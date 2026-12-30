"""Background analysis job runner for the web app.

Wraps :func:`gigaseal.analysis.runner.run_batch` in a thread pool. A job runs
one module (custom mode) or several (preset); the result is kept in memory as
ordered named sheets (see :mod:`.results`) and served / exported on demand.

A global cap limits concurrent jobs per ``WebConfig.max_concurrent_jobs``;
overflow is reported back as HTTP 429 by the route layer. Finished jobs are
dropped after the session TTL.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd

from .config import WebConfig
from .results import KEY, build_module_sheets, combine_sheets

logger = logging.getLogger(__name__)

_MAX_WARNINGS = 50
ATLAS_SHEET = "Atlas Map"
_MAX_JOBS_PER_SESSION = 20


@dataclass
class Job:
    job_id: str
    session_id: str
    label: str  # module name (custom mode) or preset id
    modules: List[str]
    file_paths: List[str]
    params: Dict[str, Dict[str, Any]]  # {module_name: {param: value}}
    selected_sweeps: Optional[List[int]]
    preset: Optional[str] = None
    # Protocol filter passed to run_batch (case-insensitive substring, as in
    # the desktop app). None → every protocol of every file.
    protocol: Optional[str] = None
    status: str = "queued"  # queued | running | done | error
    progress: float = 0.0  # 0.0–1.0
    completed: int = 0
    total: int = 0
    current_module: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    error: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    sheets: "OrderedDict[str, pd.DataFrame]" = field(default_factory=OrderedDict, repr=False)

    @property
    def module_name(self) -> str:
        return self.label

    def sheet(self, name: Optional[str] = None) -> Optional[pd.DataFrame]:
        if not self.sheets:
            return None
        if name is None:
            return next(iter(self.sheets.values()))
        return self.sheets.get(name)

    def _has_atlas_table(self) -> bool:
        from gigaseal.database.atlas import find_atlas_table

        return bool(self.sheets) and find_atlas_table(self.sheets) is not None

    def to_dict(self) -> dict:
        first = self.sheet()
        return {
            "job_id": self.job_id,
            "module": self.label,
            "preset": self.preset,
            "protocol": self.protocol,
            "modules": self.modules,
            "current_module": self.current_module,
            "status": self.status,
            "progress": round(self.progress, 3),
            "completed": self.completed,
            "total": self.total,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "warnings": self.warnings,
            "sheets": [
                {"name": name, "columns": [str(c) for c in df.columns], "row_count": int(len(df))}
                for name, df in self.sheets.items()
            ],
            # a long square table to export for patchOTDA (/export/atlas.csv)
            "atlas_csv": self.status == "done" and self._has_atlas_table(),
            "atlas_map": ATLAS_SHEET in self.sheets,
            # Primary-sheet shortcuts (kept for older clients).
            "columns": [str(c) for c in first.columns] if first is not None else [],
            "row_count": int(len(first)) if first is not None else 0,
        }


class JobManager:
    """Thread-pooled job manager with a global concurrency cap."""

    def __init__(self, config: WebConfig):
        self.config = config
        self._jobs: Dict[str, Job] = {}
        self._lock = threading.RLock()
        # Threads, not processes: the job store is in-memory and the
        # app is meant to run as a single gunicorn worker.
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, config.max_concurrent_jobs),
            thread_name_prefix="gigaseal-job",
        )

    # ------------------------------------------------------------------
    # Submission
    # ------------------------------------------------------------------

    def submit(
        self,
        session_id: str,
        modules: List[str],
        file_paths: List[str],
        params: Optional[Dict[str, Dict[str, Any]]] = None,
        selected_sweeps: Optional[List[int]] = None,
        preset: Optional[str] = None,
        protocol: Optional[str] = None,
    ) -> Job:
        self.prune()
        with self._lock:
            active = sum(
                1 for j in self._jobs.values() if j.status in ("queued", "running")
            )
            if active >= self.config.max_concurrent_jobs:
                raise JobRejected(
                    f"server is busy ({active}/{self.config.max_concurrent_jobs} "
                    "concurrent jobs); please retry shortly"
                )
            job = Job(
                job_id=uuid.uuid4().hex[:12],
                session_id=session_id,
                label=preset or modules[0],
                modules=list(modules),
                file_paths=list(file_paths),
                params=dict(params or {}),
                selected_sweeps=selected_sweeps,
                preset=preset,
                protocol=protocol,
                total=len(file_paths) * len(modules),
            )
            self._jobs[job.job_id] = job
        self._executor.submit(self._run, job)
        return job

    # ------------------------------------------------------------------
    # Lookup / maintenance
    # ------------------------------------------------------------------

    def get(self, session_id: str, job_id: str) -> Optional[Job]:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None or job.session_id != session_id:
            return None
        return job

    def list_for_session(self, session_id: str) -> List[Job]:
        with self._lock:
            return [j for j in self._jobs.values() if j.session_id == session_id]

    def prune(self, now: Optional[float] = None) -> int:
        """Drop finished jobs older than the session TTL, and cap per-session history."""
        now = now or time.time()
        cutoff = now - self.config.session_ttl_h * 3600
        removed = 0
        with self._lock:
            for jid, job in list(self._jobs.items()):
                if job.finished_at is not None and job.finished_at < cutoff:
                    del self._jobs[jid]
                    removed += 1
            by_session: Dict[str, List[Job]] = {}
            for job in self._jobs.values():
                if job.finished_at is not None:
                    by_session.setdefault(job.session_id, []).append(job)
            for jobs in by_session.values():
                jobs.sort(key=lambda j: j.created_at)
                for job in jobs[:-_MAX_JOBS_PER_SESSION]:
                    del self._jobs[job.job_id]
                    removed += 1
        return removed

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def _warn(self, job: Job, module_name: str, message: str) -> None:
        for path in job.file_paths:
            message = message.replace(path, os.path.basename(path))
        line = f"{module_name}: {message}"
        if line not in job.warnings and len(job.warnings) < _MAX_WARNINGS:
            job.warnings.append(line)

    def _add_atlas_map(self, job: Job, sheets) -> None:
        """Add an "Atlas Map" sheet if the job has long square features. The features are the
        result; a problem with the map is only a note."""
        from gigaseal.database.atlas import find_atlas_table

        table = find_atlas_table(sheets)
        if table is None:
            return
        try:
            from gigaseal.database.atlas_map import map_cells

            keys = [c for c in (KEY, "protocol") if c in table.columns]
            sheets[ATLAS_SHEET] = pd.concat([table[keys], map_cells(table)], axis=1)
        except Exception as exc:  # noqa: BLE001
            logger.exception("job %s: atlas map failed", job.job_id)
            self._warn(job, "atlas map", f"{type(exc).__name__}: {exc}")

    def _run(self, job: Job) -> None:
        # Local imports keep test-time import light and avoid pulling
        # IPFX during app construction.
        from gigaseal.analysis import get as get_module, run_batch

        job.status = "running"
        job.started_at = time.time()
        n_files = len(job.file_paths)

        try:
            per_module = []
            for mi, name in enumerate(job.modules):
                job.current_module = name
                registered = get_module(name)
                if registered is None:
                    self._warn(job, name, "module is not registered; skipped")
                    continue
                # Fresh instance with this job's per-module overrides.
                module = type(registered)(**job.params.get(name, {}))

                def on_progress(done: int, total: int, _mi: int = mi) -> None:
                    job.completed = _mi * n_files + done
                    job.progress = job.completed / job.total if job.total else 0.0

                try:
                    result = run_batch(
                        module,
                        job.file_paths,
                        protocol_filter=job.protocol,
                        selected_sweeps=job.selected_sweeps,
                        n_jobs=1,
                        progress_callback=on_progress,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.exception("job %s: module %s failed", job.job_id, name)
                    self._warn(job, name, f"{type(exc).__name__}: {exc}")
                    continue

                for msg in list(result.errors) + list(result.warnings):
                    self._warn(job, name, str(msg))
                per_module.append((name, build_module_sheets(name, result)))
                job.completed = (mi + 1) * n_files
                job.progress = job.completed / job.total if job.total else 1.0

            sheets = combine_sheets(per_module)
            if not sheets:
                detail = "; ".join(job.warnings[:3]) or "no rows produced"
                raise RuntimeError(f"analysis produced no results ({detail})")
            self._add_atlas_map(job, sheets)
            job.sheets = sheets
            job.progress = 1.0
            job.status = "done"
        except Exception as exc:  # noqa: BLE001
            logger.exception("job %s failed", job.job_id)
            job.error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            job.status = "error"
        finally:
            job.current_module = None
            job.finished_at = time.time()


class JobRejected(Exception):
    """Raised when the global concurrency cap blocks a new submission."""
