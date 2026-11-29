"""Turn :class:`~gigaseal.analysis.AnalysisResult` objects into named sheets.

The web app shows (and exports) each job as an ordered set of tables:

* generic modules → ``Summary`` (one row per file), any module-supplied
  sheets, then ``Raw`` (one row per sweep / file);
* ``legacy_spike`` → the desktop *spike finder* workbook layout: a
  ``Spike Count`` sheet ordered by :func:`featureExtractor.organize_data_frames`
  plus one sheet per running-bin feature (``Trough``, ``Peak``, …);
* multi-module presets → a ``Cell Summary`` (each module's per-file table
  outer-joined on ``filename``) followed by every module's own sheets.

Server-side paths are stripped: every sheet is keyed by a ``filename`` column
holding the upload's basename.
"""

from __future__ import annotations

import io
import json
import logging
import ntpath
import posixpath
import re
import zipfile
from collections import OrderedDict
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .json_provider import json_safe

logger = logging.getLogger(__name__)

KEY = "filename"
Sheets = "OrderedDict[str, pd.DataFrame]"

# Columns that leak server-side directory paths.
_PATH_COLUMNS = ("foldername", "__fold_name")
# Row-index columns that are meaningless once averaged into a per-file row.
_INDEX_COLUMNS = ("sweep", "sweep_number")


def _basename(value):
    if not isinstance(value, str):
        return value
    return posixpath.basename(ntpath.basename(value))


def normalize_sheet(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Replace the absolute ``file`` path with a leading ``filename`` column."""
    if df is None:
        return pd.DataFrame()
    df = df.copy()
    if df.index.name in ("file", KEY):
        df = df.reset_index()
    if "file" in df.columns:
        # The framework's ``file`` column is authoritative; module-supplied
        # ``filename`` values can be placeholders (e.g. "unamed_<uuid>").
        names = df["file"].map(_basename)
        df = df.drop(columns=["file"])
        if KEY in df.columns:
            df[KEY] = names
        else:
            df.insert(0, KEY, names)
    if KEY in df.columns:
        df[KEY] = df[KEY].map(_basename)
        lead = [KEY] + (["protocol"] if "protocol" in df.columns else [])
        df = df[lead + [c for c in df.columns if c not in lead]]
    df = df.drop(columns=[c for c in _PATH_COLUMNS if c in df.columns])
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------
# Per-module sheet builders
# ----------------------------------------------------------------------


def _generic_sheets(result) -> Sheets:
    sheets: Sheets = OrderedDict()
    try:
        summary = normalize_sheet(result.summary_dataframe())
        # An averaged sweep index is meaningless in a per-file row.
        sheets["Summary"] = summary.drop(
            columns=[c for c in _INDEX_COLUMNS if c in summary.columns])
    except Exception:  # noqa: BLE001 — a summary bug must not hide the raw data
        logger.exception("summary_dataframe failed for %s", result.name)
    for name, frame in result.sheets.items():
        sheets[str(name)] = normalize_sheet(frame)
    sheets["Raw"] = normalize_sheet(result.to_dataframe())
    return sheets


def _legacy_spike_sheets(result) -> Sheets:
    """Mirror the desktop ``spike_count_*.xlsx`` workbook."""
    from gigaseal.featureExtractor import organize_data_frames, running_lab

    sheets: Sheets = OrderedDict()
    spike = result.to_dataframe()
    if spike is not None and not spike.empty:
        try:
            _, spike, _ = organize_data_frames(None, spike, None)
        except Exception:  # noqa: BLE001 — fall back to native order
            logger.exception("organize_data_frames failed; keeping native order")
        sheets["Spike Count"] = normalize_sheet(spike)

    running = normalize_sheet(result.sheets.get("Running Bin"))
    if not running.empty:
        id_cols = [c for c in (KEY, "protocol", "Sweep Number") if c in running.columns]
        for label in running_lab:
            cols = [c for c in running.columns if label in c and c not in id_cols]
            if cols:
                sheets[label] = running[id_cols + cols]
    return sheets


_BUILDERS: Dict[str, Callable] = {"legacy_spike": _legacy_spike_sheets}


def build_module_sheets(module_name: str, result) -> Sheets:
    """Ordered, non-empty display sheets for one module's batch result."""
    builder = _BUILDERS.get(module_name, _generic_sheets)
    sheets = builder(result)
    return OrderedDict((k, v) for k, v in sheets.items() if v is not None and not v.empty)


def build_cell_summary(per_module: Iterable[Tuple[str, Sheets]]) -> pd.DataFrame:
    """Outer-join each module's first (per-recording) sheet.

    Rows are keyed by ``filename`` plus ``protocol`` when present (an NWB
    file holds one recording per protocol). Feature columns are prefixed
    ``<module>.`` so features from different modules never collide.
    """
    merged: Optional[pd.DataFrame] = None
    for name, sheets in per_module:
        if not sheets:
            continue
        primary = next(iter(sheets.values()))
        if KEY not in primary.columns:
            continue
        primary = primary.drop(columns=[c for c in _INDEX_COLUMNS if c in primary.columns])
        own_keys = [c for c in (KEY, "protocol") if c in primary.columns]
        primary = primary.drop_duplicates(subset=own_keys, keep="first")
        primary = primary.rename(
            columns={c: f"{name}.{c}" for c in primary.columns if c not in own_keys})
        if merged is None:
            merged = primary
            continue
        keys = [c for c in own_keys if c in merged.columns]
        extra = [c for c in own_keys if c not in keys]
        primary = primary.rename(columns={c: f"{name}.{c}" for c in extra})
        merged = merged.merge(primary, on=keys, how="outer")
    return merged if merged is not None else pd.DataFrame()


def combine_sheets(per_module: List[Tuple[str, Sheets]]) -> Sheets:
    """Final job sheets: single module as-is, or Cell Summary + prefixed sheets."""
    per_module = [(n, s) for n, s in per_module if s]
    if len(per_module) == 1:
        return per_module[0][1]
    out: Sheets = OrderedDict()
    summary = build_cell_summary(per_module)
    if not summary.empty:
        out["Cell Summary"] = summary
    for name, sheets in per_module:
        for sheet_name, frame in sheets.items():
            out[f"{name} · {sheet_name}"] = frame
    return out


# ----------------------------------------------------------------------
# Selection + export
# ----------------------------------------------------------------------


def select_columns(df: pd.DataFrame, columns: Optional[Sequence[str]]) -> pd.DataFrame:
    """Keep ``filename`` / ``protocol`` plus *columns* (in sheet order). ``None`` → all."""
    if columns is None:
        return df
    wanted = set(columns) | {KEY, "protocol"}
    keep = [c for c in df.columns if c in wanted]
    return df[keep]


def apply_selection(
    sheets: Sheets,
    columns: Optional[Dict[str, Sequence[str]]] = None,
    only: Optional[Sequence[str]] = None,
) -> Sheets:
    """Restrict to sheet names in *only* and per-sheet column lists in *columns*."""
    columns = columns or {}
    out: Sheets = OrderedDict()
    for name, frame in sheets.items():
        if only is not None and name not in only:
            continue
        out[name] = select_columns(frame, columns.get(name))
    return out


def _fmt_scalar(v) -> str:
    if v is None:
        return ""
    if isinstance(v, (float, np.floating)):
        return "" if not np.isfinite(v) else repr(float(v))
    return str(v)


def _cell_to_text(v):
    """List / array / dict cells → one spreadsheet-friendly string."""
    if isinstance(v, np.ndarray):
        v = v.tolist()
    if isinstance(v, (list, tuple)):
        return "; ".join(_fmt_scalar(x) for x in v)
    if isinstance(v, dict):
        return json.dumps(json_safe(v))
    return v


def export_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns[df.dtypes == object]:
        df[col] = df[col].map(_cell_to_text)
    return df.replace([np.inf, -np.inf], np.nan)


_BAD_SHEET_CHARS = re.compile(r"[\[\]:*?/\\]")


def _unique_names(names: Iterable[str], limit: int, pattern: re.Pattern) -> List[str]:
    seen: Dict[str, int] = {}
    out = []
    for name in names:
        base = pattern.sub("_", name).strip() or "sheet"
        candidate = base[:limit]
        i = 1
        while candidate.lower() in seen:
            suffix = f" ({i})"
            candidate = base[: limit - len(suffix)] + suffix
            i += 1
        seen[candidate.lower()] = 1
        out.append(candidate)
    return out


def to_xlsx(sheets: Sheets) -> io.BytesIO:
    """Multi-sheet workbook (Excel caps sheet names at 31 characters)."""
    buf = io.BytesIO()
    names = _unique_names(sheets.keys(), 31, _BAD_SHEET_CHARS)
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        if not sheets:
            pd.DataFrame().to_excel(writer, sheet_name="empty", index=False)
        for safe, frame in zip(names, sheets.values()):
            export_frame(frame).to_excel(writer, sheet_name=safe, index=False)
    buf.seek(0)
    return buf


_BAD_FILE_CHARS = re.compile(r"[^A-Za-z0-9._ -]+")


def to_csv_bytes(frame: pd.DataFrame) -> bytes:
    return export_frame(frame).to_csv(index=False, lineterminator="\n").encode("utf-8")


def to_zip(sheets: Sheets) -> io.BytesIO:
    """One CSV per sheet."""
    buf = io.BytesIO()
    names = _unique_names(sheets.keys(), 80, _BAD_FILE_CHARS)
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for safe, frame in zip(names, sheets.values()):
            zf.writestr(f"{safe}.csv", to_csv_bytes(frame))
    buf.seek(0)
    return buf
