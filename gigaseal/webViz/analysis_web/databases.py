"""Cell databases for the analysis web app: tsDatabase workbooks (.xlsx) on disk.

The lab profile keeps named databases in one folder shared by everyone who can log in
(``WebConfig.database_root``). The public profile keeps them inside the browser session's own
folder, so they are private to it and deleted with it. They hold results and file names, not the
recordings. The same workbook opens in the desktop database builder.

Locks and the cache live in this process: run the app with a single worker.
"""

from __future__ import annotations

import io
import logging
import os
import re
import tempfile
import threading
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import List, Optional

import pandas as pd

from gigaseal.database.tsDatabase import tsDatabase

from .config import WebConfig
from .session import QuotaError, SessionStore

logger = logging.getLogger(__name__)

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _-]{0,59}")
_SESSION_FOLDER = "databases"
_CACHE_SIZE = 4
_MAX_PER_SESSION = 5  # public profile
# Uncompressed size allowed for an uploaded workbook (a small .xlsx can unpack to gigabytes)
_MAX_UNPACKED_MB = {"public": 40, "lab": 1024}


class DatabaseError(QuotaError):
    """A database request that cannot be done; carries the HTTP status like QuotaError."""


class ExistingRecordings(Exception):
    """Some recordings are already in the database and the caller did not say what to do."""

    def __init__(self, names: List[str]):
        super().__init__(f"already in the database: {', '.join(names)}")
        self.names = names


def _stem(name) -> str:
    return os.path.splitext(os.path.basename(str(name)))[0]


class DatabaseStore:
    def __init__(self, config: WebConfig, sessions: SessionStore):
        self.config = config
        self.sessions = sessions
        self._locks: dict = {}
        self._cache: "OrderedDict[Path, tuple]" = OrderedDict()  # path -> (mtime_ns, tsDatabase)
        self._guard = threading.Lock()

    @property
    def shared(self) -> bool:
        return self.config.database_root is not None

    # ------------------------------------------------------------------
    # Files
    # ------------------------------------------------------------------

    def _folder(self, sid: str) -> Path:
        return Path(self.config.database_root) if self.shared else self.sessions.dir_for(sid) / _SESSION_FOLDER

    def _path(self, sid: str, name: str) -> Path:
        name = (name or "").strip()
        if not _NAME.fullmatch(name):
            raise DatabaseError("a database name has 1-60 letters, digits, spaces, - or _, "
                                "and starts with a letter or digit")
        return self._folder(sid) / f"{name}.xlsx"

    def _lock(self, path: Path) -> threading.RLock:
        with self._guard:
            return self._locks.setdefault(path, threading.RLock())

    def _load(self, path: Path) -> tsDatabase:
        """The database at path; call with its lock held."""
        if not path.is_file():
            raise DatabaseError(f"no database named {path.stem!r}", status_code=404)
        mtime = path.stat().st_mtime_ns
        with self._guard:
            hit = self._cache.get(path)
            if hit and hit[0] == mtime:
                self._cache.move_to_end(path)
                return hit[1]
        db = tsDatabase()
        db.load_xlsx(str(path))
        self._remember(path, db)
        return db

    def _remember(self, path: Path, db: tsDatabase) -> None:
        with self._guard:
            self._cache[path] = path.stat().st_mtime_ns, db
            self._cache.move_to_end(path)
            while len(self._cache) > _CACHE_SIZE:
                self._cache.popitem(last=False)

    def _forget(self, path: Path) -> None:
        with self._guard:
            self._cache.pop(path, None)

    def _save(self, path: Path, db: tsDatabase) -> None:
        """Write next to the file, then swap it in, so a crash never leaves half a database."""
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".saving_", suffix=".xlsx", dir=path.parent)
        os.close(fd)
        try:
            db.path = ""  # server folders are of no use to whoever opens the file
            db.save_xlsx(tmp)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            self._forget(path)  # db was changed in memory but not saved
            raise
        self._remember(path, db)

    def _check_new(self, sid: str, path: Path) -> None:
        if path.exists():
            raise DatabaseError(f"there is already a database named {path.stem!r}", status_code=409)
        if not self.shared and len(self.list(sid)) >= _MAX_PER_SESSION:
            raise DatabaseError(f"a session can hold {_MAX_PER_SESSION} databases")

    # ------------------------------------------------------------------
    # Operations
    # ------------------------------------------------------------------

    def list(self, sid: str) -> List[dict]:
        folder = self._folder(sid)
        if not folder.is_dir():
            return []
        files = [p for p in folder.glob("*.xlsx") if _NAME.fullmatch(p.stem)]
        return [{"name": p.stem, "modified": p.stat().st_mtime}
                for p in sorted(files, key=lambda p: p.stem.lower())]

    def create(self, sid: str, name: str) -> str:
        path = self._path(sid, name)
        with self._lock(path):
            self._check_new(sid, path)
            self._save(path, tsDatabase())
        return path.stem

    def upload(self, sid: str, name: str, stream) -> str:
        """Store an uploaded database workbook under a new name."""
        path = self._path(sid, name)
        data = stream.read()
        limit = _MAX_UNPACKED_MB.get(self.config.profile, 40)
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                too_big = sum(i.file_size for i in zf.infolist()) > limit * 1024 * 1024
        except zipfile.BadZipFile:
            raise DatabaseError("not an Excel workbook (.xlsx)", status_code=415) from None
        if too_big:
            raise DatabaseError(f"the workbook unpacks to more than {limit} MB", status_code=413)
        db = tsDatabase()
        try:
            db.load_xlsx(io.BytesIO(data))
        except Exception as exc:  # noqa: BLE001 - whatever pandas / openpyxl raise on a foreign file
            raise DatabaseError(f"not a gigaseal database workbook: {exc}", status_code=415) from None
        if any(c not in db.features.columns for c in db.FEATURE_LINK_COLS):
            db.clear_features()
        with self._lock(path):
            self._check_new(sid, path)
            db.map_to_atlas()  # never trust, or keep, positions from another atlas version
            self._save(path, db)
        return path.stem

    def add_long_square(self, sid: str, name: str, table: pd.DataFrame,
                        on_existing: Optional[str] = None) -> dict:
        """Add a job's long square table and place it on the atlas map.

        A recording is identified by its file name. If some are in the database already, on_existing
        decides: "replace" or "skip"; None raises ExistingRecordings and changes nothing."""
        if on_existing not in (None, "replace", "skip"):
            raise DatabaseError("on_existing must be 'replace' or 'skip'")
        path = self._path(sid, name)
        with self._lock(path):
            db = self._load(path)
            stored = set(db.long_square_table()["file"].map(_stem))
            known = table["filename"].map(_stem).isin(stored)
            if known.any() and on_existing is None:
                raise ExistingRecordings(table.loc[known, "filename"].tolist())
            if on_existing == "skip":
                table = table[~known]
            skipped = int(known.sum()) if on_existing == "skip" else 0
            replaced = int(known.sum()) - skipped
            if len(table):
                try:
                    db.add_long_square(table)
                    db.map_to_atlas()
                except BaseException:
                    self._forget(path)  # half-changed copy
                    raise
                self._save(path, db)
        return {"added": len(table) - replaced, "replaced": replaced, "skipped": skipped,
                "cells": db.cell_count()}

    def remove_cell(self, sid: str, name: str, cell: str) -> None:
        path = self._path(sid, name)
        with self._lock(path):
            db = self._load(path)
            if cell not in db.cellindex.index:
                raise DatabaseError(f"no cell {cell!r} in {path.stem!r}", status_code=404)
            db.remove_cell(cell)
            self._save(path, db)

    def recordings(self, sid: str, name: str) -> pd.DataFrame:
        """The long square rows of a database (a copy), with "cell" and "file" columns."""
        path = self._path(sid, name)
        with self._lock(path):
            return self._load(path).long_square_table()

    def read_bytes(self, sid: str, name: str) -> bytes:
        path = self._path(sid, name)
        with self._lock(path):
            if not path.is_file():
                raise DatabaseError(f"no database named {path.stem!r}", status_code=404)
            return path.read_bytes()
