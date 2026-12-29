"""
tsDatabase - cell-level database for intracellular electrophysiology recordings.

Each row is one **cell**.  Columns fall into two categories:

* **Protocol columns** hold file paths (or ``;``-delimited lists of paths)
  linking recordings to the cell.  Within-cell conditions use the naming
  convention ``{protocol} - {condition}`` (e.g. ``IC1 - control``,
  ``IC1 + NE``).
* **Metadata columns** hold cell-level annotations such as ``condition``,
  ``group``, ``drug``, ``experimenter``, ``date``, ``notes``.

The database round-trips through Excel (``.xlsx``) and CSV so that
bench scientists can open and hand-edit the file.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Separator between protocol base name and condition in column headers
CONDITION_SEP = " - "

# Default metadata column names recognised on import
DEFAULT_METADATA_COLS = [
    "condition", "group", "drug", "experimenter", "date", "notes",
    "sex", "age", "animal_id", "cell_type", "well",
]

# Extra lab-CSV metadata names matched case-insensitively in addition to
# DEFAULT_METADATA_COLS. Anything matching here is auto-classified as
# metadata unless the caller overrides.
_EXTENDED_METADATA_NAMES = {
    "cell_id", "cell_num", "cell_number", "unique_id", "recording_id",
    "note", "exclude", "put. cell type", "putative cell type",
    "exclude?", "burst",
}

# Column names that, when present, suggest a per-recording row mode.
_UNIQUE_ID_CANDIDATES = ("unique_id", "recording_id", "rec_id")

# "ap_1_width_3_long_square": group 1 is the current step above rheobase (0 = rheobase)
_ABOVE_RHEO_RE = re.compile(r"_(\d+)_long_square$")

# Text columns that look numeric: pandas would reload cluster "1.10" as 1.1 and cell "0012" as 12
_TEXT_COLS = ("cell", "protocol", "condition", "source_file",
              "atlas.coarse_cluster", "atlas.fine_cluster")

_FILE_ID_RE = re.compile(r"^[A-Za-z0-9_\-./\\:]+$")


def _file_stem(path: str) -> str:
    """File name without folder and extension, for / and \\ paths alike."""
    return os.path.splitext(path.replace("\\", "/").rsplit("/", 1)[-1])[0]


def _same_file(a: str, b: str) -> bool:
    """Whether two references with the same file stem can be the same file: always, unless both
    are full paths and differ."""
    if os.path.isabs(a) and os.path.isabs(b):
        return os.path.normpath(a) == os.path.normpath(b)
    return True


# ----------------------------------------------------------------------
# Value-type sniffing helpers (module-level, pure)
# ----------------------------------------------------------------------

def _clean_header_cell(value: Any) -> str:
    """Strip a header cell to its display text; treat NaN/blank/Unnamed as ''."""
    if value is None:
        return ""
    s = str(value).strip()
    if not s or s.lower() == "nan":
        return ""
    if s.startswith("Unnamed:"):
        return ""
    return s


def _parses_as_float(value: Any) -> bool:
    """True iff *value* parses as a decimal number (and contains no ``_``).

    Python's :func:`float` accepts underscores between digits
    (``"240507_0000"`` → ``2.405070000e8``); for our purposes those are
    file-id tokens, not numbers.
    """
    s = str(value)
    if "_" in s:
        return False
    try:
        float(s)
        return True
    except (TypeError, ValueError):
        return False


def _looks_like_file_id(value: Any) -> bool:
    """Return True if *value* looks like a recording-file identifier.

    Matches bare numeric IDs ≥4 chars (``26505004``), date-stamped tokens
    (``240507_0000``, ``2025_07_25_0000``), composite labels
    (``SLICE1_CELL1_240507_0000``), and full paths with extensions.
    Excludes pure floats, plain English words, Yes/No, and short
    integers.
    """
    s = str(value).strip()
    if not s or s.lower() in {"nan", "none"}:
        return False
    if not _FILE_ID_RE.match(s):
        return False
    if not any(c.isdigit() for c in s):
        return False
    if "." in s and not ("/" in s or "\\" in s):
        # Numeric-with-decimal → metric, not file id.
        if _parses_as_float(s):
            return False
    # Pure-digit tokens must be long enough to look like an acquisition ID.
    if s.isdigit() and len(s) < 4:
        return False
    return True


def _classify_column_values(series: pd.Series) -> str:
    """Return ``'file_id'``, ``'flag'``, ``'metric'``, ``'empty'``, or ``'text'``."""
    non_empty = [
        str(v).strip() for v in series
        if pd.notna(v) and str(v).strip() not in ("", "nan", "None")
    ]
    if not non_empty:
        return "empty"
    lower = {v.lower() for v in non_empty}
    if lower <= {"yes", "no", "y", "n", "true", "false"}:
        return "flag"
    file_id_hits = sum(1 for v in non_empty if _looks_like_file_id(v))
    if file_id_hits / len(non_empty) >= 0.6:
        return "file_id"
    if all(_parses_as_float(v) for v in non_empty):
        return "metric"
    return "text"


def suggest_column_role(col: str, series: pd.Series,
                        drug_col: str = "drug") -> str:
    """Return ``'metadata'`` or ``'protocol'`` for a column.

    Name-based metadata matching wins over value sniffing so ID-shaped
    metadata (``CELL_ID``, ``DATE``, ``UNIQUE_ID``) is never mistaken
    for recording references.
    """
    meta_lookup = {m.lower() for m in DEFAULT_METADATA_COLS} \
        | set(_EXTENDED_METADATA_NAMES) \
        | {drug_col.lower()}
    base = col.split(CONDITION_SEP, 1)[0]
    if col.strip().lower() in meta_lookup or base.strip().lower() in meta_lookup:
        return "metadata"
    if _classify_column_values(series) == "file_id":
        return "protocol"
    return "metadata"


# ----------------------------------------------------------------------
# CSV header / structure helpers (module-level, pure)
# ----------------------------------------------------------------------

def _detect_header_rows(path: str, max_levels: int = 3) -> int:
    """Probe top of *path* to detect how many rows form the header (1..max_levels).

    Strategy: read a few rows raw; the header section is the run of
    leading rows whose non-empty cells are mostly *labels* rather than
    bare numeric IDs, date-stamped tokens, or floats. Returns at least 1.
    """
    try:
        probe = pd.read_csv(
            path, nrows=max_levels + 1, header=None,
            dtype=str, keep_default_na=False,
        )
    except Exception:
        return 1
    if probe.empty:
        return 1
    n_rows = min(len(probe), max_levels + 1)

    _date_stamp_re = re.compile(r"^\d{4,}[_\-]\d{2,}")

    def _is_strong_data_token(v: str) -> bool:
        if not v:
            return False
        if _parses_as_float(v):  # plain float, no underscores
            return True
        if v.isdigit() and len(v) >= 5:  # long numeric acquisition ID
            return True
        if _date_stamp_re.match(v):  # 240507_0000 / 2025_07_25_0000
            return True
        if "/" in v or "\\" in v:  # path-like
            return True
        return False

    def _is_data_row(row: pd.Series) -> bool:
        vals = [_clean_header_cell(v) for v in row]
        vals = [v for v in vals if v]
        if not vals:
            return False
        # Any strong-data token (long ID, date-stamp, float, or path)
        # is enough — header rows shouldn't contain those.
        return any(_is_strong_data_token(v) for v in vals)

    for i in range(n_rows):
        if _is_data_row(probe.iloc[i]):
            return max(1, min(i, max_levels))
    return min(n_rows, max_levels)


def _flatten_grouped_columns(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Collapse a MultiIndex column header to flat names + group map.

    .. note::
        Prefer :func:`_read_grouped_csv` for fresh reads — it bypasses
        pandas' silent deduplication of duplicate column tuples (which
        loses the very repetition we need to detect pre/post-drug
        blocks). This function is kept for in-memory DataFrames whose
        columns are already a clean :class:`pd.MultiIndex`.
    """
    if not isinstance(df.columns, pd.MultiIndex):
        return df, {c: "" for c in df.columns}

    n_levels = df.columns.nlevels
    upper_levels: List[List[str]] = []
    for i in range(n_levels - 1):
        raw = [_clean_header_cell(v) for v in df.columns.get_level_values(i)]
        upper_levels.append(raw)
    bottom = [_clean_header_cell(v) for v in df.columns.get_level_values(-1)]

    return _build_flat_from_raw(df.values, upper_levels, bottom, df.index)


def _read_grouped_csv(
    path: str, n_hdr: int,
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Read a CSV whose top ``n_hdr`` rows form a (possibly grouped) header.

    Returns ``(df_with_flat_columns, group_map)``. Bypasses pandas'
    duplicate-column auto-suffixing by reading the header rows as raw
    strings and constructing flat column names ourselves.
    """
    raw = pd.read_csv(
        path, header=None, dtype=str, keep_default_na=False,
    )
    if raw.empty:
        return pd.DataFrame(), {}
    header_rows: List[List[str]] = []
    for i in range(min(n_hdr, len(raw))):
        header_rows.append([_clean_header_cell(v) for v in raw.iloc[i].tolist()])
    data = raw.iloc[n_hdr:].reset_index(drop=True)
    # Convert empty strings back to NaN so dtype inference & ``pd.isna`` work
    data = data.replace("", pd.NA)

    upper_levels = header_rows[:-1] if n_hdr >= 2 else []
    bottom = header_rows[-1]
    return _build_flat_from_raw(data.values, upper_levels, bottom, data.index)


def _build_flat_from_raw(
    data: Any,
    upper_levels: List[List[str]],
    bottom: List[str],
    index: Any,
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Construct a flat-columned DataFrame from raw 2-D data + header rows."""
    # Forward-fill upper levels (treat blanks/Unnamed: as carry-down)
    filled_uppers: List[List[str]] = []
    for level in upper_levels:
        filled: List[str] = []
        last = ""
        for v in level:
            if not v:
                filled.append(last)
            else:
                last = v
                filled.append(v)
        filled_uppers.append(filled)

    counts: Dict[str, int] = {}
    for n in bottom:
        if n:
            counts[n] = counts.get(n, 0) + 1

    flat_names: List[Optional[str]] = []
    group_map: Dict[str, str] = {}
    seen: Dict[str, int] = {}
    emitted: set = set()
    for j, name in enumerate(bottom):
        # When the bottom-level name is blank but an upper-level group
        # exists, the upper label IS the column name (lab convention for
        # DRUG / NOTES blocks where the super-header carries the meaning).
        group_parts = [
            filled_uppers[i][j]
            for i in range(len(filled_uppers))
            if j < len(filled_uppers[i]) and filled_uppers[i][j]
        ]
        group = " / ".join(group_parts)
        if not name:
            if group_parts:
                name = group_parts[-1]
                group = " / ".join(group_parts[:-1])
            else:
                flat_names.append(None)
                continue
            # Recompute count contribution for promoted-name disambiguation
            counts[name] = counts.get(name, 0) + 1
        occ = seen.get(name, 0) + 1
        seen[name] = occ
        total = counts[name]
        if total == 1:
            flat = name
        elif total == 2:
            flat = f"{name}{CONDITION_SEP}control" if occ == 1 else f"{name}{CONDITION_SEP}drug"
        else:
            base_flat = f"{name}{CONDITION_SEP}{group}" if group else f"{name}_{occ}"
            flat = base_flat
            dedup = 2
            while flat in emitted:
                flat = f"{base_flat}_{dedup}"
                dedup += 1
        emitted.add(flat)
        flat_names.append(flat)
        group_map[flat] = group

    keep_idx = [j for j, n in enumerate(flat_names) if n is not None]
    kept_names = [flat_names[j] for j in keep_idx]
    # data is 2-D ndarray; slice columns by keep_idx
    if hasattr(data, "shape") and len(getattr(data, "shape", ())) == 2:
        sub = data[:, keep_idx] if len(keep_idx) else data[:, :0]
        df_out = pd.DataFrame(sub, index=index, columns=kept_names)
    else:
        df_out = pd.DataFrame(data, index=index)
    return df_out, group_map


def _pick_index_column(
    df: pd.DataFrame,
    cell_id_col: Optional[str],
    unique_id_col: Optional[str],
    row_mode: str,
) -> Tuple[str, str]:
    """Decide which column to use as the dataframe index and the effective row_mode.

    Returns ``(index_col_name, resolved_row_mode)``.
    """
    cols_lower = {c.lower(): c for c in df.columns}

    if unique_id_col and unique_id_col in df.columns:
        return unique_id_col, "per_recording"
    if cell_id_col and cell_id_col in df.columns:
        chosen = cell_id_col
    else:
        # Auto-detect cell-id column
        for candidate in ("cell_id", "cell", "cellid", "cellname"):
            if candidate in cols_lower:
                chosen = cols_lower[candidate]
                break
        else:
            chosen = df.columns[0]

    if row_mode == "per_recording":
        # Prefer an explicit unique-id column if one exists
        for candidate in _UNIQUE_ID_CANDIDATES:
            if candidate in cols_lower:
                return cols_lower[candidate], "per_recording"
        return chosen, "per_recording"

    if row_mode == "per_cell":
        return chosen, "per_cell"

    # row_mode == "auto"
    # An explicitly supplied cell_id_col wins over the unique-id auto-switch:
    # the caller told us which column identifies the row. Duplicates in it
    # simply mean per-recording semantics on that same index.
    if cell_id_col and cell_id_col in df.columns:
        if df[chosen].duplicated().any():
            return chosen, "per_recording"
        return chosen, "per_cell"
    for candidate in _UNIQUE_ID_CANDIDATES:
        if candidate in cols_lower:
            return cols_lower[candidate], "per_recording"
    if chosen in df.columns and df[chosen].duplicated().any():
        return chosen, "per_recording"
    return chosen, "per_cell"


# ----------------------------------------------------------------------
# File-ID → path resolution
# ----------------------------------------------------------------------

def resolve_file_ids(
    db: "tsDatabase",
    folder: str,
    *,
    extensions: Tuple[str, ...] = (".abf", ".nwb"),
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Rewrite file-ID tokens inside *db*'s protocol cells to absolute paths.

    Walks *folder* recursively, building ``{stem: path}`` for files whose
    suffix is in *extensions*. For each protocol cell in ``db.cellindex``,
    splits the value on ``;`` and replaces tokens whose ``str(stem)``
    matches a known file. Unmatched tokens are preserved. Numeric tokens
    that match by zero-stripped equality are also accepted (``"4"`` ↔
    ``"240507_0004"`` does **not** match — only exact-stem and
    int-equality matches are honoured). Tokens carrying a known extension
    (``240507_0000.abf``) or a float-coercion artefact (``26505004.0``)
    are normalised before lookup.

    Returns a summary dict ``{resolved, unresolved, samples_unresolved,
    collisions, columns_scanned}`` for the caller to surface.
    """
    folder = os.path.abspath(folder)
    stem_map: Dict[str, str] = {}
    int_map: Dict[int, str] = {}
    collisions: List[str] = []

    if os.path.isdir(folder):
        for root, _dirs, files in os.walk(folder):
            for fname in files:
                stem, ext = os.path.splitext(fname)
                if ext.lower() not in extensions:
                    continue
                full = os.path.join(root, fname)
                if stem in stem_map and stem_map[stem] != full:
                    collisions.append(stem)
                else:
                    stem_map[stem] = full
                if stem.isdigit():
                    n = int(stem)
                    if n not in int_map:
                        int_map[n] = full

    resolved = 0
    unresolved = 0
    unresolved_samples: List[str] = []
    if db.cellindex.empty:
        return {
            "resolved": 0, "unresolved": 0,
            "samples_unresolved": [], "collisions": sorted(set(collisions)),
            "columns_scanned": [],
        }

    proto_cols = db.get_protocol_columns()
    for cell in db.cellindex.index:
        for col in proto_cols:
            try:
                val = db.cellindex.at[cell, col]
            except KeyError:
                continue
            # pd.isna covers None, float NaN, and pd.NA sentinels
            if not isinstance(val, str) and pd.isna(val):
                continue
            s = str(val).strip()
            if not s or s.lower() in {"nan", "none", "<na>"}:
                continue
            tokens = [t.strip() for t in s.split(";") if t.strip()]
            new_tokens: List[str] = []
            changed = False
            for tok in tokens:
                if os.path.isabs(tok) or os.path.sep in tok or "/" in tok:
                    new_tokens.append(tok)
                    continue
                key = tok
                root, ext = os.path.splitext(key)
                if ext.lower() in extensions:
                    key = root
                # repair float-coerced IDs ("26505004.0")
                if key.endswith(".0") and key[:-2].isdigit():
                    key = key[:-2]
                hit = stem_map.get(key)
                if hit is None and key.isdigit():
                    hit = int_map.get(int(key))
                if hit:
                    new_tokens.append(hit)
                    resolved += 1
                    changed = True
                else:
                    new_tokens.append(tok)
                    unresolved += 1
                    if len(unresolved_samples) < 10:
                        unresolved_samples.append(tok)
            if changed and not dry_run:
                db.cellindex.at[cell, col] = ";".join(new_tokens)

    return {
        "resolved": resolved,
        "unresolved": unresolved,
        "samples_unresolved": unresolved_samples,
        "collisions": sorted(set(collisions)),
        "columns_scanned": list(proto_cols),
    }


# ======================================================================
# experimentalStructure - protocol & column-role registry
# ======================================================================

class experimentalStructure:
    """Track which columns are protocols vs metadata and manage conditions."""

    def __init__(self):
        # protocol name -> {altnames: [...], conditions: [...], ...}
        self._protocols: Dict[str, dict] = {}
        # set of column names that are metadata (not protocols)
        self._metadata_cols: set = set()
        self.primary: Optional[str] = None

    # -- protocols ---------------------------------------------------------

    def add_protocol(self, name: str, altnames: Optional[list] = None,
                     conditions: Optional[list] = None,
                     group: Optional[str] = None, **flags):
        """Register a protocol (idempotent).

        ``group`` records the original lab-CSV super-header (e.g. ``SIM1``,
        ``PRE / NETCLAMP``) so the grouped writer can restore it.
        """
        entry = self._protocols.setdefault(name, {
            "altnames": [],
            "conditions": [],
            "group": "",
        })
        if altnames:
            for a in altnames:
                if a not in entry["altnames"]:
                    entry["altnames"].append(a)
        if conditions:
            for c in conditions:
                if c not in entry["conditions"]:
                    entry["conditions"].append(c)
        if group is not None and group != "" and not entry.get("group"):
            entry["group"] = group
        entry.update(flags)

    def get_protocol(self, name: str) -> Optional[dict]:
        """Look up by name or altname; return the entry dict or *None*."""
        if name in self._protocols:
            return self._protocols[name]
        for pname, entry in self._protocols.items():
            if name in entry.get("altnames", []):
                return entry
        return None

    def remove_protocol(self, name: str):
        self._protocols.pop(name, None)

    def protocol_names(self) -> List[str]:
        return list(self._protocols.keys())

    def set_primary(self, name: str):
        self.primary = name

    # -- metadata columns --------------------------------------------------

    def mark_metadata(self, col: str):
        self._metadata_cols.add(col)

    def unmark_metadata(self, col: str):
        self._metadata_cols.discard(col)

    def is_metadata(self, col: str) -> bool:
        return col in self._metadata_cols

    def metadata_columns(self) -> List[str]:
        return sorted(self._metadata_cols)

    # -- serialisation helpers ---------------------------------------------

    def to_dataframe(self) -> pd.DataFrame:
        """Serialise protocol registry to a DataFrame for saving."""
        rows = []
        for name, entry in self._protocols.items():
            rows.append({
                "name": name,
                "altnames": ";".join(entry.get("altnames", [])),
                "conditions": ";".join(entry.get("conditions", [])),
                "group": entry.get("group", "") or "",
            })
        if not rows:
            return pd.DataFrame(columns=["name", "altnames", "conditions", "group"])
        return pd.DataFrame(rows)

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame) -> "experimentalStructure":
        """Reconstruct from a DataFrame (e.g. the *Protocols* sheet)."""
        exp = cls()
        if df is None or df.empty:
            return exp
        for _, row in df.iterrows():
            name = str(row.get("name", ""))
            if not name:
                continue
            raw_alt = row.get("altnames", "")
            altnames = [a for a in str(raw_alt).split(";") if a] if pd.notna(raw_alt) else []
            raw_cond = row.get("conditions", "")
            conditions = [c for c in str(raw_cond).split(";") if c] if pd.notna(raw_cond) else []
            raw_group = row.get("group", "")
            group = str(raw_group) if pd.notna(raw_group) and str(raw_group) else None
            exp.add_protocol(name, altnames=altnames, conditions=conditions,
                             group=group)
        return exp

    # -- backward-compat shims ---------------------------------------------

    @property
    def protocols(self) -> pd.DataFrame:
        """Legacy accessor - returns a DataFrame view."""
        return self.to_dataframe()

    @protocols.setter
    def protocols(self, df: pd.DataFrame):
        """Legacy setter - rebuild from DataFrame."""
        self._protocols.clear()
        if df is not None and not df.empty:
            for _, row in df.iterrows():
                name = str(row.get("name", ""))
                if not name:
                    continue
                raw_alt = row.get("altnames", "")
                altnames = [a for a in str(raw_alt).split(";") if a] if pd.notna(raw_alt) else []
                self.add_protocol(name, altnames=altnames)

    def addProtocol(self, name, flags=None, **kw):
        """Legacy wrapper."""
        flags = flags or {}
        altnames = flags.get("altnames", kw.get("altnames"))
        if isinstance(altnames, np.ndarray):
            altnames = altnames.tolist()
        if isinstance(altnames, str):
            altnames = [altnames]
        self.add_protocol(name, altnames=altnames)

    def getProtocol(self, name):
        """Legacy wrapper - returns a one-row DataFrame or None."""
        entry = self.get_protocol(name)
        if entry is None:
            return None
        return pd.DataFrame([{"name": name, **entry}])

    def setPrimary(self, name):
        self.set_primary(name)


# ======================================================================
# tsDatabase
# ======================================================================

class tsDatabase:
    """Cell-level database mapping cells -> protocols -> recording files.

    The main data structure is ``cellindex``, a :class:`pandas.DataFrame`
    where each row is a cell and columns are either *protocol* columns
    (holding file paths) or *metadata* columns (holding annotations).

    Protocol columns may encode within-cell conditions using the naming
    convention ``{base_protocol} - {condition}`` (see ``CONDITION_SEP``).
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    #: Link columns of the feature store (everything else is a feature).
    FEATURE_LINK_COLS = ["cell", "protocol", "condition", "source_file"]

    def __init__(self, path: Optional[str] = None,
                 exp: Optional[experimentalStructure] = None):
        self.path: str = path or os.getcwd()
        self.exp: experimentalStructure = exp or experimentalStructure()
        self.cellindex: pd.DataFrame = pd.DataFrame()
        self.cellindex.index.name = "cell"
        # Dedicated per-recording feature store (kept out of cellindex so the
        # hand-editable cell sheet stays lean even with many features).
        self.features: pd.DataFrame = pd.DataFrame(columns=self.FEATURE_LINK_COLS)
        self._save_path: Optional[str] = None  # last-used save location

    # ------------------------------------------------------------------
    # Cell CRUD
    # ------------------------------------------------------------------

    def add_cell(self, name: str, metadata: Optional[dict] = None):
        """Add a new cell row.  *metadata* sets cell-level columns."""
        if name in self.cellindex.index:
            logger.warning("Cell %r already exists", name)
            return
        row: Dict[str, Any] = {}
        if metadata:
            for k, v in metadata.items():
                row[k] = v
                self.exp.mark_metadata(k)
        new_row = pd.DataFrame([row], index=pd.Index([name], name="cell"))
        # align columns
        for col in self.cellindex.columns:
            if col not in new_row.columns:
                new_row[col] = None
        self.cellindex = pd.concat([self.cellindex, new_row])

    def remove_cell(self, name: str):
        """Remove a cell row and the cell's features."""
        self.cellindex = self.cellindex.drop(index=name, errors="ignore")
        self.features = self.features[self.features["cell"] != name].reset_index(drop=True)

    def rename_cell(self, old: str, new: str):
        """Rename a cell (index label)."""
        if old not in self.cellindex.index:
            logger.warning("Cell %r not found", old)
            return
        self.cellindex = self.cellindex.rename(index={old: new})
        self.features = self.features.assign(cell=self.features["cell"].replace({old: new}))

    def cell_names(self) -> List[str]:
        return list(self.cellindex.index)

    def get_cell(self, name: str) -> dict:
        """Return a single cell as a flat dict."""
        if name not in self.cellindex.index:
            return {}
        return self.cellindex.loc[name].to_dict()

    def cell_count(self) -> int:
        return len(self.cellindex)

    # ------------------------------------------------------------------
    # Metadata CRUD
    # ------------------------------------------------------------------

    def set_cell_metadata(self, cell: str, key: str, value):
        """Set a metadata column value for a cell."""
        self.exp.mark_metadata(key)
        if key not in self.cellindex.columns:
            self.cellindex[key] = None
        if cell in self.cellindex.index:
            self.cellindex.loc[cell, key] = value
        else:
            logger.warning("Cell %r not found", cell)

    def get_metadata_columns(self) -> List[str]:
        """Return metadata column names present in cellindex."""
        return [c for c in self.cellindex.columns if self.exp.is_metadata(c)]

    # ------------------------------------------------------------------
    # Protocol / column CRUD
    # ------------------------------------------------------------------

    @staticmethod
    def _col_name(protocol: str, condition: Optional[str] = None) -> str:
        if condition:
            return f"{protocol}{CONDITION_SEP}{condition}"
        return protocol

    def add_protocol(self, name: str, condition: Optional[str] = None):
        """Add a protocol column (creates column if missing)."""
        col = self._col_name(name, condition)
        if col not in self.cellindex.columns:
            self.cellindex[col] = None
        # register in experimental structure
        conds = [condition] if condition else None
        self.exp.add_protocol(name, conditions=conds)

    def remove_protocol(self, name: str, condition: Optional[str] = None):
        """Drop a protocol column."""
        col = self._col_name(name, condition)
        if col in self.cellindex.columns:
            self.cellindex = self.cellindex.drop(columns=[col])
        if not condition:
            self.exp.remove_protocol(name)

    def get_protocol_columns(self) -> List[str]:
        """Return protocol column names (non-metadata) in cellindex."""
        return [c for c in self.cellindex.columns if not self.exp.is_metadata(c)]

    def protocol_base_name(self, col: str) -> str:
        """Extract the base protocol name (strip condition suffix)."""
        if CONDITION_SEP in col:
            return col.split(CONDITION_SEP, 1)[0]
        return col

    def protocol_condition(self, col: str) -> Optional[str]:
        """Extract the condition suffix, or None."""
        if CONDITION_SEP in col:
            return col.split(CONDITION_SEP, 1)[1]
        return None

    # ------------------------------------------------------------------
    # File assignment
    # ------------------------------------------------------------------

    def assign_file(self, cell: str, protocol: str, filepath: str,
                    condition: Optional[str] = None, *, append: bool = False):
        """Assign a recording file to *cell* under *protocol*.

        If *append* is True and the cell already has a value, append with
        ``;`` (multi-file protocol support).
        """
        col = self._col_name(protocol, condition)
        # ensure column exists
        if col not in self.cellindex.columns:
            self.add_protocol(protocol, condition)
        if cell not in self.cellindex.index:
            logger.warning("Cell %r not found - creating it", cell)
            self.add_cell(cell)

        existing = self.cellindex.loc[cell, col]
        if append and pd.notna(existing) and str(existing).strip():
            paths = str(existing).split(";")
            if filepath not in paths:
                paths.append(filepath)
            self.cellindex.loc[cell, col] = ";".join(paths)
        else:
            self.cellindex.loc[cell, col] = filepath

    def unassign_file(self, cell: str, protocol: str,
                      condition: Optional[str] = None):
        """Clear the file assignment for a cell+protocol."""
        col = self._col_name(protocol, condition)
        if col in self.cellindex.columns and cell in self.cellindex.index:
            self.cellindex.loc[cell, col] = None

    def get_file_list(self, cell: str, protocol: str,
                      condition: Optional[str] = None) -> List[str]:
        """Return the list of file paths for a cell+protocol."""
        col = self._col_name(protocol, condition)
        if col not in self.cellindex.columns or cell not in self.cellindex.index:
            return []
        val = self.cellindex.loc[cell, col]
        if pd.isna(val) or not str(val).strip():
            return []
        return [p.strip() for p in str(val).split(";") if p.strip()]

    # ------------------------------------------------------------------
    # Save / Load - Excel (.xlsx)
    # ------------------------------------------------------------------

    def save_xlsx(self, path: str, *,
                  feature_export: Literal["none", "sheet", "merged"] = "sheet") -> str:
        """Save to a multi-sheet Excel workbook.

        Sheets: *CellIndex*, *Protocols*, *_config*, *_metadata_cols*, and
        (when features exist and ``feature_export="sheet"``) *Features*.

        ``feature_export`` controls how computed features surface:

        * ``"sheet"`` (default) - write the raw feature store to a
          dedicated *Features* worksheet; *CellIndex* stays lean.
        * ``"merged"`` - left-join per-cell features into the *CellIndex*
          sheet (wide table); no separate *Features* sheet.
        * ``"none"`` - omit features entirely.
        """
        if not path.endswith(".xlsx"):
            path += ".xlsx"

        has_features = not self.features.empty
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            # main table (optionally merged with per-cell features)
            if feature_export == "merged" and has_features:
                main = self.get_features(merge=True)
            else:
                main = self.cellindex
            main.to_excel(writer, sheet_name="CellIndex", index=True)

            # protocol registry
            self.exp.to_dataframe().to_excel(writer, sheet_name="Protocols", index=False)

            # config
            pd.DataFrame({
                "key": ["version", "created_by", "database_type", "path"],
                "value": ["2.0", "gigaseal", "tsDatabase", self.path],
            }).to_excel(writer, sheet_name="_config", index=False)

            # metadata column list (so we know which cols are metadata on load)
            pd.DataFrame({
                "column": sorted(self.exp._metadata_cols),
            }).to_excel(writer, sheet_name="_metadata_cols", index=False)

            # raw feature store
            if feature_export == "sheet" and has_features:
                self.features.to_excel(writer, sheet_name="Features", index=False)

        self._save_path = path
        logger.info("Database saved to %s", path)
        return path

    def load_xlsx(self, path: str):
        """Load from a multi-sheet Excel workbook (a path or a binary file object)."""
        self.cellindex = pd.read_excel(path, sheet_name="CellIndex", index_col=0, converters={0: str})
        self.cellindex.index.name = "cell"

        try:
            proto_df = pd.read_excel(path, sheet_name="Protocols")
            self.exp = experimentalStructure.from_dataframe(proto_df)
        except Exception:
            logger.warning("No Protocols sheet found - using empty registry")
            self.exp = experimentalStructure()

        try:
            meta_df = pd.read_excel(path, sheet_name="_metadata_cols")
            for col in meta_df["column"]:
                self.exp.mark_metadata(str(col))
        except Exception:
            # fall back: guess metadata cols by name
            for col in self.cellindex.columns:
                if col.lower() in {m.lower() for m in DEFAULT_METADATA_COLS}:
                    self.exp.mark_metadata(col)

        try:
            cfg = pd.read_excel(path, sheet_name="_config")
            cfg_dict = dict(zip(cfg["key"], cfg["value"]))
            if isinstance(cfg_dict.get("path"), str):  # an empty cell reads as NaN
                self.path = cfg_dict["path"]
        except Exception:
            pass

        try:
            self.features = pd.read_excel(path, sheet_name="Features",
                                          dtype={c: str for c in _TEXT_COLS})
        except Exception:
            self.clear_features()

        self._save_path = path if isinstance(path, (str, os.PathLike)) else None
        logger.info("Database loaded from %s (%d cells)", path, len(self.cellindex))

    # ------------------------------------------------------------------
    # Save / Load - CSV
    # ------------------------------------------------------------------

    def save_csv(self, path: str, *, grouped: bool = False,
                 drug_col: str = "drug",
                 feature_export: Literal["none", "separate", "merged"] = "separate") -> str:
        """Save ``cellindex`` as a CSV.

        With ``grouped=False`` (default) emit a flat single-row header.
        With ``grouped=True`` emit a two-row header where row 0 holds
        the lab group labels (recovered from ``exp._protocols[name]["group"]``)
        and row 1 holds the column names. Conditioned columns of the
        form ``base - control`` / ``base - drug`` are reduced back to
        ``base`` on row 1 so the spreadsheet matches the lab convention.

        ``feature_export`` controls how computed features surface:

        * ``"separate"`` (default) - write the raw feature store to a
          sidecar ``<name>_features.csv`` (keeps the cell sheet clean).
        * ``"merged"`` - left-join per-cell features into the flat CSV
          (only honoured when ``grouped=False``; falls back to a sidecar
          for grouped output).
        * ``"none"`` - omit features entirely.
        """
        if not path.endswith(".csv"):
            path += ".csv"

        has_features = not self.features.empty

        def _write_feature_sidecar() -> None:
            if has_features and feature_export == "separate":
                side = path[:-4] + "_features.csv"
                self.features.to_csv(side, index=False)
                logger.info("Features exported to %s", side)

        if not grouped:
            if feature_export == "merged" and has_features:
                main = self.get_features(merge=True)
            else:
                main = self.cellindex
            main.to_csv(path, index=True)
            _write_feature_sidecar()
            logger.info("Database exported to %s", path)
            return path

        # Build a two-level column header
        df = self.cellindex.copy()
        meta_cols = set(self.get_metadata_columns())
        group_row: List[str] = []
        name_row: List[str] = []
        for col in df.columns:
            if col in meta_cols:
                group_row.append("")
                name_row.append(str(col))
                continue
            base = self.protocol_base_name(col)
            cond = self.protocol_condition(col)
            entry = self.exp.get_protocol(base) or {}
            stored_group = (entry.get("group") or "").strip()
            if cond == "control":
                group_label = stored_group or "PRE"
            elif cond == "drug":
                group_label = stored_group or drug_col.upper()
            else:
                group_label = stored_group
            group_row.append(group_label)
            name_row.append(base)

        # Write manually so the index column slot sits inline with the
        # header rows (pandas' to_csv would emit the index *name* on its
        # own line when the columns are a MultiIndex, breaking
        # round-tripping).
        index_label = str(df.index.name) if df.index.name else "cell"
        import csv as _csv
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = _csv.writer(fh)
            w.writerow([""] + group_row)
            w.writerow([index_label] + name_row)
            for idx, row in zip(df.index, df.itertuples(index=False, name=None)):
                w.writerow(
                    [idx] + [
                        "" if pd.isna(v) else v for v in row
                    ]
                )
        _write_feature_sidecar()
        logger.info("Database exported (grouped) to %s", path)
        return path

    def load_csv(self, path: str,
                 cell_id_col: Optional[str] = None,
                 protocol_cols: Optional[List[str]] = None,
                 metadata_cols: Optional[List[str]] = None,
                 *,
                 header_rows: Optional[int] = None,
                 header_mode: Literal["auto", "flat", "grouped"] = "auto",
                 row_mode: Literal["auto", "per_cell", "per_recording"] = "auto",
                 drug_col: str = "drug",
                 unique_id_col: Optional[str] = None):
        """Load from a CSV. Supports 1-, 2-, and 3-row headers.

        Parameters
        ----------
        path
            CSV file to load.
        cell_id_col
            Column name to use as the cell-id index. Auto-detected from
            ``CELL_ID``/``cell``/``cell_id`` when omitted.
        protocol_cols, metadata_cols
            Optional explicit classification. Anything not listed is
            auto-classified.
        header_rows
            Force a specific header depth (1, 2, or 3). ``None`` =
            auto-detect via :func:`_detect_header_rows`.
        header_mode
            ``"auto"`` (default) uses :func:`_detect_header_rows`;
            ``"flat"`` forces a single-row header; ``"grouped"`` forces
            multi-row reading (uses ``header_rows`` if set, else 2).
        row_mode
            ``"auto"`` chooses ``per_recording`` when a unique-id column
            is present or the cell-id column has duplicates; otherwise
            ``per_cell``.
        drug_col
            Name of the metadata column carrying drug labels (case-
            insensitive). Always marked as metadata when present.
        unique_id_col
            Explicit per-recording key column (forces ``per_recording``).
        """
        # 1. Decide header depth
        if header_mode == "flat":
            n_hdr = 1
        elif header_mode == "grouped":
            n_hdr = header_rows if header_rows else 2
        else:  # auto
            n_hdr = header_rows if header_rows else _detect_header_rows(path)
        n_hdr = max(1, min(n_hdr, 3))

        # 2. Read raw
        if n_hdr == 1:
            # dtype=str stops pandas float-coercing bare numeric IDs
            # ("26505004" → 26505004.0), which breaks file-ID resolution.
            df = pd.read_csv(path, dtype=str, keep_default_na=False)
            df = df.replace("", pd.NA)
            group_map: Dict[str, str] = {c: "" for c in df.columns}
        else:
            df, group_map = _read_grouped_csv(path, n_hdr)

        # 3-5. Delegate index selection + column classification + assignment
        # to the shared ingestion path (also used by from_dataframe).
        resolved_row_mode = self._ingest_dataframe(
            df, group_map,
            cell_id_col=cell_id_col,
            protocol_cols=protocol_cols,
            metadata_cols=metadata_cols,
            row_mode=row_mode,
            drug_col=drug_col,
            unique_id_col=unique_id_col,
        )
        self._save_path = path
        logger.info(
            "Database loaded from CSV %s (%d rows, header_rows=%d, mode=%s)",
            path, len(self.cellindex), n_hdr, resolved_row_mode,
        )

    def _ingest_dataframe(self, df: pd.DataFrame,
                          group_map: Optional[Dict[str, str]] = None,
                          *,
                          cell_id_col: Optional[str] = None,
                          protocol_cols: Optional[List[str]] = None,
                          metadata_cols: Optional[List[str]] = None,
                          row_mode: str = "auto",
                          drug_col: str = "drug",
                          unique_id_col: Optional[str] = None) -> str:
        """Populate ``cellindex`` + ``exp`` from an already-parsed DataFrame.

        Shared by :meth:`load_csv` and :meth:`from_dataframe`. ``group_map``
        maps each column name to its lab group label (empty strings for
        flat sources). Columns not listed in ``protocol_cols`` /
        ``metadata_cols`` are auto-classified by name and value type.
        Returns the resolved row mode.
        """
        if group_map is None:
            group_map = {c: "" for c in df.columns}

        # Pick the index column and resolve row mode
        idx_col, resolved_row_mode = _pick_index_column(
            df, cell_id_col, unique_id_col, row_mode,
        )
        if idx_col in df.columns:
            df = df.set_index(idx_col)
        # Drop rows with empty / sentinel index values
        df = df[df.index.notna()]
        df = df[~df.index.astype(str).str.strip().isin({"", "_", "nan", "None"})]
        df.index.name = "cell"

        # The database is cell-level: the index must be unique. When multiple
        # rows share a cell id (per-recording source indexed by cell), collapse
        # them into one cell, keeping the first non-null value per column so
        # file assignments spread across rows are aggregated.
        if not df.index.is_unique:
            df = df.groupby(level=0, sort=False).first()
            df.index.name = "cell"

        # Build experimentalStructure and classify columns
        self.exp = experimentalStructure()
        explicit_meta = {c for c in (metadata_cols or [])}
        explicit_proto = {c for c in (protocol_cols or [])}

        for col in df.columns:
            base = self.protocol_base_name(col)
            cond = self.protocol_condition(col)
            group_label = group_map.get(col, "")

            if col in explicit_meta:
                self.exp.mark_metadata(col)
                continue
            if col in explicit_proto:
                self.exp.add_protocol(
                    base, conditions=[cond] if cond else None,
                    group=group_label or None,
                )
                continue

            # Auto-classify: name-based metadata match wins, then value type
            if suggest_column_role(col, df[col], drug_col) == "protocol":
                self.exp.add_protocol(
                    base, conditions=[cond] if cond else None,
                    group=group_label or None,
                )
            else:
                # flag / metric / text / empty → safest as metadata
                self.exp.mark_metadata(col)

        self.cellindex = df
        return resolved_row_mode

    def from_dataframe(self, df: pd.DataFrame, *,
                       filename_cols: Optional[List[str]] = None,
                       cell_id_col: Optional[str] = None,
                       metadata_cols: Optional[List[str]] = None,
                       protocol_cols: Optional[List[str]] = None,
                       row_mode: str = "auto",
                       drug_col: str = "drug",
                       unique_id_col: Optional[str] = None) -> bool:
        """Ingest an in-memory DataFrame (flat single-row header).

        The DataFrame counterpart to :meth:`load_csv`: each row is a
        cell (or recording), each column is auto-classified into a
        *protocol* (holds file ids/paths) or *metadata* column unless
        explicitly listed. ``filename_cols`` is a backward-compatible
        alias for ``protocol_cols``. Returns ``True`` on success.
        """
        if df is None or getattr(df, "empty", True):
            logger.error("from_dataframe: received an empty DataFrame")
            return False
        protos = protocol_cols if protocol_cols is not None else filename_cols
        df = df.copy()
        group_map = {c: "" for c in df.columns}
        resolved = self._ingest_dataframe(
            df, group_map,
            cell_id_col=cell_id_col,
            protocol_cols=protos,
            metadata_cols=metadata_cols,
            row_mode=row_mode,
            drug_col=drug_col,
            unique_id_col=unique_id_col,
        )
        self._save_path = None
        logger.info(
            "Database loaded from DataFrame (%d rows, mode=%s)",
            len(self.cellindex), resolved,
        )
        return True

    # ------------------------------------------------------------------
    # Feature store (computed features attached to recordings)
    # ------------------------------------------------------------------

    def import_spike_data(self, csv_path: str, *,
                          prefix: str = "spike_",
                          filename_col: str = "filename",
                          create_missing: bool = False) -> Dict[str, Any]:
        """Import a computed-feature CSV and attach features to cells.

        Each CSV row is matched to a recording by comparing its
        ``filename_col`` value's *stem* (basename without extension)
        against the file ids/paths stored in the database's protocol
        columns. Matched feature values go to :attr:`features` (one row
        per matched CSV row), with columns renamed to
        ``{prefix}{feature}``; rows imported earlier for the same
        recording and prefix are replaced (see :meth:`add_features`). Non-feature link columns
        (``foldername``/``folder``/``protocol``/``filepath``) are skipped.

        Parameters
        ----------
        csv_path
            Path to the feature CSV (e.g. a spike-finder output).
        prefix
            Prefix applied to imported feature column names.
        filename_col
            Column in the CSV holding the recording filename.
        create_missing
            When True, rows whose filename matches no existing recording
            create a new cell (named after the file stem) and assign the
            file under its ``protocol`` value (or ``spike_analysis``).

        Returns
        -------
        dict
            ``{matched, unmatched, replaced, feature_cols, samples_unmatched}``.
        """
        spike_df = pd.read_csv(csv_path)
        if filename_col not in spike_df.columns:
            raise ValueError(
                f"CSV must contain a {filename_col!r} column; "
                f"found {list(spike_df.columns)}"
            )

        return self.add_features(spike_df, prefix=prefix, filename_col=filename_col,
                                 create_missing=create_missing)

    def _file_index(self) -> Dict[str, List[Tuple[str, str, Optional[str], str]]]:
        """File stem -> [(cell, base protocol, condition, stored value), ...] over the protocol columns."""
        index: Dict[str, List[Tuple[str, str, Optional[str], str]]] = {}
        for col in self.get_protocol_columns():
            base, cond = self.protocol_base_name(col), self.protocol_condition(col)
            for cell, val in self.cellindex[col].items():
                if pd.isna(val):
                    continue
                for tok in (t.strip() for t in str(val).split(";")):
                    if tok:
                        index.setdefault(_file_stem(tok), []).append((str(cell), base, cond, tok))
        return index

    def add_features(self, df: pd.DataFrame, *,
                     prefix: str,
                     filename_col: str = "filename",
                     create_missing: bool = False,
                     default_protocol: str = "spike_analysis",
                     use_row_protocol: bool = True) -> Dict[str, Any]:
        """Attach a computed-feature table (one or more rows per recording) to the cells.

        Rows are matched to the recordings in the protocol columns by path when both sides have
        one, otherwise by file stem. Matched rows go to :attr:`features` with the feature columns
        renamed to ``{prefix}{feature}``. Rows of the same recording that were added earlier with
        the same *prefix* are replaced, so analysing a file again updates it.

        With *create_missing*, a recording that is not in the database gets a new cell named after
        the file, assigned under the row's ``protocol`` (if *use_row_protocol*) or *default_protocol*.

        Returns ``{matched, unmatched, replaced, feature_cols, samples_unmatched}``.
        """
        if filename_col not in df.columns:
            raise ValueError(f"the feature table must contain a {filename_col!r} column; "
                             f"found {list(df.columns)}")
        link_like = {
            filename_col.lower(), "foldername", "folder", "protocol",
            "filename", "filepath", "file_path", "path",
        }
        feature_cols = [c for c in df.columns if str(c).lower() not in link_like]
        index = self._file_index()

        matched = 0
        unmatched = 0
        samples_unmatched: List[str] = []
        new_rows: List[Dict[str, Any]] = []
        for row in df.to_dict(orient="records"):
            raw_name = row[filename_col]
            if pd.isna(raw_name):
                continue
            raw_name = str(raw_name)
            stem = _file_stem(raw_name)
            targets = [t for t in index.get(stem, []) if _same_file(raw_name, t[3])]
            if not targets:
                if not create_missing:
                    unmatched += 1
                    if len(samples_unmatched) < 10:
                        samples_unmatched.append(raw_name)
                    continue
                cell, n = stem, 2
                while cell in self.cellindex.index and stem in index:
                    cell, n = f"{stem}_{n}", n + 1  # another file of the same name
                if cell not in self.cellindex.index:
                    self.add_cell(cell)
                proto = row.get("protocol") if use_row_protocol else None
                proto = "" if proto is None or pd.isna(proto) else str(proto).strip()
                proto = proto or default_protocol
                self.assign_file(cell, proto, raw_name, append=True)
                targets = [(cell, self.protocol_base_name(proto), self.protocol_condition(proto), raw_name)]
                index.setdefault(stem, []).extend(targets)

            for cell, base, cond, _tok in targets:
                new_rows.append({
                    "cell": cell, "protocol": base, "condition": cond, "source_file": raw_name,
                    **{f"{prefix}{c}": row[c] for c in feature_cols},
                })
                matched += 1

        replaced = 0
        if new_rows:
            add_df = pd.DataFrame(new_rows)
            replaced = self._drop_feature_rows(add_df, prefix)
            self.features = (add_df if self.features.empty
                             else pd.concat([self.features, add_df], ignore_index=True))

        logger.info(
            "add_features: %d matched (%d rows replaced), %d unmatched, %d feature columns",
            matched, replaced, unmatched, len(feature_cols),
        )
        return {
            "matched": matched,
            "unmatched": unmatched,
            "replaced": replaced,
            "feature_cols": [f"{prefix}{c}" for c in feature_cols],
            "samples_unmatched": samples_unmatched,
        }

    def _drop_feature_rows(self, new: pd.DataFrame, prefix: str) -> int:
        """Drop the stored *prefix* rows of the recordings in *new*; returns how many."""
        if self.features.empty:
            return 0

        def keys(frame):
            link = frame[["cell", "protocol", "condition"]].astype(object)
            link = link.where(link.notna(), "").astype(str)
            return list(zip(link["cell"], link["protocol"], link["condition"],
                            frame["source_file"].map(lambda f: _file_stem(str(f)))))

        cols = [c for c in self.features.columns
                if c not in self.FEATURE_LINK_COLS and str(c).startswith(prefix)]
        fresh = set(keys(new))
        stale = (np.array([k in fresh for k in keys(self.features)], dtype=bool)
                 & self.features[cols].notna().any(axis=1).to_numpy(dtype=bool))
        self.features = self.features[~stale].reset_index(drop=True)
        return int(stale.sum())

    # ------------------------------------------------------------------
    # Long square features and the DANDI atlas map
    # ------------------------------------------------------------------

    #: Prefixes of the long square features and of their place on the DANDI atlas map.
    LONG_SQUARE_PREFIX = "long_square."
    ATLAS_PREFIX = "atlas."

    def add_long_square(self, df: pd.DataFrame, *, create_missing: bool = True) -> Dict[str, Any]:
        """Add a LongSquareAnalysis table (one row per recording; "file" or "filename" column).

        New recordings get a cell each. The columns per current step above rheobase
        (``ap_1_width_3_long_square``) are left out: there are over a thousand, and different ones for
        each cell. Returns the :meth:`add_features` summary.
        """
        name_col = "file" if "file" in df.columns else "filename"
        keep = [c for c in df.columns
                if not ((m := _ABOVE_RHEO_RE.search(str(c))) and m.group(1) != "0")]
        return self.add_features(df[keep], prefix=self.LONG_SQUARE_PREFIX, filename_col=name_col,
                                 create_missing=create_missing, default_protocol="long_square",
                                 use_row_protocol=False)

    def long_square_table(self) -> pd.DataFrame:
        """The stored long square rows with their original column names, plus "cell" and "file".
        The index is that of :attr:`features`."""
        cols = [c for c in self.features.columns if str(c).startswith(self.LONG_SQUARE_PREFIX)]
        rows = self.features[self.features[cols].notna().any(axis=1).astype(bool)] if cols \
            else self.features.iloc[:0]
        out = rows[cols].rename(columns=lambda c: c[len(self.LONG_SQUARE_PREFIX):])
        out.insert(0, "cell", rows["cell"])
        out.insert(1, "file", rows["source_file"])
        return out

    def map_to_atlas(self) -> pd.DataFrame:
        """Place every recording with long square features on the DANDI atlas map.

        The result (``atlas.map_x``, ``atlas.fine_cluster``, ...; see
        :func:`gigaseal.database.atlas_map.map_cells`) is stored in the recording's row of
        :attr:`features` and returned without the prefix. Each recording is placed on its own: a
        merged per-cell row could mix features of several files.
        """
        from gigaseal.database.atlas_map import MAP_COLUMNS, map_cells

        mapped = map_cells(self.long_square_table())
        stored = mapped.rename(columns=lambda c: f"{self.ATLAS_PREFIX}{c}").reindex(self.features.index)
        old = [f"{self.ATLAS_PREFIX}{c}" for c in MAP_COLUMNS]
        self.features = pd.concat([self.features.drop(columns=old, errors="ignore"), stored], axis=1)
        return mapped

    def get_features(self, merge: bool = False) -> pd.DataFrame:
        """Return the feature store.

        With ``merge=False`` (default) return the raw per-recording
        store. With ``merge=True`` aggregate features to one row per
        cell (last non-null value) and left-join onto ``cellindex`` for
        a wide per-cell view.
        """
        if not merge or self.features.empty:
            return self.features.copy()
        feat_cols = [c for c in self.features.columns
                     if c not in self.FEATURE_LINK_COLS]
        if not feat_cols:
            return self.cellindex.copy()
        agg = self.features.groupby("cell")[feat_cols].last()
        return self.cellindex.join(agg, how="left")

    def to_anndata(self):
        """Return the feature store as an :class:`anndata.AnnData`.

        ``obs`` holds the link columns (cell/protocol/condition/source),
        ``X`` the numeric feature matrix, ``var`` the feature names.
        Requires the optional ``anndata`` package (``gigaseal[web]``).
        """
        try:
            import anndata as ad
        except ImportError as exc:  # pragma: no cover - optional dep
            raise ImportError(
                "to_anndata() requires the 'anndata' package. "
                "Install it via: pip install 'gigaseal[web]'"
            ) from exc

        link_cols = [c for c in self.FEATURE_LINK_COLS
                     if c in self.features.columns]
        feat_cols = [c for c in self.features.columns if c not in link_cols]
        obs = self.features[link_cols].reset_index(drop=True).copy()
        obs.index = obs.index.astype(str)
        # h5py cannot serialize object columns containing None/NaN (e.g. an
        # unset ``condition``); coerce string-like obs columns to plain str.
        for col in obs.columns:
            if obs[col].dtype == object or isinstance(obs[col].dtype, pd.StringDtype):
                obs[col] = obs[col].fillna("").astype(str)
        if feat_cols:
            X = (self.features[feat_cols]
                 .apply(pd.to_numeric, errors="coerce")
                 .to_numpy(dtype=float))
        else:
            X = np.empty((len(self.features), 0), dtype=float)
        var = pd.DataFrame({"feature_name": feat_cols}, index=feat_cols)
        return ad.AnnData(X=X, obs=obs, var=var)

    def save_h5ad(self, path: str) -> str:
        """Write the feature store to an AnnData ``.h5ad`` file."""
        if not path.endswith(".h5ad"):
            path += ".h5ad"
        self.to_anndata().write_h5ad(path)
        logger.info("Features exported to %s", path)
        return path

    # ------------------------------------------------------------------
    # Convenience: new empty database
    # ------------------------------------------------------------------

    def clear(self):
        """Reset to an empty database."""
        self.cellindex = pd.DataFrame()
        self.cellindex.index.name = "cell"
        self.exp = experimentalStructure()
        self.clear_features()
        self._save_path = None

    def clear_features(self):
        """Reset the feature store to empty."""
        self.features = pd.DataFrame(columns=self.FEATURE_LINK_COLS)

    def next_cell_name(self) -> str:
        """Generate the next auto-incremented cell name."""
        n = self.cell_count() + 1
        while f"Cell_{n:03d}" in self.cellindex.index:
            n += 1
        return f"Cell_{n:03d}"

    # ------------------------------------------------------------------
    # Backward-compat shims (old API -> new API)
    # ------------------------------------------------------------------

    def addEntry(self, name: str, paths=None):
        """Legacy: add a cell, optionally with files."""
        self.add_cell(name)
        if paths is not None:
            if isinstance(paths, (str, os.PathLike)):
                paths = [paths]
            for p in paths:
                try:
                    from ..dataset import cellData
                    cd = cellData(str(p))
                    proto = getattr(cd, "protocol", "unknown")
                    self.assign_file(name, proto, str(p))
                except Exception as exc:
                    logger.warning("Could not parse %s: %s", p, exc)

    def addProtocol(self, cell, protocol, **kwargs):
        """Legacy: add protocol column and optionally assign a file path."""
        path = kwargs.pop("path", None)
        self.add_protocol(protocol)
        if path and cell in self.cellindex.index:
            self.assign_file(cell, protocol, path)

    def updateEntry(self, name, **kwargs):
        """Legacy: update cell-level values."""
        for key, val in kwargs.items():
            if key in self.get_protocol_columns():
                self.cellindex.loc[name, key] = val
            else:
                self.set_cell_metadata(name, key, val)

    def save(self, path):
        """Legacy: save to Excel."""
        return self.save_xlsx(path)

    def load_from_excel(self, path):
        """Legacy: load from Excel."""
        self.load_xlsx(path)

    def getEntries(self):
        return self.cellindex.to_dict(orient="records")

    def getCells(self):
        return self.cellindex.to_dict(orient="index")
