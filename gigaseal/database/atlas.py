"""The DANDI atlas long square features: how they are computed, checked and exported.

AtlasParams / ATLAS_V1 / rank_atlas define the features. Any change there changes the
features: bump the version and rebuild the atlas. QC_FEATURE_BOUNDS / feature_qc_flags flag
implausible feature values (gigaseal flags them; the atlas build drops those cells).
load_schema / to_atlas_frame export a feature table to the atlas reference columns for
patchOTDA. The values were tuned in intraSPCA_DANDI_explorer/dandi_scraper, which imports
them from here.

numpy / pandas only, so this module works without ipfx.
"""
import json
from dataclasses import dataclass, asdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


# ======================================================================
# Feature definition
# ======================================================================

@dataclass(frozen=True)
class AtlasParams:
    version: str
    # Cutoff (Hz) of the Bessel filter ipfx applies before taking dv/dt, which sets spike detection,
    # threshold, upstroke, downstroke and their ratio. gigaseal caps it at 0.8 x Nyquist, so 10 kHz
    # recordings are always filtered at 4 kHz; 4000 puts every cell on that footing, 10000 is the old
    # fixed value (see the atlas repo's figures/filter_test).
    dvdt_filter_hz: float
    # ipfx spike threshold target, as a fraction of the sweep's mean upstroke (ipfx default 0.05).
    # At 0.05 thresholds in fast trains slide back to the AHP trough and get rejected by the 5 ms
    # threshold-to-peak limit, and a slow ramp to the first spike puts its threshold at stimulus
    # onset; 0.2 fixes both and leaves rheobase unchanged (thresholds ~0.6 mV higher).
    spike_thresh_frac: float
    # How far before the stimulus start (s) the spike detector's window opens. ipfx only counts a spike on an
    # upward dv/dt crossing inside the window; in some datasets (000008, 000035) the voltage leaves
    # baseline 0.1-0.3 ms before the recorded current step, so on strong steps the charging crossing
    # fell just before the window and the first spike, riding on it, was never detected. 0.5 ms
    # recovered all of them (1,137 sweeps in a 1,421-cell sample) with no change to rheobase.
    # Only the spike detector moves: ipfx reads each sweep's stim amplitude from the current right after
    # the train extractor's start (shifting that too gives 0 pA and no rheobase), and latency and the
    # subthreshold features stay measured from the true step.
    stim_start_lead_s: float
    amp_interval: int          # pA bins above rheobase for the _N_ columns
    max_above_rheo: float | None
    target_duration: float     # s; run ranking prefers steps closest to this
    min_peak: float = -25.0
    subthresh_min_amp: float = -200.0

    def as_dict(self):
        return asdict(self)


ATLAS_V1 = AtlasParams(
    version="atlas_v1",
    dvdt_filter_hz=4000,
    spike_thresh_frac=0.2,
    stim_start_lead_s=0.0005,
    amp_interval=20,
    max_above_rheo=None,
    target_duration=1.0,
)


def rank_atlas(g, start_times, end_times, amps, volts, target_duration=ATLAS_V1.target_duration):
    """Sort key for picking the long square run, lower wins: step duration closest to
    target_duration, has both hyper- and depolarizing steps, spans rest-ish and spiking
    voltages, earliest in the recording (most likely baseline), then most sweeps.

    volts is LongSquareRun.volts_range, a [min, max] pair per candidate, so the voltage
    checks look at the whole group."""
    duration = end_times[g[0]] - start_times[g[0]]
    a = np.asarray(amps)[g]
    v = np.asarray(volts)[g]
    coverage = int((a < 0).any()) + int((a > 0).any())
    vm_coverage = int((v < -60).any()) + int((v > -10).any())
    return (round(abs(duration - target_duration), 2), -coverage, -vm_coverage, g[0] // 10, -len(g))


# ======================================================================
# Feature-range QC
# ======================================================================

# Plausible range of each feature, in the raw ipfx units. These are generally very liberal (for
# example, input_resistance shouldn't actually measure 0): a value outside is a detection or
# scaling artifact, not biology.
QC_FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "input_resistance": (10, 1e9),  # ohms
    "sag_nearest_minus_100": (-5, 5),  # unitless, ratio
    # Thresholds below -70 mV sit on v_baseline: the detector picked up stim onset, not a spike.
    "ap_1_threshold_v_0_long_square": (-70, 100),  # mV
    "tau": (0.01 / 1000, 0.4),  # seconds
    "ap_1_width_0_long_square": (0.1 / 1000, 10 / 1000),  # seconds
    "ap_1_fast_trough_v_0_long_square": (-100, 0),  # mV
    "avg_rate_0_long_square": (0, 500),  # Hz probably shouldnt be above 500, but maybe?
    "ap_1_upstroke_0_long_square": (0, 2000),  # mV/ms, above this is a detection/scaling artifact
    "ap_mean_upstroke_0_long_square": (0, 2000),  # mV/ms
    # A bump on the AP peak double-detected as a 2nd spike gives a mean threshold >0 mV and
    # a sub-0.12 ms mean width (gap in the distribution between 0.12 and 0.2 ms).
    "ap_mean_threshold_v_0_long_square": (-100, 0),  # mV
    "ap_mean_width_0_long_square": (0.15 / 1000, 10 / 1000),  # seconds
    "ap_1_downstroke_0_long_square": (-2000, 0),  # mV/ms, a positive downstroke is a detection error
    "ap_1_upstroke_downstroke_ratio_0_long_square": (0, 50),  # unitless, negative only if downstroke > 0
    "ap_mean_upstroke_downstroke_ratio_0_long_square": (0, 50),  # unitless
    # First spike <1 ms after step onset is a stim/capacitive artifact. These cells also
    # carry the implausible 250-290 Hz rheobase rates.
    "latency_0_long_square": (0.001, 5),  # seconds
}


def feature_qc_flags(features, bounds=None) -> list[str]:
    """Flags for features outside their plausible range, e.g. "latency_0_long_square<0.001".
    features is a dict or Series of one cell's features; missing or NaN values are not flagged."""
    bounds = QC_FEATURE_BOUNDS if bounds is None else bounds
    flags = []
    for name, (lo, hi) in bounds.items():
        value = features.get(name) if hasattr(features, "get") else None
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if np.isnan(value):
            continue
        if value < lo:
            flags.append(f"{name}<{lo:g}")
        elif value > hi:
            flags.append(f"{name}>{hi:g}")
    return flags


# ======================================================================
# Export for patchOTDA
# ======================================================================

SCHEMA_PATH = Path(__file__).with_name("atlas_schema_v1.json")


def load_schema(path=SCHEMA_PATH) -> dict:
    """The atlas schema: {"version", "index", "features": [...]}. A feature is either
    {"name", "column", "scale"} (a renamed, rescaled column) or {"name", "columns": [a, b],
    "op": "difference", "scale"} (derived: (a - b) * scale)."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def _default_schema() -> dict:
    return load_schema()


#columns that hold the data file, in gigaseal results ("filename" in the web app's sheets)
_FILE_COLUMNS = ("file", "filename")


def _cell_ids(df: pd.DataFrame) -> pd.Index:
    """One id per row: the file stem from the "file" (or "filename") column, with _2, _3, ...
    appended to repeats. Falls back to the frame's own index if there is no such column."""
    col = next((c for c in _FILE_COLUMNS if c in df.columns), None)
    if col is None:
        return pd.Index(df.index.astype(str))
    stems = [Path(str(f).replace("\\", "/")).stem for f in df[col]]
    seen, ids = {}, []
    for s in stems:
        seen[s] = seen.get(s, 0) + 1
        ids.append(s if seen[s] == 1 else f"{s}_{seen[s]}")
    return pd.Index(ids)


def _numeric(df, col):
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
    return np.full(len(df), np.nan)


def _schema_columns(schema) -> set:
    """Every input column the schema reads."""
    cols = set()
    for f in schema["features"]:
        cols.update(f["columns"] if "columns" in f else [f["column"]])
    return cols


def to_atlas_frame(df: pd.DataFrame, schema=None) -> pd.DataFrame:
    """Rename and rescale a long square feature table (one row per cell) to the atlas reference
    columns, so patchOTDA can match them by name (the raw ipfx names carry no units).
    Index: file stem (made unique). Features missing from df, or not numeric, become NaN.
    Keeps feature_schema (the schema version if df has none) and qc_flags, so patchOTDA can
    warn about, or drop, cells extracted with non-atlas settings or flagged values."""
    schema = schema or _default_schema()
    out = pd.DataFrame(index=_cell_ids(df))
    for f in schema["features"]:
        if "columns" in f:
            if f.get("op") != "difference" or len(f["columns"]) != 2:
                raise ValueError(f"unsupported derived feature in the atlas schema: {f}")
            a, b = f["columns"]
            values = _numeric(df, a) - _numeric(df, b)
        else:
            values = _numeric(df, f["column"])
        out[f["name"]] = values * f["scale"]
    out["feature_schema"] = (df["feature_schema"].to_numpy() if "feature_schema" in df.columns
                             else schema["version"])
    out["qc_flags"] = df["qc_flags"].fillna("").to_numpy() if "qc_flags" in df.columns else ""
    out.index.name = schema["index"]
    return out


def is_atlas_table(df, schema=None) -> bool:
    """True if df is a long square feature table: it has the feature_schema column every
    LongSquareAnalysis row carries (even when the features failed), or a column the schema reads."""
    if df is None:
        return False
    cols = set(df.columns)
    return "feature_schema" in cols or bool(_schema_columns(schema or _default_schema()) & cols)


def find_atlas_table(sheets: dict, schema=None):
    """The long square feature table among a results workbook's sheets: "Raw" from a long square
    run, or "<module> · Raw" from a multi-module web job; None if there is none. Summary sheets
    are never used: they drop the text columns (feature_schema, qc_flags)."""
    schema = schema or _default_schema()
    names = [n for n in sheets if n == "Raw" or str(n).endswith("· Raw")]
    names.sort(key=lambda n: (not str(n).startswith("long_square"), n != "Raw"))
    for name in names:
        if is_atlas_table(sheets[name], schema):
            return sheets[name]
    return None


def write_atlas_csv(df: pd.DataFrame, path, schema=None) -> Path:
    """Write the patchOTDA CSV for a long square feature table: "Cell ID" first, then the atlas
    reference columns, feature_schema and qc_flags. Raises ValueError if df is not a long square
    table (none of the schema's columns)."""
    schema = schema or _default_schema()
    if not is_atlas_table(df, schema):
        raise ValueError("no long square atlas features in this table: run the long_square analysis first")
    path = Path(path)
    to_atlas_frame(df, schema).to_csv(path, encoding="utf-8")
    return path
