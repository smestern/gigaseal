"""Trace-JSON helper shared by the analysis app and the legacy viewer."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


def load_trace_payload(file_path: str, max_points_per_sweep: int = 4000) -> Dict[str, Any]:
    """Load an ABF/NWB file and return a JSON-ready trace payload.

    Each sweep is downsampled to at most ``max_points_per_sweep`` points so
    payloads stay small enough for Plotly to render comfortably.

    Non-finite samples are returned as ``None`` (Plotly draws a gap) so the
    payload is always strict JSON. Sweeps of unequal length (common in NWB)
    carry their own ``"time"`` array; otherwise the shared top-level
    ``"time"`` applies.

    Returns
    -------
    dict
        ``{ "file": <basename>, "protocol": <str>, "sweep_count": <int>,
            "time": [...], "sweeps": [{"index": i, "voltage": [...],
            "command": [...], ["time": [...]]}, ...] }``
    """

    from gigaseal.loadFile import loadFile  # local import keeps app boot light

    p = Path(file_path)
    if not p.is_file():
        raise FileNotFoundError(str(p))

    x, y, c = loadFile(str(p))[:3]
    xs, ys, cs = _as_sweep_list(x), _as_sweep_list(y), _as_sweep_list(c)
    n_sweeps = len(ys)
    if n_sweeps == 0:
        raise ValueError("file contains no sweeps")

    lengths = {len(sweep) for sweep in ys}
    ragged = len(lengths) > 1
    n_samples = max(lengths)
    stride = max(1, n_samples // max_points_per_sweep)

    time_axis = _clean(xs[0][::stride])
    sweeps = []
    for i in range(n_sweeps):
        entry = {
            "index": int(i),
            "voltage": _clean(ys[i][::stride]),
            "command": _clean(cs[i][::stride]) if i < len(cs) else [],
        }
        if ragged and i < len(xs):
            entry["time"] = _clean(xs[i][::stride])
        sweeps.append(entry)

    protocol = _peek_protocol(file_path)

    return {
        "file": p.name,
        "protocol": protocol,
        "sweep_count": int(n_sweeps),
        "samples_original": int(n_samples),
        "samples_returned": len(time_axis),
        "time": time_axis,
        "sweeps": sweeps,
    }


def _as_sweep_list(arr) -> List[np.ndarray]:
    """Return a list of 1-D float arrays, one per sweep.

    Handles regular 2-D arrays, a single 1-D sweep, and ragged object arrays
    (``loadNWB`` returns ``dtype=object`` when sweep lengths differ).
    """
    a = np.asarray(arr, dtype=object) if isinstance(arr, list) else np.asarray(arr)
    if a.dtype != object and a.ndim == 1:
        return [a.astype(float)]
    if a.dtype != object:
        return [row.astype(float) for row in a.reshape(a.shape[0], -1)]
    return [np.asarray(row, dtype=float).ravel() for row in a]


def _clean(values: np.ndarray) -> list:
    """Float array → list with non-finite entries replaced by ``None``."""
    v = np.asarray(values, dtype=float)
    return np.where(np.isfinite(v), v, None).tolist()


def _peek_protocol(file_path: str) -> Optional[str]:
    """Best-effort protocol name lookup; returns None on any failure."""

    try:
        import pyabf  # type: ignore

        if file_path.lower().endswith(".abf"):
            abf = pyabf.ABF(file_path, loadData=False)
            return getattr(abf, "protocol", None)
    except Exception:  # noqa: BLE001
        return None
    return None
