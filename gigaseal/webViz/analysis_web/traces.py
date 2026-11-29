"""Trace-JSON helper shared by the analysis app and the legacy viewer."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def load_trace_payload(
    file_path: str,
    protocol: Optional[str] = None,
    max_points_per_sweep: int = 4000,
) -> Dict[str, Any]:
    """Load one recording of an ABF/NWB file and return a JSON-ready trace payload.

    NWB files can hold several protocols; only the sweeps of *protocol* are
    returned (default: the first protocol recorded). ABF files hold one
    protocol and ignore the argument. ``"protocols"`` lists every protocol in
    the file so the UI can offer the others.

    Each sweep is downsampled to at most ``max_points_per_sweep`` points so
    payloads stay small enough for Plotly to render comfortably.

    Non-finite samples are returned as ``None`` (Plotly draws a gap) so the
    payload is always strict JSON. Sweeps of unequal length (common in NWB)
    carry their own ``"time"`` array; otherwise the shared top-level
    ``"time"`` applies.

    Returns
    -------
    dict
        ``{ "file": <basename>, "protocol": <str>, "protocols": [...],
            "sweep_count": <int>, "time": [...], "sweeps": [{"index": i,
            "voltage": [...], "command": [...], ["time": [...]]}, ...] }``
    """

    from gigaseal.loadFile import ALL_PROTOCOLS, loadFile  # local import keeps app boot light

    p = Path(file_path)
    if not p.is_file():
        raise FileNotFoundError(str(p))

    protocols = recording_protocols(str(p))
    is_nwb = p.suffix.lower() == ".nwb"
    if is_nwb:
        if protocol is None:
            protocol = protocols[0] if protocols else None
        elif protocols and protocol.casefold() not in {q.casefold() for q in protocols}:
            raise ValueError(f"protocol {protocol!r} not in file; available: {protocols}")
    else:
        protocol = protocols[0] if protocols else None

    x, y, c = loadFile(str(p), protocol=(protocol if is_nwb and protocol else ALL_PROTOCOLS))[:3]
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

    return {
        "file": p.name,
        "protocol": protocol,
        "protocols": protocols,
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


@lru_cache(maxsize=256)
def _cached_protocols(file_path: str, mtime: float, size: int) -> Tuple[str, ...]:
    from gigaseal.loadFile import list_protocols

    return tuple(list_protocols(file_path))


def recording_protocols(file_path: str) -> List[str]:
    """Protocols recorded in a file (header only, cached); ``[]`` if unreadable."""
    try:
        st = Path(file_path).stat()
        return list(_cached_protocols(str(file_path), st.st_mtime, st.st_size))
    except Exception:  # noqa: BLE001 — a broken upload must not break the file list
        return []
