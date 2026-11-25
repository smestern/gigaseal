"""Strict, spec-compliant JSON for every response of the analysis web app.

Flask's default provider serialises ``float('nan')`` as a bare ``NaN`` token
(``app.json.allow_nan`` is *not* a real setting), which the browser's
``JSON.parse`` rejects — that silently broke trace plots and job polling.
:class:`SafeJSONProvider` walks every payload, maps NaN / ±inf to ``null`` and
numpy / pandas scalars to plain Python, then dumps with ``allow_nan=False``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from flask.json.provider import DefaultJSONProvider


def json_safe(value: Any) -> Any:
    """Recursively coerce NaN / ±inf / numpy / pandas values into JSON-friendly ones."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "f":
            # Fast path for large float arrays (trace payloads).
            return np.where(np.isfinite(value), value, None).tolist()
        return [json_safe(v) for v in value.tolist()]
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    try:
        import pandas as pd

        if isinstance(value, pd.Series):
            return [json_safe(v) for v in value.tolist()]
        if isinstance(value, pd.DataFrame):
            return [json_safe(r) for r in value.to_dict(orient="records")]
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


class SafeJSONProvider(DefaultJSONProvider):
    """Default provider + NaN scrubbing + stable (insertion) key order."""

    sort_keys = False

    def dumps(self, obj: Any, **kwargs: Any) -> str:
        kwargs["allow_nan"] = False
        return super().dumps(json_safe(obj), **kwargs)
