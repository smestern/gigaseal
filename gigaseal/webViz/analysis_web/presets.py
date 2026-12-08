"""Analysis presets: one click runs several modules and merges per-cell results.

Each preset lists registered module names; modules that are not registered or
are ``hidden`` are skipped, and presets with no runnable module are not shown.
Modules run with their default parameters unless the job supplies per-module
overrides (``{"params": {"spike": {"dv_cutoff": 10}}}``).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

PRESETS: List[Dict[str, Any]] = [
    {
        "id": "spike_features",
        "label": "Spike features",
        "description": "Per-sweep action-potential detection (ipfx) with a "
        "per-cell summary: spike counts, mean threshold / peak / width, "
        "and first-spike (rheobase) features.",
        "modules": ["spike"],
    },
    {
        "id": "passive",
        "label": "Passive properties",
        "description": "Resting membrane potential, sag ratio and membrane "
        "time constant per cell.",
        "modules": ["rmp", "subthreshold"],
    },
    {
        "id": "full_profile",
        "label": "Full cell profile",
        "description": "Recording QC, RMP, subthreshold and spike features "
        "merged into one row per cell (Cell Summary sheet).",
        "modules": ["qc", "rmp", "subthreshold", "spike"],
    },
    {
        "id": "atlas_long_square",
        "label": "DANDI atlas features (long square)",
        "description": "Long square features computed as in the DANDI intra-ephys atlas, one "
        "row per cell, with a per-sweep QC sheet and a CSV for mapping in patchOTDA.",
        "modules": ["long_square"],
    },
    {
        "id": "spike_finder_legacy",
        "label": "Spike finder (desktop layout)",
        "description": "The legacy desktop spike-finder output: Spike Count "
        "sheet plus running-bin sheets, matching spike_count_*.xlsx.",
        "modules": ["legacy_spike"],
    },
]


def _runnable(modules: List[str]) -> List[str]:
    from gigaseal.analysis import get_all

    registry = get_all()
    return [
        m for m in modules
        if m in registry and not getattr(registry[m], "hidden", False)
    ]


def list_presets() -> List[Dict[str, Any]]:
    """Presets whose modules are available, with the runnable module list."""
    out = []
    for preset in PRESETS:
        modules = _runnable(preset["modules"])
        if modules:
            out.append({**preset, "modules": modules})
    return out


def get_preset(preset_id: str) -> Optional[Dict[str, Any]]:
    return next((p for p in list_presets() if p["id"] == preset_id), None)
