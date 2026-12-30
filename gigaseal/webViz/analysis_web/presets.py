"""Analysis presets: one click runs several modules and merges per-cell results.

Each preset lists registered module names; modules that are not registered or
are ``hidden`` are skipped, and presets with no runnable module are not shown.
Modules run with their default parameters unless the job supplies per-module
overrides (``{"params": {"spike": {"dv_cutoff": 10}}}``).

The page lists them in this order with the first one selected; a profile can recommend one
(``WebConfig.recommended_preset``), which then comes first. The page leaves out those marked
``api_only``, which only ``POST /api/jobs`` can run.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

PRESETS: List[Dict[str, Any]] = [
    {
        "id": "full_profile",
        "label": "Full cell profile",
        "summary": "QC, passive properties and spikes",
        "description": "Recording QC, RMP, subthreshold and spike features "
        "merged into one row per cell (Cell Summary sheet).",
        "modules": ["qc", "rmp", "subthreshold", "spike"],
    },
    {
        "id": "spike_features",
        "label": "Spike features",
        "summary": "Threshold, peak, width, spike counts",
        "description": "Per-sweep action-potential detection (ipfx) with a "
        "per-cell summary: spike counts, mean threshold / peak / width, "
        "and first-spike (rheobase) features.",
        "modules": ["spike"],
    },
    {
        "id": "passive",
        "label": "Passive properties",
        "summary": "Resting potential, sag, time constant",
        "description": "Resting membrane potential, sag ratio and membrane "
        "time constant per cell.",
        "modules": ["rmp", "subthreshold"],
    },
    {
        "id": "atlas_long_square",
        "label": "DANDI atlas features (long square)",
        "summary": "For the atlas map and databases",
        "description": "Long square features computed as in the DANDI intra-ephys atlas, one "
        "row per cell, with a per-sweep QC sheet and a CSV for mapping in patchOTDA.",
        "modules": ["long_square"],
    },
    {
        "id": "spike_finder_legacy",
        "label": "Spike finder (desktop layout)",
        "api_only": True,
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


def list_presets(recommended: Optional[str] = None) -> List[Dict[str, Any]]:
    """Presets whose modules are available, with the runnable module list.

    The ``recommended`` one comes first and is marked as such."""
    out = []
    for preset in PRESETS:
        modules = _runnable(preset["modules"])
        if modules:
            out.append({**preset, "modules": modules})
    for preset in out:
        preset["recommended"] = preset["id"] == recommended
    return sorted(out, key=lambda p: not p["recommended"])


def get_preset(preset_id: str) -> Optional[Dict[str, Any]]:
    return next((p for p in list_presets() if p["id"] == preset_id), None)
