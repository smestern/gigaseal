"""How the web page presents each analysis setting: label, unit, explanation and choices.

Only wording lives here; names, types and defaults come from the analysis modules. A setting
that is missing here is shown under its plain name. Keys of a setting:

``label``, ``unit``
    Shown above the field.
``help``
    One or two sentences, shown when the user asks for them.
``choices``
    ``{value: label}`` for a text setting that accepts only certain values.
``hidden``
    Why the page leaves it out. ``POST /api/jobs`` still accepts it.
"""

from __future__ import annotations

from typing import Any, Dict

# Shown above the settings of a module
MODULE_NOTES: Dict[str, str] = {
    "long_square": "The defaults are the ones the DANDI atlas was made with. If you change the "
    "spike detection or current step settings, your cells are less comparable with it and are "
    "marked “check” on the map.",
}

_START = {"label": "start", "unit": "s", "help": "Ignore everything before this time in each sweep."}
_END = {"label": "end", "unit": "s", "help": "Ignore everything after this time in each sweep. 0 = end of the sweep."}
_NOT_USED = "the analysis does not use it yet"

PARAM_HELP: Dict[str, Dict[str, Dict[str, Any]]] = {
    "spike": {
        "dv_cutoff": {
            "label": "dV/dt cutoff", "unit": "mV/ms",
            "help": "The voltage must rise at least this fast to count as a spike. Raise it if noise "
            "is picked up as spikes, lower it if slow spikes are missed.",
        },
        "start": _START,
        "end": _END,
        "max_interval": {
            "label": "longest threshold-to-peak time", "unit": "s",
            "help": "The peak must follow the spike's threshold within this time.",
        },
        "min_height": {
            "label": "smallest spike height", "unit": "mV",
            "help": "Smallest rise from threshold to peak that counts as a spike.",
        },
        "min_peak": {
            "label": "lowest spike peak", "unit": "mV",
            "help": "The peak must reach at least this voltage. Lower it for small spikes that stay "
            "below it.",
        },
        "thresh_frac": {
            "label": "threshold fraction",
            "help": "Sets where a spike starts: the point where dV/dt reaches this fraction of the "
            "average maximum rise rate of the sweep's spikes. 0.2 = 20%. A lower value puts the "
            "threshold earlier.",
        },
        "filter": {
            "label": "low-pass filter", "unit": "kHz",
            "help": "Smooths dV/dt before spikes are detected; voltages are still measured on the raw "
            "trace. 0 = off. Skipped for recordings sampled too slowly for it (below about 2.2 "
            "times this value); the results say so.",
        },
        "bessel_filter": {"hidden": "older name for the low-pass filter, in Hz"},
    },
    "rmp": {
        "window": {
            "label": "window", "unit": "s",
            "help": "Length of the stretch at the start and at the end of each sweep that are measured "
            "separately, to show drift. Shorter sweeps are used whole.",
        },
        "crop_spikes": {
            "label": "leave out spikes",
            "help": "Remove spikes before measuring, so that they don't pull the average up.",
        },
        "method": {
            "label": "how to find the most common voltage",
            "choices": {"mode": "rounded to 0.1 mV", "hsm": "half-sample mode (no rounding)"},
            "help": "Used for the “mode” columns only; means and medians don't change. The half-sample "
            "mode doesn't depend on where the 0.1 mV steps fall.",
        },
        "bin_time": {"hidden": _NOT_USED},
        "filter": {"hidden": _NOT_USED},
    },
    "subthreshold": {
        "start": {**_START, "help": "Look for the hyperpolarizing step after this time in each sweep."},
        "end": {**_END, "help": "Look for the hyperpolarizing step before this time in each sweep. "
                "0 = end of the sweep."},
    },
    "qc": {
        "filter": {"hidden": _NOT_USED},
    },
    "long_square": {
        "dvdt_filter_hz": {
            "label": "dV/dt low-pass filter", "unit": "Hz",
            "help": "Smooths dV/dt before spikes are detected. Lowered automatically for recordings "
            "sampled too slowly for it.",
        },
        "spike_thresh_frac": {
            "label": "threshold fraction",
            "help": "Sets where a spike starts: the point where dV/dt reaches this fraction of the "
            "average maximum rise rate of the sweep's spikes. 0.2 = 20%.",
        },
        "stim_start_lead_s": {
            "label": "look for spikes before the step", "unit": "s",
            "help": "Start looking this long before the current step, so that a spike right at its "
            "start isn't missed.",
        },
        "amp_interval": {
            "label": "current step size", "unit": "pA",
            "help": "Sweeps above rheobase are sorted into steps of this size. Each step gets its own "
            "set of columns (…_0_…, …_1_…), 0 being rheobase.",
        },
        "max_above_rheo": {
            "label": "highest current above rheobase", "unit": "pA",
            "help": "Leave out the per-step columns beyond this. 0 = no limit.",
        },
        "target_duration": {
            "label": "preferred step length", "unit": "s",
            "help": "If a recording holds several families of current steps, the one closest to this "
            "length is used.",
        },
        "sweep_ids": {
            "label": "use only these sweeps",
            "help": "For example 3,4,5, with the numbers from the sweep_id column of the "
            "long_square_qc sheet. Empty = choose automatically. It applies to every file in the run.",
        },
        "qc_mode": {
            "label": "sweeps that fail quality control",
            "choices": {"auto": "automatic", "enforce": "leave out", "flag": "keep, but flag"},
            "help": "Automatic leaves them out, unless you chose the sweeps yourself: then they are "
            "kept and flagged.",
        },
        "trust_scaling": {
            "label": "trust the voltage units",
            "help": "Also use sweeps whose voltages look implausible in the units the file gives.",
        },
        "find_long_square_run": {
            "label": "find the long square sweeps",
            "help": "Pick the best family of long current steps in each recording. Off = treat all "
            "usable sweeps as one family.",
        },
        "feature_qc": {
            "label": "flag implausible values",
            "help": "Mark features outside a plausible range in the qc_flags column. Nothing is removed.",
        },
        "make_qc_plot": {"hidden": "the figure is saved on the server, where the page can't show it"},
    },
}


def describe(module: str, param: str) -> Dict[str, Any]:
    """The entry for a setting, for the page: {label, unit?, help?, choices?, hidden}."""
    info = dict(PARAM_HELP.get(module, {}).get(param, {}))
    info.setdefault("label", param.replace("_", " "))
    info["hidden"] = bool(info.get("hidden"))
    if "choices" in info:  # a list keeps the order in JSON
        info["choices"] = [{"value": v, "label": label} for v, label in info["choices"].items()]
    return info
