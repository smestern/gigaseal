"""Long square analysis on heterogeneous current clamp files.

select_long_square_run picks the long square sweeps out of a loaded file, groups them into
protocol runs (same step duration) and returns the chosen run aligned on a common onset.
long_square_features runs ipfx's LongSquareAnalysis on such a run and flattens the result
into one row of cell features. Which run to analyze is a policy choice, so the ranking is
a parameter; the default just takes the largest run (the DANDI atlas uses
gigaseal.database.atlas.rank_atlas). run_columns / run_qc_frame / plot_long_square_qc report
which sweeps were used and why the others were not.
"""
import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ipfx.bin import run_feature_collection
from ipfx.sweep import SweepSet, Sweep
import ipfx.stimulus_protocol_analysis as spa
import ipfx.data_set_features as dsf
import ipfx.feature_vectors as fv

from gigaseal.database.protocol_detect import (
    nwb_traces, celldata_traces, _group_long_square_runs, match_protocol,
    QC_voltage_data,
)
from gigaseal.ipfxPatch import get_stim_characteristics

log = logging.getLogger(__name__)


@dataclass
class LongSquareRun:
    """Result of select_long_square_run. Candidate lists are parallel and in file order;
    groups and primary hold indexes into them."""
    sweeps: SweepSet  # the chosen run, each sweep shifted onto the latest onset; empty if none
    start: Optional[float] = None
    end: Optional[float] = None
    candidates: list = field(default_factory=list)  # every long square Sweep that passed QC, unaligned
    start_times: list = field(default_factory=list)
    end_times: list = field(default_factory=list)
    amps: list = field(default_factory=list)
    volts_range: list = field(default_factory=list)  # [v.min(), v.max()] per candidate
    groups: list = field(default_factory=list)  # candidate indexes per protocol run
    primary: Optional[list] = None  # the group in sweeps
    log: dict = field(default_factory=dict)  # sweep id -> why it was skipped or kept
    status: dict = field(default_factory=dict)  # sweep id -> skipped | excluded | candidate
    flags: dict = field(default_factory=dict)  # sweep id -> QC failures kept anyway (qc="flag")
    traces: dict = field(default_factory=dict)  # sweep id -> (t, v) as analyzed, for QC plots

    @property
    def amps_used(self):
        return [] if self.primary is None else [self.amps[k] for k in self.primary]


def _largest_run(g, start_times, end_times, amps, volts):
    #default ranking: most sweeps, then earliest in the recording
    return (-len(g), g[0])


def _as_traces(source):
    """Trace iterator for select_long_square_run: a loadNWB(..., return_obj=True) data_set, a
    gigaseal cellData, or anything already yielding (sweep_id, t, v, i, skip_reason)."""
    if hasattr(source, "sweepMetadata"):
        return nwb_traces(source)
    if hasattr(source, "sweepClampModes") and hasattr(source, "sweepCount"):
        return celldata_traces(source)
    return source


def select_long_square_run(source, rank=None, sweep_ids=None, time_tol=0.005, qc="enforce"):
    """Pick the long square run to analyze from a file's current clamp traces.

    source is an iterable of (sweep_id, t, v, i, skip_reason) with t in s, v in mV and i in pA
    (protocol_detect.nwb_traces / array_traces / celldata_traces), or a loadNWB(...,
    return_obj=True) data_set or gigaseal cellData, which are wrapped in the matching one.

    rank(group, start_times, end_times, amps, volts_range) returns a sort key for a group of
    candidate indexes, lowest wins; defaults to the largest run (the atlas uses atlas.rank_atlas).
    If sweep_ids is given, only those sweeps are considered and they are taken as the run as-is,
    without regrouping (a run picked earlier, or by the user).

    qc="enforce" drops sweeps that do not look like a long square or fail the voltage QC (the
    atlas behaviour). qc="flag" keeps them as candidates and records why in run.flags; sweeps the
    trace source skipped, or with no step at all, are never used. Returns a LongSquareRun."""
    if qc not in ("enforce", "flag"):
        raise ValueError(f"qc must be 'enforce' or 'flag', not {qc!r}")
    rank = rank or _largest_run
    run = LongSquareRun(sweeps=SweepSet([]))
    for sweep, t, v, i, skip_reason in _as_traces(source):
        if skip_reason is not None:
            log.debug(f"sweep {sweep} skipped: {skip_reason}")
            run.log[sweep] = skip_reason
            run.status[sweep] = "skipped"
            continue
        if sweep_ids is not None and sweep not in sweep_ids:
            continue
        run.traces[sweep] = (t, v)
        dt = t[1] - t[0]
        flags = []

        #try to figure out if this is a long square
        if match_protocol(i, t) != "Long Square":
            log.debug(f"sweep {sweep} is likely not a long square")
            if qc == "enforce":
                run.log[sweep] = "likely not a long square"
                run.status[sweep] = "excluded"
                continue
            flags.append("likely not a long square")

        start_time, duration, amplitude, start_idx, end_idx = get_stim_characteristics(i, t)
        if start_time is None:
            run.log[sweep] = "no step found"
            run.status[sweep] = "excluded"
            continue

        if QC_voltage_data(t, v, i) == 0:
            log.debug(f"sweep {sweep} failed QC")
            if qc == "enforce":
                run.log[sweep] = "failed QC"
                run.status[sweep] = "excluded"
                continue
            flags.append("failed QC")

        #floating point errors can cause issues here, so round to the nearest 0.1 pA
        #since we are doing long square; if this was ramp or noise or something this is bad.
        i = np.round(i, decimals=1)
        window = f"{start_time:.3f}-{start_time+duration:.3f}s"
        run.log[sweep] = f"passed QC {window}" if not flags else f"flagged ({', '.join(flags)}) {window}"
        run.status[sweep] = "candidate"
        if flags:
            run.flags[sweep] = flags
        run.start_times.append(start_time)
        run.end_times.append(start_time+duration)
        run.candidates.append(Sweep(t, v, i, clamp_mode="CurrentClamp", sampling_rate=int(1/dt), sweep_number=sweep))
        run.amps.append(amplitude)
        run.volts_range.append([v.min(), v.max()])

    #split the passing sweeps into runs of the same protocol, then keep only the best run
    if sweep_ids is not None:
        run.groups = [list(range(len(run.candidates)))] if run.candidates else []
    else:
        run.groups = _group_long_square_runs(run.start_times, run.end_times, time_tol=time_tol)
    if not run.groups:
        log.error("No long square sweeps passed QC")
        return run

    starts, ends, cands = run.start_times, run.end_times, run.candidates
    run.primary = min(run.groups, key=lambda g: rank(g, starts, ends, run.amps, run.volts_range))
    #onsets can differ within a group, so shift each sweep's time axis to line up on the latest onset
    run.start = max(starts[k] for k in run.primary)
    run.end = run.start + float(np.median([ends[k] - starts[k] for k in run.primary]))
    for n, g in enumerate(run.groups):
        if g is not run.primary:
            for k in g:
                run.log[cands[k].sweep_number] += f", not used (group {n})"
    run.sweeps = SweepSet([Sweep(cands[k].t + (run.start - starts[k]), cands[k].v, cands[k].i,
                                 clamp_mode="CurrentClamp", sampling_rate=int(round(1 / (cands[k].t[1] - cands[k].t[0]))),
                                 sweep_number=cands[k].sweep_number) for k in run.primary])
    return run


def run_columns(run) -> dict:
    """Provenance columns for a feature row, as the DANDI atlas writes them: n_protocol_groups,
    protocol_groups ("<duration>s:<sweep ids>|..."), analyzed_sweeps ("<sweep id>:<amp pA>;...")
    and analyzed_window ("<start>-<end>" s). Empty if no run was found."""
    if run.primary is None:
        return {}
    cands, starts, ends = run.candidates, run.start_times, run.end_times
    return {
        "n_protocol_groups": len(run.groups),
        "protocol_groups": "|".join(
            f"{ends[g[0]] - starts[g[0]]:.3f}s:" + ",".join(str(cands[k].sweep_number) for k in g)
            for g in run.groups),
        "analyzed_sweeps": ";".join(f"{cands[k].sweep_number}:{run.amps[k]:.1f}" for k in run.primary),
        "analyzed_window": f"{run.start:.4f}-{run.end:.4f}",
    }


def parse_sweep_ids(text):
    """Sweep ids from a sweep_ids parameter ("3,4,5") or an analyzed_sweeps value
    ("3:-50.0;4:-30.0"), so a run picked earlier can be passed back as sweep_ids.
    None if text is empty or not a string."""
    if not isinstance(text, str) or not text.strip():
        return None
    parts = [p for p in text.replace(";", ",").split(",") if p.strip()]
    return [int(p.split(":")[0]) for p in parts]


QC_FRAME_COLUMNS = ["sweep_id", "sweep", "step", "sweep_number", "protocol", "clamp_mode", "scaling",
                    "status", "reason", "flags", "group", "amp_pA", "start_s", "end_s"]


def run_qc_frame(run, celldata=None):
    """One row per sweep select_long_square_run saw, answering "why was (not) my sweep used?".

    status: used (in the analyzed run), other_run (passed, but another run was chosen),
    excluded (not a long square / failed QC / no step), skipped (by the trace source: not current
    clamp, implausible voltage scale, empty command). sweep_id is as analyzed; sweep and step split
    it for recordings holding a step family back-to-back (sweep_id = sweep * 1000 + step; ids
    beyond the view's sweep count are steps, so step 0 of sweep 0 reads as the whole sweep). With
    celldata, sweep_number / protocol / clamp_mode / scaling come from its current view."""
    import pandas as pd

    cand_index = {c.sweep_number: k for k, c in enumerate(run.candidates)}
    group_of = {k: n for n, g in enumerate(run.groups) for k in g}
    primary = set(run.primary or [])
    n_view = getattr(celldata, "sweepCount", None)
    rows = []
    for sid, reason in run.log.items():
        is_step = sid >= n_view if n_view is not None else sid >= 1000
        sweep, step = (sid // 1000, sid % 1000) if is_step else (sid, None)
        k = cand_index.get(sid)
        status = run.status.get(sid, "excluded")
        if k is not None:
            status = "used" if k in primary else "other_run"
        row = dict(sweep_id=sid, sweep=sweep, step=step, sweep_number=None, protocol=None,
                   clamp_mode=None, scaling=None, status=status, reason=reason,
                   flags=";".join(run.flags.get(sid, [])), group=group_of.get(k),
                   amp_pA=run.amps[k] if k is not None else None,
                   start_s=run.start_times[k] if k is not None else None,
                   end_s=run.end_times[k] if k is not None else None)
        if celldata is not None and 0 <= sweep < (n_view or 0):
            numbers = celldata.sweepNumbers
            row.update(sweep_number=numbers[sweep] if numbers else sweep,
                       protocol=celldata.sweepProtocols[sweep],
                       clamp_mode=celldata.sweepClampModes[sweep],
                       scaling=celldata.sweepScaling[sweep])
        rows.append(row)
    return pd.DataFrame(rows, columns=QC_FRAME_COLUMNS)


def long_square_features(sweeps, start, end, amp_interval=20, max_above_rheo=None,
                         min_peak=-25, subthresh_min_amp=-200.0, max_filter_hz=10000, thresh_frac=0.05,
                         detect_lead=0.0):
    """ipfx LongSquareAnalysis on an aligned SweepSet with a common step window (start, end), in s.

    Returns (features, sweep_indexes): features is a flat dict of passive properties, rheobase,
    spike and sweep features per amp_interval step above rheobase (keyed by step number) and the
    FI fit; sweep_indexes are the suprathreshold sweeps used. Raises on failure (e.g. no spiking
    sweeps), so the caller decides how to record it."""
    result = {}
    lsq_spx, lsq_spfx = dsf.extractors_for_sweeps(
        sweeps,
        start=start,
        end=end,
        min_peak=min_peak,
        thresh_frac=thresh_frac,
    )
    #open only the spike detector's window detect_lead (s) before the step, so a dv/dt crossing that
    #lands just before the recorded step (voltage leading the stored stimulus) still counts. The train
    #extractor keeps the true start: ipfx reads stim_amp from the current right after its start,
    #and latency is measured from it.
    lsq_spx.start = start - detect_lead

    #ipfx defaults to a filter @10kHz, this breaks for signals sampled at or below 20kHz, so cap it below Nyquist.
    #Do NOT put the cutoff right at Nyquist (we used to use 0.99999*Nyquist): the 4-pole bessel then has a pole
    #just outside the unit circle, filtfilt grows ~1.0001^N, and long sweeps give dv/dt up to ~1e23 mV/ms
    min_sample_rate = min(sweeps.sampling_rate)
    filter_cutoff = min(max_filter_hz, 0.8 * min_sample_rate / 2)
    if filter_cutoff < max_filter_hz:
        log.warning(f"Minimum sample rate is {min_sample_rate} Hz, lowering the dv/dt filter cutoff to {filter_cutoff:.0f} Hz.")

    lsq_spx.filter = filter_cutoff / 1000 #in kHz

    lsq_an = spa.LongSquareAnalysis(lsq_spx, lsq_spfx,
        subthresh_min_amp=subthresh_min_amp)
    if start < 0.01:
       lsq_an.sptx.baseline_interval = start*0.1
       lsq_an.sptx.sag_baseline_interval = start*0.1
    #ipfx measures the baseline over a fixed interval before the spike window's start (100 ms; 30 ms for sag).
    #Shorten it to the recording available before the step, else steps within ~100 ms of the sweep start raise
    #in find_time_index (detect_lead alone puts a step at exactly 100 ms out of range).
    pre_step = max(lsq_spx.start - max(s.t[0] for s in sweeps.sweeps), 0.0)
    lsq_an.sptx.baseline_interval = min(lsq_an.sptx.baseline_interval, pre_step)
    lsq_an.sptx.sag_baseline_interval = min(lsq_an.sptx.sag_baseline_interval, pre_step)
    lsq_features = lsq_an.analyze(sweeps)

    result.update({
            "input_resistance": lsq_features["input_resistance"],
            "tau": lsq_features["tau"],
            "v_baseline": lsq_features["v_baseline"],
            "sag_nearest_minus_100": lsq_features["sag"],
            "sag_measured_at": lsq_features["vm_for_sag"],
            "rheobase_i": int(lsq_features["rheobase_i"]),
            "fi_linear_fit_slope": lsq_features["fi_fit_slope"],
        })
    # Identify suprathreshold set for analysis
    sweep_table = lsq_features["spiking_sweeps"]
    mask_supra = sweep_table["stim_amp"] >= lsq_features["rheobase_i"]
    sweep_indexes = fv._consolidated_long_square_indexes(sweep_table.loc[mask_supra, :])
    amps = np.rint(sweep_table.loc[sweep_indexes, "stim_amp"].values - lsq_features["rheobase_i"])
    spike_data = lsq_features["spikes_set"]

    # Assign each sweep to the nearest amp_interval step above rheobase, keeping the
    # closest sweep per step. Requiring an exact multiple of amp_interval left cells
    # recorded with other step sizes (e.g. 10, 25, 100 pA) with only the rheobase sweep.
    best_by_label = {}
    for amp, swp_ind in zip(amps, sweep_indexes):
        amp_label = int(np.floor(amp / amp_interval + 0.5))
        if (amp < 0) or (max_above_rheo is not None and amp_label * amp_interval > max_above_rheo):
            continue
        offset = abs(amp - amp_label * amp_interval)
        if amp_label not in best_by_label or offset < best_by_label[amp_label][0]:
            best_by_label[amp_label] = (offset, amp, swp_ind)

    sweep_feature_list = [
        "first_isi",
        "avg_rate",
        "isi_cv",
        "latency",
        "median_isi",
        "adapt",
    ]
    for amp_label, (_, amp, swp_ind) in sorted(best_by_label.items()):

        first_spike_lsq_sweep_features = run_feature_collection.first_spike_lsq(spike_data[swp_ind])
        result.update({"ap_1_{:s}_{:d}_long_square".format(f, amp_label): v
                            for f, v in first_spike_lsq_sweep_features.items()})

        mean_spike_lsq_sweep_features = run_feature_collection.mean_spike_lsq(spike_data[swp_ind])
        result.update({"ap_mean_{:s}_{:d}_long_square".format(f, amp_label): v
                            for f, v in mean_spike_lsq_sweep_features.items()})

        result.update({"{:s}_{:d}_long_square".format(f, amp_label): sweep_table.at[swp_ind, f]
                            for f in sweep_feature_list})
        result["stimulus_amplitude_{:d}_long_square".format(amp_label)] = int(amp + lsq_features["rheobase_i"])

    rates = sweep_table.loc[sweep_indexes, "avg_rate"].values
    result.update(run_feature_collection.fi_curve_fit(amps, rates))
    return result, sweep_indexes


def plot_long_square_qc(run, fig=None, fallback=None):
    """QC figure for a LongSquareRun, two panels: sweeps that were not candidates, coloured by
    reason (red = failed QC) / candidate sweeps (green = analyzed, orange = another run), with the
    analysis window as dashed lines. One legend entry per category.

    Sweeps skipped by the trace source have no trace in run.traces; fallback(sweep_id) -> (t, v)
    supplies one (e.g. lambda s: (ds.dataX[s], ds.dataY[s])), otherwise they are left out.
    Returns the figure; the caller saves or embeds it, and closes it (pyplot keeps a reference)."""
    import matplotlib.pyplot as plt  #only needed for the plot

    if fig is None:
        fig = plt.figure()
    ax = fig.subplots(2, 1)
    labelled = (set(), set())  #categories already in each panel's legend
    other_colors = {}  #distinct colour per reason other than "failed QC"
    tab10 = plt.cm.tab10.colors
    color_cycle = (c for c in tab10[1:] if c != tab10[3])  #skip blue/red, used for start time and "failed QC"

    def _label(ax_idx, category):
        if category in labelled[ax_idx]:
            return "_nolegend_"
        labelled[ax_idx].add(category)
        return category

    for sweep, category in run.log.items():
        if run.status.get(sweep) == "candidate":
            log.debug(f"sweep {sweep} {category}")
            ax[1].plot(*run.traces[sweep], label=_label(1, category),
                       c='tab:orange' if "not used" in category else 'g')
            continue
        log.debug(f"sweep {sweep} not used: {category}")
        if sweep in run.traces:
            trace = run.traces[sweep]
        elif fallback is not None:
            trace = fallback(sweep)
        else:
            continue
        if category == "failed QC":
            color = 'r'
        else:
            if category not in other_colors:
                other_colors[category] = next(color_cycle, 'k')  #black once the colours run out
            color = other_colors[category]
        ax[0].plot(*trace, label=_label(0, category), c=color)
    if run.start is not None:
        ax[1].axvline(x=run.start, color='b', linestyle='--', label='start time')
    if run.end is not None:
        ax[1].axvline(x=run.end, color='m', linestyle='--', label='end time')
    ax[0].legend(loc='right', bbox_to_anchor=(1.2, 0.5))
    ax[1].legend(loc='right', bbox_to_anchor=(1.2, 0.5))
    return fig
