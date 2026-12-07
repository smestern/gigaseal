"""
Long square cell features, computed as in the DANDI intra-ephys atlas (intraSPCA_DANDI_explorer).

Works from what the user provides: the cellData and the x, y, c sweep arrays the framework
passes in, for ABF and NWB alike (NWB current clamp sweeps are already scaled the way the atlas
scales them; see loadFile.loadNWB). By default the long square run is picked and QC'd
automatically with the atlas policy; every decision is reported (QC sheet, flag columns) so the
user can check it and override it with sweep_ids, a sweep selection or qc_mode="flag".

One row per file (protocol_scope = "all": every protocol of an NWB file at once, since a long
square family can be spread over several protocol names).
"""
from functools import partial
import importlib.util
import logging
import os

import numpy as np

from .core.base import AnalysisBase
from gigaseal.database.atlas import ATLAS_V1, rank_atlas, feature_qc_flags

logger = logging.getLogger(__name__)

# The helpers in gigaseal.database.long_square / protocol_detect need ipfx and are slow to import
# (and protocol_detect prints on import), so analyze() imports them; without ipfx the module is hidden.
HAS_IPFX = importlib.util.find_spec("ipfx") is not None


class LongSquareAnalysis(AnalysisBase):
    """Long square cell features (ipfx, current clamp), computed as in the DANDI atlas. One row per cell."""

    name = "long_square"
    display_name = "Long Square (atlas features)"
    sweep_mode = "per_file"
    protocol_scope = "all"
    summary_exclude = ["protocol_groups", "sweeps_used", "qc_flags"]

    # Defaults = ATLAS_V1. Keep plain scalar types so the GUI form, CLI flags and web
    # params work without new widgets.
    dvdt_filter_hz: float = ATLAS_V1.dvdt_filter_hz
    spike_thresh_frac: float = ATLAS_V1.spike_thresh_frac
    stim_start_lead_s: float = ATLAS_V1.stim_start_lead_s
    amp_interval: int = ATLAS_V1.amp_interval
    max_above_rheo: float = 0.0          # 0 = no cap (atlas: None)
    target_duration: float = ATLAS_V1.target_duration
    # Sweep choice and QC
    sweep_ids: str = ""                  # "3,4,5" or a row's analyzed_sweeps: use exactly these sweeps
    qc_mode: str = "auto"                # "enforce" | "flag" | "auto" (enforce unless the user picked sweeps)
    trust_scaling: bool = False          # also use sweeps whose voltage had no plausible scale
    find_long_square_run: bool = True    # pick the run with the atlas ranking; False: use the given sweeps as one run
    feature_qc: bool = True              # flag features outside atlas.QC_FEATURE_BOUNDS (never drops)
    make_qc_plot: bool = False           # save the run-selection QC figure as <file>.long_square_qc.png

    def params_match_atlas(self) -> bool:
        a = ATLAS_V1
        return (self.dvdt_filter_hz, self.spike_thresh_frac, self.stim_start_lead_s,
                self.amp_interval, self.max_above_rheo or None, self.target_duration) == \
               (a.dvdt_filter_hz, a.spike_thresh_frac, a.stim_start_lead_s,
                a.amp_interval, a.max_above_rheo, a.target_duration)

    def resolve_qc(self, sweeps_given=False) -> str:
        """The select_long_square_run qc mode: qc_mode, with "auto" meaning "flag" when the user
        chose the sweeps (sweeps_given, sweep_ids or find_long_square_run=False) and "enforce" when
        the run is picked automatically."""
        if self.qc_mode in ("enforce", "flag"):
            return self.qc_mode
        if self.qc_mode != "auto":
            raise ValueError(f"qc_mode must be 'auto', 'enforce' or 'flag', not {self.qc_mode!r}")
        user_chose = sweeps_given or self.sweep_ids.strip() or not self.find_long_square_run
        return "flag" if user_chose else "enforce"

    def run_selection(self) -> str:
        """How the run is chosen: "sweep_ids" (exactly those), "atlas" (ranked) or "given" (all given sweeps)."""
        if self.sweep_ids.strip():
            return "sweep_ids"
        return "atlas" if self.find_long_square_run else "given"

    def analyze(self, x, y, c, celldata=None, selected_sweeps=None, sweeps_given=False,
                file_path=None, **kwargs) -> dict:
        """One row of long square features for the file.

        x, y, c hold the selected sweeps of the view (s / mV / pA; an object array if their lengths
        differ), selected_sweeps their positions in celldata's view and sweeps_given whether the user
        picked them. celldata supplies per-sweep metadata (clamp mode, voltage scaling, protocol).

        The row: provenance (feature_schema, gigaseal_version, run_selection, qc_mode, the spike
        settings and the applied dv/dt filter, stimulus_name), the run (run_columns, sweeps_used),
        the ipfx features, qc_flags, and error_stage / error_class / error_message on failure, keeping
        whatever was computed before it. The "long_square_qc" sheet has one row per sweep.
        """
        from gigaseal import __version__
        from gigaseal.database.long_square import (select_long_square_run, long_square_features,
                                                   run_columns, run_qc_frame, parse_sweep_ids)
        from gigaseal.database.protocol_detect import array_traces

        if selected_sweeps is None:
            selected_sweeps = list(range(len(y))) #hopefully we have at least one sweep
        qc = self.resolve_qc(sweeps_given)
        row = {
            "feature_schema": ATLAS_V1.version if self.params_match_atlas() else "custom", #for replication purposes, log which schema was used
            "gigaseal_version": __version__, 
            "run_selection": self.run_selection(),
            "qc_mode": qc,
            "spike_thresh_frac": self.spike_thresh_frac,
            "stim_start_lead_s": self.stim_start_lead_s,
        }
        warnings, sheets = [], {}
        stage = "select"
        try:
            # Data preprocessing
            #per-sweep metadata, lined up with the selected sweeps in x, y, c
            modes = scaling = None
            if celldata is not None:
                modes = [celldata.sweepClampModes[k] for k in selected_sweeps] #in case the user only selects certain sweeps
                scaling = [celldata.sweepScaling[k] for k in selected_sweeps]
            traces = list(array_traces(x, y, c, selected_sweeps, clamp_modes=modes, scaling=scaling,
                                       trust_scaling=self.trust_scaling))
            ids = parse_sweep_ids(self.sweep_ids)
            if ids is None and not self.find_long_square_run: 
                # every usable sweep given, as one run (ids from the traces: split step families
                # are numbered sweep * 1000 + step)
                ids = [s for s, *_, skip in traces if skip is None]
            run = select_long_square_run(traces, rank=partial(rank_atlas, target_duration=self.target_duration),
                                         sweep_ids=ids, qc=qc) #try and find matching long square run
            row.update(run_columns(run))
            sheets["long_square_qc"] = run_qc_frame(run, celldata)
            #same idea as dandi atlas, if you want to figure out why the long square run was selected or rejected
            if self.make_qc_plot:
                self._save_qc_plot(run, file_path, warnings)
            if run.primary is None:
                row.update(error_stage=stage, error_class="NoLongSquareRun",
                           error_message="no long square sweeps passed QC")
                return {**row, "_sheets": sheets, "_warnings": warnings}
            if run.flags:
                warnings.append(f"{len(run.flags)} sweep(s) kept despite failing QC (qc_mode='flag'), "
                                "see the long_square_qc sheet")
            duration = run.end - run.start
            if abs(duration - ATLAS_V1.target_duration) > 0.1:
                warnings.append(f"step duration {duration:.2f} s differs from the atlas ({ATLAS_V1.target_duration:g} s): "
                                "rate, latency and adaptation features are not comparable")
            if celldata is not None:
                used = sorted({sid if sid < celldata.sweepCount else sid // 1000 for sid in
                               (run.candidates[k].sweep_number for k in run.primary)})
                row["stimulus_name"] = ", ".join(dict.fromkeys(celldata.sweepProtocols[k] for k in used))


            # End of data preprocessing, ready for feature extraction
            stage = "features"
            # the cutoff actually applied, after long_square_features' 0.8 x Nyquist cap
            row["dvdt_filter_hz"] = min(self.dvdt_filter_hz, 0.8 * min(run.sweeps.sampling_rate) / 2) #This is a bit of brute-force, 
            #but ensures we don't exceed the Nyquist limit #TODO: Maybe allow the user to override this completely (and hopefully avoid Nyquist issues)
            features, sweep_indexes = long_square_features(
                run.sweeps, run.start, run.end, amp_interval=self.amp_interval,
                max_above_rheo=self.max_above_rheo or None, max_filter_hz=self.dvdt_filter_hz,
                thresh_frac=self.spike_thresh_frac, detect_lead=self.stim_start_lead_s,
                min_peak=ATLAS_V1.min_peak, subthresh_min_amp=ATLAS_V1.subthresh_min_amp) #using ATLAS_V1 parameters for feature extraction
            row.update(features) #update the row with extracted features
            row["sweeps_used"] = np.array2string(np.asarray(sweep_indexes), separator=";",
                                                 threshold=np.inf, max_line_width=np.inf)

            stage = "feature_qc"
            if self.feature_qc:
                flags = feature_qc_flags(features)
                row["qc_flags"] = ";".join(flags)
                if flags:
                    warnings.append(f"features outside the atlas QC bounds: {', '.join(flags)}")
        except Exception as exc:  # a partial row is still useful: patchOTDA imputes missing features
            logger.debug("long square analysis failed at %s", stage, exc_info=True)
            row.update(error_stage=stage, error_class=type(exc).__name__, error_message=str(exc))
        return {**row, "_sheets": sheets, "_warnings": warnings}

    @staticmethod
    def _save_qc_plot(run, file_path, warnings):
        """Save plot_long_square_qc next to the data file (skipped for array input)."""
        if not file_path or not os.path.isfile(str(file_path)):
            warnings.append("make_qc_plot: no data file to save the figure next to")
            return
        import matplotlib.pyplot as plt
        from gigaseal.database.long_square import plot_long_square_qc

        fig = plot_long_square_qc(run)
        try:
            fig.savefig(f"{file_path}.long_square_qc.png", bbox_inches="tight")
        finally:
            plt.close(fig)


if not HAS_IPFX:
    LongSquareAnalysis.hidden = True
