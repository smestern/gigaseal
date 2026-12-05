"""
Spike analysis module — wraps the legacy featureExtractor.

Demonstrates how to build a per-sweep analysis module that delegates
to existing, well-tested code.
"""

import copy
import logging
import os
import numpy as np
import pandas as pd

from .core.base import AnalysisBase

logger = logging.getLogger(__name__)


class LegacySpikeAnalysis(AnalysisBase):
    """
    Detect action potentials and extract spike features using the ipfx
    feature extractor.

    This module wraps ``gigaseal.featureExtractor.analyze``
    so all existing spike-detection logic is reused. 

    Parameters
    ----------
    dv_cutoff : float
        Minimum dV/dt (mV/ms) to consider a spike.
    start : float
        Time (s) to start looking for spikes.
    end : float
        Time (s) to stop looking (0 = end of sweep).
    max_interval : float
        Max interval (s) between consecutive spike peaks.
    min_height : float
        Min spike height (mV) from threshold to peak.
    min_peak : float
        Min absolute voltage (mV) at spike peak.
    thresh_frac : float
        Fraction of spike height for threshold.
    filter : float
        ipfx low-pass (Bessel) cutoff in kHz, applied to dV/dt for spike
        detection; 0 = off. Defaults to 9.999 kHz, the desktop spike finder's
        9999 Hz "Bessel Filter" default, so output matches the desktop app
        exactly. Skipped unless the file is sampled faster than ~2.2x the
        cutoff (e.g. 10 kHz recordings).
    bessel_filter : float
        Older name for ``filter``, in Hz; -1 = not set. Kept so older
        parameter sets still work. If both are set the lower cutoff is used.
    """

    name = "legacy_spike"
    display_name = "Legacy Spike Analysis"
    sweep_mode = "per_file"
    hidden = False

    # Parameters as typed class attributes with defaults
    dv_cutoff: float = 7.0
    start: float = 0.0
    end: float = 0.0
    max_interval: float = 0.005
    min_height: float = 2.0
    min_peak: float = -10.0
    thresh_frac: float = 0.2
    filter: float = 9.999
    bessel_filter: float = -1

    def analyze(self, x, y, c, **kwargs) -> dict:
        """
        Run ipfx spike extraction on a file.

        Returns a flat dict of spike features.  If no spikes are found,
        returns ``{"spike_count": 0}``.
        """
        from ..featureExtractor import analyze, save_data_frames, lowpass_decision

        # Build ipfx-compatible param_dict from our class attributes
        param_dict = {
            "dv_cutoff": self.dv_cutoff,
            "start": self.start,
            "end": self.end,
            "max_interval": self.max_interval,
            "min_height": self.min_height,
            "min_peak": self.min_peak,
            "thresh_frac": self.thresh_frac,
            "filter": self.filter,
            # analyze() pops this and hands it to analyze_sweep (-1 = off)
            "bessel_filter": self.bessel_filter,
        }



        if param_dict["end"] == 0.0:
            param_dict["end"] = float(x[0, -1]) #presumably the sweeps are the same length, which are like (1, N) arrays, so we can just take the first one to get the length

        spike_df, spike_train, df_running_bin = analyze(x, y, c,
                                        file=None,
                                        param_dict=param_dict,
                                        return_summary_frames=True)
        


        # Build output dict
        result = spike_df.to_dict(orient="list")
        # should be a one item list so we need to pop up for the new formatting
        for key in result.keys():
            if len(result[key]) == 1:
                result[key] = result[key][0]
            else:
                logger.warning(f"LegacySpikeAnalysis: expected single value for {key}, got {len(result[key])} values. Keeping as list.")
                result[key] = result[key]

        # Extra table -> its own "Running Bin" sheet, merged across files by run_batch.
        if isinstance(df_running_bin, pd.DataFrame) and not df_running_bin.empty:
            result["_sheets"] = {"Running Bin": df_running_bin}

        # analyze() added the sample_rate_khz / lowpass_khz columns; log the
        # spike-detection low-pass under the real file name and show it to the user
        # with the job's results.
        file_path = kwargs.get("file_path")
        lowpass = lowpass_decision(x[0], self.filter, self.bessel_filter,
                                   name=os.path.basename(file_path) if file_path else None)
        result["_warnings"] = [lowpass["message"]]
        return result

class SpikeAnalysis(AnalysisBase):
    """
    Detect action potentials and extract spike features using the ipfx
    feature extractor.

    This module wraps ``gigaseal.featureExtractor.analyze_sweep``
    so all existing spike-detection logic is reused.

    Parameters
    ----------
    dv_cutoff : float
        Minimum dV/dt (mV/ms) to consider a spike.
    start : float
        Time (s) to start looking for spikes.
    end : float
        Time (s) to stop looking (0 = end of sweep).
    max_interval : float
        Max interval (s) between consecutive spike peaks.
    min_height : float
        Min spike height (mV) from threshold to peak.
    min_peak : float
        Min absolute voltage (mV) at spike peak.
    thresh_frac : float
        Fraction of spike height for threshold.
    filter : float
        ipfx low-pass (Bessel) cutoff in kHz; 0 = off. Skipped unless the
        file is sampled faster than ~2.2x the cutoff (e.g. 10 and 20 kHz
        recordings), which the acquisition hardware has already band-limited.
        Unfiltered high-rate data (e.g. 50 kHz) splits spikes on noise and is
        ~15x slower, so turn it off (``filter=0``) only when you need to.
    bessel_filter : int
        Older name for ``filter``, in Hz; -1 = not set. If both are set the
        lower cutoff is used.
    """

    name = "spike"
    display_name = "Spike Analysis"
    sweep_mode = "per_sweep"

    # Parameters as typed class attributes with defaults
    dv_cutoff: float = 7.0
    start: float = 0.0
    end: float = 0.0
    max_interval: float = 0.005
    min_height: float = 2.0
    min_peak: float = -10.0
    thresh_frac: float = 0.2
    filter: float = 10.0
    bessel_filter: int = -1

    # ---- Summary-sheet configuration ---------------------------------
    # Collapse per-spike arrays (peak_v, threshold_v, width, ...) to a per-sweep
    # mean, then average across sweeps -> "mean height / threshold / width".
    summary_list_reducer = "mean"
    summary_default_reducer = "mean"
    summary_aggregations = {"spike_count": "mean"}
    # Also emit one legacy-style column per sweep, e.g. "Sweep 001 spike count".
    summary_per_sweep_columns = {"spike_count": "Sweep {n:03d} spike count"}
    # Drop index/time columns -- averaging spike times/indices is meaningless.
    summary_exclude = ["sweep_number", "clipped", "*_index", "*_i", "*_t"]
    # "rheobase" features: first spike of the first sweep that fired.
    summary_first_spike = {
        "trigger": "spike_count",
        "columns": {
            "threshold_v": "rheobase_threshold",
            "peak_v": "rheobase_peak",
            "width": "rheobase_width",
            "upstroke": "rheobase_upstroke",
            "downstroke": "rheobase_downstroke",
            "fast_trough_v": "rheobase_fast_trough",
            "slow_trough_v": "rheobase_slow_trough",
            "train_latency": "rheobase_latency",
        },
    }

    def analyze(self, x, y, c, **kwargs) -> dict:
        """
        Run ipfx spike extraction on a single sweep.

        Returns a flat dict of spike features.  If no spikes are found,
        returns ``{"spike_count": 0}``.
        """
        from ..featureExtractor import analyze_sweep, lowpass_decision

        # Build ipfx-compatible param_dict from our class attributes
        param_dict = {
            "dv_cutoff": self.dv_cutoff,
            "start": self.start,
            "end": self.end,
            "max_interval": self.max_interval,
            "min_height": self.min_height,
            "min_peak": self.min_peak,
            "thresh_frac": self.thresh_frac,
            "filter": self.filter,
        }

        bessel = self.bessel_filter if self.bessel_filter != -1 else None

        if param_dict["end"] == 0.0:
            param_dict["end"] = x[-1]

        spike_df, spike_train = analyze_sweep(x, y, c,
                                               param_dict=param_dict,
                                               bessel_filter=bessel)

        # Build output dict
        result = {"spike_count": len(spike_df)}

        if not spike_df.empty:
            # Include per-spike features from ipfx
            for col in spike_df.columns:
                values = spike_df[col].tolist()
                result[col] = values if len(values) > 1 else values[0]

        # Include spike-train-level features
        if isinstance(spike_train, dict):
            for key, val in spike_train.items():
                result[f"train_{key}"] = val

        # Report the spike-detection low-pass: a column on every sweep, and one log
        # line plus one user-facing note per recording (on its first sweep).
        file_path = kwargs.get("file_path")
        recording = (file_path, id(kwargs.get("celldata")))
        first_sweep = recording != getattr(self, "_lowpass_reported_for", None)
        lowpass = lowpass_decision(x, self.filter, bessel, log=first_sweep,
                                   name=os.path.basename(file_path) if file_path else None)
        result["sample_rate_khz"] = lowpass["sample_rate_khz"]
        result["lowpass_khz"] = lowpass["lowpass_khz"]
        if first_sweep:
            self._lowpass_reported_for = recording
            result["_warnings"] = [lowpass["message"]]

        return result


