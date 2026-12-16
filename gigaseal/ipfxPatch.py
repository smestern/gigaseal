import inspect
import logging
import warnings

import numpy as np
from scipy.signal import savgol_filter

# submodules must be imported explicitly; `import ipfx` alone does not load them
import ipfx
import ipfx.error as er
import ipfx.spike_detector
import ipfx.stim_features
import ipfx.subthresh_features
import ipfx.time_series_utils as tsu

logger = logging.getLogger(__name__)


### IPFX FIXES
# here we have a few functions that are used to fix the IPFX package, since there is a few errors
# in the original code. The functions are copied from the IPFX package and modified to work with
# the current version of the package. The functions are:
# find_downstroke_indexes
# find_upstroke_indexes
# get_stim_characteristics 
def find_downstroke_indexes(v, t, peak_indexes, trough_indexes, clipped=None, filter=10., dvdt=None):
    """Find indexes of minimum voltage (troughs) between spikes.

    Parameters
    ----------
    v : numpy array of voltage time series in mV
    t : numpy array of times in seconds
    peak_indexes : numpy array of spike peak indexes
    trough_indexes : numpy array of threshold indexes
    clipped: boolean array - False if spike not clipped by edge of window
    filter : cutoff frequency for 4-pole low-pass Bessel filter in kHz (optional, default 10)
    dvdt : pre-calculated time-derivative of voltage (optional)

    Returns
    -------
    downstroke_indexes : numpy array of downstroke indexes
    """

    if not trough_indexes.size:
        return np.array([])

    if dvdt is None:
        dvdt = tsu.calculate_dvdt(v, t, filter)

    if clipped is None:
        clipped = np.zeros_like(peak_indexes, dtype=bool)

    if len(peak_indexes) < len(trough_indexes):
        raise er.FeatureError("Cannot have more troughs than peaks")
    # Taking this out...with clipped info, should always have the same number of points
    #     peak_indexes = peak_indexes[:len(trough_indexes)]

    valid_peak_indexes = peak_indexes[~clipped].astype(int)
    valid_trough_indexes = trough_indexes[~clipped].astype(int)

    downstroke_indexes = np.zeros_like(peak_indexes) * np.nan

    #handle argmin of empty array
    zipped_idxs = []
    for i,j in zip(valid_peak_indexes, valid_trough_indexes):
        #if j is less than i just add one
        if j <= i:
            j = i+1
        zipped_idxs.append((i, j))

    downstroke_index_values = [np.argmin(dvdt[peak:trough]) + peak for peak, trough
                         in zipped_idxs]
    downstroke_indexes[~clipped] = downstroke_index_values

    return downstroke_indexes

def find_upstroke_indexes(v, t, spike_indexes, peak_indexes, filter=10., dvdt=None):
    """Find indexes of maximum upstroke of spike.

    Parameters
    ----------
    v : numpy array of voltage time series in mV
    t : numpy array of times in seconds
    spike_indexes : numpy array of preliminary spike indexes
    peak_indexes : numpy array of indexes of spike peaks
    filter : cutoff frequency for 4-pole low-pass Bessel filter in kHz (optional, default 10)
    dvdt : pre-calculated time-derivative of voltage (optional)

    Returns
    -------
    upstroke_indexes : numpy array of upstroke indexes

    """

    if dvdt is None:
        dvdt = tsu.calculate_dvdt(v, t, filter)
    #handle argmax of empty array
    if not spike_indexes.size or not peak_indexes.size:
        return np.array([])
    
    zipped_idxs = []
    for spike, peak in zip(spike_indexes, peak_indexes):
        if peak <= spike:
            peak = spike + 1
        zipped_idxs.append((spike, peak))
        

    upstroke_indexes = [np.argmax(dvdt[spike:peak]) + spike for spike, peak in
                        zipped_idxs]

    return np.array(upstroke_indexes)

def get_stim_characteristics(i, t, test_pulse=True, start_epoch=None, end_epoch=None, test_pulse_length=0.250):
    """
    Identify the start time, duration, amplitude, start index, and end index of a general stimulus.
    """
    from .database.protocol_detect import find_step_transitions, _longest_stim_epoch, _holding_current
    # noise-robust edge detection instead of flagging every nonzero diff
    di_idx, thr = find_step_transitions(i)

    if len(di_idx) == 0:    # if no stimulus is found
        return None, None, 0.0, None, None

    start_idx = di_idx[0] + 1   # shift by one to compensate for diff()
    end_idx = di_idx[-1]

    #here we will check for test pulses and skip them if present.
    #test pulses can come before OR after the main stimulus (e.g. dandiset 001261 has a
    #trailing -20pA test pulse), so we split the command into excursions away from baseline
    #and keep the longest one as the stimulus
    if test_pulse and len(di_idx) > 3: # if there are more than 3 up/down transitions, there is probably a test pulse
        epoch = _longest_stim_epoch(i, di_idx, thr)
        if epoch is not None:
            start_idx, end_idx = epoch
    if start_idx >= end_idx: # sweep has been cut off before stimulus end
        return None, None, 0.0, None, None

    start_time = float(t[start_idx])
    duration = float(t[end_idx] - t[start_idx-1])

    #measure amplitude relative to the holding current, not raw command
    stim = i[start_idx:end_idx+1] - _holding_current(i, start_idx)

    peak_high = max(stim)
    peak_low = min(stim)

    if abs(peak_high) > abs(peak_low):
        amplitude = float(peak_high)
    else:
        amplitude = float(peak_low)

    return start_time, duration, amplitude, start_idx, end_idx


def find_time_index(t, t_0):#
    """ Find the index value of a given time (t_0) in a time series (t).


    Parameters
    ----------
    t   : time array
    t_0 : time point to find an index

    Returns
    -------
    idx: index of t closest to t_0
    """
    # ipfx rejects any time outside the trace. Absorb off-by-one / float rounding errors, but still
    # reject anything further out: clamping those measures features on the wrong window
    # (e.g. the baseline of a test pulse at the start of the sweep).
    tol = 2 * (t[1] - t[0])
    if not (t[0] - tol <= t_0 <= t[-1] + tol):  # also true for nan
        raise ValueError(f"Given time ({t_0}) is outside of time range ({t[0]}, {t[-1]})")
    t_0 = min(max(t_0, t[0]), t[-1])

    idx = np.argmin(abs(t - t_0))
    return idx


# voltage_deflection: a 'transient' starting this soon after the window opens (s) and lasting longer than
# this (s) is the cell's response to the step
RESPONSE_ONSET_S = 0.002
RESPONSE_MIN_DURATION_S = 0.05


def voltage_deflection(
    t, v, i, start, end, deflect_type=None, reject_transients=False, smoothing=True
):
    """Measure deflection (min or max, between start and end if specified).

    Parameters
    ----------
    deflect_type : measure minimal ('min') or maximal ('max') voltage deflection
        If not specified, it will check to see if the current (i) is positive or negative
        between start and end, then choose 'max' or 'min', respectively
        If the current is not defined, it will default to 'min'.

    Returns
    -------
    deflect_v : peak
    deflect_index : index of peak deflection
    """

    deflect_dispatch = {
        "min": np.argmin,
        "max": np.argmax,
    }

    start_index = tsu.find_time_index(t, start)
    end_index = tsu.find_time_index(t, end)

    if deflect_type is None:
        if i is not None:
            halfway_index = tsu.find_time_index(t, (end - start) / 2.0 + start)
            if i[halfway_index] >= 0:
                deflect_type = "max"
            else:
                deflect_type = "min"
        else:
            deflect_type = "min"

    deflect_func = deflect_dispatch[deflect_type]

    if smoothing:
        v_smooth = savgol_filter(v, 40, 2)
        #guard for failing if the window is empty
        if start_index >= end_index:
            return v[start_index], start_index
        v_window = v_smooth[start_index:end_index]
    else:
        #guard for failing if the window is empty
        if start_index >= end_index:
            return v[start_index], start_index
        v_window = v[start_index:end_index]

    deflect_index = deflect_func(v_window) + start_index

    # Try to automatically detect and reject transients if requested
    # - look near the peak for high dv/dt values and block them out
    if reject_transients:
        nan_deflect_dispatch = {
            "min": np.nanargmin,
            "max": np.nanargmax,
        }
        nan_deflect_func = nan_deflect_dispatch[deflect_type]

        # use an adaptive threshold to avoid treating the start of the step as a transient
        dvdt_thresh = 1.0  # mV/ms
        t_envelope = 1e3 * (t[start_index:end_index] - t[start_index])
        dvdt_thresh_envelope = 5 * np.exp(-t_envelope / 2) + dvdt_thresh

        window_width = 400
        dvdt = savgol_filter(
            v, 50, 2, deriv=1, delta=1e3 * (t[1] - t[0])
        )  # mV/ms, smoothed
        if smoothing:
            temp_v = v_smooth.copy()
        else:
            temp_v = v.copy()

        window_start = max(deflect_index - window_width, start_index)
        window_end = min(deflect_index + window_width, end_index)
        dvdt_window = dvdt[window_start:window_end]
        peak_dvdt_ind = np.argmax(np.abs(dvdt_window))
        peak_dvdt = dvdt_window[peak_dvdt_ind]
        peak_dvdt_ind += window_start

        iter_count = 0
        max_iter = 500
        while np.abs(peak_dvdt) > dvdt_thresh_envelope[peak_dvdt_ind - start_index]:
            # found a peak to reject
            iter_count += 1
            if iter_count > max_iter:
                break
            # determine extent of transient

            # find start
            search_start = min(deflect_index, peak_dvdt_ind)
            # gigaseal: slice forwards then reverse, a window starting at sample 0 gave an empty slice
            quiet = np.flatnonzero(
                np.abs(dvdt[start_index : search_start + 1][::-1])
                < dvdt_thresh_envelope[: search_start - start_index + 1][::-1] / 5
            )
            transient_start_index = search_start - quiet[0] if len(quiet) else start_index

            # find end
            search_start = max(deflect_index, peak_dvdt_ind)
            if len(quiet) and transient_start_index > 0:
                # gigaseal: clamp to 0, a negative start gave an empty (nan) baseline
                transient_base_avg = np.mean(
                    v[max(transient_start_index - window_width * 2, 0) : transient_start_index]
                )
                transient_base_range = 3 * np.std(
                    v[max(transient_start_index - window_width, 0) : transient_start_index]
                )
                baseline_return = np.flatnonzero(
                    np.abs(v[search_start:] - transient_base_avg) < transient_base_range
                )
            else:
                # gigaseal: no baseline before the transient (e.g. it is at the step onset),
                # so it ends where dv/dt settles instead
                baseline_return = np.flatnonzero(
                    np.abs(dvdt[search_start:end_index])
                    < dvdt_thresh_envelope[search_start - start_index :] / 5
                )
            if len(baseline_return) > 0:
                transient_end_index = baseline_return[0]
                transient_end_index += search_start
            else:
                transient_end_index = len(t) - 1

            # gigaseal: a large, fast response can itself exceed the dv/dt threshold. It only returns to
            # baseline when the step ends, so blanking it left just the edge of the window, i.e. a
            # deflection of ~0 mV. Artifacts last a few ms: keep the peak if this one is the response.
            if (t[transient_start_index] - t[start_index] < RESPONSE_ONSET_S
                    and t[transient_end_index] - t[transient_start_index] > RESPONSE_MIN_DURATION_S):
                break

            # blank out the transient

            temp_v[transient_start_index : transient_end_index + 1] = np.nan
            dvdt[transient_start_index : transient_end_index + 1] = np.nan

            # find a new peak
            v_window = temp_v[start_index:end_index]
            if np.all(np.isnan(v_window)):
                break  # gigaseal: nothing left to search, keep the last peak
            deflect_index = nan_deflect_func(v_window) + start_index

            # check the dv/dt around the new peak
            window_start = max(deflect_index - window_width, start_index)
            window_end = min(deflect_index + window_width, end_index)
            dvdt_window = dvdt[window_start:window_end]
            if np.all(np.isnan(dvdt_window)):
                break
            peak_dvdt_ind = np.nanargmax(np.abs(dvdt_window))
            peak_dvdt = dvdt_window[peak_dvdt_ind]
            peak_dvdt_ind += window_start

    return v[deflect_index], deflect_index


def _step_stim_amp(t, i, start):
    from .database.protocol_detect import _holding_current, find_step_transitions
    #stim amp is relative to the holding current, so cells with a bias current get the true step size
    t_index = tsu.find_time_index(t, start)
    holding = _holding_current(i, t_index)
    if t_index + 1 >= len(i):
        return i[t_index] - holding
    #take the median over the step (up to the next edge) rather than a single sample,
    #recorded/filtered commands have ramped edges that are still settling just after onset
    di_idx, _ = find_step_transitions(i)
    later = di_idx[di_idx > t_index + 1]
    end_index = later[0] + 1 if len(later) else len(i)
    return float(np.median(i[t_index + 1:end_index])) - holding


### APPLY THE OVERRIDES
# (ipfx module, replacement); the replacement has the same name as the function it overrides
_OVERRIDES = [
    (ipfx.spike_detector, find_downstroke_indexes),
    (ipfx.spike_detector, find_upstroke_indexes),
    (ipfx.stim_features, get_stim_characteristics),
    (ipfx.stim_features, _step_stim_amp),
    (tsu, find_time_index),
    (ipfx.subthresh_features, voltage_deflection),
]


def signature_problems(original, patch):
    """Reasons why a call that is valid for `original` could fail or mean something else on `patch`.

    Every parameter of `original` must exist in `patch` with the same position, kind and default.
    `patch` may add parameters after those, if they are optional. Returns a list, empty if compatible.
    """
    orig = list(inspect.signature(original).parameters.values())
    new = list(inspect.signature(patch).parameters.values())
    new_by_name = {p.name: p for p in new}
    problems = []
    for pos, p in enumerate(orig):
        q = new_by_name.get(p.name)
        if q is None:
            problems.append(f"missing parameter '{p}'")
            continue
        if q.kind != p.kind:
            problems.append(f"'{p.name}' is {q.kind.description}, ipfx has {p.kind.description}")
        elif p.kind is not p.KEYWORD_ONLY and new.index(q) != pos:
            problems.append(f"'{p.name}' is at position {new.index(q)}, ipfx has it at {pos}")
        if repr(q.default) != repr(p.default):  # repr: safe for nan and array defaults
            problems.append(f"default differs: '{q}', ipfx has '{p}'")
    orig_names = {p.name for p in orig}
    for q in new:
        if (q.name not in orig_names and q.default is q.empty
                and q.kind not in (q.VAR_POSITIONAL, q.VAR_KEYWORD)):
            problems.append(f"extra required parameter '{q.name}'")
    return problems


def _override(module, patch):
    """Replace module.<patch name> with `patch`, warning if ipfx has changed underneath it.

    On a signature mismatch the patch is still applied: falling back to the ipfx version would
    change results. If ipfx no longer has the function there is nothing to override, so skip it.
    """
    name = patch.__name__
    target = f"{module.__name__}.{name}"
    version = getattr(ipfx, "__version__", "unknown")
    original = getattr(module, name, None)
    if original is None:
        warnings.warn(f"ipfx {version} has no {target}; the gigaseal override was not applied. "
                      f"Update gigaseal/ipfxPatch.py.", RuntimeWarning, stacklevel=2)
        return
    # after a reload the current function is our own earlier patch: compare with the real original
    original = getattr(original, "_ipfx_original", original)
    problems = signature_problems(original, patch)
    if problems:
        warnings.warn(f"The gigaseal override of {target} does not match ipfx {version}: "
                      f"{'; '.join(problems)}. Features that use it may fail or be wrong. "
                      f"Update gigaseal/ipfxPatch.py.", RuntimeWarning, stacklevel=2)
    patch._ipfx_original = original
    setattr(module, name, patch)
    logger.info(f"Overridden {target} with custom implementation")


for _module, _patch in _OVERRIDES:
    _override(_module, _patch)
