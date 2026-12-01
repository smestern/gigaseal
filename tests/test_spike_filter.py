"""Spike-detection filtering across sample rates.

ipfx's low-pass (``filter``, kHz) must sit below Nyquist, so 10 kHz recordings used
to fail with ``filter=10``; they are now analysed unfiltered. ``bessel_filter`` (Hz)
used to receive 1/10000 as its sampling rate, so it never filtered anything; it is now
the older name for ``filter`` (one low-pass setting, applied to dV/dt by ipfx).
"""

from pathlib import Path

import numpy as np
import pytest
import scipy.signal as ss

from gigaseal import featureExtractor as fe
from gigaseal.analysis import get as get_module
from gigaseal.loadFile import loadFile

DEMO = Path(__file__).resolve().parent.parent / "data" / "demo_data_2.abf"
SWEEP = 10  # sweep 11: a dense train where unfiltered 50 kHz detection splits spikes
PARAMS = dict(fe.DEFAULT_DICT, end=0.0)


@pytest.fixture(scope="module")
def sweeps():
    """(t, v, c) of one sweep at 50 kHz, and an anti-aliased 10 kHz copy."""
    x, y, c = loadFile(str(DEMO))
    t50, v50, c50 = (np.array(a[SWEEP], dtype=float) for a in (x, y, c))
    v10 = ss.decimate(v50, 5, ftype="iir", zero_phase=True)
    t10, c10 = t50[::5][: len(v10)], c50[::5][: len(v10)]
    return {50: (t50, v50, c50), 10: (t10, v10, c10)}


def _spikes(t, v, c, **params):
    spikes, _ = fe.analyze_sweep(t, v, c, param_dict=dict(PARAMS, **params))
    return spikes


def test_usable_filter_khz():
    t10 = np.arange(100) / 10_000
    t20 = np.arange(100) / 20_000
    t25 = np.arange(100) / 25_000
    t50 = np.arange(100) / 50_000
    assert fe._usable_filter_khz(10, t10) == 0      # above Nyquist (5 kHz)
    assert fe._usable_filter_khz(4.5, t10) == 0     # at 90% of Nyquist
    assert fe._usable_filter_khz(4, t10) == 4
    assert fe._usable_filter_khz(10, t20) == 0      # 100% of Nyquist
    assert fe._usable_filter_khz(9.999, t20) == 0   # 99.99%: would ring
    assert fe._usable_filter_khz(10, t25) == 10     # 80% of Nyquist: applied
    assert fe._usable_filter_khz(10, t50) == 10
    assert fe._usable_filter_khz(0, t50) == 0
    assert fe._usable_filter_khz(10, None) == 10    # unknown rate: leave it to ipfx


def test_near_nyquist_cutoff_adds_no_spikes(sweeps):
    """The desktop default (9999 Hz) on 20 kHz data used to ring into extra spikes."""
    t50, v50, c50 = sweeps[50]
    v = ss.resample_poly(v50, 2, 5)
    t = np.arange(len(v)) / 20_000
    c = np.interp(t, t50, c50)
    desktop, _ = fe.analyze_sweep(t, v, c, param_dict=dict(PARAMS, filter=0), bessel_filter=9999.0)
    unfiltered = _spikes(t, v, c, filter=0)
    np.testing.assert_array_equal(desktop["peak_t"], unfiltered["peak_t"])


def test_10khz_sweep_with_filter_runs_unfiltered(sweeps):
    t, v, c = sweeps[10]
    filtered = _spikes(t, v, c, filter=10)          # used to raise ValueError
    unfiltered = _spikes(t, v, c, filter=0)
    assert len(filtered) > 0
    np.testing.assert_array_equal(filtered["peak_t"], unfiltered["peak_t"])


def test_50khz_sweep_is_still_filtered(sweeps):
    t, v, c = sweeps[50]
    filtered = _spikes(t, v, c, filter=10)
    unfiltered = _spikes(t, v, c, filter=0)
    # Unfiltered noise splits single action potentials into several detections.
    assert len(filtered) < len(unfiltered)
    # Filtered 50 kHz and the band-limited 10 kHz copy see the same spikes.
    assert len(filtered) == len(_spikes(*sweeps[10], filter=10))


def test_bessel_filter_is_the_same_setting_as_filter(sweeps):
    t, v, c = sweeps[50]
    via_filter = _spikes(t, v, c, filter=10)
    via_bessel, _ = fe.analyze_sweep(t, v, c, param_dict=dict(PARAMS, filter=0), bessel_filter=10_000)
    np.testing.assert_array_equal(via_bessel["peak_t"], via_filter["peak_t"])
    # voltages are measured on the raw trace, so the peak is the raw local maximum
    k = np.searchsorted(t, via_bessel["peak_t"].to_numpy())
    np.testing.assert_allclose(via_bessel["peak_v"], [v[j - 25:j + 25].max() for j in k])


def test_lowpass_khz_merges_both_settings():
    assert fe._lowpass_khz(10, None) == 10
    assert fe._lowpass_khz(0, 9999) == pytest.approx(9.999)
    assert fe._lowpass_khz(10, 2000) == 2          # lower cutoff wins
    assert fe._lowpass_khz(5, 9999) == 5
    assert fe._lowpass_khz(0, -1) == 0             # both off
    assert fe._lowpass_khz(None, None) == 0


def test_lowpass_bessel(sweeps, caplog):
    from scipy import signal
    from gigaseal.patchUtils import filter_bessel, lowpass_bessel

    t, v, _ = sweeps[50]
    # Same 4-pole zero-phase Bessel as the old b, a / filtfilt code.
    b, a = signal.bessel(4, 2000, "low", norm="phase", fs=50_000)
    np.testing.assert_allclose(lowpass_bessel(v, 2000, t=t), signal.filtfilt(b, a, v), atol=1e-6)
    np.testing.assert_allclose(filter_bessel(v, 50_000, 2000), lowpass_bessel(v, 2000, fs=50_000))
    assert lowpass_bessel(v, -1, fs=50_000) is v                 # off
    with caplog.at_level("WARNING"):
        assert lowpass_bessel(v, 30_000, fs=50_000) is v         # above Nyquist: unchanged
        assert lowpass_bessel(v, 24_000, fs=50_000) is v         # 96% of Nyquist: unchanged
    assert "Nyquist" in caplog.text
    with pytest.raises(ValueError, match="sample interval"):
        filter_bessel(v, 1 / 10_000, 5000)                       # the old bug, now loud
    with pytest.raises(TypeError):
        lowpass_bessel(v, 2000)                                  # rate is required, by name


def test_module_filter_defaults():
    assert get_module("spike").filter == 10.0
    # legacy_spike mirrors the desktop spike finder's 9999 Hz Bessel default, set
    # through ipfx's own `filter` (kHz) so the web app shows one low-pass setting
    legacy = get_module("legacy_spike")
    assert legacy.filter == 9.999
    assert legacy.bessel_filter == -1


def test_legacy_module_matches_desktop_defaults():
    """The web "desktop layout" preset applies the desktop app's Bessel default."""
    import contextlib
    import copy
    import io

    from gigaseal.analysis import run_batch

    gui_params = copy.deepcopy(fe.DEFAULT_DICT)
    gui_params["bessel_filter"] = 9999.0  # the desktop GUI's default
    # legacy_spike has no stim_find parameter (it runs as stim_find=False); the
    # desktop default (True) shifts one sweep's count by a spike, independent of
    # filtering, so compare like with like here.
    gui_params["stim_find"] = False
    with contextlib.redirect_stdout(io.StringIO()):
        desktop, _, _ = fe.process_file(str(DEMO), gui_params, "")
        web = run_batch(type(get_module("legacy_spike"))(), [str(DEMO)], n_jobs=1).to_sheets()
    cols = [c for c in desktop.columns if "spike count" in str(c).lower()]
    web_counts = next(df for df in web.values() if set(cols) <= set(df.columns))
    np.testing.assert_array_equal(web_counts[cols].to_numpy(dtype=float)[0],
                                  desktop[cols].to_numpy(dtype=float)[0])


def test_legacy_filter_default_reproduces_old_bessel_default():
    """legacy_spike moved its 9999 Hz default from `bessel_filter` (Hz) to ipfx's
    `filter` (9.999 kHz); every output value is unchanged."""
    import contextlib
    import io

    import pandas as pd

    from gigaseal.analysis import run_batch
    from gigaseal.analysis.spike import LegacySpikeAnalysis

    def sheets(module):
        with contextlib.redirect_stdout(io.StringIO()):
            return run_batch(module, [str(DEMO)], n_jobs=1).to_sheets()

    def generated_names(df):
        # the Running Bin sheet's filename is a random "unamed_<uuid>" (legacy_spike
        # hands analyze() arrays, not a file), so it differs between any two runs
        return [c for c in df.columns
                if df[c].astype(str).str.startswith("unamed_").all() and len(df)]

    new, old = sheets(LegacySpikeAnalysis()), sheets(LegacySpikeAnalysis(filter=0, bessel_filter=9999.0))
    assert new.keys() == old.keys()
    for name in new:
        pd.testing.assert_frame_equal(new[name].drop(columns=generated_names(new[name])),
                                      old[name].drop(columns=generated_names(old[name])), obj=name)
