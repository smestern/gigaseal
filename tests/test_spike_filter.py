"""Spike-detection filtering across sample rates.

ipfx's low-pass (``filter``, kHz) must sit below Nyquist, so 10 kHz recordings used
to fail with ``filter=10``; they are now analysed unfiltered. ``bessel_filter`` (Hz)
used to receive 1/10000 as its sampling rate, so it never filtered anything.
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
    t50 = np.arange(100) / 50_000
    assert fe._usable_filter_khz(10, t10) == 0      # cutoff above 5 kHz Nyquist
    assert fe._usable_filter_khz(5, t10) == 0       # at Nyquist: ipfx rejects it too
    assert fe._usable_filter_khz(4, t10) == 4
    assert fe._usable_filter_khz(10, t50) == 10
    assert fe._usable_filter_khz(0, t50) == 0
    assert fe._usable_filter_khz(10, None) == 10    # unknown rate: leave it to ipfx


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


def test_bessel_filter_gets_sampling_rate(sweeps, monkeypatch):
    seen = []
    real = fe.filter_bessel
    monkeypatch.setattr(fe, "filter_bessel", lambda v, fs, cutoff: seen.append(fs) or real(v, fs, cutoff))
    t, v, c = sweeps[50]
    fe.analyze_sweep(t, v, c, param_dict=dict(PARAMS, filter=10), bessel_filter=2000)
    assert seen and seen[0] == pytest.approx(50_000)
    # and it really filters now (it used to return the data unchanged)
    assert not np.array_equal(real(v, seen[0], 2000), v)


def test_module_filter_defaults():
    assert get_module("spike").filter == 10.0
    # legacy_spike mirrors the desktop spike finder's defaults so its output matches
    legacy = get_module("legacy_spike")
    assert legacy.filter == 0
    assert legacy.bessel_filter == 9999.0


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
