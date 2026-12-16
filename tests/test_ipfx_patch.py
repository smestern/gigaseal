"""gigaseal.ipfxPatch: the overrides are in place and still match the installed ipfx."""
import types
import warnings

import numpy as np
import pytest

pytest.importorskip("ipfx")
from gigaseal.ipfxPatch import (  # noqa: E402
    _OVERRIDES, _override, find_time_index, signature_problems, voltage_deflection,
)

IDS = [patch.__name__ for _, patch in _OVERRIDES]


@pytest.mark.parametrize("module, patch", _OVERRIDES, ids=IDS)
def test_override_applied_and_matches_ipfx(module, patch):
    current = getattr(module, patch.__name__)
    assert current.__module__ == "gigaseal.ipfxPatch"
    assert current._ipfx_original.__module__.startswith("ipfx.")
    assert signature_problems(current._ipfx_original, current) == []


def _ipfx_func(t, v, start, smoothing=True):
    pass


@pytest.mark.parametrize("patch, expected", [
    (lambda t, v, start, smoothing=True: 0, None),
    (lambda t, v, start, smoothing=True, extra=None: 0, None),
    (lambda t, v, start: 0, "missing parameter 'smoothing=True'"),  # the ipfx 2.2.0 breakage
    (lambda v, t, start, smoothing=True: 0, "position"),
    (lambda t, v, start, smoothing=False: 0, "default differs"),
    (lambda t, v, start, *, smoothing=True: 0, "keyword-only"),
    (lambda t, v, start, smoothing=True, *, extra: 0, "extra required parameter 'extra'"),
])
def test_signature_problems(patch, expected):
    problems = signature_problems(_ipfx_func, patch)
    if expected is None:
        assert problems == []
    else:
        assert any(expected in p for p in problems), problems


def test_mismatch_warns_but_applies():
    def func(t):
        pass
    module = types.SimpleNamespace(__name__="ipfx.fake", func=lambda t, new=1: None)
    with pytest.warns(RuntimeWarning, match=r"ipfx\.fake\.func.*missing parameter 'new=1'"):
        _override(module, func)
    assert module.func is func


def test_removed_function_warns_and_skips():
    def func(t):
        pass
    module = types.SimpleNamespace(__name__="ipfx.fake")
    with pytest.warns(RuntimeWarning, match=r"has no ipfx\.fake\.func"):
        _override(module, func)
    assert not hasattr(module, "func")


def test_reload_keeps_the_real_original():
    module = types.SimpleNamespace(__name__="ipfx.fake", func=_ipfx_func)

    def make():
        def func(t, v, start, smoothing=True):
            pass
        return func
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _override(module, make())
        _override(module, make())
    assert module.func._ipfx_original is _ipfx_func


def test_find_time_index_tolerance():
    t = np.arange(1000) / 20_000
    dt = t[1]
    assert find_time_index(t, t[500]) == 500
    # off-by-one errors are clamped to the trace
    assert find_time_index(t, t[0] - dt) == 0
    assert find_time_index(t, t[-1] + dt) == len(t) - 1
    # anything further out is a bad window
    for bad in (t[0] - 0.035, t[-1] + 0.035, np.nan):
        with pytest.raises(ValueError, match="outside of time range"):
            find_time_index(t, bad)


def _hyperpolarized_sweep():
    """Passive response to a -100 pA step at 0.5-1.5 s: -70 mV to -90 mV."""
    t = np.arange(40_000) / 20_000
    i = np.where((t >= 0.5) & (t < 1.5), -100.0, 0.0)
    v = -70 - 20 * (np.exp(-np.clip(t - 1.5, 0, None) / 0.02) - np.exp(-np.clip(t - 0.5, 0, None) / 0.02))
    return t, v + np.random.default_rng(0).normal(0, 0.02, len(t)), i


@pytest.mark.parametrize("sample, start", [
    (0, 0.0), (200, 0.0), (500, 0.005), (3000, 0.05), (10_000, 0.5), (20_000, 0.5),
], ids=["first_sample", "window_from_0", "early", "before_step", "step_onset", "mid_step"])
def test_voltage_deflection_rejects_transient(sample, start):
    t, v, i = _hyperpolarized_sweep()
    v[sample:sample + 10] -= 200
    peak, _ = voltage_deflection(t, v, i, start, 1.5, "min", reject_transients=True)
    assert peak == pytest.approx(-90, abs=0.2)


def _fast_response():
    """Large, fast response with sag to a step at 0.5-1.5 s: the trough (~-120 mV, ~20 ms in) is close enough
    to the onset for ipfx to take the whole response for a transient."""
    t = np.arange(100_000) / 50_000
    i = np.where((t >= 0.5) & (t < 1.5), -100.0, 0.0)
    s, e = np.clip(t - 0.5, 0, None), np.clip(t - 1.5, 0, None)
    v = -70 - 90 * (1 - np.exp(-s / 0.01)) + 65 * (1 - np.exp(-s / 0.03))
    v = np.where(t < 1.5, v, -70 - 25 * np.exp(-e / 0.01))
    return t, v + np.random.default_rng(0).normal(0, 0.02, len(t)), i


@pytest.mark.parametrize("artifact", [False, True])
def test_voltage_deflection_keeps_fast_response(artifact):
    t, v, i = _fast_response()
    trough = v.min()
    if artifact:
        v[50_000:50_010] -= 200  # a real artifact later in the step is still rejected
    args = (t, v, i, 0.4995, 1.5, "min")
    peak, idx = voltage_deflection(*args, reject_transients=True)
    assert peak == pytest.approx(trough, abs=0.3) and 0.51 < t[idx] < 0.54
    # the ipfx behaviour this works around: drop the workaround if this fails
    assert voltage_deflection._ipfx_original(*args, reject_transients=True)[0] == pytest.approx(-70, abs=1)


@pytest.mark.parametrize("reject", [False, True])
def test_voltage_deflection_matches_ipfx(reject):
    t, v, i = _hyperpolarized_sweep()
    args = (t, v, i, 0.5, 1.5, "min")
    assert (voltage_deflection(*args, reject_transients=reject)
            == voltage_deflection._ipfx_original(*args, reject_transients=reject))
