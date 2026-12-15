"""gigaseal.ipfxPatch: the overrides are in place and still match the installed ipfx."""
import types
import warnings

import numpy as np
import pytest

pytest.importorskip("ipfx")
from gigaseal.ipfxPatch import _OVERRIDES, _override, find_time_index, signature_problems  # noqa: E402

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
