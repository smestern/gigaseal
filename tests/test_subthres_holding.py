"""subthres_allen finds the step whatever the holding current, test pulses and baseline length in the command."""
import logging

import numpy as np
import pytest

pytest.importorskip("ipfx")
from gigaseal.analysis.subthreshold import subthres_allen  # noqa: E402
from gigaseal.patchUtils import find_hyperpolarization_segment  # noqa: E402

FS = 20_000
TAU = 0.02
TEST_PULSE = (-25, 0.25, 0.26)


def passive_cell(*pulses, hold=0.0, noise=0.0, r_gohm=0.2):
    """Passive response (s, mV, pA) to (amp, on, off) pulses on top of a holding current, over 3 s."""
    t = np.arange(3 * FS) / FS
    di = np.zeros_like(t)
    v = np.full_like(t, -70.0 + hold * r_gohm)
    for amp, on, off in pulses:
        di[round(on * FS):round(off * FS)] += amp
        v += amp * r_gohm * (1 - np.exp(-np.clip(t - on, 0, None) / TAU))
        v -= amp * r_gohm * (1 - np.exp(-np.clip(t - off, 0, None) / TAU))
    rng = np.random.default_rng(0)
    return t, v + rng.normal(0, 0.02, len(t)), hold + di + rng.normal(0, noise, len(t))


def step_window(t, i, **kwargs):
    """The step as (first sample, sample after the last)."""
    start, end = find_hyperpolarization_segment(t, i, 0, t[-1], **kwargs)
    return start, end + 1


@pytest.mark.parametrize("test_pulse", [(), (TEST_PULSE,)], ids=["no_tp", "tp"])
@pytest.mark.parametrize("hold", [0, -20, 20])
@pytest.mark.parametrize("step", [-100, -50])
def test_negative_step(hold, step, test_pulse):
    t, v, i = passive_cell((step, 0.5, 1.5), *test_pulse, hold=hold)
    before = i.copy()
    sag, tau, (v_peak, _) = subthres_allen(t, v, i, 0, t[-1])
    assert tau == pytest.approx(TAU, rel=0.05)
    assert sag == pytest.approx(0, abs=0.02)
    assert v_peak == pytest.approx(-70 + (hold + step) * 0.2, abs=0.2)
    np.testing.assert_array_equal(i, before)  # the caller's command is left alone


@pytest.mark.parametrize("hold", [0, -20, 20])
def test_positive_step_has_no_result(hold):
    # at -20 pA the return to holding after the step used to be measured as the step
    t, v, i = passive_cell((100, 0.5, 1.5), hold=hold)
    assert subthres_allen(t, v, i, 0, t[-1]) is None


@pytest.mark.parametrize("duration", [0.03, 0.05, 0.1])
def test_short_steps_run(duration):
    t, v, i = passive_cell((-100, 0.5, 0.5 + duration))
    assert step_window(t, i) == (0.5 * FS, round((0.5 + duration) * FS))
    assert subthres_allen(t, v, i, 0, t[-1])[1] == pytest.approx(TAU, rel=0.05)


@pytest.mark.parametrize("pulses, noise, window", [
    ([TEST_PULSE, (-100, 0.5, 1.5)], 0, (0.5, 1.5)),
    ([(-100, 0.5, 1.5), (-25, 2.0, 2.01)], 0, (0.5, 1.5)),
    ([(-20, 0.3, 0.6), (100, 0.6, 1.3)], 0, (0.3, 0.6)),  # IC1: the pre-step runs into the main step
    ([(-100, 0.5, 3.0)], 0, (0.5, 3.0)),
    ([TEST_PULSE, (-100, 0.5, 1.5)], 1.0, (0.5, 1.5)),
], ids=["leading_tp", "trailing_tp", "ic1_prestep", "open_ended", "noisy"])
def test_step_window(pulses, noise, window):
    t, _, i = passive_cell(*pulses, noise=noise)
    assert step_window(t, i) == (round(window[0] * FS), round(window[1] * FS))


def test_test_pulse_is_not_the_step():
    # a 100 ms test pulse is long enough to measure, but the positive step is the stimulus
    t, _, i = passive_cell((-25, 0.2, 0.3), (100, 0.5, 1.5))
    with pytest.raises(ValueError, match="no hyperpolarizing step"):
        step_window(t, i)
    # a test pulse on its own is too short, unless the caller asks for it
    t, _, i = passive_cell(TEST_PULSE)
    with pytest.raises(ValueError, match="too short"):
        step_window(t, i)
    assert step_window(t, i, min_duration=0.01) == (0.25 * FS, 0.26 * FS)


@pytest.mark.parametrize("t_first", [0.0, 10.0], ids=["from_0", "offset_time"])
@pytest.mark.parametrize("on", [0.01, 0.04, 0.1, 0.15, 0.2])
def test_short_baseline(on, t_first):
    # the window used to start 100 ms before the step, and ipfx looks another 100 ms back from there
    t, v, i = passive_cell((-100, on, on + 1))
    sag, tau, (v_peak, _) = subthres_allen(t + t_first, v, i, 0, t_first + t[-1])
    assert tau == pytest.approx(TAU, rel=0.05)
    assert sag == pytest.approx(0, abs=0.02)
    assert v_peak == pytest.approx(-90, abs=0.2)


def _sweep_features(t, v, i):
    from gigaseal.featureExtractor import _custom_sweepwise_features
    return _custom_sweepwise_features(t, v, i, "001", {"start": 0, "end": t[-1], "filter": 0}, None, None)


def test_spike_analysis_reports_failures(caplog, monkeypatch):
    import gigaseal.featureExtractor as fx
    t, v, i = passive_cell((-100, 0.04, 1.04))
    with caplog.at_level(logging.WARNING, logger=fx.logger.name):
        assert _sweep_features(t, v, i)["Taum 001"] == pytest.approx(TAU, rel=0.05)
        # nothing to measure is not a failure, also when noise takes the command below 0
        for noise in (0, 1.0):
            assert "Taum 001" not in _sweep_features(*passive_cell((100, 0.5, 1.5), noise=noise))
        assert not caplog.records

        def broken(*args):
            raise RuntimeError("the reason")
        monkeypatch.setattr(fx, "subthres_allen", broken)
        assert "Taum 001" not in _sweep_features(t, v, i)
    assert "sweep 001" in caplog.text and "RuntimeError: the reason" in caplog.text
