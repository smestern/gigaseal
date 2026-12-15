"""subthres_allen measures the step relative to the holding current in the command."""
import numpy as np
import pytest

pytest.importorskip("ipfx")
from gigaseal.analysis.subthreshold import subthres_allen  # noqa: E402

FS = 20_000
TAU = 0.02


def passive_cell(hold, step, test_pulse=0.0, r_gohm=0.2):
    """Passive response (s, mV, pA) to a 0.5-1.5 s step on top of a holding current."""
    t = np.arange(3 * FS) / FS
    di = np.zeros_like(t)
    v = np.full_like(t, -70.0 + hold * r_gohm)
    for amp, on, off in ((test_pulse, 0.25, 0.26), (step, 0.5, 1.5)):
        di[(t >= on) & (t < off)] += amp
        v += amp * r_gohm * (1 - np.exp(-np.clip(t - on, 0, None) / TAU))
        v -= amp * r_gohm * (1 - np.exp(-np.clip(t - off, 0, None) / TAU))
    return t, v + np.random.default_rng(0).normal(0, 0.02, len(t)), hold + di


@pytest.mark.parametrize("test_pulse", [0, -25])
@pytest.mark.parametrize("hold", [0, -20, 20])
@pytest.mark.parametrize("step", [-100, -50])
def test_negative_step(hold, step, test_pulse):
    t, v, i = passive_cell(hold, step, test_pulse)
    before = i.copy()
    sag, tau, (v_peak, _) = subthres_allen(t, v, i, 0, t[-1])
    assert tau == pytest.approx(TAU, rel=0.05)
    assert sag == pytest.approx(0, abs=0.02)
    assert v_peak == pytest.approx(-70 + (hold + step) * 0.2, abs=0.2)
    np.testing.assert_array_equal(i, before)  # the caller's command is left alone


@pytest.mark.parametrize("hold", [0, -20, 20])
def test_positive_step_has_no_result(hold):
    # at -20 pA the return to holding after the step used to be measured as the step
    t, v, i = passive_cell(hold, 100)
    assert subthres_allen(t, v, i, 0, t[-1]) is None
