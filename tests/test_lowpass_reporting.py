"""Users are told which spike-detection low-pass was used for every recording: one log
line, one note with the results (shown in the web app's job notices), and
``sample_rate_khz`` / ``lowpass_khz`` columns in the output."""

import contextlib
import io
import logging
from pathlib import Path

import numpy as np
import pytest
import scipy.signal as ss

from gigaseal import featureExtractor as fe
from gigaseal.analysis import get as get_module, run_batch
from gigaseal.loadFile import loadFile

DEMO = Path(__file__).resolve().parent.parent / "data" / "demo_data_1.abf"
FE_LOGGER = "gigaseal.featureExtractor"


def _quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def _lowpass_logs(caplog):
    return [r for r in caplog.records if r.name == FE_LOGGER and "low-pass" in r.getMessage()]


@pytest.fixture(scope="module")
def ten_khz():
    """Three sweeps of the demo file, anti-aliased down to 10 kHz (an older recording)."""
    x, y, c = loadFile(str(DEMO))
    v = np.array([ss.decimate(np.asarray(s, float), 5, ftype="iir", zero_phase=True) for s in y[:3]])
    t = np.tile(np.arange(v.shape[1]) / 10_000, (v.shape[0], 1))
    return t, v, np.asarray(c)[:3, ::5][:, : v.shape[1]]


def test_lowpass_decision_messages(caplog):
    t50 = np.arange(1000) / 50_000
    t10 = np.arange(1000) / 10_000
    with caplog.at_level(logging.INFO, logger=FE_LOGGER):
        applied = fe.lowpass_decision(t50, 10, name="a.abf")
        skipped = fe.lowpass_decision(t10, 0, 9999, name="b.abf")
        off = fe.lowpass_decision(t50, 0, -1, name="c.abf")
        fe.lowpass_decision(t50, 10, name="quiet.abf", log=False)

    assert (applied["sample_rate_khz"], applied["lowpass_khz"]) == (50, 10)
    assert (skipped["sample_rate_khz"], skipped["lowpass_khz"]) == (10, 0)
    assert off["lowpass_khz"] == 0
    assert "low-pass filtering dV/dt at 10 kHz" in applied["message"]
    assert "9.999 kHz low-pass skipped" in skipped["message"]
    assert "no low-pass filter set" in off["message"]

    # each message says how to change the filter or turn it off, naming only the
    # setting(s) in use
    assert applied["message"].endswith(
        "To change the cutoff set filter (kHz); to turn it off set filter to 0.")
    assert skipped["message"].endswith(
        "To filter this file anyway, set bessel_filter below 4500 Hz.")
    assert off["message"].endswith(
        "To add one, set filter (kHz) or bessel_filter (Hz) to a cutoff below 22.5 kHz.")

    levels = {r.getMessage().split(":")[0]: r.levelno for r in _lowpass_logs(caplog)}
    assert levels == {"a.abf": logging.INFO, "b.abf": logging.WARNING, "c.abf": logging.INFO}


def test_lowpass_hint_with_both_settings():
    t10, t50 = np.arange(1000) / 10_000, np.arange(1000) / 50_000
    both = fe.lowpass_decision(t50, 10, 9999, log=False)["message"]
    assert both.endswith("To change the cutoff set filter (kHz) or bessel_filter (Hz), whichever "
                         "is lower is used; to turn it off set filter to 0 and bessel_filter to -1.")
    skipped = fe.lowpass_decision(t10, 10, 9999, log=False)["message"]
    assert skipped.endswith("set filter below 4.5 kHz or bessel_filter below 4500 Hz.")


@pytest.mark.parametrize("off", [dict(filter=0, bessel_filter=-1), dict(filter=0, bessel_filter=0)])
def test_turning_the_filter_off_as_the_hint_says(off):
    """Following the "turn it off" hint really does analyse unfiltered."""
    x, y, c = loadFile(str(DEMO))
    unfiltered = fe.lowpass_decision(x[0], off["filter"], off["bessel_filter"], log=False)
    assert unfiltered["lowpass_khz"] == 0
    result = _quiet(type(get_module("spike"))(**off).run, x=x[:1], y=y[:1], c=c[:1])
    assert set(result.to_sheets()["Raw"]["lowpass_khz"]) == {0.0}


def test_desktop_output_records_and_logs_lowpass(caplog):
    params = dict(fe.DEFAULT_DICT, bessel_filter=9999.0)  # the desktop GUI's defaults
    with caplog.at_level(logging.INFO, logger=FE_LOGGER):
        spike_count, _, _ = _quiet(fe.process_file, str(DEMO), params, "")

    # appended to the per-file row (the desktop folder loop later sorts columns by name)
    assert list(spike_count.columns[-2:]) == ["sample_rate_khz", "lowpass_khz"]
    assert spike_count["sample_rate_khz"].iloc[0] == 50
    assert spike_count["lowpass_khz"].iloc[0] == pytest.approx(9.999)
    logs = _lowpass_logs(caplog)
    assert len(logs) == 1 and logs[0].getMessage().startswith("demo_data_1: sampled at 50 kHz")


def test_spike_module_reports_once_per_recording(caplog):
    with caplog.at_level(logging.INFO, logger=FE_LOGGER):
        result = _quiet(run_batch, type(get_module("spike"))(), [str(DEMO)], n_jobs=1)

    notes = [w for w in result.warnings if "low-pass" in w]
    assert len(notes) == 1
    assert notes[0].startswith("demo_data_1.abf: sampled at 50 kHz; low-pass filtering dV/dt at 10 kHz")
    assert len(_lowpass_logs(caplog)) == 1  # one line per recording, not one per sweep
    raw = result.to_sheets()["Raw"]
    assert set(raw["sample_rate_khz"]) == {50.0}
    assert set(raw["lowpass_khz"]) == {10.0}


@pytest.mark.parametrize("module", ["spike", "legacy_spike"])
def test_skipped_filter_warns_once(module, ten_khz, caplog):
    t, v, c = ten_khz
    with caplog.at_level(logging.INFO, logger=FE_LOGGER):
        result = _quiet(type(get_module(module))().run, x=t, y=v, c=c)

    notes = [w for w in result.warnings if "low-pass" in w]
    assert len(notes) == 1
    assert "sampled at 10 kHz" in notes[0] and "skipped" in notes[0]
    assert [r.levelno for r in _lowpass_logs(caplog)] == [logging.WARNING]
