"""
Tests for NWB loading of files that hold several protocols.

Unlike an ABF file, one NWB file usually holds a whole cell: e.g. a long-pulse family followed
by a short-pulse family, at different sampling rates and sweep lengths. Covers:

- loadNWB / loadFile: sweep pairing, recording order, protocol labels and selection, units
- cellData: one protocol per view, setProtocol, metadata-only loads, ABF behaviour unchanged
- the analysis framework running on a protocol view
- a pynwb-written file (skipped without pynwb)
- the real lab recordings in tests/test_data/*.nwb (skipped if absent; they are not in git).
  Set GIGASEAL_NWB_TEST_DATA to point at another folder holding them.

The synthetic files are written with plain h5py in the NWB 2 layout, so they always run.
"""

import logging
import os
from functools import lru_cache

import h5py
import numpy as np
import pytest

import shutil

from gigaseal.analysis.core.base import AnalysisBase
from gigaseal.analysis.core.result import AnalysisResult, FirstSpikeSpec, SummarySpec
from gigaseal.analysis.core.runner import find_data_files, run_batch
from gigaseal.dataset import cellData
from gigaseal.loadFile import ALL_PROTOCOLS, list_protocols, loadFile, loadNWB

# ======================================================================
# Synthetic multi-protocol NWB files
# ======================================================================

R_INPUT = 200e6  # ohm, response = V_rest + I * R during the step
V_REST = -0.070  # V

# (protocol, sweep_number, amplitude pA). Long Pulse is re-run after Short Pulse (e.g. after a
# wash-in), so one protocol can appear in two separate runs. 17 sweeps -> keys Sweep_0..Sweep_16,
# which sort lexically as 0, 1, 10, 11, ..., 2: the order bug this guards against.
SWEEPS = (
    [("Long Pulse", n, -110.0 + 20.0 * (n - 1)) for n in range(1, 13)]
    + [("Short Pulse", n, 100.0 * (n - 12)) for n in range(13, 17)]
    + [("Long Pulse", 17, 130.0)]
)
LONG = dict(rate=10_000.0, n=10_000, step=(1_000, 6_000))  # 1 s sweeps, 0.5 s step
SHORT = dict(rate=50_000.0, n=5_000, step=(1_000, 1_150))  # 0.1 s sweeps, 3 ms step
N_LONG = sum(p == "Long Pulse" for p, _, _ in SWEEPS)
N_SHORT = sum(p == "Short Pulse" for p, _, _ in SWEEPS)


def _names(layout, k):
    if layout == "mies":  # MIES/Allen style: response and stimulus series have different names
        return f"data_{k:05d}_AD0", f"data_{k:05d}_DA0"
    return f"Sweep_{k}", f"Sweep_{k}"  # matnwb style (as in the lab files): same name in both groups


def _write_series(group, name, data, unit, rate, neurodata_type, protocol, sweep_number,
                  conversion=1.0, offset=0.0):
    g = group.create_group(name)
    g.attrs["neurodata_type"] = neurodata_type
    g.attrs["namespace"] = "core"
    g.attrs["description"] = "Recording during current clamp"
    g.attrs["stimulus_description"] = protocol
    if sweep_number is not None:
        g.attrs["sweep_number"] = np.uint64(sweep_number)
    d = g.create_dataset("data", data=data)
    d.attrs["unit"] = unit
    d.attrs["conversion"] = np.float32(conversion)
    d.attrs["offset"] = offset
    d.attrs["resolution"] = -1.0
    st = g.create_dataset("starting_time", data=0.0)
    st.attrs["rate"] = np.float32(rate)
    st.attrs["unit"] = "seconds"


def write_multiprotocol_nwb(path, layout="matnwb", protocols=("Long Pulse", "Short Pulse")):
    """Write a small NWB 2 file holding the sweeps of SWEEPS whose protocol is in protocols.

    layout: "matnwb" (same series names, sweep_number attrs), "mies" (different response /
    stimulus names, paired only through sweep_number) or "no_sweep_number" (same names, no
    sweep_number). Long Pulse is stored as float32 volts / amperes; Short Pulse as mV / pA raw
    values with conversion and offset, so the loader must apply both. An extra acquisition
    series with no stimulus must be skipped, not paired.
    """
    with h5py.File(path, "w") as f:
        f.attrs["namespace"] = "core"
        f.attrs["neurodata_type"] = "NWBFile"
        acq = f.create_group("acquisition")
        pres = f.create_group("stimulus").create_group("presentation")
        f["stimulus"].create_group("templates")
        for protocol, sweep_number, amp in SWEEPS:
            if protocol not in protocols:
                continue
            cfg = LONG if protocol == "Long Pulse" else SHORT
            a, b = cfg["step"]
            i_pA = np.zeros(cfg["n"])
            i_pA[a:b] = amp
            v = V_REST + i_pA * 1e-12 * R_INPUT  # volts
            resp_name, stim_name = _names(layout, sweep_number - 1)
            number = None if layout == "no_sweep_number" else sweep_number
            if protocol == "Long Pulse":
                resp = dict(data=v.astype(np.float32), unit="volts")
                stim = dict(data=(i_pA * 1e-12).astype(np.float32), unit="amperes")
            else:
                resp = dict(data=(v - V_REST) * 1e3, unit="volts", conversion=1e-3, offset=V_REST)
                stim = dict(data=i_pA, unit="amperes", conversion=1e-12)
            _write_series(acq, resp_name, rate=cfg["rate"], neurodata_type="CurrentClampSeries",
                          protocol=protocol, sweep_number=number, **resp)
            _write_series(pres, stim_name, rate=cfg["rate"], neurodata_type="CurrentClampStimulusSeries",
                          protocol=protocol, sweep_number=number, **stim)
        _write_series(acq, "TestPulse", data=np.zeros(100), unit="volts", rate=10_000.0,
                      neurodata_type="CurrentClampSeries", protocol="TestPulse",
                      sweep_number=None if layout == "no_sweep_number" else 999)
    return str(path)


@pytest.fixture(params=["matnwb", "mies", "no_sweep_number"])
def nwb_path(request, tmp_path):
    return write_multiprotocol_nwb(tmp_path / f"cell_{request.param}.nwb", layout=request.param)


@pytest.fixture
def matnwb_path(tmp_path):
    return write_multiprotocol_nwb(tmp_path / "cell.nwb")


def _step_amp(c, protocol):
    a, b = (LONG if protocol == "Long Pulse" else SHORT)["step"]
    return float(np.median(c[a:b]))


def _expected(protocol=None):
    return [s for s in SWEEPS if protocol is None or s[0] == protocol]


# ======================================================================
# 1) loadNWB / loadFile
# ======================================================================

class TestLoadNWB:
    def test_load_file_dispatches_nwb(self, matnwb_path):
        # regression: loadFile passed load_data= to loadNWB, which raised TypeError
        x, y, c = loadFile(matnwb_path)
        assert len(y) == len(SWEEPS)

    def test_protocol_inventory(self, nwb_path):
        *_, obj = loadNWB(nwb_path, return_obj=True, protocol=ALL_PROTOCOLS)
        assert obj.protocols == ["Long Pulse", "Short Pulse"]
        assert obj.fileSweepProtocols.count("Long Pulse") == N_LONG
        assert obj.fileSweepProtocols.count("Short Pulse") == N_SHORT

    def test_unpaired_series_skipped(self, nwb_path):
        *_, obj = loadNWB(nwb_path, return_obj=True, protocol=ALL_PROTOCOLS)
        assert obj.sweepCount == len(SWEEPS)
        assert "TestPulse" not in obj.protocols
        assert all(m["resp_key"] != "TestPulse" for m in obj.sweepMetadata)

    def test_sweeps_in_recording_order(self, nwb_path):
        _, _, c, obj = loadFile(nwb_path, return_obj=True)
        assert obj.sweepProtocols == [p for p, _, _ in SWEEPS]
        assert [_step_amp(ci, p) for ci, p in zip(c, obj.sweepProtocols)] == pytest.approx(
            [amp for _, _, amp in SWEEPS])
        if "no_sweep_number" not in nwb_path:
            assert obj.sweepNumbers == [n for _, n, _ in SWEEPS]

    def test_response_paired_with_its_stimulus(self, nwb_path):
        _, y, c = loadFile(nwb_path)
        for (protocol, _, amp), yi, ci in zip(SWEEPS, y, c):
            # the response deflection must match the command of the same sweep
            assert _step_amp(yi, protocol) - yi[0] == pytest.approx(amp * 1e-12 * R_INPUT * 1e3, abs=1e-3)

    def test_ragged_sweeps_become_object_array(self, matnwb_path):
        x, y, c = loadFile(matnwb_path)
        assert y.dtype == object and y.ndim == 1
        assert {len(s) for s in y} == {LONG["n"], SHORT["n"]}

    def test_select_one_protocol(self, nwb_path):
        x, y, c, obj = loadNWB(nwb_path, return_obj=True, protocol="short pulse", scale_units=True)
        assert y.shape == (N_SHORT, SHORT["n"])  # equal lengths -> stacked 2-D
        assert obj.protocol == "Short Pulse"
        assert x[0][1] == pytest.approx(1 / SHORT["rate"])
        assert obj.sweepRates == [SHORT["rate"]] * N_SHORT
        assert [_step_amp(ci, "Short Pulse") for ci in c] == pytest.approx(
            [amp for _, _, amp in _expected("Short Pulse")])
        # Short Pulse is stored as raw mV with conversion + offset: both must be applied
        assert y[:, 0] == pytest.approx(V_REST * 1e3)

    def test_select_several_protocols(self, matnwb_path):
        *_, obj = loadNWB(matnwb_path, return_obj=True, protocol=["Long Pulse", "Short Pulse"])
        assert obj.sweepCount == len(SWEEPS)

    def test_unknown_protocol_raises(self, matnwb_path):
        with pytest.raises(ValueError, match="Available protocols"):
            loadNWB(matnwb_path, protocol="Ramp")

    def test_scale_units(self, matnwb_path):
        _, y, c, obj = loadNWB(matnwb_path, return_obj=True, protocol="Long Pulse", scale_units=True)
        assert y[0, 0] == pytest.approx(V_REST * 1e3, abs=1e-3)
        assert [_step_amp(ci, "Long Pulse") for ci in c] == pytest.approx(
            [amp for _, _, amp in _expected("Long Pulse")], abs=1e-3)
        assert obj.adcUnits == ["mV"] and obj.dacUnits == ["pA"]
        assert obj.sweepLabelY == "Membrane Potential (mV)"

    def test_unscaled_keeps_file_units(self, matnwb_path):
        _, y, _, obj = loadNWB(matnwb_path, return_obj=True, protocol="Long Pulse")
        assert y[0, 0] == pytest.approx(V_REST, abs=1e-6)
        assert obj.adcUnits == ["V"] and obj.dacUnits == ["A"]

    def test_legacy_default_filter(self, matnwb_path):
        # protocol=None keeps the GLOBAL_STIM_NAMES long-square filter the database code relies on
        _, y, _, obj = loadNWB(matnwb_path, return_obj=True)
        assert obj.sweepProtocols == ["Long Pulse"] * N_LONG
        assert np.max(np.abs(y)) < 1  # still volts
        assert obj.protocols == ["Long Pulse", "Short Pulse"]  # inventory ignores the filter

    def test_metadata_only(self, nwb_path):
        x, y, c, obj = loadNWB(nwb_path, return_obj=True, protocol=ALL_PROTOCOLS, load_into_mem=False)
        assert len(x) == len(y) == len(c) == 0
        assert obj.sweepCount == len(SWEEPS)
        assert obj.protocols == ["Long Pulse", "Short Pulse"]

    def test_list_protocols(self, nwb_path):
        assert list_protocols(nwb_path) == ["Long Pulse", "Short Pulse"]


def add_non_icephys_series(path):
    """Add what an ecephys+icephys file (e.g. DANDI 000294) or a MIES file with TTL channels holds
    beside the sweeps: a multi-channel ElectricalSeries in /acquisition (no sweep_number, sorts
    before the sweeps) and a TTL TimeSeries in /stimulus/presentation reusing a sweep's number.
    Either one used to push pairing off sweep_number and onto position."""
    with h5py.File(path, "a") as f:
        es = f["acquisition"].create_group("ElectricalSeries_run1")
        es.attrs["neurodata_type"] = "ElectricalSeries"
        es.create_dataset("data", data=np.zeros((50, 8), dtype=np.uint16))
        _write_series(f["stimulus"]["presentation"], "TTL_1", data=np.zeros(100), unit="volts",
                      rate=10_000.0, neurodata_type="TimeSeries", protocol="TTL", sweep_number=SWEEPS[0][1])
        #an untyped 2-D series is not a sweep either
        f["acquisition"].create_group("AAA_untyped").create_dataset("data", data=np.zeros((10, 3)))
    return path


class TestNonIcephysSeries:
    @pytest.fixture
    def mixed_path(self, nwb_path):
        return add_non_icephys_series(nwb_path)

    def test_ignored_and_pairing_unchanged(self, mixed_path, caplog):
        with caplog.at_level(logging.WARNING, logger="gigaseal.loadFile.loadNWB"):
            _, y, c, obj = loadNWB(mixed_path, return_obj=True, protocol=ALL_PROTOCOLS)
        assert "pairing them by position" not in caplog.text
        assert obj.sweepCount == len(SWEEPS)
        keys = {m["resp_key"] for m in obj.sweepMetadata} | {m["stim_key"] for m in obj.sweepMetadata}
        assert not keys & {"ElectricalSeries_run1", "TTL_1", "AAA_untyped"}
        assert obj.protocols == ["Long Pulse", "Short Pulse"]
        if "no_sweep_number" not in mixed_path:
            assert obj.sweepNumbers == [n for _, n, _ in SWEEPS]
        for (protocol, _, amp), yi, ci in zip(SWEEPS, y, c):
            assert _step_amp(ci, protocol) == pytest.approx(amp * 1e-12)
            assert _step_amp(yi, protocol) - yi[0] == pytest.approx(amp * 1e-12 * R_INPUT, abs=1e-6)

    def test_untyped_1d_series_still_loaded(self, tmp_path):
        #older writers may leave neurodata_type off; a 1-D series is still taken as a sweep
        path = write_multiprotocol_nwb(tmp_path / "untyped.nwb")
        with h5py.File(path, "a") as f:
            for grp in (f["acquisition"], f["stimulus"]["presentation"]):
                for k in grp:
                    if "neurodata_type" in grp[k].attrs:
                        del grp[k].attrs["neurodata_type"]
        *_, obj = loadNWB(path, return_obj=True, protocol=ALL_PROTOCOLS)
        assert obj.sweepCount == len(SWEEPS)


# ======================================================================
# 2) cellData
# ======================================================================

class TestCellDataNWB:
    def test_defaults_to_first_protocol_with_warning(self, matnwb_path, caplog):
        with caplog.at_level(logging.WARNING, logger="gigaseal.dataset"):
            cd = cellData(matnwb_path)
        assert cd.protocol == "Long Pulse"
        assert cd.protocols == ["Long Pulse", "Short Pulse"]
        assert cd.sweepCount == N_LONG
        assert "2 protocols" in caplog.text

    def test_single_protocol_file_no_warning(self, tmp_path, caplog):
        path = write_multiprotocol_nwb(tmp_path / "lp_only.nwb", protocols=("Long Pulse",))
        with caplog.at_level(logging.WARNING, logger="gigaseal.dataset"):
            cd = cellData(path)
        assert cd.protocols == ["Long Pulse"]
        assert "protocols" not in caplog.text

    def test_protocol_view(self, nwb_path):
        cd = cellData(nwb_path, protocol="Short Pulse")
        assert cd.protocol == "Short Pulse"
        assert cd.sweepCount == N_SHORT and cd.sweepList == list(range(N_SHORT))
        assert cd.dataY.shape == (N_SHORT, SHORT["n"])
        assert cd.sweepProtocols == ["Short Pulse"] * N_SHORT
        if "no_sweep_number" not in nwb_path:
            assert cd.sweepNumbers == [n for _, n, _ in _expected("Short Pulse")]
        cd.setSweep(2)
        assert _step_amp(cd.sweepC, "Short Pulse") == pytest.approx(300.0)
        assert cd.sweepLengthSec == pytest.approx((SHORT["n"] - 1) / SHORT["rate"])

    def test_units_match_abf_convention(self, matnwb_path):
        cd = cellData(matnwb_path)
        assert cd.respUnits == ["mV"] and cd.stimUnits == ["pA"]
        assert cd.sweepLabelY == "Membrane Potential (mV)"
        assert cd.sweepLabelC == "Applied Current (pA)"
        assert cd.sweepY[0] == pytest.approx(V_REST * 1e3, abs=1e-3)

    def test_set_protocol_switches_view(self, matnwb_path):
        cd = cellData(matnwb_path, protocol="Long Pulse")
        cd.setSweep(5)
        cd.setProtocol("SHORT PULSE")  # case-insensitive
        assert cd.protocol == "Short Pulse"
        assert cd.sweep == 0 and cd.sweepCount == N_SHORT
        assert len(cd.sweepX) == SHORT["n"]
        cd.setProtocol("Long Pulse")
        assert cd.sweepNumbers == [n for _, n, _ in _expected("Long Pulse")]  # both runs, in order
        assert [_step_amp(ci, "Long Pulse") for ci in cd.dataC] == pytest.approx(
            [amp for _, _, amp in _expected("Long Pulse")], abs=1e-3)

    def test_all_protocols_view(self, matnwb_path):
        cd = cellData(matnwb_path, protocol=ALL_PROTOCOLS)
        assert cd.sweepCount == len(SWEEPS)
        assert cd.protocol == "Long Pulse, Short Pulse"
        assert cd.dataY.dtype == object
        assert cd.sweepProtocols == [p for p, _, _ in SWEEPS]

    def test_unknown_protocol_raises(self, matnwb_path):
        with pytest.raises(ValueError, match="Available protocols"):
            cellData(matnwb_path, protocol="Ramp")
        cd = cellData(matnwb_path)
        with pytest.raises(ValueError):
            cd.setProtocol("Ramp")
        assert cd.protocol == "Long Pulse"  # view left untouched

    def test_metadata_only(self, matnwb_path):
        cd = cellData(matnwb_path, loadData=False)
        assert cd.protocols == ["Long Pulse", "Short Pulse"]
        assert cd.sweepCount == N_LONG
        cd.setProtocol("Short Pulse")
        assert cd.sweepCount == N_SHORT
        assert len(cd.dataY) == 0


@pytest.mark.skipif(not os.path.exists(os.path.join(os.path.dirname(__file__), "..", "data", "demo_data_1.abf")),
                    reason="demo ABF not available")
class TestCellDataABFUnchanged:
    ABF = os.path.join(os.path.dirname(__file__), "..", "data", "demo_data_1.abf")

    def test_abf_protocols(self):
        cd = cellData(self.ABF)
        assert cd.protocols == [cd.protocol]
        assert cd.sweepProtocols == [cd.protocol] * cd.sweepCount
        assert cd.sweepNumbers is None

    def test_abf_set_protocol_only_relabels(self):
        cd = cellData(self.ABF)
        n = cd.sweepCount
        cd.setProtocol("relabelled")
        assert cd.protocol == "relabelled" and cd.sweepCount == n

    def test_protocol_kwarg_for_abf(self):
        # an ABF holds one protocol: naming it (or ALL_PROTOCOLS) is fine, so
        # callers can pass (path, protocol) for any file; naming another raises
        assert cellData(self.ABF, protocol="ic1").protocol == "IC1"
        assert cellData(self.ABF, protocol=ALL_PROTOCOLS).protocol == "IC1"
        with pytest.raises(ValueError, match="holds protocol 'IC1'"):
            cellData(self.ABF, protocol="Long Pulse")

    def test_list_protocols_abf(self):
        assert list_protocols(self.ABF) == ["IC1"]


# ======================================================================
# 2b) Unit scaling (the DANDI atlas's rules) and per-sweep clamp mode
# ======================================================================

UNIT_RATE = 10_000.0
_T = np.arange(5_000) / UNIT_RATE
_STEP = (_T >= 0.1) & (_T < 0.4)
_I_PA = np.where(_STEP, 50.0, 0.0)            # 50 pA step
_V_MV = -70.0 + 10.0 * _STEP                  # 10 mV deflection

# (resp, resp unit, resp conversion, stim, stim unit, stim conversion, resp type, stim type);
# resp / stim are data * conversion, the values in the labelled unit as the NWB spec reads them
UNIT_CASES = {
    "correct": (_V_MV / 1e3, "volts", 1.0, _I_PA * 1e-12, "amperes", 1.0,
                "CurrentClampSeries", "CurrentClampStimulusSeries"),
    "mv_pa_labelled_si": (_V_MV, "volts", 1.0, _I_PA, "amperes", 1.0,  # 000008 / 000035 style
                          "CurrentClampSeries", "CurrentClampStimulusSeries"),
    "pa_labelled_amperes": (_V_MV / 1e3, "volts", 1.0, _I_PA, "amperes", 1.0,  # 001261 style
                            "CurrentClampSeries", "CurrentClampStimulusSeries"),
    # 001281 style: volts stored as-is plus a stray 1e-12 conversion, so data * conversion is ~1e-14
    "bogus_conversion": (_V_MV / 1e3 * 1e-12, "volts", 1e-12, _I_PA * 1e-12, "amperes", 1.0,
                         "CurrentClampSeries", "CurrentClampStimulusSeries"),
    "flat": (np.full_like(_T, 5.0), "volts", 1.0, _I_PA * 1e-12, "amperes", 1.0,  # no plausible Vm
             "CurrentClampSeries", "CurrentClampStimulusSeries"),
    "voltage_clamp": (_I_PA * 1e-12, "amperes", 1.0, _V_MV / 1e3, "volts", 1.0,
                      "VoltageClampSeries", "VoltageClampStimulusSeries"),
}


def write_unit_cases_nwb(path):
    """One sweep per UNIT_CASES entry, in its order, all under one protocol."""
    with h5py.File(path, "w") as f:
        f.attrs["namespace"] = "core"
        f.attrs["neurodata_type"] = "NWBFile"
        acq = f.create_group("acquisition")
        pres = f.create_group("stimulus").create_group("presentation")
        f["stimulus"].create_group("templates")
        for n, (v, vu, vc, i, iu, ic, vt, it) in enumerate(UNIT_CASES.values(), start=1):
            # data are stored divided by their conversion, so data * conversion is the given array
            _write_series(acq, f"Sweep_{n}", data=v / vc, unit=vu, conversion=vc, rate=UNIT_RATE,
                          neurodata_type=vt, protocol="Units", sweep_number=n)
            _write_series(pres, f"Sweep_{n}", data=i / ic, unit=iu, conversion=ic, rate=UNIT_RATE,
                          neurodata_type=it, protocol="Units", sweep_number=n)
    return str(path)


@pytest.fixture
def units_cd(tmp_path):
    return cellData(write_unit_cases_nwb(tmp_path / "units.nwb"))


def _case(name):
    return list(UNIT_CASES).index(name)


class TestUnitScaling:
    @pytest.mark.parametrize("name", ["correct", "mv_pa_labelled_si", "pa_labelled_amperes", "bogus_conversion"])
    def test_current_clamp_in_mV_pA(self, units_cd, name):
        k = _case(name)
        np.testing.assert_allclose(units_cd.dataY[k], _V_MV, rtol=1e-5)
        np.testing.assert_allclose(units_cd.dataC[k], _I_PA, rtol=1e-5, atol=1e-6)
        assert units_cd.sweepScaling[k] != "implausible voltage scale"

    def test_scaling_recorded(self, units_cd):
        scaling = units_cd.sweepScaling
        assert scaling[_case("correct")] == "conversion as multiplier, x1000"
        assert scaling[_case("mv_pa_labelled_si")] == "conversion as multiplier, x1"
        assert scaling[_case("bogus_conversion")] == "conversion ignored, x1000"
        assert scaling[_case("voltage_clamp")] is None  # only current clamp sweeps are rescaled

    def test_implausible_sweep_still_loaded(self, units_cd):
        k = _case("flat")
        assert units_cd.sweepScaling[k] == "implausible voltage scale"
        np.testing.assert_allclose(units_cd.dataY[k], 5000.0)  # scaled by its "volts" label

    def test_voltage_clamp_scaled_by_label(self, units_cd):
        k = _case("voltage_clamp")
        np.testing.assert_allclose(units_cd.dataY[k], _I_PA, atol=1e-6)  # pA
        np.testing.assert_allclose(units_cd.dataC[k], _V_MV, rtol=1e-5)  # mV

    def test_clamp_modes(self, units_cd):
        expected = ["VoltageClamp" if n == "voltage_clamp" else "CurrentClamp" for n in UNIT_CASES]
        assert units_cd.sweepClampModes == expected

    def test_clamp_modes_follow_protocol_view(self, tmp_path):
        cd = cellData(write_multiprotocol_nwb(tmp_path / "cell.nwb"), protocol="Short Pulse")
        assert cd.sweepClampModes == ["CurrentClamp"] * N_SHORT
        assert len(cd.sweepScaling) == N_SHORT

    def test_file_units_unchanged(self, tmp_path):
        path = write_unit_cases_nwb(tmp_path / "units.nwb")
        _, y, c, obj = loadNWB(path, return_obj=True, protocol=ALL_PROTOCOLS)
        k = _case("mv_pa_labelled_si")
        np.testing.assert_allclose(y[k], _V_MV)  # as stored: data * conversion
        np.testing.assert_allclose(c[k], _I_PA)
        assert "scaling" not in obj.sweepMetadata[k]
        assert obj.sweepClampModes[_case("voltage_clamp")] == "VoltageClamp"

    def test_matches_atlas_trace_source(self, tmp_path):
        # the DANDI atlas reads file units and scales in protocol_detect; cellData must agree
        pd_ = pytest.importorskip("gigaseal.database.protocol_detect")
        path = write_unit_cases_nwb(tmp_path / "units.nwb")
        *_, obj = loadNWB(path, return_obj=True, protocol=ALL_PROTOCOLS)
        cd = cellData(path)
        for sweep, t, v, i, skip in pd_._iter_current_clamp_traces(obj):
            if skip is not None:
                assert cd.sweepClampModes[sweep] != "CurrentClamp" or \
                    cd.sweepScaling[sweep] == "implausible voltage scale"
                continue
            np.testing.assert_array_equal(v, np.nan_to_num(cd.dataY[sweep]))
            np.testing.assert_array_equal(i, np.nan_to_num(cd.dataC[sweep]))


@pytest.mark.skipif(not os.path.exists(os.path.join(os.path.dirname(__file__), "..", "data", "demo_data_1.abf")),
                    reason="demo ABF not available")
def test_abf_clamp_mode_from_units():
    cd = cellData(os.path.join(os.path.dirname(__file__), "..", "data", "demo_data_1.abf"))
    assert cd.sweepClampModes == ["CurrentClamp"] * cd.sweepCount
    assert cd.sweepScaling == [None] * cd.sweepCount


def test_array_clamp_mode():
    t = np.tile(_T, (2, 1))
    assert cellData(dataX=t, dataY=t, dataC=t).sweepClampModes == ["CurrentClamp"] * 2
    assert cellData(dataX=t, dataY=t, dataC=t, stimUnits="mV", respUnits="pA").sweepClampModes == ["VoltageClamp"] * 2


# ======================================================================
# 3) Analysis framework on a protocol view
# ======================================================================

class _StepAmplitude(AnalysisBase):
    """Minimal per-sweep module (module level so it stays picklable)."""
    name = "test_nwb_step_amplitude"
    sweep_mode = "per_sweep"

    def analyze(self, x, y, c, **kwargs):
        return {"n_samples": len(y), "max_command": float(np.max(c))}


class TestAnalysisFrameworkNWB:
    def test_run_on_protocol_view(self, matnwb_path):
        cd = cellData(matnwb_path, protocol="Short Pulse")
        result = _StepAmplitude().run(celldata=cd)
        assert result.success, result.errors
        assert result.metadata["protocol"] == "Short Pulse"
        assert result.metadata["sweep_count"] == N_SHORT
        df = result.to_dataframe()
        assert df["n_samples"].tolist() == [SHORT["n"]] * N_SHORT
        assert df["max_command"].tolist() == pytest.approx([amp for _, _, amp in _expected("Short Pulse")])

    def test_run_on_every_protocol(self, matnwb_path):
        cd = cellData(matnwb_path)
        counts = {}
        for protocol in cd.protocols:
            cd.setProtocol(protocol)
            counts[protocol] = len(_StepAmplitude().run(celldata=cd).to_dataframe())
        assert counts == {"Long Pulse": N_LONG, "Short Pulse": N_SHORT}


class _FailOnShortPulse(AnalysisBase):
    """Per-file module that fails on the Short Pulse protocol only."""
    name = "test_nwb_fail_on_short"
    sweep_mode = "per_file"

    def analyze(self, x, y, c, celldata=None, **kwargs):
        if celldata.protocol == "Short Pulse":
            raise RuntimeError("cannot analyse short pulses")
        return {"n_sweeps_seen": len(y)}


# ======================================================================
# 3b) run_batch over multi-protocol NWB files
# ======================================================================

DEMO_ABF = os.path.join(os.path.dirname(__file__), "..", "data", "demo_data_1.abf")
HAS_DEMO_ABF = os.path.exists(DEMO_ABF)


@pytest.fixture
def batch_folder(tmp_path):
    """cell_a.nwb (Long + Short Pulse) and lp_only.nwb (Long Pulse only), in a subfolder too."""
    write_multiprotocol_nwb(tmp_path / "cell_a.nwb")
    (tmp_path / "sub").mkdir()
    write_multiprotocol_nwb(tmp_path / "sub" / "lp_only.nwb", protocols=("Long Pulse",))
    return tmp_path


def _recordings(result):
    raw = result.to_dataframe()
    return sorted({(os.path.basename(f), p) for f, p in zip(raw["file"], raw["protocol"])})


def _rows_per_recording(result):
    raw = result.to_dataframe()
    return raw.assign(file=raw["file"].map(os.path.basename)).groupby(["file", "protocol"]).size().to_dict()


class TestRunBatchNWB:
    def test_folder_search_includes_nwb(self, batch_folder):
        names = [os.path.basename(f) for f in find_data_files(str(batch_folder))]
        assert names == ["cell_a.nwb", "lp_only.nwb"]

    def test_one_result_per_protocol(self, batch_folder):
        result = run_batch(_StepAmplitude(), str(batch_folder))
        assert result.success, result.errors
        assert result.metadata["file_count"] == 3  # cell_a x 2 protocols + lp_only
        assert sorted(result.metadata["protocols"]) == ["Long Pulse", "Long Pulse", "Short Pulse"]
        assert _rows_per_recording(result) == {
            ("cell_a.nwb", "Long Pulse"): N_LONG,
            ("cell_a.nwb", "Short Pulse"): N_SHORT,
            ("lp_only.nwb", "Long Pulse"): N_LONG,
        }

    def test_summary_one_row_per_recording(self, batch_folder):
        summary = run_batch(_StepAmplitude(), str(batch_folder)).summary_dataframe()
        assert list(summary.columns[:3]) == ["file", "protocol", "n_sweeps"]
        got = {(os.path.basename(f), p): n for f, p, n in zip(summary["file"], summary["protocol"], summary["n_sweeps"])}
        assert got == {("cell_a.nwb", "Long Pulse"): N_LONG, ("cell_a.nwb", "Short Pulse"): N_SHORT,
                       ("lp_only.nwb", "Long Pulse"): N_LONG}
        # protocols are not averaged together
        short = summary[summary["protocol"] == "Short Pulse"].iloc[0]
        assert short["n_samples"] == SHORT["n"]

    def test_protocol_filter_selects_within_nwb(self, batch_folder):
        result = run_batch(_StepAmplitude(), str(batch_folder), protocol_filter="short")
        assert _recordings(result) == [("cell_a.nwb", "Short Pulse")]

    def test_protocol_filter_no_match(self, batch_folder):
        result = run_batch(_StepAmplitude(), str(batch_folder), protocol_filter="Ramp")
        assert not result.success
        assert result.errors == ["No files matched protocol filter 'Ramp'"]

    def test_selected_sweeps_apply_within_each_protocol(self, batch_folder):
        result = run_batch(_StepAmplitude(), str(batch_folder), selected_sweeps=[0, 1])
        assert set(_rows_per_recording(result).values()) == {2}

    def test_failure_in_one_protocol_keeps_the_others(self, batch_folder):
        result = run_batch(_FailOnShortPulse(), str(batch_folder / "cell_a.nwb"))
        assert not result.success
        assert any("cannot analyse short pulses" in e for e in result.errors)
        raw = result.to_dataframe()
        assert raw["protocol"].tolist() == ["Long Pulse"]
        assert raw["n_sweeps_seen"].tolist() == [N_LONG]

    def test_parallel_matches_sequential(self, batch_folder):
        seq = run_batch(_StepAmplitude(), str(batch_folder), n_jobs=1).summary_dataframe()
        par = run_batch(_StepAmplitude(), str(batch_folder), n_jobs=2).summary_dataframe()
        assert par.equals(seq)

    def test_progress_counts_files(self, batch_folder):
        calls = []
        run_batch(_StepAmplitude(), str(batch_folder), progress_callback=lambda d, t: calls.append((d, t)))
        assert calls == [(1, 2), (2, 2)]

    def test_legacy_module_protocol_column_filled(self, matnwb_path):
        # LegacySpikeAnalysis rebuilds a cellData from arrays and reports protocol ""
        # itself; the framework's protocol must win
        from gigaseal.analysis import get
        result = run_batch(get("legacy_spike"), [matnwb_path])
        raw = result.to_dataframe()
        assert sorted(raw["protocol"]) == ["Long Pulse", "Short Pulse"]

    @pytest.mark.skipif(not HAS_DEMO_ABF, reason="demo ABF not available")
    def test_mixed_abf_and_nwb(self, batch_folder):
        shutil.copy(DEMO_ABF, batch_folder / "demo.abf")
        result = run_batch(_StepAmplitude(), str(batch_folder))
        assert ("demo.abf", "IC1") in _recordings(result)
        assert len(result.summary_dataframe()) == 4
        # an ABF filter still works on whole files, NWB files contribute nothing here
        only_abf = run_batch(_StepAmplitude(), str(batch_folder), protocol_filter="IC1")
        assert _recordings(only_abf) == [("demo.abf", "IC1")]


# ======================================================================
# 3c) Summary grouping by (file, protocol)
# ======================================================================

class _AllScope(AnalysisBase):
    """Per-file module that wants every protocol of a file at once."""
    name = "test_nwb_all_scope"
    sweep_mode = "per_file"
    protocol_scope = "all"

    def analyze(self, x, y, c, celldata=None, sweeps_given=None, **kwargs):
        return {"n_sweeps_seen": len(y), "lengths": ",".join(sorted({str(len(s)) for s in y})),
                "view": celldata.protocol, "sweeps_given": sweeps_given}


class _EachScope(_AllScope):
    name = "test_nwb_each_scope"
    protocol_scope = "each"


class TestProtocolScope:
    def test_default_is_each(self):
        assert AnalysisBase.protocol_scope == "each"
        assert "protocol_scope" not in _AllScope().get_parameters()

    def test_all_scope_one_result_per_file(self, batch_folder):
        result = run_batch(_AllScope(), str(batch_folder / "cell_a.nwb"))
        assert result.success, result.errors
        assert result.metadata["file_count"] == 1
        row = result.to_dataframe().iloc[0]
        # 1 s and 0.1 s sweeps together: ragged, so analyze() gets an object array of sweeps
        assert row["n_sweeps_seen"] == N_LONG + N_SHORT
        assert row["lengths"] == ",".join(sorted({str(LONG["n"]), str(SHORT["n"])}))

    def test_each_scope_one_result_per_protocol(self, batch_folder):
        result = run_batch(_EachScope(), str(batch_folder / "cell_a.nwb"))
        assert result.metadata["file_count"] == 2
        assert sorted(result.to_dataframe()["n_sweeps_seen"]) == sorted([N_LONG, N_SHORT])

    def test_all_scope_filter_narrows_view(self, batch_folder):
        raw = run_batch(_AllScope(), str(batch_folder), protocol_filter="long").to_dataframe()
        assert sorted(map(os.path.basename, raw["file"])) == ["cell_a.nwb", "lp_only.nwb"]
        assert raw["n_sweeps_seen"].tolist() == [N_LONG, N_LONG]
        assert set(raw["view"]) == {"Long Pulse"}
        short = run_batch(_AllScope(), str(batch_folder), protocol_filter="short").to_dataframe()
        assert list(map(os.path.basename, short["file"])) == ["cell_a.nwb"]  # lp_only has no match

    def test_all_scope_parallel_matches_sequential(self, batch_folder):
        seq = run_batch(_AllScope(), str(batch_folder), n_jobs=1).to_dataframe()
        par = run_batch(_AllScope(), str(batch_folder), n_jobs=2).to_dataframe()
        assert par.equals(seq)

    def test_sweeps_given(self, matnwb_path):
        cd = cellData(matnwb_path, protocol=ALL_PROTOCOLS)
        assert _AllScope().run(celldata=cd).to_dataframe()["sweeps_given"].tolist() == [False]
        given = _AllScope().run(celldata=cd, selected_sweeps=[0, 1]).to_dataframe()
        assert given["sweeps_given"].tolist() == [True] and given["n_sweeps_seen"].tolist() == [2]


class TestProtocolListView:
    def test_list_of_protocols(self, matnwb_path):
        cd = cellData(matnwb_path, protocol=ALL_PROTOCOLS)
        cd.setProtocol(["short pulse", "Long Pulse"])
        assert cd.sweepCount == N_LONG + N_SHORT
        assert cd.protocol == "Long Pulse, Short Pulse"  # recording order, not the order given
        assert cd.sweepNumbers == [n for _, n, _ in SWEEPS]
        cd.setProtocol(["Short Pulse"])
        assert cd.sweepCount == N_SHORT and cd.protocol == "Short Pulse"

    def test_unknown_protocol_in_list(self, matnwb_path):
        cd = cellData(matnwb_path)
        with pytest.raises(ValueError):
            cd.setProtocol(["Long Pulse", "Ramp"])
        with pytest.raises(ValueError):
            cd.setProtocol([])


def _result(file, protocol, sweeps, spec=None):
    r = AnalysisResult(name="t", file_path=file, metadata={"protocol": protocol} if protocol else {},
                       summary_spec=spec)
    r.sweep_results = [dict(s, sweep_number=k) for k, s in enumerate(sweeps)]
    return r


class TestSummaryByRecording:
    def test_same_file_two_protocols_not_merged(self):
        combined = AnalysisResult.concatenate([
            _result("cell.nwb", "Long Pulse", [{"spike_count": 0}, {"spike_count": 4}]),
            _result("cell.nwb", "Short Pulse", [{"spike_count": 1}] * 3),
        ])
        s = combined.summary_dataframe()
        assert s[["protocol", "n_sweeps", "total_spike_count"]].values.tolist() == [
            ["Long Pulse", 2, 4], ["Short Pulse", 3, 3]]

    def test_first_spike_and_pivot_per_recording(self):
        spec = SummarySpec(first_spike=FirstSpikeSpec(columns=["threshold_v"]),
                           per_sweep_columns=["spike_count"])
        combined = AnalysisResult.concatenate([
            _result("cell.nwb", "Long Pulse", [{"spike_count": 0, "threshold_v": []},
                                               {"spike_count": 2, "threshold_v": [-40.0, -38.0]}], spec),
            _result("cell.nwb", "Short Pulse", [{"spike_count": 1, "threshold_v": [-50.0]}], spec),
        ])
        s = combined.summary_dataframe().set_index("protocol")
        assert s.loc["Long Pulse", "rheobase_threshold_v"] == -40.0
        assert s.loc["Short Pulse", "rheobase_threshold_v"] == -50.0
        assert s.loc["Long Pulse", "Sweep 001 spike_count"] == 2
        assert np.isnan(s.loc["Short Pulse", "Sweep 001 spike_count"])  # SP has one sweep only

    def test_without_protocol_summary_is_per_file(self):
        combined = AnalysisResult.concatenate([
            _result("a.abf", None, [{"spike_count": 1}]),
            _result("b.abf", None, [{"spike_count": 2}]),
        ])
        s = combined.summary_dataframe()
        assert "protocol" not in s.columns
        assert s["file"].tolist() == ["a.abf", "b.abf"]

    def test_missing_protocol_rows_still_summarised(self):
        combined = AnalysisResult.concatenate([
            _result("a.abf", None, [{"spike_count": 1}]),
            _result("cell.nwb", "Long Pulse", [{"spike_count": 2}]),
        ])
        s = combined.summary_dataframe()
        assert s[["file", "protocol"]].values.tolist() == [["a.abf", ""], ["cell.nwb", "Long Pulse"]]


# ======================================================================
# 3d) GUI recording list (Qt-free helpers)
# ======================================================================

class TestGuiRecordings:
    def test_multi_protocol_nwb_listed_per_protocol(self, matnwb_path):
        from gigaseal.gui.recordings import recordings_for_file
        recs = recordings_for_file(matnwb_path)
        assert [(r.name, r.protocol) for r in recs] == [
            ("cell.nwb [Long Pulse]", "Long Pulse"), ("cell.nwb [Short Pulse]", "Short Pulse")]
        assert all(r.path == matnwb_path and r.filename == "cell.nwb" for r in recs)

    def test_single_protocol_file_listed_once(self, tmp_path):
        from gigaseal.gui.recordings import recordings_for_file
        path = write_multiprotocol_nwb(tmp_path / "lp.nwb", protocols=("Long Pulse",))
        assert [(r.name, r.protocol) for r in recordings_for_file(path)] == [("lp.nwb", "Long Pulse")]

    def test_unreadable_file_still_listed(self, tmp_path):
        from gigaseal.gui.recordings import recordings_for_file
        bad = tmp_path / "broken.nwb"
        bad.write_bytes(b"not an hdf5 file")
        assert [(r.name, r.protocol) for r in recordings_for_file(str(bad))] == [("broken.nwb", "")]

    @pytest.mark.skipif(not HAS_DEMO_ABF, reason="demo ABF not available")
    def test_abf(self):
        from gigaseal.gui.recordings import recordings_for_file
        assert [(r.name, r.protocol) for r in recordings_for_file(DEMO_ABF)] == [("demo_data_1.abf", "IC1")]

    def test_find_files(self, batch_folder):
        from gigaseal.gui.recordings import find_files
        assert [os.path.basename(f) for f in find_files(str(batch_folder))] == ["cell_a.nwb", "lp_only.nwb"]


# ======================================================================
# 4) A file written by pynwb
# ======================================================================

def _write_with_pynwb(path):
    pynwb = pytest.importorskip("pynwb")
    from datetime import datetime, timezone
    from pynwb.icephys import CurrentClampSeries, CurrentClampStimulusSeries

    nwbfile = pynwb.NWBFile(session_description="multi-protocol test", identifier="test-multi",
                            session_start_time=datetime(2026, 1, 1, tzinfo=timezone.utc))
    device = nwbfile.create_device(name="amp")
    electrode = nwbfile.create_icephys_electrode(name="elec0", description="test", device=device)
    for protocol, sweep_number, amp in SWEEPS:
        cfg = LONG if protocol == "Long Pulse" else SHORT
        a, b = cfg["step"]
        i_A = np.zeros(cfg["n"])
        i_A[a:b] = amp * 1e-12
        v = V_REST + i_A * R_INPUT
        common = dict(electrode=electrode, gain=1.0, rate=cfg["rate"], starting_time=0.0,
                      sweep_number=sweep_number, stimulus_description=protocol)
        nwbfile.add_acquisition(CurrentClampSeries(name=f"Sweep_{sweep_number - 1}", data=v, **common))
        nwbfile.add_stimulus(CurrentClampStimulusSeries(name=f"Sweep_{sweep_number - 1}", data=i_A, **common))
    with pynwb.NWBHDF5IO(str(path), "w") as io:
        io.write(nwbfile)
    return str(path)


class TestPynwbWrittenFile:
    def test_round_trip(self, tmp_path):
        path = _write_with_pynwb(tmp_path / "pynwb_cell.nwb")
        cd = cellData(path, protocol="Short Pulse")
        assert cd.protocols == ["Long Pulse", "Short Pulse"]
        assert cd.sweepNumbers == [n for _, n, _ in _expected("Short Pulse")]
        assert [_step_amp(ci, "Short Pulse") for ci in cd.dataC] == pytest.approx(
            [amp for _, _, amp in _expected("Short Pulse")])
        assert cd.dataY[0, 0] == pytest.approx(V_REST * 1e3)


# ======================================================================
# 5) Real lab recordings (local only, not in git)
# ======================================================================

REAL_DIR = os.environ.get("GIGASEAL_NWB_TEST_DATA",
                          os.path.join(os.path.dirname(__file__), "test_data"))
# file -> sweeps per protocol, from the files' stimulus_description attributes
REAL_FILES = {
    "A12_SA_A1_C01.nwb": {"Long Pulse": 18, "Short Pulse": 85},
    "A12_SA_A1_C02.nwb": {"Long Pulse": 15, "Short Pulse": 22},
    "A12_SA_A1_C03.nwb": {"Long Pulse": 22, "Short Pulse": 27},
    "A12_SA_A2_C04.nwb": {"Long Pulse": 20, "Short Pulse": 9},
}


def _real(name):
    path = os.path.join(REAL_DIR, name)
    if not os.path.exists(path):
        pytest.skip(f"{name} not available (set GIGASEAL_NWB_TEST_DATA)")
    return path


@lru_cache(maxsize=None)
def _real_all(name):
    return cellData(_real(name), protocol=ALL_PROTOCOLS)


@pytest.mark.parametrize("name", sorted(REAL_FILES))
class TestRealMultiProtocolFiles:
    def test_protocol_inventory(self, name):
        cd = _real_all(name)
        assert cd.protocols == list(REAL_FILES[name])
        assert {p: cd.sweepProtocols.count(p) for p in cd.protocols} == REAL_FILES[name]

    def test_sweeps_in_recording_order(self, name):
        numbers = _real_all(name).sweepNumbers
        assert numbers == sorted(numbers) and len(set(numbers)) == len(numbers)

    def test_commands_match_icephys_table(self, name):
        """Each loaded sweep's command (pA) must equal the amplitude the lab's
        IntracellularRecordingsTable records for that stimulus series: checks pairing,
        ordering and unit scaling against an independent source."""
        cd = _real_all(name)
        stim_keys = [m["stim_key"] for m in cd._file_obj.sweepMetadata]
        with h5py.File(_real(name), "r") as f:
            table = f["general/intracellular_ephys/intracellular_recordings/stimuli"]
            expected = {f[ref].name.split("/")[-1]: (start, count, amp)
                        for (start, count, ref), amp in zip(table["stimulus"][()], table["current_amplitude"][()])}
        assert set(stim_keys) == set(expected)
        for k, key in enumerate(stim_keys):
            start, count, amp = expected[key]
            assert float(np.median(cd.dataC[k][start:start + count])) == pytest.approx(amp, abs=0.5), key

    def test_voltage_in_mV(self, name):
        cd = _real_all(name)
        for y in cd.dataY:
            assert -110 < np.percentile(y, 5) < -40

    def test_spike_analysis_on_long_pulse(self, name):
        from gigaseal.analysis.spike import SpikeAnalysis
        cd = cellData(_real(name), protocol="Long Pulse")
        result = SpikeAnalysis().run(celldata=cd)
        assert result.success, result.errors
        df = result.to_dataframe()
        amps = [float(c[np.argmax(np.abs(c))]) for c in cd.dataC]  # signed step amplitude, pA
        spikes = df["spike_count"].to_numpy()
        assert len(spikes) == cd.sweepCount
        assert spikes.max() > 0, "no spikes on any long pulse sweep (units / scaling wrong?)"
        assert amps[int(np.argmax(spikes))] > 0, "most spikes on a hyperpolarizing step (mis-paired sweeps?)"


def test_real_files_batch_one_summary_row_per_recording():
    paths = [_real(name) for name in sorted(REAL_FILES)]
    summary = run_batch(_StepAmplitude(), paths).summary_dataframe()
    got = {(os.path.basename(f), p): n for f, p, n in zip(summary["file"], summary["protocol"], summary["n_sweeps"])}
    assert got == {(name, p): n for name, counts in REAL_FILES.items() for p, n in counts.items()}
