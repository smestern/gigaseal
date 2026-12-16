"""DANDI atlas long square port, network-free: atlas parameters / ranking / feature QC / export,
the trace sources, run selection (enforce vs flag), provenance columns, the QC sheet and plot,
and the LongSquareAnalysis scaffold.

Golden parity against the DANDI scraper (needs a local dandiset cache) comes once
LongSquareAnalysis.analyze() is written.
"""
import ast
import importlib
import os

import numpy as np
import pandas as pd
import pytest

from gigaseal.database.atlas import (
    ATLAS_V1, AtlasParams, QC_FEATURE_BOUNDS, SCHEMA_PATH, feature_qc_flags, find_atlas_table, is_atlas_table,
    load_schema, rank_atlas, to_atlas_frame, write_atlas_csv,
)

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
DEMO_ABFS = [os.path.join(DATA, f"demo_data_{k}.abf") for k in (1, 2)]

# patchOTDA scripts/build_dandi_reference.py::FEATURE_MAP, as of the port
PATCHOTDA_FEATURE_MAP = [
    ("Input resistance (MΩ)", "input_resistance", 1.0),
    ("Resting membrane potential (mV)", "v_baseline", 1.0),
    ("Sag ratio", "sag_nearest_minus_100", 1.0),
    ("AP width (ms)", "ap_1_width_0_long_square", 1000.0),
    ("AP threshold (mV)", "ap_1_threshold_v_0_long_square", 1.0),
    ("Upstroke/downstroke ratio (long square)", "ap_1_upstroke_downstroke_ratio_0_long_square", 1.0),
    ("F I curve slope", "fi_linear_fit_slope", 1.0),
    ("Rheobase (pA)", "rheobase_i", 1.0),
    ("Threshold I (long square) (picoamps)", "rheobase_i", 1.0),
    ("AP peak (mV)", "ap_1_peak_v_0_long_square", 1.0),
    ("AP fast trough (mV)", "ap_1_fast_trough_v_0_long_square", 1.0),
    ("AP upstroke (mV/ms)", "ap_1_upstroke_0_long_square", 1.0),
    ("Membrane time constant (ms)", "tau", 1000.0),
    ("Threshold V (long square) (millivolts)", "ap_1_threshold_v_0_long_square", 1.0),
    ("Latency (ms)", "latency_0_long_square", 1000.0),
]
# derived for the app's upload features (AP peak - AP threshold)
AP_AMPLITUDE = ("AP amplitude (mV)", ["ap_1_peak_v_0_long_square", "ap_1_threshold_v_0_long_square"], "difference")
ATLAS_NAMES = [n for n, *_ in PATCHOTDA_FEATURE_MAP] + [AP_AMPLITUDE[0]]

# patchOTDA's DANDI reference: the feature columns of patchOTDA/DANDI_ephys.csv
PATCHOTDA_DANDI_COLUMNS = [
    "AP amplitude (mV)", "AP fast trough (mV)", "AP peak (mV)", "AP threshold (mV)", "AP upstroke (mV/ms)",
    "AP width (ms)", "F I curve slope", "Input resistance (MΩ)", "Latency (ms)", "Membrane time constant (ms)",
    "Resting membrane potential (mV)", "Rheobase (pA)", "Sag ratio", "Threshold I (long square) (picoamps)",
    "Threshold V (long square) (millivolts)", "Upstroke/downstroke ratio (long square)",
]
# the features the DANDI map (umap) was built from: dandi_scraper config.COLS_TO_KEEP
DANDI_MAP_FEATURES = [
    "input_resistance", "tau", "v_baseline", "sag_nearest_minus_100", "ap_1_threshold_v_0_long_square",
    "ap_1_peak_v_0_long_square", "ap_1_upstroke_0_long_square", "ap_1_width_0_long_square",
    "ap_1_fast_trough_v_0_long_square", "fi_linear_fit_slope", "latency_0_long_square",
]


# ======================================================================
# atlas.py
# ======================================================================

class TestAtlasParams:
    def test_v1_values(self):
        # changing any of these changes the atlas features: bump the version instead
        assert ATLAS_V1.as_dict() == dict(
            version="atlas_v1", dvdt_filter_hz=4000, spike_thresh_frac=0.2, stim_start_lead_s=0.0005,
            amp_interval=20, max_above_rheo=None, target_duration=1.0, min_peak=-25.0,
            subthresh_min_amp=-200.0)

    def test_frozen(self):
        with pytest.raises(Exception):
            ATLAS_V1.amp_interval = 10
        assert isinstance(ATLAS_V1, AtlasParams)

    def test_no_ipfx_import(self):
        # importing gigaseal already pulls ipfx in when installed, so check the source itself
        tree = ast.parse(open(importlib.import_module("gigaseal.database.atlas").__file__).read())
        names = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        names |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
        assert not {n for n in names if n.split(".")[0] in ("ipfx", "gigaseal")}


def _rank_inputs(groups):
    """Candidate lists for rank_atlas from {group: [(start, end, amp, vmin, vmax), ...]} in file order."""
    starts, ends, amps, volts, idx = [], [], [], [], {}
    for name, sweeps in groups.items():
        idx[name] = []
        for s, e, a, lo, hi in sweeps:
            idx[name].append(len(starts))
            starts.append(s); ends.append(e); amps.append(a); volts.append([lo, hi])
    return idx, starts, ends, amps, volts


def _best(groups, **kw):
    idx, *lists = _rank_inputs(groups)
    return min(idx, key=lambda n: rank_atlas(idx[n], *lists, **kw))


FULL = [(0.1, 1.1, a, -80, 30) for a in (-50, 50)]  # 1 s, hyper + depol, spans rest and spikes


class TestRankAtlas:
    def test_key_matches_scraper(self):
        # same tuple as dandi_scraper.extract._rank_long_square_group
        idx, *lists = _rank_inputs({"g": [(0.1, 0.6, -20, -75, -65), (0.1, 0.6, 40, -70, 20)]})
        assert rank_atlas(idx["g"], *lists) == (0.5, -2, -2, 0, -2)

    def test_duration_closest_to_target_wins(self):
        half = [(0.1, 0.6, a, -80, 30) for a in (-50, 50)]
        assert _best({"half": half, "full": FULL}) == "full"
        assert _best({"half": half, "full": FULL}, target_duration=0.5) == "half"

    def test_duration_rounded_before_comparing(self):
        near = [(0.1, 1.104, a, -80, 30) for a in (-50, -25, 25, 50)]
        assert _best({"full": FULL, "near": near}) == "near"  # same rounded distance, bigger run

    def test_current_coverage_beats_vm_coverage(self):
        depol_only = [(0.1, 1.1, a, -80, 30) for a in (25, 50)]
        both_no_spikes = [(0.1, 1.1, a, -80, -40) for a in (-50, 50)]
        assert _best({"depol_only": depol_only, "both": both_no_spikes}) == "both"

    def test_vm_coverage(self):
        no_spikes = [(0.1, 1.1, a, -80, -40) for a in (-50, 50)]
        assert _best({"no_spikes": no_spikes, "full": FULL}) == "full"

    def test_earlier_block_of_ten_wins_over_size(self):
        later = [(0.1, 1.1, a, -80, 30) for a in (-50, 50, -40, 40, -30, 30, -20, 20, -10, 10, 5, 15)]
        groups = {"first": FULL}
        groups.update({f"pad{k}": [(0.1, 0.3, 10, -70, -60)] for k in range(9)})
        groups["later"] = later
        assert _best(groups) == "first"  # first starts at candidate 0, later at 11 (block 1)

    def test_size_breaks_ties(self):
        big = [(0.1, 1.1, a, -80, 30) for a in (-50, -25, 25, 50)]
        assert _best({"small": FULL, "big": big}) == "big"


class TestFeatureQc:
    def test_in_range_and_missing(self):
        assert feature_qc_flags({"tau": 0.02, "latency_0_long_square": np.nan, "ap_1_width_0_long_square": None}) == []
        assert feature_qc_flags({}) == []

    def test_out_of_range(self):
        flags = feature_qc_flags(pd.Series({"latency_0_long_square": 0.0005, "ap_1_threshold_v_0_long_square": -80.0,
                                            "ap_1_upstroke_0_long_square": 2500.0, "tau": 0.02}))
        assert flags == ["ap_1_threshold_v_0_long_square<-70", "ap_1_upstroke_0_long_square>2000",
                         "latency_0_long_square<0.001"]

    def test_custom_bounds(self):
        assert feature_qc_flags({"x": 3}, bounds={"x": (0, 1)}) == ["x>1"]
        assert set(QC_FEATURE_BOUNDS) >= {"tau", "latency_0_long_square"}


class TestAtlasExport:
    def test_schema_matches_patchotda_feature_map(self):
        schema = load_schema()
        assert schema["version"] == ATLAS_V1.version
        plain = [f for f in schema["features"] if "column" in f]
        derived = [f for f in schema["features"] if "columns" in f]
        assert [(f["name"], f["column"], float(f["scale"])) for f in plain] == PATCHOTDA_FEATURE_MAP
        assert [(f["name"], f["columns"], f["op"]) for f in derived] == [AP_AMPLITUDE]
        assert SCHEMA_PATH.parent.name == "database"

    def test_matches_patchotda_dandi_reference(self):
        # the export targets patchOTDA's DANDI map: exactly the DANDI reference's feature columns
        assert sorted(f["name"] for f in load_schema()["features"]) == sorted(PATCHOTDA_DANDI_COLUMNS)

    def test_covers_dandi_map_features(self):
        read = set()
        for f in load_schema()["features"]:
            read.update(f.get("columns", [f.get("column")]))
        assert set(DANDI_MAP_FEATURES) <= read

    def test_to_atlas_frame(self):
        df = pd.DataFrame({
            "file": ["/a/cell1.nwb", "/b/cell1.nwb", r"C:\x\cell2.abf"],
            "input_resistance": [100.0, 200.0, 300.0],
            "tau": [0.01, 0.02, None],
            "ap_1_width_0_long_square": [0.0005, "bad", 0.001],
            "rheobase_i": [50, 60, 70],
            "ap_1_peak_v_0_long_square": [30.0, 20.0, None],
            "ap_1_threshold_v_0_long_square": [-40.0, -35.0, -30.0],
            "feature_schema": ["atlas_v1", "atlas_v1", "custom"],
            "qc_flags": ["", "tau>0.4", np.nan],
        })
        out = to_atlas_frame(df)
        assert out.index.name == "Cell ID"
        assert out.index.tolist() == ["cell1", "cell1_2", "cell2"]
        assert list(out.columns) == ATLAS_NAMES + ["feature_schema", "qc_flags"]
        np.testing.assert_allclose(out["AP amplitude (mV)"], [70, 55, np.nan])
        np.testing.assert_allclose(out["Membrane time constant (ms)"], [10, 20, np.nan])
        np.testing.assert_allclose(out["AP width (ms)"], [0.5, np.nan, 1.0])
        assert out["Latency (ms)"].isna().all()
        assert out["feature_schema"].tolist() == ["atlas_v1", "atlas_v1", "custom"]
        assert out["qc_flags"].tolist() == ["", "tau>0.4", ""]

    def test_defaults(self):
        out = to_atlas_frame(pd.DataFrame({"tau": [0.015]}, index=["x"]))
        assert out.index.tolist() == ["x"]
        assert out["Membrane time constant (ms)"].iloc[0] == pytest.approx(15)
        assert out["feature_schema"].tolist() == ["atlas_v1"]
        assert out["qc_flags"].tolist() == [""]
        assert out["AP amplitude (mV)"].isna().all()

    def test_filename_column(self):
        # the web app's sheets carry "filename" (basename) instead of "file"
        out = to_atlas_frame(pd.DataFrame({"filename": ["a.abf", "a.abf"], "tau": [0.01, 0.02]}))
        assert out.index.tolist() == ["a", "a_2"]

    def test_find_atlas_table(self):
        raw = pd.DataFrame({"file": ["a.abf"], "tau": [0.01]})
        other = pd.DataFrame({"file": ["a.abf"], "n_spikes": [3]})
        assert find_atlas_table({"long_square_qc": other, "Summary": raw, "Raw": raw}) is raw
        assert find_atlas_table({"spike · Raw": other, "long_square · Raw": raw, "Cell Summary": raw}) is raw
        assert find_atlas_table({"Summary": raw, "Raw": other}) is None
        assert is_atlas_table(raw) and not is_atlas_table(other) and not is_atlas_table(None)

    def test_write_atlas_csv(self, tmp_path):
        df = pd.DataFrame({"file": ["/x/c1.nwb"], "tau": [0.01], "qc_flags": [""]})
        path = write_atlas_csv(df, tmp_path / "out.csv")
        back = pd.read_csv(path)
        assert list(back.columns) == ["Cell ID"] + ATLAS_NAMES + ["feature_schema", "qc_flags"]
        assert back["Cell ID"].tolist() == ["c1"] and back["Membrane time constant (ms)"].tolist() == [10.0]
        with pytest.raises(ValueError):
            write_atlas_csv(pd.DataFrame({"file": ["a"], "n_spikes": [1]}), tmp_path / "bad.csv")


# ======================================================================
# Trace sources and run selection (need ipfx)
# ======================================================================

pytest.importorskip("ipfx")
from gigaseal.dataset import cellData  # noqa: E402
# protocol_detect / long_square are slow to import, so the tests below import them locally.


def synthetic_cell(amps, rate=20_000, dur=2.0, on=0.5, step=1.0, r_mohm=200.0, tau=0.02, first_id=0):
    """Passive square-step responses (no spikes) as (sweep_id, t, v, i, None), in s / mV / pA."""
    t = np.arange(int(dur * rate)) / rate
    traces = []
    for k, amp in enumerate(amps):
        i = np.where((t >= on) & (t < on + step), float(amp), 0.0)
        dv = np.zeros_like(t)
        m = t >= on
        dv[m] = amp * r_mohm / 1000 * (1 - np.exp(-(t[m] - on) / tau))
        m = t >= on + step
        dv[m] = amp * r_mohm / 1000 * np.exp(-(t[m] - on - step) / tau) * (1 - np.exp(-step / tau))
        v = -70 + dv + np.random.default_rng(k).normal(0, 0.05, t.size)
        traces.append((first_id + k, t, v, i, None))
    return traces


def _arrays(traces):
    return ([t for _, t, *_ in traces], [v for _, _, v, *_ in traces], [i for *_, i, _ in traces])


class TestTraceSources:
    def test_nwb_traces_alias(self):
        from gigaseal.database.protocol_detect import nwb_traces, _iter_current_clamp_traces
        assert nwb_traces is _iter_current_clamp_traces

    def test_array_traces_passthrough(self):
        from gigaseal.database.protocol_detect import array_traces
        traces = synthetic_cell([-50, 50])
        out = list(array_traces(*_arrays(traces), [7, 9]))
        assert [s for s, *_ in out] == [7, 9]
        np.testing.assert_array_equal(out[1][2], traces[1][2])

    def test_skips(self):
        from gigaseal.database.protocol_detect import array_traces, IMPLAUSIBLE_SCALE
        traces = synthetic_cell([-50, 50, 30, 10])
        x, y, c = _arrays(traces)
        c[3] = np.zeros_like(c[3])
        out = {s: r for s, *_, r in array_traces(x, y, c, [0, 1, 2, 3],
                                                 clamp_modes=["CurrentClamp", "VoltageClamp", "CurrentClamp", "CurrentClamp"],
                                                 scaling=[None, None, IMPLAUSIBLE_SCALE, None])}
        assert out[0] is None
        assert out[1] == "not current clamp (VoltageClamp)"
        assert out[2] == IMPLAUSIBLE_SCALE
        assert out[3] == "command waveform is empty"

    def test_trust_scaling(self):
        from gigaseal.database.protocol_detect import array_traces, IMPLAUSIBLE_SCALE
        x, y, c = _arrays(synthetic_cell([-50]))
        (_, t, *_, r), = array_traces(x, y, c, [0], scaling=[IMPLAUSIBLE_SCALE], trust_scaling=True)
        assert r is None and t is not None

    def test_nan_to_num_and_ragged(self):
        from gigaseal.database.protocol_detect import array_traces
        a, b = synthetic_cell([-50])[0], synthetic_cell([50], dur=1.5)[0]
        y = np.empty(2, dtype=object)
        y[0], y[1] = a[2].copy(), b[2]
        y[0][10] = np.nan
        x = np.empty(2, dtype=object); x[0], x[1] = a[1], b[1]
        c = np.empty(2, dtype=object); c[0], c[1] = a[3], b[3]
        out = list(array_traces(x, y, c, [0, 1]))
        assert out[0][2][10] == 0 and len(out[1][1]) == len(b[1])

    def test_splits_concatenated_steps(self):
        # 001454-style: one long sweep holding a step family, 0.5 s step every 2 s
        from gigaseal.database.protocol_detect import array_traces
        rate, n_steps = 2_000, 6
        t = np.arange(int((1 + 2 * n_steps) * rate)) / rate
        c = np.zeros_like(t)
        for k in range(n_steps):
            c[(t >= 1 + 2 * k) & (t < 1.5 + 2 * k)] = -50 + 20 * k
        out = list(array_traces([t], [np.full_like(t, -70.0)], [c], [3]))
        assert [s for s, *_ in out] == [3000 + j for j in range(n_steps)]
        assert all(ts[0] == 0 and r is None for _, ts, _, _, r in out)

    @pytest.mark.parametrize("path", DEMO_ABFS)
    def test_celldata_traces_abf(self, path):
        from gigaseal.database.protocol_detect import celldata_traces
        if not os.path.exists(path):
            pytest.skip("demo ABF not available")
        cd = cellData(path)
        traces = list(celldata_traces(cd))
        assert [s for s, *_ in traces] == list(range(cd.sweepCount))
        for k, (_, t, v, i, skip) in enumerate(traces):
            assert skip is None
            np.testing.assert_array_equal(v, cd.dataY[k])
            np.testing.assert_array_equal(i, cd.dataC[k])
        assert [s for s, *_ in celldata_traces(cd, sweeps=[2, 4])] == [2, 4]

    def test_celldata_traces_voltage_clamp(self):
        from gigaseal.database.protocol_detect import celldata_traces
        t = np.tile(np.arange(100) / 1e4, (2, 1))
        cd = cellData(dataX=t, dataY=np.zeros_like(t), dataC=np.ones_like(t), stimUnits="mV", respUnits="pA")
        assert all("not current clamp" in r for *_, r in celldata_traces(cd))


def _with_bad(traces, bad):
    """traces with a >500 mV artifact in the given sweep ids, so QC_voltage_data fails them."""
    out = []
    for s, t, v, i, r in traces:
        if s in bad:
            v = v.copy(); v[100] = 600.0
        out.append((s, t, v, i, r))
    return out


class TestSelectRun:
    def test_plain_traces(self):
        from gigaseal.database.long_square import select_long_square_run
        run = select_long_square_run(synthetic_cell([-50, -30, -10, 10, 30]))
        assert run.primary == [0, 1, 2, 3, 4]
        assert run.start == pytest.approx(0.5) and run.end == pytest.approx(1.5)
        assert run.amps_used == pytest.approx([-50, -30, -10, 10, 30])
        assert set(run.status.values()) == {"candidate"} and run.flags == {}

    def test_rank_and_sweep_ids(self):
        from gigaseal.database.long_square import select_long_square_run
        traces = synthetic_cell([-50, 50]) + synthetic_cell([-50, -25, 25, 50], step=0.5, first_id=10)
        assert len(select_long_square_run(traces).primary) == 4  # default: largest run
        run = select_long_square_run(traces, rank=rank_atlas)
        assert [run.candidates[k].sweep_number for k in run.primary] == [0, 1]  # the 1 s run
        assert "not used" in run.log[10]
        run = select_long_square_run(traces, sweep_ids=[11, 12])
        assert [run.candidates[k].sweep_number for k in run.primary] == [11, 12]

    def test_enforce_drops_failed_qc(self):
        from gigaseal.database.long_square import select_long_square_run
        run = select_long_square_run(_with_bad(synthetic_cell([-50, -10, 30]), {1}))
        assert run.log[1] == "failed QC" and run.status[1] == "excluded"
        assert [run.candidates[k].sweep_number for k in run.primary] == [0, 2]

    def test_flag_keeps_failed_qc(self):
        from gigaseal.database.long_square import select_long_square_run
        run = select_long_square_run(_with_bad(synthetic_cell([-50, -10, 30]), {1}), qc="flag")
        assert [run.candidates[k].sweep_number for k in run.primary] == [0, 1, 2]
        assert run.flags == {1: ["failed QC"]}
        assert run.log[1].startswith("flagged (failed QC)")

    def test_flag_never_uses_skipped_or_stepless(self):
        from gigaseal.database.long_square import select_long_square_run
        traces = synthetic_cell([-50, 30]) + [(5, None, None, None, "not current clamp (VoltageClamp)")]
        flat = synthetic_cell([0], first_id=6)  # no step at all
        run = select_long_square_run(traces + flat, qc="flag")
        assert run.status[5] == "skipped" and run.status[6] == "excluded"
        assert run.log[6] == "no step found"
        assert [run.candidates[k].sweep_number for k in run.primary] == [0, 1]

    def test_bad_qc_value(self):
        from gigaseal.database.long_square import select_long_square_run
        with pytest.raises(ValueError):
            select_long_square_run([], qc="loose")

    def test_celldata_source(self):
        from gigaseal.database.long_square import select_long_square_run
        traces = synthetic_cell([-50, -10, 30])
        x, y, c = _arrays(traces)
        run = select_long_square_run(cellData(dataX=np.array(x), dataY=np.array(y), dataC=np.array(c)))
        assert run.primary == [0, 1, 2]


class TestRunReporting:
    def _run(self):
        from gigaseal.database.long_square import select_long_square_run
        traces = (synthetic_cell([-50, 50]) + synthetic_cell([-50, 50], step=0.5, first_id=2)
                  + [(4, None, None, None, "not current clamp (VoltageClamp)")])
        return select_long_square_run(_with_bad(traces, {3}), rank=rank_atlas)

    def test_run_columns(self):
        from gigaseal.database.long_square import select_long_square_run, run_columns
        cols = run_columns(self._run())
        assert cols == {"n_protocol_groups": 2,
                        "protocol_groups": "1.000s:0,1|0.500s:2",
                        "analyzed_sweeps": "0:-50.0;1:50.0",
                        "analyzed_window": "0.5000-1.5000"}
        assert run_columns(select_long_square_run([])) == {}

    def test_parse_sweep_ids(self):
        from gigaseal.database.long_square import run_columns, parse_sweep_ids
        assert parse_sweep_ids(run_columns(self._run())["analyzed_sweeps"]) == [0, 1]
        assert parse_sweep_ids("3, 4,5") == [3, 4, 5]
        assert parse_sweep_ids("") is None and parse_sweep_ids(None) is None

    def test_qc_frame(self):
        from gigaseal.database.long_square import run_qc_frame, QC_FRAME_COLUMNS
        df = run_qc_frame(self._run())
        assert list(df.columns) == QC_FRAME_COLUMNS
        status = dict(zip(df["sweep_id"], df["status"]))
        assert status == {0: "used", 1: "used", 2: "other_run", 3: "excluded", 4: "skipped"}
        used = df[df["status"] == "used"]
        assert used["amp_pA"].tolist() == pytest.approx([-50, 50]) and used["group"].tolist() == [0, 0]

    def test_qc_frame_with_celldata(self):
        from gigaseal.database.long_square import select_long_square_run, run_qc_frame
        traces = synthetic_cell([-50, 50])
        x, y, c = _arrays(traces)
        cd = cellData(dataX=np.array(x), dataY=np.array(y), dataC=np.array(c))
        df = run_qc_frame(select_long_square_run(cd), cd)
        assert df["clamp_mode"].tolist() == ["CurrentClamp"] * 2
        assert df["sweep_number"].tolist() == [0, 1]

    def test_qc_frame_split_steps(self):
        from gigaseal.database.long_square import select_long_square_run, run_qc_frame
        rate = 2_000
        t = np.arange(13 * rate) / rate
        c = np.zeros_like(t)
        for k in range(6):
            c[(t >= 1 + 2 * k) & (t < 1.5 + 2 * k)] = -50 + 20 * k
        v = -70 + 0.2 * c
        cd = cellData(dataX=t[None], dataY=v[None], dataC=c[None])
        df = run_qc_frame(select_long_square_run(cd), cd)
        assert df["sweep"].tolist() == [0] * 6
        assert df["step"].tolist()[1:] == [1, 2, 3, 4, 5]

    def test_qc_plot(self):
        from gigaseal.database.long_square import plot_long_square_qc
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        run = self._run()
        fig = plot_long_square_qc(run)
        try:
            top, bottom = fig.axes
            labels = [t.get_text() for t in bottom.get_legend().get_texts()]
            assert labels == ["passed QC 0.500-1.500s", "passed QC 0.500-1.000s, not used (group 1)",
                              "start time", "end time"]
            assert [l.get_label() for l in top.get_lines()] == ["failed QC"]  # skipped sweep 4 has no trace
            fig2 = plot_long_square_qc(run, fallback=lambda s: (np.arange(5), np.zeros(5)))
            assert {l.get_label() for l in fig2.axes[0].get_lines()} == {"failed QC", "not current clamp (VoltageClamp)"}
            plt.close(fig2)
        finally:
            plt.close(fig)


# ======================================================================
# LongSquareAnalysis scaffold
# ======================================================================

class TestScaffold:
    def test_registered(self):
        from gigaseal.analysis import get, LongSquareAnalysis
        m = get("long_square")
        assert isinstance(m, LongSquareAnalysis)
        assert m.sweep_mode == "per_file" and m.protocol_scope == "all"
        assert "protocol_scope" not in m.get_parameters()

    def test_defaults_match_atlas(self):
        from gigaseal.analysis import LongSquareAnalysis
        assert LongSquareAnalysis().params_match_atlas()
        assert not LongSquareAnalysis(spike_thresh_frac=0.05).params_match_atlas()

    def test_resolve_qc(self):
        from gigaseal.analysis import LongSquareAnalysis
        assert LongSquareAnalysis().resolve_qc(sweeps_given=False) == "enforce"
        assert LongSquareAnalysis().resolve_qc(sweeps_given=True) == "flag"
        assert LongSquareAnalysis(sweep_ids="0:-50.0;1:50.0").resolve_qc() == "flag"
        assert LongSquareAnalysis(qc_mode="enforce").resolve_qc(sweeps_given=True) == "enforce"
        with pytest.raises(ValueError):
            LongSquareAnalysis(qc_mode="strict").resolve_qc()


class TestModule:
    """LongSquareAnalysis end to end on synthetic passive cells (no spikes, so ipfx's spiking
    features fail: the row keeps the run and the QC sheet and records the failure)."""

    def _cd(self, *groups):
        traces = [tr for g in groups for tr in g]
        x, y, c = _arrays(traces)
        return cellData(dataX=np.array(x, dtype=object) if len({len(a) for a in x}) > 1 else np.array(x),
                        dataY=np.array(y), dataC=np.array(c))

    def test_resolve_qc_find_flag(self):
        from gigaseal.analysis import LongSquareAnalysis
        m = LongSquareAnalysis(find_long_square_run=False)
        assert m.resolve_qc() == "flag" and m.run_selection() == "given"
        assert LongSquareAnalysis().run_selection() == "atlas"
        assert LongSquareAnalysis(sweep_ids="1,2").run_selection() == "sweep_ids"

    def test_atlas_selection_row(self):
        from gigaseal.analysis import LongSquareAnalysis
        cd = self._cd(synthetic_cell([-50, 50]), synthetic_cell([-50, -25, 25, 50], step=0.5, first_id=2))
        res = LongSquareAnalysis().run(celldata=cd)
        row = res.to_dataframe().iloc[0]
        assert row["feature_schema"] == "atlas_v1" and row["run_selection"] == "atlas" and row["qc_mode"] == "enforce"
        assert row["analyzed_sweeps"] == "0:-50.0;1:50.0"  # the 1 s run, not the larger 0.5 s one
        assert row["error_stage"] == "features"  # passive cell: no spiking sweep
        qc = res.sheets["long_square_qc"] if hasattr(res, "sheets") else res.to_sheets()["long_square_qc"]
        assert sorted(set(qc["status"])) == ["other_run", "used"]

    def test_given_sweeps_as_one_run(self):
        from gigaseal.analysis import LongSquareAnalysis
        cd = self._cd(synthetic_cell([-50, 50]), synthetic_cell([-30, 30], first_id=2, on=0.6))
        row = LongSquareAnalysis(find_long_square_run=False).run(celldata=cd).to_dataframe().iloc[0]
        assert row["run_selection"] == "given" and row["qc_mode"] == "flag"
        assert row["analyzed_sweeps"] == "0:-50.0;1:50.0;2:-30.0;3:30.0"

    def test_custom_params_and_no_run(self):
        from gigaseal.analysis import LongSquareAnalysis
        t = np.tile(np.arange(2000) / 1e4, (2, 1))
        cd = cellData(dataX=t, dataY=np.full_like(t, -70.0), dataC=np.zeros_like(t))
        row = LongSquareAnalysis(spike_thresh_frac=0.05).run(celldata=cd).to_dataframe().iloc[0]
        assert row["feature_schema"] == "custom"
        assert row["error_class"] == "NoLongSquareRun"


class TestShortBaseline:
    """ipfx averages a fixed 100 ms before the step; shorter recordings use what there is."""

    # (step start, time of the first sample): exactly 100 ms before the step, which detect_lead puts
    # out of range, the same on a run whose aligned sweeps do not start at 0, and a really short baseline
    @pytest.mark.parametrize("on, t_first", [(0.1, 0.0), (0.5, 0.4), (0.04, 0.0)])
    def test_features(self, on, t_first):
        from ipfx.sweep import Sweep, SweepSet
        from gigaseal.database.long_square import long_square_features
        rate, onset = 20_000, on - t_first
        sweeps = []
        for k, t, v, i, _ in synthetic_cell([-100, -75, -50, 50, 100], on=onset, dur=1.5, rate=rate):
            if i.max() > 0:  # add spikes: 0.5 ms rise, 1 ms decay, every 100 ms
                for t_spk in np.arange(onset + 0.05, onset + 0.95, 0.1):
                    v = v + 90 * np.interp(t - t_spk, [0, 0.0005, 0.0015], [0, 1, 0])
            sweeps.append(Sweep(t + t_first, v, i, "CurrentClamp", rate, sweep_number=k))
        f, _ = long_square_features(SweepSet(sweeps), on, on + 1.0, max_filter_hz=4000, thresh_frac=0.2,
                                    detect_lead=0.0005)
        assert f["v_baseline"] == pytest.approx(-70, abs=0.05)
        assert f["input_resistance"] == pytest.approx(200, rel=0.02)
        assert f["tau"] == pytest.approx(0.02, rel=0.05)


# ======================================================================
# Golden parity with the DANDI scraper (needs a local dandiset cache)
# ======================================================================

GOLDEN = os.path.join(os.path.dirname(__file__), "test_data", "atlas_golden.csv")
DANDI_CACHE = os.environ.get("GIGASEAL_DANDI_CACHE")
# not compared: ids, the generator's note, the atlas's stimulus_name (sweep 0's description,
# gigaseal names the protocols of the sweeps used) and free-text error messages
GOLDEN_SKIP = {"specimen_id", "golden_reason", "stimulus_name", "error_message"}
# settings the scraper writes only once features succeed; gigaseal records them on failures too
GOLDEN_PROVENANCE = {"spike_thresh_frac", "stim_start_lead_s", "dvdt_filter_hz"}


def _golden_rows():
    if not os.path.exists(GOLDEN):
        return []
    return pd.read_csv(GOLDEN).to_dict("records")


def _same(expected, got):
    if expected is None or (isinstance(expected, float) and np.isnan(expected)):
        return got is None or (isinstance(got, float) and np.isnan(got))
    try:
        return bool(np.isclose(float(expected), float(got), rtol=1e-9, atol=0))
    except (TypeError, ValueError):
        return str(expected) == str(got)


@pytest.mark.skipif(not DANDI_CACHE, reason="set GIGASEAL_DANDI_CACHE to the dandiset cache root to run atlas parity")
@pytest.mark.parametrize("golden", _golden_rows(), ids=lambda r: r["golden_reason"])
def test_matches_atlas(golden):
    """LongSquareAnalysis reproduces the DANDI scraper's row (tools/make_gigaseal_golden.py)."""
    from gigaseal.analysis import LongSquareAnalysis, run_batch

    path = os.path.join(DANDI_CACHE, golden["specimen_id"])
    if not os.path.exists(path):
        pytest.skip(f"{golden['specimen_id']} not in the cache")
    row = run_batch(LongSquareAnalysis(), [path]).to_dataframe().iloc[0].to_dict()
    failed = isinstance(golden.get("error_stage"), str)
    diffs = {k: (v, row.get(k)) for k, v in golden.items()
             if k not in GOLDEN_SKIP and not _same(v, row.get(k))
             and not (failed and k in GOLDEN_PROVENANCE and _same(v, None))}
    assert not diffs, diffs
