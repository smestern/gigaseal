"""
Tests for the new analysis framework.

Covers:
- AnalysisBase subclassing and parameter introspection
- AnalysisResult creation, concatenation, DataFrame export
- Registry register / get / list
- run() with per_sweep and per_file modes
- Integration with demo ABF files (if available)
"""

import os
import numpy as np
import pandas as pd
import pytest

# ======================================================================
# Fixtures
# ======================================================================

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
DEMO_ABF_1 = os.path.join(DATA_DIR, "demo_data_1.abf")
DEMO_ABF_2 = os.path.join(DATA_DIR, "demo_data_2.abf")

HAS_DEMO_DATA = os.path.exists(DEMO_ABF_1)


def _make_fake_sweep(n_points=10000, dt=1e-4, spike=False):
    """Generate a simple synthetic sweep (1-D arrays)."""
    x = np.arange(n_points) * dt
    c = np.zeros(n_points)
    # Subthreshold baseline near -70 mV
    y = np.full(n_points, -70.0)
    if spike:
        # Insert a crude spike in the middle
        mid = n_points // 2
        y[mid - 5 : mid + 5] = 30.0
    return x, y, c


def _make_fake_data_2d(n_sweeps=3, n_points=10000, dt=1e-4):
    """Generate multi-sweep 2-D arrays."""
    xs, ys, cs = [], [], []
    for _ in range(n_sweeps):
        x, y, c = _make_fake_sweep(n_points, dt)
        xs.append(x)
        ys.append(y)
        cs.append(c)
    return np.array(xs), np.array(ys), np.array(cs)


# ======================================================================
# 1) AnalysisResult
# ======================================================================

class TestAnalysisResult:
    def test_basic_creation(self):
        from gigaseal.analysis.core.result import AnalysisResult
        r = AnalysisResult(name="test", file_path="foo.abf")
        assert r.success is True
        assert r.name == "test"

    def test_add_error_marks_failure(self):
        from gigaseal.analysis.core.result import AnalysisResult
        r = AnalysisResult(name="test")
        r.add_error("something broke")
        assert r.success is False
        assert "something broke" in r.errors

    def test_to_dataframe_single(self):
        from gigaseal.analysis.core.result import AnalysisResult
        r = AnalysisResult(name="test", data={"peak": 42, "width": 1.5})
        df = r.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1
        assert df["peak"].iloc[0] == 42

    def test_to_dataframe_sweep_results(self):
        from gigaseal.analysis.core.result import AnalysisResult
        r = AnalysisResult(name="test", file_path="f.abf", data={"cell_id": "A"},
                           sweep_results=[{"v": -70}, {"v": -65}, {"v": -60}])
        df = r.to_dataframe()
        assert len(df) == 3
        assert list(df["sweep"]) == [0, 1, 2]
        # file-level data is broadcast
        assert all(df["cell_id"] == "A")

    def test_concatenate(self):
        from gigaseal.analysis.core.result import AnalysisResult
        r1 = AnalysisResult(name="t", file_path="a.abf", data={"x": 1})
        r2 = AnalysisResult(name="t", file_path="b.abf", data={"x": 2})
        combined = AnalysisResult.concatenate([r1, r2])
        df = combined.to_dataframe()
        assert len(df) == 2
        assert set(df["file"]) == {"a.abf", "b.abf"}

    def test_concatenate_empty(self):
        from gigaseal.analysis.core.result import AnalysisResult
        combined = AnalysisResult.concatenate([])
        assert combined.success is False


# ======================================================================
# 1b) Summary sheet + multi-sheet export
# ======================================================================

class TestSummarySheets:
    def _make_batch_result(self):
        """Combined result mimicking a per-sweep spike batch over 2 files."""
        from gigaseal.analysis.core.result import AnalysisResult
        r1 = AnalysisResult(
            name="spike", file_path="a.abf",
            sweep_results=[
                {"spike_count": 2, "rate": 10.0, "peak_t": [0.1, 0.2]},
                {"spike_count": 4, "rate": 20.0, "peak_t": [0.1, 0.2, 0.3, 0.4]},
            ],
        )
        r2 = AnalysisResult(
            name="spike", file_path="b.abf",
            sweep_results=[
                {"spike_count": 0, "rate": 0.0, "peak_t": []},
            ],
        )
        return AnalysisResult.concatenate([r1, r2])

    def test_summary_one_row_per_file(self):
        combined = self._make_batch_result()
        summary = combined.summary_dataframe()
        assert len(summary) == 2
        assert set(summary["file"]) == {"a.abf", "b.abf"}

    def test_summary_n_sweeps_and_means(self):
        combined = self._make_batch_result()
        summary = combined.summary_dataframe().set_index("file")
        assert summary.loc["a.abf", "n_sweeps"] == 2
        assert summary.loc["b.abf", "n_sweeps"] == 1
        # mean rate for a.abf = (10 + 20) / 2
        assert summary.loc["a.abf", "rate"] == pytest.approx(15.0)

    def test_summary_drops_list_columns(self):
        combined = self._make_batch_result()
        summary = combined.summary_dataframe()
        # peak_t holds lists -> not numeric -> excluded from the summary
        assert "peak_t" not in summary.columns
        # sweep is a row index, not a feature
        assert "sweep" not in summary.columns

    def test_summary_total_spike_count(self):
        combined = self._make_batch_result()
        summary = combined.summary_dataframe().set_index("file")
        assert summary.loc["a.abf", "total_spike_count"] == 6
        assert summary.loc["b.abf", "total_spike_count"] == 0

    def test_summary_empty_result(self):
        from gigaseal.analysis.core.result import AnalysisResult
        # A batch where the only file failed -> combined raw frame is empty.
        failed = AnalysisResult(name="spike", file_path="a.abf")
        failed.add_error("boom")
        combined = AnalysisResult.concatenate([failed])
        assert combined.to_dataframe().empty
        assert combined.summary_dataframe().empty

    def test_to_sheets_order_and_contents(self):
        combined = self._make_batch_result()
        sheets = combined.to_sheets()
        assert list(sheets.keys()) == ["Summary", "Raw"]
        pd.testing.assert_frame_equal(sheets["Raw"], combined.to_dataframe())
        assert len(sheets["Summary"]) == 2

    def test_to_sheets_respects_module_override(self):
        from gigaseal.analysis.core.result import AnalysisResult
        custom = pd.DataFrame({"x": [1, 2]})
        r = AnalysisResult(name="t", data={"v": 1}, sheets={"Custom": custom})
        sheets = r.to_sheets()
        assert list(sheets.keys())[0] == "Custom"
        assert "Summary" in sheets and "Raw" in sheets

    def test_save_results_multi_sheet_xlsx(self, tmp_path):
        from gigaseal.analysis.core.runner import save_results
        combined = self._make_batch_result()
        # fmt="csv" should be promoted to xlsx because there are >1 sheets
        path = save_results(combined, str(tmp_path), tag="t1", fmt="csv")
        assert path.endswith(".xlsx")
        book = pd.read_excel(path, sheet_name=None)
        assert set(book.keys()) == {"Summary", "Raw"}
        assert len(book["Summary"]) == 2


# ======================================================================
# 1b) Module-supplied extra sheets via the reserved "_sheets" key
# ======================================================================

class TestExtraSheets:
    def _per_file_module(self):
        from gigaseal.analysis.core.base import AnalysisBase

        class BinModule(AnalysisBase):
            name = "bin_module"
            sweep_mode = "per_file"

            def analyze(self, x, y, c, **kwargs):
                bins = pd.DataFrame({"bin": [0, 1], "mean_v": [float(y.mean())] * 2})
                return {"n_sweeps_seen": y.shape[0], "_sheets": {"Running Bin": bins}}

        return BinModule()

    def _per_sweep_module(self):
        from gigaseal.analysis.core.base import AnalysisBase

        class SweepBinModule(AnalysisBase):
            name = "sweep_bin_module"
            sweep_mode = "per_sweep"

            def analyze(self, x, y, c, **kwargs):
                return {"max_v": float(y.max()),
                        "_sheets": {"Bins": pd.DataFrame({"bin": [0, 1, 2]})}}

        return SweepBinModule()

    def test_per_file_sheet_is_popped_and_tagged(self):
        x, y, c = _make_fake_data_2d(n_sweeps=3)
        result = self._per_file_module().run(x=x, y=y, c=c)
        assert result.success
        assert "_sheets" not in result.data
        assert "_sheets" not in result.to_dataframe().columns
        sheet = result.sheets["Running Bin"]
        assert list(sheet.columns[:1]) == ["file"]
        assert (sheet["file"] == result.file_path).all()
        assert len(sheet) == 2

    def test_per_sweep_sheets_accumulate(self):
        x, y, c = _make_fake_data_2d(n_sweeps=3)
        result = self._per_sweep_module().run(x=x, y=y, c=c)
        assert result.success
        assert all("_sheets" not in s for s in result.sweep_results)
        sheet = result.sheets["Bins"]
        assert len(sheet) == 9  # 3 sweeps x 3 bins
        assert sorted(sheet["sweep_number"].unique()) == [0, 1, 2]

    def test_concatenate_merges_sheets_across_files(self):
        from gigaseal.analysis.core.result import AnalysisResult
        module = self._per_file_module()
        x, y, c = _make_fake_data_2d(n_sweeps=2)
        r1 = module.run(x=x, y=y, c=c)
        r2 = module.run(x=x, y=y, c=c)
        r1.sheets["Running Bin"]["file"] = "a.abf"
        r2.sheets["Running Bin"]["file"] = "b.abf"
        failed = AnalysisResult(name="bin_module", file_path="c.abf",
                                sheets={"Running Bin": pd.DataFrame({"file": ["c.abf"]})})
        failed.add_error("boom")

        combined = AnalysisResult.concatenate([r1, r2, failed])
        merged = combined.sheets["Running Bin"]
        assert list(merged["file"]) == ["a.abf", "a.abf", "b.abf", "b.abf"]
        assert list(combined.to_sheets().keys()) == ["Running Bin", "Summary", "Raw"]

    def test_save_results_writes_extra_sheet(self, tmp_path):
        from gigaseal.analysis.core.result import AnalysisResult
        from gigaseal.analysis.core.runner import save_results
        x, y, c = _make_fake_data_2d(n_sweeps=2)
        combined = AnalysisResult.concatenate([self._per_file_module().run(x=x, y=y, c=c)])
        path = save_results(combined, str(tmp_path), tag="bins")
        book = pd.read_excel(path, sheet_name=None)
        assert "Running Bin" in book
        assert len(book["Running Bin"]) == 2

    def test_non_dict_sheets_warns(self):
        from gigaseal.analysis.core.base import AnalysisBase

        class BadModule(AnalysisBase):
            name = "bad_sheets"
            sweep_mode = "per_file"

            def analyze(self, x, y, c, **kwargs):
                return {"v": 1, "_sheets": pd.DataFrame({"a": [1]})}

        x, y, c = _make_fake_data_2d(n_sweeps=1)
        result = BadModule().run(x=x, y=y, c=c)
        assert result.sheets == {}
        assert "_sheets" not in result.data
        assert any("_sheets" in w for w in result.warnings)


# ======================================================================
# 1c) Spec-driven summary aggregation
# ======================================================================

class TestSummarySpec:
    def _make_spec_batch(self, spec):
        """Combined per-sweep result over 2 files carrying *spec*."""
        from gigaseal.analysis.core.result import AnalysisResult
        r1 = AnalysisResult(
            name="spike", file_path="a.abf", summary_spec=spec,
            sweep_results=[
                {"spike_count": 2, "peak_v": [40.0, 20.0], "peak_t": [0.1, 0.2],
                 "peak_index": [10, 20]},
                {"spike_count": 4, "peak_v": [50.0, 30.0, 10.0, 0.0],
                 "peak_t": [0.1, 0.2, 0.3, 0.4], "peak_index": [1, 2, 3, 4]},
            ],
        )
        r2 = AnalysisResult(
            name="spike", file_path="b.abf", summary_spec=spec,
            sweep_results=[
                {"spike_count": 0, "peak_v": [], "peak_t": [], "peak_index": []},
            ],
        )
        return AnalysisResult.concatenate([r1, r2])

    def test_spec_propagates_through_concatenate(self):
        from gigaseal.analysis.core.result import SummarySpec
        spec = SummarySpec(list_reducer="mean")
        combined = self._make_spec_batch(spec)
        assert combined.summary_spec is spec

    def test_list_reducer_makes_per_spike_features_averageable(self):
        from gigaseal.analysis.core.result import SummarySpec
        spec = SummarySpec(list_reducer="mean")
        summary = self._make_spec_batch(spec).summary_dataframe().set_index("file")
        # a.abf: sweep means = mean(40,20)=30 and mean(50,30,10,0)=22.5
        #        file mean = (30 + 22.5) / 2 = 26.25
        assert summary.loc["a.abf", "peak_v"] == pytest.approx(26.25)
        # b.abf has only an empty sweep -> NaN mean
        assert np.isnan(summary.loc["b.abf", "peak_v"])

    def test_summary_exclude_globs(self):
        from gigaseal.analysis.core.result import SummarySpec
        spec = SummarySpec(list_reducer="mean",
                           summary_exclude=["*_t", "*_index"])
        summary = self._make_spec_batch(spec).summary_dataframe()
        assert "peak_t" not in summary.columns
        assert "peak_index" not in summary.columns
        assert "peak_v" in summary.columns

    def test_aggregation_reducer_override(self):
        from gigaseal.analysis.core.result import SummarySpec
        spec = SummarySpec(aggregations={"spike_count": "sum"})
        summary = self._make_spec_batch(spec).summary_dataframe().set_index("file")
        # spike_count summed instead of meaned: a.abf = 2 + 4 = 6
        assert summary.loc["a.abf", "spike_count"] == 6

    def test_per_sweep_pivot_generic_labels(self):
        from gigaseal.analysis.core.result import SummarySpec
        spec = SummarySpec(per_sweep_columns=["spike_count"])
        summary = self._make_spec_batch(spec).summary_dataframe().set_index("file")
        assert summary.loc["a.abf", "Sweep 000 spike_count"] == 2
        assert summary.loc["a.abf", "Sweep 001 spike_count"] == 4

    def test_per_sweep_pivot_legacy_template(self):
        from gigaseal.analysis.core.result import SummarySpec
        spec = SummarySpec(
            per_sweep_columns={"spike_count": "Sweep {n:03d} spike count"})
        summary = self._make_spec_batch(spec).summary_dataframe().set_index("file")
        assert summary.loc["a.abf", "Sweep 001 spike count"] == 4
        # b.abf only has sweep 0 -> sweep-1 column is NaN for it
        assert np.isnan(summary.loc["b.abf", "Sweep 001 spike count"])

    def test_spike_module_declares_spec(self):
        from gigaseal.analysis import SpikeAnalysis
        spec = SpikeAnalysis()._summary_spec()
        assert spec.list_reducer == "mean"
        assert spec.per_sweep_columns == {"spike_count": "Sweep {n:03d} spike count"}
        assert "*_t" in spec.summary_exclude

    def test_first_spike_takes_first_of_first_firing_sweep(self):
        from gigaseal.analysis.core.result import SummarySpec, FirstSpikeSpec
        # a.abf: sweep 0 already fires -> rheobase = sweep 0, spike 0.
        spec = SummarySpec(
            first_spike=FirstSpikeSpec(columns={"peak_v": "rheobase_peak"}))
        summary = self._make_spec_batch(spec).summary_dataframe().set_index("file")
        # first spike of sweep 0 (peak_v[0]) = 40.0, NOT the mean.
        assert summary.loc["a.abf", "rheobase_peak"] == pytest.approx(40.0)

    def test_first_spike_scalar_column(self):
        from gigaseal.analysis.core.result import AnalysisResult, SummarySpec, FirstSpikeSpec
        # train_latency is a per-sweep scalar, not a list -> taken as-is.
        r = AnalysisResult(
            name="spike", file_path="a.abf",
            summary_spec=SummarySpec(
                first_spike=FirstSpikeSpec(
                    columns={"train_latency": "rheobase_latency"})),
            sweep_results=[
                {"spike_count": 0, "train_latency": np.nan},
                {"spike_count": 3, "train_latency": 0.05},
            ],
        )
        combined = AnalysisResult.concatenate([r])
        summary = combined.summary_dataframe().set_index("file")
        assert summary.loc["a.abf", "rheobase_latency"] == pytest.approx(0.05)

    def test_first_spike_no_spikes_absent_or_nan(self):
        from gigaseal.analysis.core.result import SummarySpec, FirstSpikeSpec
        spec = SummarySpec(
            first_spike=FirstSpikeSpec(columns={"peak_v": "rheobase_peak"}))
        summary = self._make_spec_batch(spec).summary_dataframe().set_index("file")
        # b.abf never fires -> no rheobase value.
        assert np.isnan(summary.loc["b.abf", "rheobase_peak"])

    def test_first_spike_list_form_uses_prefix(self):
        from gigaseal.analysis.core.result import SummarySpec, FirstSpikeSpec
        spec = SummarySpec(
            first_spike=FirstSpikeSpec(columns=["peak_v"], prefix="rheo_"))
        summary = self._make_spec_batch(spec).summary_dataframe().set_index("file")
        assert summary.loc["a.abf", "rheo_peak_v"] == pytest.approx(40.0)

    def test_spike_module_declares_rheobase(self):
        from gigaseal.analysis import SpikeAnalysis
        spec = SpikeAnalysis()._summary_spec()
        assert spec.first_spike is not None
        assert spec.first_spike.trigger == "spike_count"
        assert spec.first_spike.columns["threshold_v"] == "rheobase_threshold"

    def test_summary_config_attrs_are_not_parameters(self):
        # The summary_* class attrs must not leak into parameter discovery.
        from gigaseal.analysis import SpikeAnalysis
        params = SpikeAnalysis().get_parameters()
        for leaked in ("summary_list_reducer", "summary_aggregations",
                       "summary_per_sweep_columns", "summary_exclude"):
            assert leaked not in params


# ======================================================================
# 2) AnalysisBase — subclassing and parameter introspection
# ======================================================================

class TestAnalysisBase:
    def _make_simple_module(self):
        from gigaseal.analysis.core.base import AnalysisBase

        class SimpleModule(AnalysisBase):
            name = "simple"
            sweep_mode = "per_sweep"
            threshold: float = -20.0
            window_ms: int = 5

            def analyze(self, x, y, c, **kwargs):
                return {"max_v": float(np.max(y)), "above": float(np.max(y)) > self.threshold}

        return SimpleModule

    def test_param_discovery(self):
        Cls = self._make_simple_module()
        m = Cls()
        params = m.get_parameters()
        assert "threshold" in params
        assert "window_ms" in params
        assert params["threshold"]["default"] == -20.0
        assert params["threshold"]["type"] is float

    def test_param_override_in_constructor(self):
        Cls = self._make_simple_module()
        m = Cls(threshold=-40.0)
        assert m.threshold == -40.0

    def test_set_parameters(self):
        Cls = self._make_simple_module()
        m = Cls()
        m.set_parameters(threshold=-50.0, window_ms=10)
        assert m.threshold == -50.0
        assert m.window_ms == 10

    def test_collect_param_dict(self):
        Cls = self._make_simple_module()
        m = Cls(threshold=-30.0)
        d = m._collect_param_dict()
        assert d == {"threshold": -30.0, "window_ms": 5}

    def test_auto_name(self):
        from gigaseal.analysis.core.base import AnalysisBase

        class MyFancyAnalysis(AnalysisBase):
            def analyze(self, x, y, c, **kwargs):
                return {}

        m = MyFancyAnalysis()
        assert m.name == "myfancyanalysis"

    def test_run_per_sweep_with_arrays(self):
        Cls = self._make_simple_module()
        m = Cls()
        x, y, c = _make_fake_data_2d(n_sweeps=3)
        result = m.run(x=x, y=y, c=c)
        assert result.success
        assert len(result.sweep_results) == 3
        # Each sweep should have max_v of -70
        for sr in result.sweep_results:
            assert sr["max_v"] == pytest.approx(-70.0)

    def test_run_per_file_mode(self):
        from gigaseal.analysis.core.base import AnalysisBase

        class FileMode(AnalysisBase):
            name = "filemode"
            sweep_mode = "per_file"

            def analyze(self, x, y, c, **kwargs):
                # x, y, c are 2-D here
                return {"n_sweeps": x.shape[0], "mean_v": float(np.mean(y))}

        m = FileMode()
        x, y, c = _make_fake_data_2d(n_sweeps=4)
        result = m.run(x=x, y=y, c=c)
        assert result.success
        assert result.data["n_sweeps"] == 4
        assert result.data["mean_v"] == pytest.approx(-70.0)

    def test_run_handles_exceptions(self):
        from gigaseal.analysis.core.base import AnalysisBase

        class Crasher(AnalysisBase):
            name = "crasher"
            sweep_mode = "per_sweep"

            def analyze(self, x, y, c, **kwargs):
                raise RuntimeError("intentional crash")

        m = Crasher()
        x, y, c = _make_fake_sweep()
        # Should not raise — error is captured in the result
        result = m.run(x=np.array([x]), y=np.array([y]), c=np.array([c]))
        # The sweep-level failure is a warning, not a top-level error
        assert len(result.sweep_results) == 1
        assert "_error" in result.sweep_results[0]

    def test_selected_sweeps(self):
        Cls = self._make_simple_module()
        m = Cls()
        x, y, c = _make_fake_data_2d(n_sweeps=5)
        result = m.run(x=x, y=y, c=c, selected_sweeps=[0, 2, 4])
        assert len(result.sweep_results) == 3
        assert result.sweep_results[0]["sweep_number"] == 0
        assert result.sweep_results[1]["sweep_number"] == 2
        assert result.sweep_results[2]["sweep_number"] == 4


# ======================================================================
# 3) Registry
# ======================================================================

class TestRegistry:
    def test_register_and_get(self):
        from gigaseal.analysis.core.registry import register, get, clear
        from gigaseal.analysis.core.base import AnalysisBase

        class Dummy(AnalysisBase):
            name = "test_dummy"
            def analyze(self, x, y, c, **kwargs):
                return {}

        # Save state and register
        register(Dummy)
        m = get("test_dummy")
        assert m is not None
        assert m.name == "test_dummy"

    def test_list_modules(self):
        from gigaseal.analysis.core.registry import list_modules
        names = list_modules()
        assert isinstance(names, list)
        # Built-ins should be registered by default
        assert "spike" in names
        assert "subthreshold" in names
        assert "peak_detector" in names

    def test_register_with_overrides(self):
        from gigaseal.analysis.core.registry import register, get
        from gigaseal.analysis.core.base import AnalysisBase

        class ParamTest(AnalysisBase):
            name = "param_test_reg"
            cutoff: float = 5.0
            def analyze(self, x, y, c, **kwargs):
                return {}

        register(ParamTest, cutoff=99.0)
        m = get("param_test_reg")
        assert m.cutoff == 99.0


# ======================================================================
# 4) Integration with demo ABF data
# ======================================================================

@pytest.mark.skipif(not HAS_DEMO_DATA, reason="Demo ABF files not found")
class TestWithDemoData:
    def test_spike_analysis_runs(self):
        from gigaseal.analysis import get
        module = get("spike")
        result = module.run(file=DEMO_ABF_1)
        assert result.success
        assert len(result.sweep_results) > 0
        df = result.to_dataframe()
        assert "spike_count" in df.columns

    def test_subthreshold_analysis_runs(self):
        from gigaseal.analysis import get
        module = get("subthreshold")
        result = module.run(file=DEMO_ABF_1)
        assert result.success
        df = result.to_dataframe()
        assert "sag_ratio" in df.columns

    def test_peak_detector_runs(self):
        from gigaseal.analysis import get
        module = get("peak_detector")
        result = module.run(file=DEMO_ABF_1)
        assert result.success
        df = result.to_dataframe()
        assert "peak_voltage" in df.columns

    def test_run_batch(self):
        from gigaseal.analysis import get, run_batch
        module = get("peak_detector")
        result = run_batch(module, DATA_DIR)
        df = result.to_dataframe()
        # Should have processed at least the 2 demo ABF files
        assert len(df) > 0

    def test_legacy_spike_analysis_runs(self):
        from gigaseal.analysis import get
        from gigaseal.loadFile import loadABF
        module = get("legacy_spike")
        result = module.run(file=DEMO_ABF_1)

        assert result.success
        df = result.to_dataframe()

        #try on x,y,c arrays as well
        x, y, c = loadABF(DEMO_ABF_1)
        result = module.run(x=x, y=y, c=c)
        assert result.success
        df = result.to_dataframe()
        assert "Sweep 003 spike count" in df.columns #the legacy spike analysis names its columns like this, so we check for one of them to confirm it worked

    def test_legacy_spike_running_bin_sheet(self):
        from gigaseal.analysis import get, run_batch
        module = get("legacy_spike")
        result = module.run(file=DEMO_ABF_1)
        assert result.success
        assert "_sheets" not in result.data
        running_bin = result.sheets["Running Bin"]
        assert not running_bin.empty
        assert (running_bin["file"] == result.file_path).all()

        combined = run_batch(module, DATA_DIR)
        assert "Running Bin" in combined.to_sheets()
        files_in_bin = set(combined.sheets["Running Bin"]["file"])
        assert len(files_in_bin) >= 2

# ======================================================================
# 5) Legacy import compatibility
# ======================================================================

class TestLegacyImports:
    def test_feature_extractor_still_importable(self):
        from gigaseal.featureExtractor import analyze, batch_feature_extract, analyze_sweep
        assert callable(analyze)
        assert callable(batch_feature_extract)
        assert callable(analyze_sweep)

    def test_dataset_still_importable(self):
        from gigaseal.dataset import cellData
        assert callable(cellData)


# ======================================================================
# Migrated bin/ analysis modules (scaffolded — analyze() bodies pending)
# ======================================================================

def _make_growth_sweep(dt=5e-5, onset=0.2, length=1.0, noise=0.05):
    """A current step charging the membrane in two phases, with taus of 5 and 80 ms."""
    x = np.arange(0, length, dt)
    on = x >= onset
    t = x[on] - onset
    y = np.full_like(x, -75.0)
    y[on] = -40 - 15 * np.exp(-t / 0.005) - 20 * np.exp(-t / 0.080)
    y += np.random.default_rng(0).normal(0, noise, y.size)
    return x, y, np.where(on, 50.0, 0.0)


class TestGrowthFactor:
    """Both growth fits take ``end_index`` as the spike's sample index and stop ``spike_offset`` s before it.

    Checked against curves with known taus, not the legacy script: small differences from it are accepted.
    """

    @staticmethod
    def _fit(phases, x, y, c, **kwargs):
        from gigaseal.analysis.growth_factor import exp_growth_factor, exp_growth_factor_2p
        if phases == 1:
            return np.array(exp_growth_factor(x, y, c, 1 / 0.080, **kwargs), dtype=float)
        return np.array(exp_growth_factor_2p(x, y, c, **kwargs), dtype=float)

    def test_two_phase_recovers_known_taus(self):
        x, y, c = _make_growth_sweep()
        plateau, h_fast, tau_fast, h_slow, tau_slow, _ = self._fit(2, x, y, c, end_index=16000)
        assert plateau == pytest.approx(-40, abs=0.5)
        assert (h_fast, h_slow) == (pytest.approx(15, rel=0.05), pytest.approx(20, rel=0.05))
        assert (tau_fast, tau_slow) == (pytest.approx(0.005, rel=0.05), pytest.approx(0.080, rel=0.05))

    @pytest.mark.parametrize("phases", [1, 2])
    def test_window_ends_before_the_spike(self, phases):
        x, y, c = _make_growth_sweep()
        spike = 12000
        with_spike = y.copy()
        with_spike[spike - 20:] += 80  # starts 1 ms (20 samples) before the threshold
        # ipfx gives threshold_index as a float
        want = self._fit(phases, x, y, c, end_index=float(spike), spike_offset=0.002)
        got = self._fit(phases, x, with_spike, c, end_index=float(spike), spike_offset=0.002)
        assert np.all(np.isfinite(want))
        np.testing.assert_array_equal(got, want)

    @pytest.mark.parametrize("phases", [1, 2])
    @pytest.mark.parametrize("first_sample", [0, 3995], ids=["long_baseline", "step_at_the_start"])
    def test_spike_right_after_the_step_is_nan(self, phases, first_sample):
        """No data to fit. With a short baseline the window end is negative, which must not wrap around."""
        x, y, c = (a[first_sample:] for a in _make_growth_sweep())
        spike = int(np.argmax(np.diff(c))) + 10
        assert np.all(np.isnan(self._fit(phases, x, y, c, end_index=spike, spike_offset=0.001)))

    @pytest.mark.skipif(not HAS_DEMO_DATA, reason="Demo ABF files not found")
    def test_module_on_demo_file(self):
        from gigaseal.analysis.growth_factor import GrowthFactorAnalysis
        result = GrowthFactorAnalysis().run(file=DEMO_ABF_1)
        assert result.success, result.errors
        fast = np.array([v for k, v in result.data.items() if k.startswith("taufast_")], dtype=float)
        slow = np.array([v for k, v in result.data.items() if k.startswith("tauslow_")], dtype=float)
        assert len(fast) == len(slow) > 0
        assert np.all(fast <= slow)  # equal taus are a valid result: no large A-type current
        assert result.data["taufast"] == pytest.approx(np.nanmean(fast))


class TestMigratedModules:
    """Registration/parameter checks for the modules migrated from bin/.

    The ``analyze()`` bodies are intentionally left as ``NotImplementedError``
    stubs for human authoring; the ``*_analyze_pending`` tests document that
    state and should be replaced with real assertions once each body is
    ported.
    """

    def test_qc_registered(self):
        from gigaseal.analysis import get
        assert get("qc") is not None

    def test_rmp_registered(self):
        from gigaseal.analysis import get
        assert get("rmp") is not None

    def test_membrane_fit_registered(self):
        from gigaseal.analysis import get
        assert get("membrane_fit") is not None

    def test_growth_factor_registered(self):
        from gigaseal.analysis import get
        assert get("growth_factor") is not None

    def test_growth_factor_visible(self):
        from gigaseal.analysis.growth_factor import GrowthFactorAnalysis
        assert GrowthFactorAnalysis.hidden is False

    def test_growth_factor_parameters(self):
        from gigaseal.analysis.growth_factor import GrowthFactorAnalysis
        assert set(GrowthFactorAnalysis().get_parameters()) == {"end", "spike_offset"}

    def test_qc_parameters(self):
        from gigaseal.analysis.qc import QcAnalysis
        assert set(QcAnalysis().get_parameters()) == {"filter"}

    def test_rmp_parameters(self):
        from gigaseal.analysis.rmp import RmpAnalysis
        assert set(RmpAnalysis().get_parameters()) == {
            "window", "bin_time", "crop_spikes", "filter", "method",
        }

    def test_membrane_fit_parameters(self):
        from gigaseal.analysis.membrane_fit import MembraneAnalysis
        assert set(MembraneAnalysis().get_parameters()) == {
            "filter", "savgol_filter", "time_after",
            "start_search", "end_search", "subthreshold_sweeps",
        }

    def test_membrane_fit_is_per_file(self):
        from gigaseal.analysis.membrane_fit import MembraneAnalysis
        assert MembraneAnalysis.sweep_mode == "per_file"

    @pytest.mark.parametrize("module_name", ["membrane_fit"])
    def test_analyze_pending(self, module_name):
        """Bodies are stubs until human-authored — assert the TODO state."""
        from gigaseal.analysis import get
        module = get(module_name)  # registry stores instances
        with pytest.raises(NotImplementedError):
            if module.sweep_mode == "per_sweep":
                x, y, c = _make_fake_sweep()
            else:
                x, y, c = _make_fake_data_2d()
            module.analyze(x, y, c)

    def test_rmp_analyze_synthetic(self):
        """RmpAnalysis is implemented — returns per-sweep RMP statistics."""
        from gigaseal.analysis.rmp import RmpAnalysis
        x, y, c = _make_fake_sweep()
        out = RmpAnalysis().analyze(x, y, c)
        assert isinstance(out, dict)
        assert set(out) == {
            "overall_mean_vm", "overall_std_vm",
            "first_window_mean_vm", "first_window_median_vm", "first_window_mode_vm",
            "end_window_mean_vm", "end_window_median_vm", "end_window_mode_vm",
            "delta_vm", "length_s",
        }
        assert out["overall_mean_vm"] == pytest.approx(-70.0)
        assert out["delta_vm"] == pytest.approx(0.0)

    def test_qc_analyze_synthetic(self):
        """QcAnalysis is implemented — returns a flat dict of metrics."""
        from gigaseal.analysis.qc import QcAnalysis
        x, y, c = _make_fake_data_2d()
        out = QcAnalysis().analyze(x, y, c)
        assert isinstance(out, dict)
        assert set(out) == {"mean_rms", "max_rms", "mean_vm_drift", "max_vm_drift"}

    def test_run_qc_wrapper_contract(self):
        """Legacy run_qc wrapper returns the 4-item list featureExtractor expects."""
        from gigaseal.analysis.qc import run_qc
        _, y, c = _make_fake_data_2d()
        result = run_qc(y, c)
        assert len(result) == 4
        mean_rms, max_rms, mean_drift, max_drift = result  # unpackable


if __name__ == "__main__":
    pytest.main([__file__])