"""
End-to-end smoke test for the new dockable GUI (app.py).

Exercises the modular path through AnalysisController against a demo
ABF for both SpikeAnalysis and SubthresholdAnalysis, plus a
ResultsPanel CSV export round-trip.
"""

import os
import sys

import pandas as pd
import pytest

# Headless Qt — must be set before any Qt import.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PySide6 = pytest.importorskip("PySide6")

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
DEMO_ABF = os.path.abspath(os.path.join(DATA_DIR, "demo_data_1.abf"))
HAS_DEMO = os.path.exists(DEMO_ABF)


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)
    yield app


@pytest.fixture(scope="module")
def main_window(qapp):
    from gigaseal.gui.app import MainWindow
    w = MainWindow()
    yield w
    w.close()


# ---------------------------------------------------------------------------
# Phase D — param-form coverage audit
# ---------------------------------------------------------------------------

def test_param_form_covers_all_visible_module_types():
    """Every visible module's parameter types must be handled by ParamFormWidget."""
    from gigaseal.analysis import get_all

    supported = {float, int, bool, str}
    registry = get_all()
    offenders = []
    for name, cls in registry.items():
        inst = cls() if isinstance(cls, type) else cls
        if getattr(inst, "hidden", False):
            continue
        for pname, info in inst.get_parameters().items():
            ptype = info.get("type")
            if ptype not in supported:
                offenders.append(f"{name}.{pname}: {ptype}")
    assert not offenders, (
        f"ParamFormWidget does not handle these parameter types: {offenders}"
    )


def test_legacy_spike_is_visible_in_panel(qapp):
    """LegacySpikeAnalysis is a real analysis and must appear in the AnalysisPanel combo."""
    from gigaseal.gui.panels.analysis_panel import AnalysisPanel
    panel = AnalysisPanel()
    try:
        items = [panel._combo_module.itemText(i)
                 for i in range(panel._combo_module.count())]
        assert "Legacy Spike Analysis" in items
        # the demo/dummy PeakDetector must stay hidden from end users
        assert "Peak Detector (Example)" not in items
    finally:
        panel.deleteLater()


# ---------------------------------------------------------------------------
# Phase E — end-to-end against a demo ABF
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not HAS_DEMO, reason="demo_data_1.abf not found")
def test_controller_load_file(main_window):
    cd = main_window._controller.load_file(DEMO_ABF)
    assert cd is not None
    assert cd.sweepCount > 0


@pytest.mark.skipif(not HAS_DEMO, reason="demo_data_1.abf not found")
@pytest.mark.parametrize("module_name", ["spike", "subthreshold"])
def test_individual_analysis_modular(main_window, module_name):
    """Run module.run() directly on the loaded cellData — modular path only."""
    from gigaseal.analysis import get

    main_window._controller.load_file(DEMO_ABF)
    cd = main_window._controller.celldata
    module = get(module_name)
    assert module is not None, f"{module_name} not registered"

    result = module.run(celldata=cd, selected_sweeps=list(range(cd.sweepCount)))
    assert result.success, f"{module_name} errors: {result.errors}"
    df = result.to_dataframe()
    assert isinstance(df, pd.DataFrame)
    assert not df.empty, f"{module_name} produced empty DataFrame"


@pytest.mark.skipif(not HAS_DEMO, reason="demo_data_1.abf not found")
@pytest.mark.parametrize("module_name", ["spike", "subthreshold"])
def test_batch_analysis_modular(tmp_path, module_name):
    """Run runner.run_batch directly against data/ folder for determinism."""
    from gigaseal.analysis import get, run_batch, save_results

    module = get(module_name)
    folder = os.path.abspath(DATA_DIR)

    progress_calls = []

    def cb(done, total):
        progress_calls.append((done, total))

    result = run_batch(module, folder, n_jobs=1, progress_callback=cb)
    assert result is not None
    # progress callback should fire at least once per processed file
    assert progress_calls, "progress_callback was never invoked"
    assert progress_calls[-1][0] == progress_calls[-1][1]

    # save_results should write a CSV
    out_path = save_results(result, str(tmp_path), tag="smoke", fmt="csv")
    assert os.path.exists(out_path)


# ---------------------------------------------------------------------------
# Phase C — ResultsPanel export / import round-trip
# ---------------------------------------------------------------------------

def test_results_panel_csv_roundtrip(qapp, tmp_path):
    from gigaseal.gui.panels.results_panel import ResultsPanel

    panel = ResultsPanel()
    try:
        df = pd.DataFrame({
            "filename": ["a.abf", "b.abf"],
            "spike_count": [3, 7],
            "rheobase": [0.05, 0.10],
        })
        panel.set_dataframe(df, index_col=None)

        out = tmp_path / "results.csv"
        panel.get_dataframe().to_csv(out, index=False)
        assert out.exists()

        reloaded = pd.read_csv(out)
        pd.testing.assert_frame_equal(
            df.reset_index(drop=True),
            reloaded.reset_index(drop=True),
        )
    finally:
        panel.deleteLater()


def test_results_panel_set_sheets_tabs(qapp):
    """set_sheets builds one tab per non-empty sheet and skips empties."""
    from collections import OrderedDict
    from gigaseal.gui.panels.results_panel import ResultsPanel

    panel = ResultsPanel()
    try:
        sheets = OrderedDict([
            ("Summary", pd.DataFrame({"filename": ["a.abf"], "n_sweeps": [3]})),
            ("Raw", pd.DataFrame({"filename": ["a.abf", "a.abf"], "spike_count": [1, 2]})),
            ("Empty", pd.DataFrame()),
        ])
        panel.set_sheets(sheets, index_col=None)

        assert panel._tabs.count() == 2
        labels = [panel._tabs.tabText(i) for i in range(panel._tabs.count())]
        assert labels == ["Summary", "Raw"]

        # Active-tab DataFrame and full sheet round-trip
        panel._tabs.setCurrentIndex(0)
        assert "n_sweeps" in panel.get_dataframe().columns
        assert set(panel.get_sheets().keys()) == {"Summary", "Raw"}
    finally:
        panel.deleteLater()


def test_results_panel_export_for_patchotda(qapp, tmp_path, monkeypatch):
    """The patchOTDA export is enabled for long square results only and writes the atlas CSV."""
    from collections import OrderedDict
    from gigaseal.gui.panels import results_panel as rp

    panel = rp.ResultsPanel()
    try:
        panel.set_sheets(OrderedDict([("Raw", pd.DataFrame({"file": ["/d/a.abf"], "spike_count": [1]}))]), index_col=None)
        assert not panel._btn_atlas.isEnabled() and panel.atlas_table() is None

        raw = pd.DataFrame({"file": [str(tmp_path / "cell1.abf")], "feature_schema": ["atlas_v1"],
                            "tau": [0.02], "qc_flags": [""]})
        panel.set_sheets(OrderedDict([("long_square_qc", pd.DataFrame({"file": ["x"], "status": ["used"]})),
                                      ("Summary", pd.DataFrame({"file": ["x"], "tau": [0.02]})),
                                      ("Raw", raw)]), index_col=None)
        assert panel._btn_atlas.isEnabled()

        out = tmp_path / "atlas.csv"
        asked = {}

        def fake_dialog(parent, title, default, filt):
            asked["default"] = default
            return str(out), filt
        monkeypatch.setattr(rp.QFileDialog, "getSaveFileName", fake_dialog)
        assert panel.export_atlas() == str(out)
        assert asked["default"] == str(tmp_path / f"{tmp_path.name}_atlas.csv")
        df = pd.read_csv(out)
        assert df["Cell ID"].tolist() == ["cell1"] and df["Membrane time constant (ms)"].tolist() == [20.0]

        panel.clear()
        assert not panel._btn_atlas.isEnabled()
    finally:
        panel.deleteLater()



# ---------------------------------------------------------------------------
# Multi-protocol NWB files: one list row per (file, protocol) recording
# ---------------------------------------------------------------------------

@pytest.fixture
def nwb_folder(tmp_path):
    """cell.nwb (Long + Short Pulse) plus the demo ABF when available."""
    import shutil
    from tests.test_nwb import write_multiprotocol_nwb

    write_multiprotocol_nwb(tmp_path / "cell.nwb")
    if HAS_DEMO:
        shutil.copy(DEMO_ABF, tmp_path / "demo.abf")
    return tmp_path


@pytest.fixture
def file_panel(qapp, nwb_folder):
    from gigaseal.gui.panels.file_panel import FilePanel

    panel = FilePanel()
    panel._current_folder = str(nwb_folder)
    panel._scan_folder(str(nwb_folder))
    yield panel
    panel.deleteLater()


def _list_texts(panel):
    return [panel._file_list.item(i).text() for i in range(panel._file_list.count())]


def test_file_panel_lists_each_nwb_protocol(file_panel):
    expected = ["cell.nwb [Long Pulse]", "cell.nwb [Short Pulse]"] + (["demo.abf"] if HAS_DEMO else [])
    assert _list_texts(file_panel) == expected
    combo = [file_panel._combo_protocol.itemText(i) for i in range(file_panel._combo_protocol.count())]
    assert combo == ["[No Filter]"] + sorted(["Long Pulse", "Short Pulse"] + (["IC1"] if HAS_DEMO else []))
    assert file_panel.get_protocol_filter() is None


def test_file_panel_protocol_filter(file_panel):
    file_panel._combo_protocol.setCurrentText("Short Pulse")
    assert _list_texts(file_panel) == ["cell.nwb [Short Pulse]"]
    assert file_panel.get_protocol_filter() == "Short Pulse"
    file_panel._combo_protocol.setCurrentText("[No Filter]")
    assert len(_list_texts(file_panel)) == (3 if HAS_DEMO else 2)


def test_file_panel_click_emits_protocol(file_panel, nwb_folder):
    got = []
    file_panel.file_selected.connect(lambda *args: got.append(args))
    file_panel._file_list.setCurrentRow(1)
    assert got == [("cell.nwb [Short Pulse]", str(nwb_folder / "cell.nwb"), "Short Pulse")]
    assert file_panel.get_current_recording().protocol == "Short Pulse"


def test_file_panel_highlight_recording(file_panel):
    file_panel.highlight_file("cell.nwb", "Short Pulse")
    assert file_panel._file_list.currentRow() == 1
    file_panel.highlight_file("cell.nwb", "Long Pulse")
    assert file_panel._file_list.currentRow() == 0


def test_main_window_loads_selected_protocol(main_window, nwb_folder):
    from tests.test_nwb import N_SHORT, SHORT

    path = str(nwb_folder / "cell.nwb")
    main_window._on_file_selected("cell.nwb [Short Pulse]", path, "Short Pulse")
    cd = main_window._controller.celldata
    assert cd.protocol == "Short Pulse"
    assert cd.sweepCount == N_SHORT and len(cd.sweepX) == SHORT["n"]
    assert main_window._file_panel.get_selected_sweeps() == list(range(N_SHORT))


def test_controller_load_file_protocol(main_window, nwb_folder):
    cd = main_window._controller.load_file(str(nwb_folder / "cell.nwb"), protocol="Long Pulse")
    assert cd.protocol == "Long Pulse"
    cd = main_window._controller.load_file(str(nwb_folder / "cell.nwb"))  # default: first protocol
    assert cd.protocol == "Long Pulse" and cd.protocols == ["Long Pulse", "Short Pulse"]


def test_results_row_maps_to_recording(qapp):
    from gigaseal.gui.panels.results_panel import ResultsPanel

    framework = pd.DataFrame({"file": ["C:/data/cell.nwb"], "protocol": ["Short Pulse"], "n_sweeps": [4]})
    assert ResultsPanel.row_recording(framework.iloc[0], framework.columns) == ("cell.nwb", "Short Pulse")
    legacy = pd.DataFrame({"filename": ["2021_09_23_0037"]})
    assert ResultsPanel.row_recording(legacy.iloc[0], legacy.columns) == ("2021_09_23_0037.abf", "")
    assert ResultsPanel.row_recording(pd.Series({"x": 1}), ["x"]) is None
