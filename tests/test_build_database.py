"""Folder -> database -> atlas map, from Python and the command line."""
import os
import shutil

import pandas as pd
import pytest

pytest.importorskip("ipfx")

from gigaseal import cli  # noqa: E402
from gigaseal.database.build_database import run_analysis  # noqa: E402
from gigaseal.database.tsDatabase import tsDatabase  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
NWB = os.path.join(HERE, "test_data", "A12_SA_A1_C01.nwb")        # an atlas cell (dandiset 001776)
ABF = os.path.join(HERE, "..", "data", "demo_data_1.abf")         # no usable long square family


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    root = tmp_path_factory.mktemp("recordings")
    (root / "day2").mkdir()
    for src, dst in ((NWB, root / "cell_a.nwb"), (ABF, root / "day2" / "cell_b.abf")):
        if not os.path.isfile(src):
            pytest.skip(f"{src} not available")
        shutil.copy(src, dst)
    return root


@pytest.fixture(scope="module")
def workbook(folder, tmp_path_factory):
    out = tmp_path_factory.mktemp("out") / "lab.xlsx"
    assert cli.main(["build-database", str(folder), "-o", str(out)]) == 0
    return out


def test_workbook_opens_as_a_database(workbook):
    db = tsDatabase()
    db.load_xlsx(str(workbook))
    assert sorted(db.cell_names()) == ["cell_a", "cell_b"]
    rows = db.features.set_index("cell")
    assert rows.loc["cell_a", "atlas.map_status"] == "mapped"
    assert "001776" in rows.loc["cell_a", "atlas.map_notes"]
    # a recording that cannot be used keeps a row that says why
    assert rows.loc["cell_b", "atlas.map_status"] == "not placed"
    assert isinstance(rows.loc["cell_b", "long_square.error_message"], str)
    assert os.path.isfile(db.get_file_list("cell_a", "long_square")[0])


def test_map_atlas_command(workbook, folder, tmp_path):
    out = tmp_path / "map.csv"
    assert cli.main(["map-atlas", str(workbook), "-o", str(out)]) == 0
    df = pd.read_csv(out).set_index("cell")
    assert df.loc["cell_a", "map_status"] == "mapped" and pd.isna(df.loc["cell_b", "map_x"])
    # the patchOTDA CSV of the same results gives the same place
    atlas = tmp_path / "atlas.csv"
    assert cli.main(["export-atlas", str(workbook), "-o", str(atlas)]) == 0
    assert cli.main(["map-atlas", str(atlas)]) == 0
    again = pd.read_csv(tmp_path / "atlas_map.csv").set_index("Cell ID")
    assert again.loc["cell_a", "map_x"] == pytest.approx(df.loc["cell_a", "map_x"])
    # not a results file
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n")
    assert cli.main(["map-atlas", str(bad)]) == 2
    assert cli.main(["map-atlas", str(tmp_path / "missing.csv")]) == 2


def test_other_formats(folder, tmp_path):
    db = run_analysis(str(folder), outfile=str(tmp_path / "db.csv"), ext="nwb")
    assert db.cell_names() == ["cell_a"]
    row = pd.read_csv(tmp_path / "db.csv").iloc[0]
    assert row["filename"] == "cell_a" and row["foldername"] == str(folder)
    assert row["Umap X"] == pytest.approx(row["map_x"])

    ad = pytest.importorskip("anndata")
    run_analysis(str(folder), outfile=str(tmp_path / "db.h5ad"), ext="nwb", map_atlas=False)
    data = ad.read_h5ad(tmp_path / "db.h5ad")
    assert data.n_obs == 1 and not any(v.startswith("atlas.") for v in data.var_names)


def test_bad_input(folder, tmp_path, capsys):
    assert cli.main(["build-database", str(tmp_path), "-o", str(tmp_path / "x.xlsx")]) == 2
    assert "no ABF or NWB files" in capsys.readouterr().err
    with pytest.raises(ValueError, match="must end in"):
        run_analysis(str(folder), outfile="x.json")


def test_web_viz_from_a_folder(folder, tmp_path, monkeypatch):
    """`gigaseal web-viz --data_folder`: builds the database, then the page."""
    pytest.importorskip("bs4")
    from gigaseal.webViz import flaskApp
    from gigaseal.webViz.run_web_viz import run_web_viz

    data = tmp_path / "data"
    shutil.copytree(folder, data)
    seen = {}

    def fake_run(self):  # instead of serving forever
        client = self.app.test_client()
        seen["page"] = client.get("/").status_code
        seen["trace"] = client.get("/api/cell_b", query_string={"foldername": str(data / "day2")}).status_code

    monkeypatch.setattr(flaskApp.tsServer, "run", fake_run)
    monkeypatch.chdir(tmp_path)
    run_web_viz(str(data), backend="dynamic")
    assert seen == {"page": 200, "trace": 200}
    assert '"cell_a"' in (tmp_path / "assets" / "data.js").read_text(encoding="utf-8")


def test_gui_launchers_point_at_modules():
    module = cli._GUI_LAUNCHERS["database-builder"]["module"]
    path = os.path.join(HERE, "..", *module.split(".")) + ".py"
    with open(path, encoding="utf-8") as f:
        assert f"def {cli._GUI_LAUNCHERS['database-builder']['attr']}(" in f.read()
