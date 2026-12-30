"""Placing cells on the DANDI atlas map (gigaseal.database.atlas_map)."""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from gigaseal.database.atlas import load_schema
from gigaseal.database.atlas_map import (
    MAP_COLUMNS, MIN_MAP_FEATURES, load_reference, map_cells, nearest_cells,
)

DATA = os.path.join(os.path.dirname(__file__), "test_data")


@pytest.fixture(scope="module")
def ref():
    return load_reference()


@pytest.fixture
def golden():
    return pd.read_csv(os.path.join(DATA, "atlas_golden.csv"))


def test_reference_is_consistent(ref):
    assert len(ref.table) == ref.config["n_cells"] > 15000
    assert ref.table.index.is_unique
    assert ref.config["schema"] == load_schema()["version"]
    assert set(ref.features) <= {f["name"] for f in load_schema()["features"]}
    # labels that look like numbers stay text
    assert "000020" in set(ref.table["dandiset"])
    assert set(ref.table["fine_cluster"].str.split(".").str[0]) == set(ref.table["coarse_cluster"])


def test_golden_cells_find_themselves(golden):
    """Raw ipfx features of atlas cells land on those same cells: units and transform agree."""
    out = map_cells(golden)
    assert list(out.columns) == MAP_COLUMNS
    failed = golden["error_stage"].notna()
    assert (out.loc[failed, "map_status"] == "not placed").all()
    assert (out.loc[~failed, "map_status"] != "not placed").all()
    nearest = nearest_cells(golden, k=3)
    for i in np.flatnonzero(~failed):
        assert golden["specimen_id"][i].endswith(nearest[i][0]["id"])
        assert nearest[i][0]["distance"] < 1e-3
        assert "is in the atlas" in out["map_notes"][i]
        assert [n["distance"] for n in nearest[i]] == sorted(n["distance"] for n in nearest[i])
    assert all(nearest[i] == [] for i in np.flatnonzero(failed))


def test_same_positions_as_patchotda():
    """atlas_map_expected.csv: cells unlike any atlas cell, placed by patchOTDA's own code
    (pypatchOTDA/scripts/make_gigaseal_map_golden.py). patchOTDA fills in the few atlas cells with a
    missing feature where gigaseal leaves them out, so an odd neighbour may differ."""
    want = pd.read_csv(os.path.join(DATA, "atlas_map_expected.csv"), index_col=0)
    got = map_cells(want)
    same = np.hypot(got["map_x"] - want["expected_x"], got["map_y"] - want["expected_y"]) < 1e-3
    assert same.mean() >= 0.95


def test_missing_features(ref):
    cell = ref.table[ref.features].dropna().iloc[[0]]
    few = cell.copy()
    few[ref.features[:len(ref.features) - MIN_MAP_FEATURES + 1]] = np.nan
    enough = cell.copy()
    enough[ref.features[:len(ref.features) - MIN_MAP_FEATURES]] = np.nan
    out = map_cells(pd.concat([cell, enough, few], ignore_index=True))
    assert out["n_map_features"].tolist() == [10, MIN_MAP_FEATURES, MIN_MAP_FEATURES - 1]
    assert out["map_status"].tolist() == ["mapped", "check", "not placed"]
    assert f"placed without {ref.features[0]}" in out["map_notes"][1]
    assert out.loc[2, ["map_x", "map_y", "coarse_cluster"]].isna().all()
    # the other cells do not change where a cell goes
    assert map_cells(cell)["map_x"].iloc[0] == out["map_x"][0]


def test_infinite_and_text_values_count_as_missing(ref):
    cell = ref.table[ref.features].dropna().iloc[[0]].astype(object)
    cell[ref.features[0]], cell[ref.features[1]] = np.inf, "bad"
    assert map_cells(cell)["n_map_features"].iloc[0] == 8


def test_cautions(ref):
    cell = ref.table[ref.features].dropna().iloc[[0]]
    odd = pd.DataFrame([[50, 2, -40, 0.9, 5, 90, 900, 3, -90, 400]], columns=ref.features)
    df = pd.concat([cell, cell, odd], ignore_index=True)
    df["feature_schema"] = ["custom", "atlas_v1", "atlas_v1"]
    df["qc_flags"] = ["", "tau>0.4", np.nan]
    out = map_cells(df)
    assert (out["map_status"] == "check").all()
    assert "not computed with the atlas settings (custom)" in out["map_notes"][0]
    assert "tau>0.4" in out["map_notes"][1]
    assert out["distance_percentile"][2] >= 99 and "few atlas cells are like" in out["map_notes"][2]


def test_keeps_index_and_handles_empty(ref):
    cell = ref.table[ref.features].dropna().iloc[[0, 1]]
    cell.index = [7, 7]
    assert map_cells(cell).index.tolist() == [7, 7]
    empty = map_cells(cell.iloc[:0])
    assert len(empty) == 0 and list(empty.columns) == MAP_COLUMNS
    assert nearest_cells(cell.iloc[:0]) == []


def test_trace_urls(ref):
    urls = ref.trace_urls("001454/sub-a b/x.nwb")
    assert urls["Trace"] == ref.config["traces"]["overrides"]["001454"] + "001454/sub-a%20b/x.nwb.svg"
    assert ref.trace_urls("000020/x.nwb")["FI curve"].startswith(ref.config["traces"]["base_url"])


def test_works_without_ipfx():
    code = ("import sys, warnings; warnings.simplefilter('ignore'); sys.modules['ipfx'] = None\n"
            "import importlib.util as u, types\n"
            "for name, path in [('gigaseal', 'gigaseal'), ('gigaseal.database', 'gigaseal/database')]:\n"
            "    m = types.ModuleType(name); m.__path__ = [path]; sys.modules[name] = m\n"
            "from gigaseal.database.atlas_map import load_reference, map_cells\n"
            "r = load_reference(); print(map_cells(r.table.iloc[:3])['map_status'].tolist())\n"
            "assert 'sklearn' not in sys.modules")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
