"""Smoke tests for the unified `gigaseal` CLI."""

import json
import os
import subprocess
import sys

import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEMO_ABF = os.path.join(REPO_ROOT, "data", "demo_data_1.abf")
HAS_DEMO = os.path.exists(DEMO_ABF)


def _run_cli(*args, check=True):
    """Invoke the CLI through `python -m gigaseal.cli` and capture output."""
    result = subprocess.run(
        [sys.executable, "-m", "gigaseal.cli", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    if check and result.returncode != 0:
        raise AssertionError(
            f"CLI exited {result.returncode}\nstdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )
    return result


class TestCLIBasics:
    def test_help_runs(self):
        r = _run_cli("--help")
        assert "gigaseal" in r.stdout

    def test_no_args_prints_help(self):
        r = _run_cli()
        assert "command" in r.stdout.lower()

    @pytest.mark.parametrize("command", ["membrane_fit", "web-viz"])
    def test_help_on_a_windows_code_page(self, command):
        """Descriptions may hold characters that a cp1252 pipe can't show."""
        r = subprocess.run([sys.executable, "-m", "gigaseal.cli", command, "--help"], cwd=REPO_ROOT,
                           capture_output=True, env={**os.environ, "PYTHONIOENCODING": "cp1252"})
        assert r.returncode == 0, r.stderr.decode("cp1252")

    def test_list_text(self):
        r = _run_cli("list")
        assert "spike" in r.stdout
        assert "subthreshold" in r.stdout

    def test_list_json(self):
        r = _run_cli("list", "--json")
        payload = json.loads(r.stdout)
        assert "subthreshold" in payload
        assert "parameters" in payload["subthreshold"]

    def test_unknown_module_errors(self):
        r = _run_cli("run", "does_not_exist", "foo", check=False)
        assert r.returncode != 0


class TestCLIRun:
    """End-to-end runs against the bundled demo ABF."""

    pytestmark = pytest.mark.skipif(not HAS_DEMO, reason="demo ABF not present")

    def test_subthreshold_subcommand(self, tmp_path):
        r = _run_cli(
            "subthreshold", DEMO_ABF,
            "-o", str(tmp_path),
            "--tag", "test",
        )
        assert "Wrote" in r.stdout
        produced = list(tmp_path.glob("subthreshold_test.*"))
        assert produced, f"no output file in {tmp_path}"

    def test_generic_run_subcommand(self, tmp_path):
        r = _run_cli(
            "run", "subthreshold", DEMO_ABF,
            "-o", str(tmp_path),
        )
        assert "Wrote" in r.stdout

    def test_parameter_flag_is_accepted(self, tmp_path):
        # `start` is a known float parameter on SubthresholdAnalysis.
        r = _run_cli(
            "subthreshold", DEMO_ABF,
            "-o", str(tmp_path),
            "--start", "0.1",
        )
        assert "Wrote" in r.stdout


class TestCLIAtlasExport:
    """long_square --atlas-csv and export-atlas: the patchOTDA CSV."""

    pytestmark = pytest.mark.skipif(not HAS_DEMO, reason="demo ABF not present")

    def test_atlas_csv_and_export_atlas(self, tmp_path):
        pd = pytest.importorskip("pandas")
        pytest.importorskip("ipfx")
        atlas = tmp_path / "atlas.csv"
        r = _run_cli("long_square", DEMO_ABF, "-o", str(tmp_path), "--tag", "t", "--atlas-csv", str(atlas))
        assert "Wrote atlas CSV" in r.stdout
        df = pd.read_csv(atlas)
        assert df.columns[0] == "Cell ID" and df["Cell ID"].tolist() == ["demo_data_1"]
        assert {"AP width (ms)", "AP amplitude (mV)", "feature_schema", "qc_flags"} <= set(df.columns)
        assert df["feature_schema"].tolist() == ["atlas_v1"]

        # the saved workbook (several sheets -> xlsx) converts to the same CSV
        (results,) = tmp_path.glob("long_square_t.xlsx")
        again = tmp_path / "again.csv"
        r = _run_cli("export-atlas", str(results), "-o", str(again))
        assert "Wrote atlas CSV" in r.stdout
        pd.testing.assert_frame_equal(pd.read_csv(again), df)

    def test_atlas_csv_rejects_other_modules(self, tmp_path):
        r = _run_cli("subthreshold", DEMO_ABF, "-o", str(tmp_path), "--atlas-csv", str(tmp_path / "a.csv"),
                     check=False)
        assert r.returncode == 2 and "long_square" in r.stderr

    def test_export_atlas_missing_file(self, tmp_path):
        r = _run_cli("export-atlas", str(tmp_path / "nope.xlsx"), check=False)
        assert r.returncode == 2
