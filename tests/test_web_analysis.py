"""End-to-end tests for the analysis web app (Flask).

Covers both deployment profiles:

* ``public`` — upload caps (5 files × 50 MB), no auth.
* ``lab``    — no caps, optional bearer auth.

Uses the bundled ``data/demo_data_1.abf`` for the round-trip test.
"""

from __future__ import annotations

import io
import os
import time
from pathlib import Path

import pytest

flask = pytest.importorskip("flask")

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_ABF = REPO_ROOT / "data" / "demo_data_1.abf"


# ----------------------------------------------------------------------
# fixtures
# ----------------------------------------------------------------------


@pytest.fixture
def public_app(tmp_path, monkeypatch):
    monkeypatch.setenv("GIGASEAL_WEB_PROFILE", "public")
    monkeypatch.setenv("GIGASEAL_SESSION_DIR", str(tmp_path))
    monkeypatch.delenv("GIGASEAL_API_TOKEN", raising=False)
    from gigaseal.webViz.analysis_web import create_app, get_config

    return create_app(get_config())


@pytest.fixture
def lab_app(tmp_path, monkeypatch):
    monkeypatch.setenv("GIGASEAL_WEB_PROFILE", "lab")
    monkeypatch.setenv("GIGASEAL_SESSION_DIR", str(tmp_path))
    monkeypatch.delenv("GIGASEAL_API_TOKEN", raising=False)
    from gigaseal.webViz.analysis_web import create_app, get_config

    return create_app(get_config())


@pytest.fixture
def lab_app_with_auth(tmp_path, monkeypatch):
    monkeypatch.setenv("GIGASEAL_WEB_PROFILE", "lab")
    monkeypatch.setenv("GIGASEAL_SESSION_DIR", str(tmp_path))
    monkeypatch.setenv("GIGASEAL_API_TOKEN", "secret-token")
    from gigaseal.webViz.analysis_web import create_app, get_config

    return create_app(get_config())


def _upload(client, name: str, data: bytes):
    return client.post(
        "/api/files",
        data={"files": (io.BytesIO(data), name)},
        content_type="multipart/form-data",
    )


# ----------------------------------------------------------------------
# config + modules
# ----------------------------------------------------------------------


def test_public_config_caps(public_app):
    client = public_app.test_client()
    r = client.get("/api/config")
    assert r.status_code == 200
    body = r.get_json()
    assert body["profile"] == "public"
    assert body["max_files_per_session"] == 5
    assert body["max_file_size_mb"] == 50


def test_lab_config_no_caps(lab_app):
    client = lab_app.test_client()
    body = client.get("/api/config").get_json()
    assert body["profile"] == "lab"
    assert body["max_files_per_session"] is None
    assert body["max_file_size_mb"] is None


def test_modules_endpoint_lists_builtins(public_app):
    client = public_app.test_client()
    body = client.get("/api/modules").get_json()
    # At least one registered analysis must be exposed.
    assert isinstance(body, dict) and body
    sample = next(iter(body.values()))
    assert "name" in sample and "parameters" in sample
    for p in sample["parameters"]:
        assert {"name", "type", "default"} <= p.keys()


# ----------------------------------------------------------------------
# upload + quota
# ----------------------------------------------------------------------


def test_public_rejects_oversized_upload(public_app):
    client = public_app.test_client()
    # Use a buffer just above 50 MB.
    payload = b"x" * (51 * 1024 * 1024)
    r = _upload(client, "big.abf", payload)
    assert r.status_code in (400, 413)
    assert b"limit" in r.data or b"exceed" in r.data.lower()


def test_public_rejects_sixth_file(public_app):
    client = public_app.test_client()
    for i in range(5):
        r = _upload(client, f"sweep_{i}.abf", b"FAKE")
        assert r.status_code == 200, r.data
    r = _upload(client, "extra.abf", b"FAKE")
    assert r.status_code == 400
    assert b"file cap" in r.data


def test_public_rejects_unsupported_extension(public_app):
    client = public_app.test_client()
    r = _upload(client, "evil.exe", b"MZ")
    assert r.status_code == 415


def test_lab_accepts_many_files(lab_app):
    client = lab_app.test_client()
    for i in range(7):
        r = _upload(client, f"sweep_{i}.abf", b"FAKE")
        assert r.status_code == 200


# ----------------------------------------------------------------------
# auth
# ----------------------------------------------------------------------


def test_lab_auth_rejects_missing_token(lab_app_with_auth):
    client = lab_app_with_auth.test_client()
    r = client.get("/api/config")
    assert r.status_code == 401


def test_lab_auth_accepts_bearer_token(lab_app_with_auth):
    client = lab_app_with_auth.test_client()
    r = client.get(
        "/api/config", headers={"Authorization": "Bearer secret-token"}
    )
    assert r.status_code == 200


# ----------------------------------------------------------------------
# round-trip
# ----------------------------------------------------------------------


@pytest.mark.skipif(not DEMO_ABF.is_file(), reason="bundled demo ABF missing")
def test_round_trip_upload_run_export(lab_app):
    client = lab_app.test_client()

    # Upload the real demo file so loadABF actually has something to parse.
    with open(DEMO_ABF, "rb") as fh:
        r = client.post(
            "/api/files",
            data={"files": (fh, DEMO_ABF.name)},
            content_type="multipart/form-data",
        )
    assert r.status_code == 200, r.data

    # Pick the first registered module.
    modules = client.get("/api/modules").get_json()
    assert modules
    module_name = next(iter(modules))

    submit = client.post(
        "/api/jobs",
        json={"module": module_name, "params": {}, "files": [DEMO_ABF.name]},
    )
    assert submit.status_code == 202, submit.data
    job_id = submit.get_json()["job_id"]

    # Poll for completion (job runs in a thread pool).
    deadline = time.time() + 60
    job = None
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").get_json()
        if job["status"] in ("done", "error"):
            break
        time.sleep(0.2)
    assert job is not None
    assert job["status"] == "done", job.get("error")
    assert job["row_count"] >= 1

    r = client.get(f"/api/jobs/{job_id}/export.csv")
    assert r.status_code == 200
    assert r.data.splitlines()[0]  # has a header row


# ----------------------------------------------------------------------
# strict JSON, presets, sheets, exports, deploy
# ----------------------------------------------------------------------


def _strict_json(raw: bytes):
    import json

    def _reject(token):
        raise ValueError(f"non-standard JSON token {token}")

    return json.loads(raw, parse_constant=_reject)


def _upload_demo(client):
    with open(DEMO_ABF, "rb") as fh:
        r = client.post(
            "/api/files",
            data={"files": (fh, DEMO_ABF.name)},
            content_type="multipart/form-data",
        )
    assert r.status_code == 200, r.data


def _run_job(client, payload, timeout=180):
    submit = client.post("/api/jobs", json=payload)
    assert submit.status_code == 202, submit.data
    job_id = submit.get_json()["job_id"]
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/api/jobs/{job_id}")
        job = _strict_json(r.data)
        if job["status"] in ("done", "error"):
            assert job["status"] == "done", job.get("error")
            return job
        time.sleep(0.3)
    raise AssertionError("job did not finish")


def test_responses_never_emit_nan_tokens(public_app):
    import numpy as np
    from flask import jsonify

    with public_app.app_context():
        r = jsonify(
            {"a": float("nan"), "b": np.float64("inf"), "c": np.array([1.0, np.nan])}
        )
    assert _strict_json(r.data) == {"a": None, "b": None, "c": [1.0, None]}


def test_trace_handles_nan_and_ragged_sweeps(public_app, monkeypatch):
    import numpy as np

    import gigaseal.loadFile as lf

    t_long, t_short = np.linspace(0, 1, 10), np.linspace(0, 0.5, 5)
    y_long = np.where(np.arange(10) == 3, np.nan, 1.0)
    fake = (
        np.array([t_long, t_short], dtype=object),
        np.array([y_long, np.ones(5)], dtype=object),
        np.array([np.zeros(10), np.full(5, np.inf)], dtype=object),
    )
    monkeypatch.setattr(lf, "loadFile", lambda *_a, **_k: fake)

    client = public_app.test_client()
    assert _upload(client, "ragged.nwb", b"FAKE").status_code == 200
    r = client.get("/api/trace/ragged.nwb")
    assert r.status_code == 200, r.data
    body = _strict_json(r.data)
    assert body["sweep_count"] == 2
    assert body["sweeps"][0]["voltage"][3] is None
    assert body["sweeps"][1]["command"] == [None] * 5
    assert len(body["sweeps"][1]["time"]) == 5


def test_healthz_bypasses_auth(lab_app_with_auth):
    r = lab_app_with_auth.test_client().get("/healthz")
    assert r.status_code == 200
    assert r.get_json() == {"status": "ok"}


def test_presets_only_list_registered_modules(public_app):
    from gigaseal.analysis import get_all

    registered = set(get_all())
    presets = public_app.test_client().get("/api/presets").get_json()
    assert presets
    for p in presets:
        assert p["modules"] and set(p["modules"]) <= registered


@pytest.mark.skipif(not DEMO_ABF.is_file(), reason="bundled demo ABF missing")
def test_preset_cell_summary_and_exports(lab_app):
    import zipfile

    import openpyxl

    client = lab_app.test_client()
    _upload_demo(client)
    job = _run_job(client, {"preset": "passive"})

    names = [s["name"] for s in job["sheets"]]
    assert names[0] == "Cell Summary"
    assert {"rmp · Summary", "subthreshold · Raw"} <= set(names)

    sheet = _strict_json(
        client.get(f"/api/jobs/{job['job_id']}/sheets/Cell Summary").data
    )
    assert sheet["columns"][0] == "filename"
    assert [row["filename"] for row in sheet["rows"]] == [DEMO_ABF.name]
    assert any(c.startswith("rmp.") for c in sheet["columns"])
    assert any(c.startswith("subthreshold.") for c in sheet["columns"])
    assert "rmp.sweep_number" not in sheet["columns"]

    r = client.get(f"/api/jobs/{job['job_id']}/export.xlsx")
    assert r.status_code == 200
    wb = openpyxl.load_workbook(io.BytesIO(r.data))
    assert len(wb.sheetnames) == len(names)

    r = client.get(f"/api/jobs/{job['job_id']}/export.zip")
    assert len(zipfile.ZipFile(io.BytesIO(r.data)).namelist()) == len(names)

    keep = next(c for c in sheet["columns"] if c.startswith("rmp."))
    r = client.post(
        f"/api/jobs/{job['job_id']}/export",
        json={"format": "csv", "sheet": "Cell Summary",
              "columns": {"Cell Summary": [keep]}},
    )
    assert r.status_code == 200
    # filename (and protocol, when known) always identify the recording.
    header = r.data.decode().splitlines()[0].split(",")
    assert header[0] == "filename" and header[-1] == keep
    assert set(header[1:-1]) <= {"protocol"}


def test_atlas_preset_listed(public_app):
    presets = {p["id"]: p for p in public_app.test_client().get("/api/presets").get_json()}
    assert presets["atlas_long_square"]["modules"] == ["long_square"]


@pytest.mark.skipif(not DEMO_ABF.is_file(), reason="bundled demo ABF missing")
def test_atlas_preset_patchotda_csv(lab_app):
    pytest.importorskip("ipfx")
    client = lab_app.test_client()
    _upload_demo(client)
    job = _run_job(client, {"preset": "atlas_long_square"})
    assert job["atlas_csv"] is True
    assert "long_square_qc" in [s["name"] for s in job["sheets"]]

    r = client.get(f"/api/jobs/{job['job_id']}/export/atlas.csv")
    assert r.status_code == 200
    assert "_atlas.csv" in r.headers["Content-Disposition"]
    lines = r.data.decode("utf-8").splitlines()
    header = lines[0].split(",")
    assert header[0] == "Cell ID" and header[-2:] == ["feature_schema", "qc_flags"]
    assert "AP amplitude (mV)" in header
    assert lines[1].startswith(DEMO_ABF.stem + ",")  # one row per cell, id = file stem

    # a job without long square results has nothing to export
    other = _run_job(client, {"preset": "passive"})
    assert other["atlas_csv"] is False
    assert client.get(f"/api/jobs/{other['job_id']}/export/atlas.csv").status_code == 404


@pytest.mark.skipif(not DEMO_ABF.is_file(), reason="bundled demo ABF missing")
def test_legacy_spike_uses_desktop_sheet_layout(lab_app):
    from gigaseal.featureExtractor import running_lab

    client = lab_app.test_client()
    _upload_demo(client)
    job = _run_job(client, {"module": "legacy_spike"})

    names = [s["name"] for s in job["sheets"]]
    assert names[0] == "Spike Count"
    assert set(running_lab) <= set(names)

    first = job["sheets"][0]
    assert first["columns"][:2] == ["filename", "protocol"]
    assert "foldername" not in first["columns"]
    # organize_data_frames puts mean_* features before per-sweep columns.
    cols = first["columns"]
    assert cols.index("mean_current") < cols.index("Sweep 001 spike count")

    rows = client.get(
        f"/api/jobs/{job['job_id']}/sheets/Spike Count"
    ).get_json()["rows"]
    assert rows[0]["filename"] == DEMO_ABF.name


def test_preset_rejects_bad_param_value(public_app):
    client = public_app.test_client()
    assert _upload(client, "x.abf", b"FAKE").status_code == 200
    r = client.post(
        "/api/jobs",
        json={"preset": "spike_features", "params": {"spike": {"dv_cutoff": "abc"}}},
    )
    assert r.status_code == 400
    assert b"spike.dv_cutoff" in r.data


@pytest.mark.skipif(not DEMO_ABF.is_file(), reason="bundled demo ABF missing")
def test_preset_applies_per_module_params(lab_app):
    client = lab_app.test_client()
    _upload_demo(client)
    # An unreachable peak threshold must suppress every spike.
    job = _run_job(
        client,
        {"preset": "spike_features", "params": {"spike": {"min_peak": 1000.0}}},
    )
    rows = client.get(
        f"/api/jobs/{job['job_id']}/sheets/Summary"
    ).get_json()["rows"]
    assert rows[0]["spike_count"] == 0


# ----------------------------------------------------------------------
# multi-protocol NWB recordings
# ----------------------------------------------------------------------


@pytest.fixture
def nwb_upload(lab_app, tmp_path):
    pytest.importorskip("h5py")
    from tests.test_nwb import write_multiprotocol_nwb

    path = write_multiprotocol_nwb(tmp_path / "source_cell.nwb")
    client = lab_app.test_client()
    with open(path, "rb") as fh:
        r = client.post(
            "/api/files",
            data={"files": (fh, "cell.nwb")},
            content_type="multipart/form-data",
        )
    assert r.status_code == 200, r.data
    return client


def test_files_list_nwb_protocols(nwb_upload):
    files = nwb_upload.get("/api/files").get_json()["files"]
    assert files[0]["protocols"] == ["Long Pulse", "Short Pulse"]


def test_trace_shows_one_protocol(nwb_upload):
    from tests.test_nwb import N_LONG, N_SHORT

    first = _strict_json(nwb_upload.get("/api/trace/cell.nwb").data)
    assert first["protocol"] == "Long Pulse"
    assert first["protocols"] == ["Long Pulse", "Short Pulse"]
    assert first["sweep_count"] == N_LONG

    short = _strict_json(nwb_upload.get("/api/trace/cell.nwb?protocol=Short Pulse").data)
    assert short["protocol"] == "Short Pulse"
    assert short["sweep_count"] == N_SHORT

    assert nwb_upload.get("/api/trace/cell.nwb?protocol=Ramp").status_code == 500


def test_nwb_job_rows_per_protocol(nwb_upload):
    job = _run_job(nwb_upload, {"preset": "passive"})
    rows = nwb_upload.get(
        f"/api/jobs/{job['job_id']}/sheets/Cell Summary"
    ).get_json()["rows"]
    assert sorted((r["filename"], r["protocol"]) for r in rows) == [
        ("cell.nwb", "Long Pulse"), ("cell.nwb", "Short Pulse")]

    job = _run_job(nwb_upload, {"module": "rmp", "protocol": "Short Pulse"})
    summary = job["sheets"][0]
    assert summary["columns"][:2] == ["filename", "protocol"]
    rows = nwb_upload.get(
        f"/api/jobs/{job['job_id']}/sheets/{summary['name']}"
    ).get_json()["rows"]
    assert [r["protocol"] for r in rows] == ["Short Pulse"]


@pytest.mark.skipif(not DEMO_ABF.is_file(), reason="bundled demo ABF missing")
def test_spike_job_tells_user_about_lowpass(lab_app):
    """The low-pass used for spike detection is shown with the job's results."""
    client = lab_app.test_client()
    _upload_demo(client)
    job = _run_job(client, {"preset": "spike_features"})

    notes = [w for w in job["warnings"] if "low-pass" in w]
    assert len(notes) == 1
    assert notes[0].startswith(
        "spike: demo_data_1.abf: sampled at 50 kHz; low-pass filtering dV/dt at 10 kHz")
