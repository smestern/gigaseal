"""End-to-end tests for the analysis web app (Flask).

Covers both deployment profiles:

* ``public`` — upload caps (5 files × 50 MB), no auth.
* ``lab``    — no caps, optional bearer auth.

Uses the bundled ``data/demo_data_1.abf`` for the round-trip test.
"""

from __future__ import annotations

import gzip
import io
import json
import os
import time
import uuid
import zipfile
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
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
    monkeypatch.setenv("GIGASEAL_SESSION_DIR", str(tmp_path / "sessions"))
    monkeypatch.setenv("GIGASEAL_DATABASE_DIR", str(tmp_path / "databases"))
    monkeypatch.delenv("GIGASEAL_API_TOKEN", raising=False)
    from gigaseal.webViz.analysis_web import create_app, get_config

    return create_app(get_config())


@pytest.fixture
def lab_app_with_auth(tmp_path, monkeypatch):
    monkeypatch.setenv("GIGASEAL_WEB_PROFILE", "lab")
    monkeypatch.setenv("GIGASEAL_SESSION_DIR", str(tmp_path / "sessions"))
    monkeypatch.setenv("GIGASEAL_DATABASE_DIR", str(tmp_path / "databases"))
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


# ----------------------------------------------------------------------
# browser login (lab)
# ----------------------------------------------------------------------


def test_lab_token_link_logs_the_browser_in(lab_app_with_auth):
    client = lab_app_with_auth.test_client()
    assert client.get("/").status_code == 401
    assert client.get("/?token=wrong").status_code == 401
    r = client.get("/?token=secret-token")
    assert r.status_code == 302 and r.headers["Location"] == "/"  # token out of the address bar
    assert "secret-token" not in r.headers["Set-Cookie"]
    assert client.get("/").status_code == 200
    assert client.get("/api/databases").status_code == 200
    # another browser is not logged in, and a wrong header is not rescued by the cookie
    assert lab_app_with_auth.test_client().get("/api/databases").status_code == 401
    assert client.get("/api/config", headers={"Authorization": "Bearer nope"}).status_code == 401


def test_lab_login_ends_when_the_token_changes(tmp_path, monkeypatch):
    from gigaseal.webViz.analysis_web import create_app, get_config

    monkeypatch.setenv("GIGASEAL_WEB_PROFILE", "lab")
    monkeypatch.setenv("GIGASEAL_SESSION_DIR", str(tmp_path / "sessions"))
    monkeypatch.setenv("GIGASEAL_DATABASE_DIR", str(tmp_path / "databases"))
    monkeypatch.setenv("GIGASEAL_SECRET_KEY", "k")
    statuses = {}
    cookie = None
    for token in ("one", "one", "two"):  # start, restart, restart with a new token
        monkeypatch.setenv("GIGASEAL_API_TOKEN", token)
        client = create_app(get_config()).test_client()
        if cookie is None:
            client.get("/?token=one")
            cookie = client.get_cookie("session").value
        else:
            client.set_cookie("session", cookie)
        statuses.setdefault(token, []).append(client.get("/api/config").status_code)
    assert statuses == {"one": [200, 200], "two": [401]}


# ----------------------------------------------------------------------
# DANDI atlas map and cell databases
# ----------------------------------------------------------------------

ATLAS_NWB = Path(__file__).parent / "test_data" / "A12_SA_A1_C01.nwb"  # an atlas cell


def _finished_job(app, client, names, tau=0.02):
    """Put a finished long square job in the client's session, without running one."""
    from gigaseal.webViz.analysis_web.jobs import Job

    client.get("/")
    with client.session_transaction() as sess:
        sid = sess["sid"]
    raw = pd.DataFrame({
        "filename": names, "feature_schema": "atlas_v1", "input_resistance": 150.0, "tau": tau,
        "v_baseline": -68.0, "sag_nearest_minus_100": 0.1, "ap_1_threshold_v_0_long_square": -38.0,
        "ap_1_peak_v_0_long_square": 35.0, "ap_1_upstroke_0_long_square": 250.0,
        "ap_1_width_0_long_square": 0.0008, "ap_1_fast_trough_v_0_long_square": -50.0,
        "latency_0_long_square": 0.05,
    })
    jobs = app.extensions["gigaseal_jobs"]
    job = Job(job_id=uuid.uuid4().hex[:12], session_id=sid, label="atlas_long_square",
              modules=["long_square"], file_paths=[], params={}, selected_sweeps=None, status="done")
    sheets = OrderedDict(Raw=raw)
    jobs._add_atlas_map(job, sheets)
    job.sheets = sheets
    jobs._jobs[job.job_id] = job
    return job.job_id


def _add(client, name, job_id, **body):
    return client.post(f"/api/databases/{name}/cells", json={"job_id": job_id, **body})


def test_atlas_reference_payload(public_app):
    client = public_app.test_client()
    r = client.get("/api/atlas/reference", headers={"Accept-Encoding": "gzip"})
    assert r.headers["Content-Encoding"] == "gzip" and len(r.data) < 600_000
    body = json.loads(gzip.decompress(r.data))
    plain = client.get("/api/atlas/reference")
    assert "Content-Encoding" not in plain.headers and plain.get_json() == body
    assert len(body["x"]) == len(body["y"]) == body["n_cells"]
    for group in body["groups"].values():
        assert len(group["codes"]) == body["n_cells"] and max(group["codes"]) < len(group["labels"])
    again = client.get("/api/atlas/reference",
                       headers={"Accept-Encoding": "gzip", "If-None-Match": r.headers["ETag"]})
    assert again.status_code == 304


@pytest.mark.skipif(not ATLAS_NWB.is_file(), reason="test NWB missing")
def test_atlas_map_of_a_real_job(public_app):
    pytest.importorskip("ipfx")
    client = public_app.test_client()
    assert _upload(client, "mine.nwb", ATLAS_NWB.read_bytes()).status_code == 200
    job = _run_job(client, {"preset": "atlas_long_square"})
    assert job["atlas_map"] is True and "Atlas Map" in [s["name"] for s in job["sheets"]]
    url = f"/api/jobs/{job['job_id']}/atlas-map"
    cell, = _strict_json(client.get(url).data)["cells"]
    assert cell["map_status"] == "mapped" and cell["cell"] == "mine.nwb"
    near = _strict_json(client.get(f"{url}/neighbours?row=0&k=3").data)["neighbours"]
    assert len(near) == 3 and near[0]["dandiset"] == "001776" and near[0]["distance"] < 1e-3
    assert near[0]["traces"]["Trace"].endswith(".svg")
    assert client.get(f"{url}/neighbours?row=1").status_code == 404
    assert client.get(f"{url}/neighbours?row=x").status_code == 400


def test_map_failure_does_not_fail_the_job(public_app, monkeypatch):
    import gigaseal.database.atlas_map as atlas_map

    def broken(_df):
        raise RuntimeError("no atlas")

    monkeypatch.setattr(atlas_map, "map_cells", broken)
    client = public_app.test_client()
    job = client.get(f"/api/jobs/{_finished_job(public_app, client, ['a.abf'])}").get_json()
    assert job["status"] == "done" and job["atlas_map"] is False
    assert any("no atlas" in w for w in job["warnings"])


def test_database_add_replace_skip_remove(lab_app):
    client = lab_app.test_client()
    first = _finished_job(lab_app, client, ["a.abf", "b.abf"])
    second = _finished_job(lab_app, client, ["b.abf", "c.abf"], tau=0.03)
    assert client.post("/api/databases", json={"name": "PV cells"}).status_code == 201
    assert client.post("/api/databases", json={"name": "PV cells"}).status_code == 409
    assert _add(client, "PV cells", first).get_json() == {"added": 2, "replaced": 0, "skipped": 0, "cells": 2}

    clash = _add(client, "PV cells", second)
    assert clash.status_code == 409 and clash.get_json()["existing"] == ["b.abf"]
    assert len(client.get("/api/databases/PV cells/atlas-map").get_json()["cells"]) == 2  # nothing changed
    assert _add(client, "PV cells", second, on_existing="skip").get_json() == \
        {"added": 1, "replaced": 0, "skipped": 1, "cells": 3}

    def tau(cell):
        table = lab_app.extensions["gigaseal_databases"].recordings("", "PV cells")
        return table.set_index("cell").loc[cell, "tau"]

    assert tau("b") == 0.02
    assert _add(client, "PV cells", second, on_existing="replace").get_json()["replaced"] == 2
    assert tau("b") == 0.03
    assert client.delete("/api/databases/PV cells/cells/b").status_code == 200
    assert client.delete("/api/databases/PV cells/cells/b").status_code == 404
    cells = client.get("/api/databases/PV cells/atlas-map").get_json()["cells"]
    assert [c["cell"] for c in cells] == ["a", "c"]
    assert _add(client, "nope", first).status_code == 404
    assert _add(client, "PV cells", "nojob").status_code == 404


def test_lab_database_outlives_the_app_and_is_shared(lab_app, tmp_path):
    from gigaseal.webViz.analysis_web import create_app, get_config

    client = lab_app.test_client()
    client.post("/api/databases", json={"name": "lab"})
    _add(client, "lab", _finished_job(lab_app, client, ["a.abf"]))
    other = create_app(get_config()).test_client()  # restarted app, someone else's browser
    listing = other.get("/api/databases").get_json()
    assert listing["shared"] is True and [d["name"] for d in listing["databases"]] == ["lab"]
    assert other.get("/api/databases/lab/atlas-map").get_json()["cells"][0]["map_status"] == "mapped"
    # the workbook holds no server paths
    data = other.get("/api/databases/lab/export.xlsx").data
    text = b"".join(zipfile.ZipFile(io.BytesIO(data)).read(n) for n in zipfile.ZipFile(io.BytesIO(data)).namelist())
    assert str(tmp_path).encode() not in text


def test_public_database_is_private_to_the_session(public_app, tmp_path):
    mine, other = public_app.test_client(), public_app.test_client()
    job = _finished_job(public_app, mine, ["a.abf"])
    mine.post("/api/databases", json={"name": "my cells"})
    _add(mine, "my cells", job)
    assert mine.get("/api/databases").get_json()["shared"] is False
    assert other.get("/api/databases").get_json()["databases"] == []
    assert other.get("/api/databases/my cells/export.xlsx").status_code == 404
    assert _add(other, "my cells", job).status_code == 404
    assert mine.get("/api/files").get_json()["files"] == []  # not a recording, no quota used

    # deleted with the session
    sid = next(p for p in tmp_path.iterdir() if (p / "databases").is_dir())
    for p in [*sid.rglob("*"), sid]:
        os.utime(p, (0, 0))
    public_app.extensions["gigaseal_sessions"].prune_expired()
    assert not sid.exists()
    assert mine.get("/api/databases/my cells/atlas-map").status_code == 404


def test_public_database_count_is_capped(public_app):
    client = public_app.test_client()
    codes = [client.post("/api/databases", json={"name": f"d{i}"}).status_code for i in range(6)]
    assert codes == [201] * 5 + [400]


@pytest.mark.parametrize("name", ["", "../x", "a/b", ".hidden", "x" * 61, "a.b"])
def test_bad_database_names(lab_app, name, tmp_path):
    assert lab_app.test_client().post("/api/databases", json={"name": name}).status_code == 400
    assert not (tmp_path / "databases").exists()


def test_database_download_upload_round_trip(lab_app, public_app):
    lab, public = lab_app.test_client(), public_app.test_client()
    lab.post("/api/databases", json={"name": "lab"})
    _add(lab, "lab", _finished_job(lab_app, lab, ["0012.abf"]))
    data = lab.get("/api/databases/lab/export.xlsx").data

    def upload(name, content):
        return public.post(f"/api/databases/{name}/upload", data={"file": (io.BytesIO(content), "x.xlsx")},
                           content_type="multipart/form-data")

    assert upload("copy", data).status_code == 201
    assert upload("copy", data).status_code == 409
    cell, = public.get("/api/databases/copy/atlas-map").get_json()["cells"]
    assert cell["cell"] == "0012" and cell["map_status"] == "mapped"

    assert upload("junk", b"not a workbook").status_code == 415
    foreign = io.BytesIO()
    pd.DataFrame({"a": [1]}).to_excel(foreign, index=False)
    assert upload("foreign", foreign.getvalue()).status_code == 415
    bomb = io.BytesIO()
    with zipfile.ZipFile(bomb, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("xl/worksheets/sheet1.xml", b"0" * (41 * 1024 * 1024))
    assert upload("bomb", bomb.getvalue()).status_code == 413
    assert [d["name"] for d in public.get("/api/databases").get_json()["databases"]] == ["copy"]


def test_simultaneous_adds_are_all_kept(lab_app):
    client = lab_app.test_client()
    client.post("/api/databases", json={"name": "lab"})
    names = [f"c{i}.abf" for i in range(8)]
    work = []
    for n in names:
        c = lab_app.test_client()
        work.append((c, _finished_job(lab_app, c, [n])))
    with ThreadPoolExecutor(8) as pool:
        codes = list(pool.map(lambda w: _add(w[0], "lab", w[1]).status_code, work))
    assert codes == [200] * 8
    cells = client.get("/api/databases/lab/atlas-map").get_json()["cells"]
    assert sorted(c["file"] for c in cells) == names


def test_failed_save_keeps_the_old_database(lab_app, monkeypatch, tmp_path):
    from gigaseal.database.tsDatabase import tsDatabase

    client = lab_app.test_client()
    client.post("/api/databases", json={"name": "lab"})
    _add(client, "lab", _finished_job(lab_app, client, ["a.abf"]))
    job = _finished_job(lab_app, client, ["b.abf"])

    def disk_full(self, path, **_kw):
        Path(path).write_bytes(b"half")
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(tsDatabase, "save_xlsx", disk_full)
        lab_app.config["PROPAGATE_EXCEPTIONS"] = False
        assert _add(client, "lab", job).status_code == 500
    assert [p.name for p in (tmp_path / "databases").iterdir()] == ["lab.xlsx"]
    cells = client.get("/api/databases/lab/atlas-map").get_json()["cells"]
    assert [c["cell"] for c in cells] == ["a"]


def test_database_and_atlas_have_their_own_tabs(public_app):
    page = public_app.test_client().get("/").get_data(as_text=True)
    head, analysis, database, atlas = page.split("<main ")
    assert head.index('href="#analysis"') < head.index('href="#database"') < head.index('href="#atlas"')
    assert 'id="results-table"' in analysis
    assert all(f'id="{i}"' in database for i in ("db-list", "db-new", "db-upload", "db-add", "db-table"))
    assert all(f'id="{i}"' in atlas for i in ("atlas-source", "atlas-cells", "atlas-plot"))


def _offered(client):
    return [p for p in client.get("/api/presets").get_json() if not p.get("api_only")]


def test_presets_offered_on_the_page(public_app, lab_app):
    lab = _offered(lab_app.test_client())
    assert [p["id"] for p in lab] == ["full_profile", "spike_features", "passive", "atlas_long_square"]
    assert all(p["summary"] for p in lab) and not any(p["recommended"] for p in lab)
    public = _offered(public_app.test_client())
    assert [p["id"] for p in public] == ["atlas_long_square", "full_profile", "spike_features", "passive"]
    assert [p["recommended"] for p in public] == [True, False, False, False]


def test_every_setting_on_the_page_is_explained(lab_app):
    from gigaseal.webViz.analysis_web.param_help import PARAM_HELP

    client = lab_app.test_client()
    modules = client.get("/api/modules").get_json()
    for name in {m for p in _offered(client) for m in p["modules"]}:
        params = {p["name"]: p for p in modules[name]["parameters"]}
        assert set(PARAM_HELP[name]) == set(params)  # none missing, none left over
        for p in params.values():
            assert p["hidden"] or p["help"], p["name"]
            if "choices" in p:
                assert p["default"] in [c["value"] for c in p["choices"]]


def test_demo_data_has_a_cell_for_the_atlas(public_app):
    client = public_app.test_client()
    files = client.post("/api/files/demo").get_json()
    listed = {f["name"]: f for f in client.get("/api/files").get_json()["files"]}
    assert listed["A12_SA_A1_C01.nwb"]["source"]["dandiset_id"] == "001776", files
    job = _run_job(client, {"preset": "atlas_long_square"})
    cells = client.get(f"/api/jobs/{job['job_id']}/atlas-map").get_json()["cells"]
    assert {c["file"]: c["map_status"] for c in cells} == {
        "A12_SA_A1_C01.nwb": "mapped", "demo_data_1.abf": "not placed", "demo_data_2.abf": "not placed"}
