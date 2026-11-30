"""DANDI Archive import for the analysis web app.

Network-free: ``DandiClient._get_json`` and ``DandiClient.open_download`` are
replaced by an in-memory fake of the DANDI API. One opt-in test
(``GIGASEAL_TEST_NETWORK=1``) talks to the real archive.
"""

from __future__ import annotations

import fnmatch
import io
import os
from pathlib import Path

import pytest

flask = pytest.importorskip("flask")
pytest.importorskip("h5py")

from gigaseal.webViz.analysis_web import dandi as dandi_mod  # noqa: E402
from gigaseal.webViz.analysis_web.dandi import (  # noqa: E402
    DandiClient,
    DandiError,
    DandiRef,
    is_allowed_download_url,
    parse_dandi_url,
)

DID = "000020"
PUBLISHED = "0.210913.1639"
SMALL = "293b402c-2217-4611-8e68-b66a6b7be3a1"  # synthetic icephys NWB
BIG = "ec217ff4-76ea-45c6-90fd-829ac45df0a6"  # 60 MB, over the public cap
JUNK = "dfb0ee02-2eb4-4f80-8c3f-c40464c0bfa0"  # .nwb that isn't HDF5 icephys
SHORT = "c218c289-b993-42fc-a53f-e6f17eb79399"  # download shorter than advertised
SMALL_PATH = "sub-1/sub-1_ses-1_icephys.nwb"
MB = 1024 * 1024


# ----------------------------------------------------------------------
# link parsing (pure)
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        (f"https://api.dandiarchive.org/api/assets/{SMALL}/download/",
         DandiRef("asset", asset_id=SMALL)),
        (f"https://api.dandiarchive.org/api/assets/{SMALL.upper()}/",
         DandiRef("asset", asset_id=SMALL)),
        (f"https://api.dandiarchive.org/api/dandisets/{DID}/versions/draft/assets/{SMALL}/download/",
         DandiRef("asset", dandiset_id=DID, version="draft", asset_id=SMALL)),
        (f"https://dandiarchive.org/dandiset/{DID}", DandiRef("dandiset", dandiset_id=DID)),
        (f"dandiarchive.org/dandiset/{DID}/", DandiRef("dandiset", dandiset_id=DID)),
        (f"https://dandiarchive.org/dandiset/{DID}/{PUBLISHED}",
         DandiRef("dandiset", dandiset_id=DID, version=PUBLISHED)),
        (f"https://dandiarchive.org/dandiset/{DID}/draft/files?location=sub-1%2F",
         DandiRef("dandiset", dandiset_id=DID, version="draft", path="sub-1/")),
        (f"https://dandiarchive.org/dandiset/{DID}/draft/files?location={SMALL_PATH}",
         DandiRef("asset", dandiset_id=DID, version="draft", path=SMALL_PATH)),
        (f"https://gui.dandiarchive.org/#/dandiset/{DID}/draft/files?location=sub-1",
         DandiRef("dandiset", dandiset_id=DID, version="draft", path="sub-1")),
        ("https://neurosift.app/?p=/nwb&url=https://api.dandiarchive.org/api/assets/"
         f"{SMALL}/download/&dandisetId={DID}&dandisetVersion=draft",
         DandiRef("asset", dandiset_id=DID, version="draft", asset_id=SMALL)),
        ("https://neurosift.app/nwb?url=https%3A%2F%2Fapi.dandiarchive.org%2Fapi%2Fassets%2F"
         f"{SMALL}%2Fdownload%2F",
         DandiRef("asset", asset_id=SMALL)),
        (f"dandi://dandi/{DID}@draft/{SMALL_PATH}",
         DandiRef("asset", dandiset_id=DID, version="draft", path=SMALL_PATH)),
        (f"dandi://DANDI/{DID}/sub-1", DandiRef("dandiset", dandiset_id=DID, path="sub-1")),
        (f"DANDI:{DID}/{PUBLISHED}", DandiRef("dandiset", dandiset_id=DID, version=PUBLISHED)),
        (f"  {DID}  ", DandiRef("dandiset", dandiset_id=DID)),
        (SMALL, DandiRef("asset", asset_id=SMALL)),
    ],
)
def test_parse_accepts(text, expected):
    assert parse_dandi_url(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "http://169.254.169.254/latest/meta-data/",
        f"https://evil.example.com/api/assets/{SMALL}/download/",
        f"https://api.dandiarchive.org.evil.com/api/assets/{SMALL}/",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "https://dandiarchive.s3.amazonaws.com/blobs/2f1/796/2f179647",
        "https://dandiarchive.org/dandiset/12345",
        f"https://dandiarchive.org/dandiset/{DID}/latest",
        "https://dandiarchive.org/about",
        f"dandi://dandi-sandbox/{DID}",
        "https://neurosift.app/?url=https://neurosift.app/?url=" + SMALL,
        "https://neurosift.app/?url=http://169.254.169.254/",
        "x" * 5000,
    ],
)
def test_parse_rejects(text):
    with pytest.raises(DandiError) as info:
        parse_dandi_url(text)
    assert info.value.status_code == 400


@pytest.mark.parametrize(
    "url, ok",
    [
        ("https://dandiarchive.s3.amazonaws.com/blobs/2f1/796/x", True),
        ("https://dandiarchive.s3.us-east-2.amazonaws.com/blobs/x", True),
        ("http://dandiarchive.s3.amazonaws.com/blobs/x", False),
        ("https://evil.s3.amazonaws.com/blobs/x", False),
        ("https://dandiarchive.s3.amazonaws.com.evil.com/x", False),
        ("https://169.254.169.254/", False),
    ],
)
def test_download_host_allowlist(url, ok):
    assert is_allowed_download_url(url) is ok


def test_redirect_to_foreign_host_refused():
    import urllib.request

    handler = dandi_mod._AllowlistRedirect(is_allowed_download_url)
    req = urllib.request.Request("https://api.dandiarchive.org/api/assets/x/download/")
    with pytest.raises(DandiError):
        handler.redirect_request(req, None, 302, "Found", {}, "http://169.254.169.254/latest/")


def test_open_download_refuses_unexpected_host():
    with pytest.raises(DandiError):
        DandiClient().open_download({"download_url": "https://evil.example.com/file.nwb"})


# ----------------------------------------------------------------------
# fake DANDI API
# ----------------------------------------------------------------------


def _meta(asset_id, path, size, urls=None):
    return {
        "path": path,
        "contentSize": size,
        "encodingFormat": "application/x-nwb",
        "access": [{"schemaKey": "AccessRequirements", "status": "dandi:OpenAccess"}],
        "contentUrl": urls if urls is not None else [
            f"https://api.dandiarchive.org/api/assets/{asset_id}/download/",
            f"https://dandiarchive.s3.amazonaws.com/blobs/abc/def/{asset_id}",
        ],
    }


class FakeDandi:
    """In-memory stand-in for the DANDI REST API."""

    def __init__(self, nwb: bytes):
        self.blobs = {SMALL: nwb, JUNK: b"definitely not hdf5" * 100, SHORT: nwb[:-10]}
        self.metas = {
            SMALL: _meta(SMALL, SMALL_PATH, len(nwb)),
            BIG: _meta(BIG, "sub-2/sub-2_ses-big_icephys.nwb", 60 * MB),
            JUNK: _meta(JUNK, "sub-3/sub-3_ses-3_ecephys.nwb", len(self.blobs[JUNK])),
            SHORT: _meta(SHORT, "sub-4/sub-4_ses-4_icephys.nwb", len(nwb)),
        }
        # Listing: the four assets plus 50 filler rows, so the 50-row pages split.
        self.listing = [
            {"asset_id": aid, "path": m["path"], "size": m["contentSize"], "zarr": None}
            for aid, m in self.metas.items()
        ] + [
            {"asset_id": f"00000000-0000-0000-0000-{i:012d}", "path": f"sub-9/sub-9_ses-{i:02d}_icephys.nwb",
             "size": MB, "zarr": None}
            for i in range(50)
        ]
        self.embargoed = set()
        self.calls = []
        self.downloads = []

    def get_json(self, path, params=None):
        self.calls.append((path, dict(params or {})))
        if path.startswith("assets/"):
            aid = path.split("/")[1]
            if aid in self.metas:
                return self.metas[aid]
        if path == f"dandisets/{DID}/":
            return {
                "identifier": DID,
                "embargo_status": "EMBARGOED" if DID in self.embargoed else "OPEN",
                "most_recent_published_version": {"version": PUBLISHED},
                "draft_version": {"version": "draft"},
            }
        for ver in (PUBLISHED, "draft"):
            base = f"dandisets/{DID}/versions/{ver}/"
            if path == base + "info/":
                return {
                    "version": ver,
                    "name": "Patch-seq recordings from mouse visual cortex",
                    "asset_count": len(self.listing),
                    "size": 123 * MB,
                    "metadata": {
                        "license": ["spdx:CC-BY-4.0"],
                        "citation": "Allen Institute (2022) Patch-seq recordings. DANDI archive.",
                    },
                }
            if path == base + "assets/":
                return self._list(params or {})
        raise DandiError("not found on DANDI (check the link)", 404)

    def _list(self, params):
        rows = sorted(self.listing, key=lambda r: r["path"])
        if params.get("path"):
            rows = [r for r in rows if r["path"].startswith(params["path"])]
        if params.get("glob"):
            rows = [r for r in rows if fnmatch.fnmatchcase(r["path"], params["glob"])]
        size = int(params.get("page_size", 100))
        page = int(params.get("page", 1))
        chunk = rows[(page - 1) * size: page * size]
        if page > 1 and not chunk:
            raise DandiError("not found on DANDI (check the link)", 404)
        return {"count": len(rows), "results": chunk}

    def open_download(self, asset):
        self.downloads.append(asset["asset_id"])
        assert is_allowed_download_url(asset["download_url"])
        return io.BytesIO(self.blobs[asset["asset_id"]])


@pytest.fixture(scope="module")
def nwb_bytes(tmp_path_factory):
    from tests.test_nwb import write_multiprotocol_nwb

    path = write_multiprotocol_nwb(tmp_path_factory.mktemp("dandi_src") / "cell.nwb")
    return Path(path).read_bytes()


@pytest.fixture
def fake(nwb_bytes, monkeypatch):
    fake = FakeDandi(nwb_bytes)
    monkeypatch.setattr(DandiClient, "_get_json", lambda self, path, params=None: fake.get_json(path, params))
    monkeypatch.setattr(DandiClient, "open_download", lambda self, asset: fake.open_download(asset))
    return fake


def _make_app(tmp_path, monkeypatch, profile="public", **env):
    monkeypatch.setenv("GIGASEAL_WEB_PROFILE", profile)
    monkeypatch.setenv("GIGASEAL_SESSION_DIR", str(tmp_path))
    monkeypatch.delenv("GIGASEAL_API_TOKEN", raising=False)
    monkeypatch.delenv("GIGASEAL_ALLOW_DANDI", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    from gigaseal.webViz.analysis_web import create_app, get_config

    return create_app(get_config())


@pytest.fixture
def client(tmp_path, monkeypatch, fake):
    return _make_app(tmp_path, monkeypatch).test_client()


def _import(client, asset_id, **extra):
    return client.post("/api/dandi/import", json={"asset_id": asset_id, **extra})


def _session_dir(client, root: Path) -> Path:
    sid = client.get("/api/files").get_json()["session_id"]
    return root / sid


# ----------------------------------------------------------------------
# client
# ----------------------------------------------------------------------


def test_asset_prefers_s3_and_falls_back_to_api(fake):
    client = DandiClient()
    assert client.asset(SMALL)["download_url"].startswith("https://dandiarchive.s3.amazonaws.com/")
    fake.metas[SMALL]["contentUrl"] = ["https://evil.example.com/blob"]
    assert client.asset(SMALL)["download_url"] == f"{client.api_url}/assets/{SMALL}/download/"


def test_asset_rejects_zarr_and_non_nwb(fake):
    fake.metas[SMALL]["encodingFormat"] = "application/x-zarr"
    with pytest.raises(DandiError) as info:
        DandiClient().asset(SMALL)
    assert info.value.status_code == 415
    fake.metas[SMALL].update(encodingFormat="video/mp4", path="sub-1/movie.mp4")
    with pytest.raises(DandiError):
        DandiClient().asset(SMALL)


def test_list_strips_glob_metacharacters(fake):
    DandiClient().list_nwb(DID, "draft", query="ses-*[big]?")
    path, params = fake.calls[-1]
    assert params["glob"] == "*ses-big*.nwb"


# ----------------------------------------------------------------------
# routes
# ----------------------------------------------------------------------


def test_config_and_page_expose_dandi(client):
    assert client.get("/api/config").get_json()["allow_dandi"] is True
    assert b'id="dandi-form"' in client.get("/").data


def test_resolve_dandiset_defaults_to_published_version(client, fake):
    r = client.get("/api/dandi/resolve", query_string={"url": f"https://dandiarchive.org/dandiset/{DID}"})
    assert r.status_code == 200, r.data
    body = r.get_json()
    assert body["kind"] == "dandiset"
    assert body["dandiset"]["version"] == PUBLISHED
    assert body["dandiset"]["license"] == ["CC-BY-4.0"]
    assert body["dandiset"]["url"] == f"https://dandiarchive.org/dandiset/{DID}/{PUBLISHED}"


def test_resolve_asset_link_and_path(client):
    r = client.get("/api/dandi/resolve",
                   query_string={"url": f"https://api.dandiarchive.org/api/assets/{BIG}/download/"})
    body = r.get_json()
    assert body["kind"] == "asset" and body["dandiset"] is None
    assert body["asset"]["asset_id"] == BIG
    assert body["asset"]["too_large"] is True  # 60 MB > public 50 MB cap
    assert "download_url" not in body["asset"]

    r = client.get("/api/dandi/resolve", query_string={"url": f"dandi://dandi/{DID}@draft/{SMALL_PATH}"})
    body = r.get_json()
    assert body["asset"]["asset_id"] == SMALL and body["asset"]["too_large"] is False
    assert body["dandiset"]["version"] == "draft"


def test_resolve_foreign_link_never_calls_out(client, fake):
    r = client.get("/api/dandi/resolve", query_string={"url": "http://169.254.169.254/latest/meta-data/"})
    assert r.status_code == 400
    assert "not a DANDI link" in r.get_json()["error"]
    assert fake.calls == []


def test_listing_pages_filters_and_flags_too_large(client):
    url = f"/api/dandi/dandisets/{DID}/assets"
    first = client.get(url, query_string={"version": "draft"}).get_json()
    assert first["count"] == 54 and first["pages"] == 2 and len(first["results"]) == 50
    assert first["max_file_size_mb"] == 50
    second = client.get(url, query_string={"version": "draft", "page": 2}).get_json()
    assert len(second["results"]) == 4
    assert client.get(url, query_string={"version": "draft", "page": 9}).get_json()["results"] == []

    big = client.get(url, query_string={"version": "draft", "q": "ses-big"}).get_json()
    assert [a["asset_id"] for a in big["results"]] == [BIG]
    assert big["results"][0]["too_large"] is True

    sub = client.get(url, query_string={"version": "draft", "path": "sub-1/"}).get_json()
    assert [a["asset_id"] for a in sub["results"]] == [SMALL]


def test_listing_rejects_bad_ids(client):
    assert client.get("/api/dandi/dandisets/12/assets").status_code == 400
    r = client.get(f"/api/dandi/dandisets/{DID}/assets", query_string={"version": "../../x"})
    assert r.status_code == 400


def test_import_happy_path(client, fake, tmp_path):
    r = _import(client, SMALL, dandiset_id=DID, version="draft")
    assert r.status_code == 200, r.data
    body = r.get_json()
    added = body["added"][0]
    assert added["name"] == "sub-1_ses-1_icephys.nwb"
    assert added["protocols"] == ["Long Pulse", "Short Pulse"]
    src = added["source"]
    assert src["origin"] == "dandi" and src["dandiset_id"] == DID and src["version"] == "draft"
    assert src["asset_id"] == SMALL and src["path"] == SMALL_PATH
    assert src["license"] == ["CC-BY-4.0"] and "DANDI archive" in src["citation"]
    assert body["quota"]["files_used"] == 1
    assert fake.downloads == [SMALL]

    # Provenance survives a fresh listing; the file behaves like an upload.
    listed = client.get("/api/files").get_json()["files"]
    assert listed[0]["source"]["dandiset_id"] == DID
    trace = client.get(f"/api/trace/{added['name']}")
    assert trace.status_code == 200 and trace.get_json()["sweep_count"] > 0

    # The sidecar is never served as a recording, and is removed with the file.
    sdir = _session_dir(client, tmp_path)
    assert (sdir / (added["name"] + ".source.json")).is_file()
    assert client.get(f"/api/trace/{added['name']}.source.json").status_code == 404
    assert client.delete(f"/api/files/{added['name']}").status_code == 200
    assert list(sdir.iterdir()) == []


def test_import_without_dandiset_links_to_asset(client):
    r = _import(client, SMALL)
    assert r.status_code == 200, r.data
    src = r.get_json()["added"][0]["source"]
    assert src["dandiset_id"] is None
    assert src["url"].endswith(f"/assets/{SMALL}/")


def test_import_oversize_rejected_before_download(client, fake):
    r = _import(client, BIG)
    assert r.status_code == 413
    assert "50 MB" in r.get_json()["error"]
    assert fake.downloads == []


def test_import_quota_full_rejected_before_download(client, fake):
    for i in range(5):
        up = client.post("/api/files", data={"files": (io.BytesIO(b"x"), f"f{i}.abf")},
                         content_type="multipart/form-data")
        assert up.status_code == 200
    r = _import(client, SMALL)
    assert r.status_code == 400 and "file cap" in r.get_json()["error"]
    assert fake.downloads == []


def test_import_non_icephys_file_is_rejected_and_removed(client, tmp_path):
    r = _import(client, JUNK)
    assert r.status_code == 422
    assert "icephys" in r.get_json()["error"]
    assert client.get("/api/files").get_json()["files"] == []
    assert list(_session_dir(client, tmp_path).iterdir()) == []


def test_import_incomplete_download_is_removed(client, tmp_path):
    r = _import(client, SHORT)
    assert r.status_code == 502
    assert list(_session_dir(client, tmp_path).iterdir()) == []


def test_import_busy_returns_429(tmp_path, monkeypatch, fake):
    app = _make_app(tmp_path, monkeypatch)
    slots = app.extensions["gigaseal_dandi_slots"]
    assert slots.acquire(blocking=False) and slots.acquire(blocking=False)
    try:
        r = _import(app.test_client(), SMALL)
        assert r.status_code == 429
        assert fake.downloads == []
    finally:
        slots.release()
        slots.release()


def test_import_rejects_bad_asset_id(client, fake):
    assert _import(client, "../../etc/passwd").status_code == 400
    assert fake.calls == []


def test_embargoed_dandiset_is_refused(client, fake):
    fake.embargoed.add(DID)
    r = client.get("/api/dandi/resolve", query_string={"url": DID})
    assert r.status_code == 403


def test_dandi_can_be_disabled(tmp_path, monkeypatch, fake):
    app = _make_app(tmp_path, monkeypatch, GIGASEAL_ALLOW_DANDI="0")
    c = app.test_client()
    assert c.get("/api/config").get_json()["allow_dandi"] is False
    assert b'id="dandi-form"' not in c.get("/").data
    assert c.get("/api/dandi/resolve", query_string={"url": DID}).status_code == 404
    assert c.get(f"/api/dandi/dandisets/{DID}/assets").status_code == 404
    assert _import(c, SMALL).status_code == 404
    assert fake.calls == [] and fake.downloads == []


def test_lab_profile_has_no_size_cap(tmp_path, monkeypatch, fake):
    c = _make_app(tmp_path, monkeypatch, profile="lab").test_client()
    r = c.get("/api/dandi/resolve", query_string={"url": BIG})
    assert r.get_json()["asset"]["too_large"] is False


# ----------------------------------------------------------------------
# live archive (opt-in)
# ----------------------------------------------------------------------


@pytest.mark.skipif(os.environ.get("GIGASEAL_TEST_NETWORK") != "1",
                    reason="set GIGASEAL_TEST_NETWORK=1 to hit the real DANDI archive")
def test_live_import_and_analyse(tmp_path, monkeypatch):
    from tests.test_web_analysis import _run_job

    c = _make_app(tmp_path, monkeypatch, profile="lab").test_client()
    found = c.get("/api/dandi/resolve", query_string={"url": f"https://dandiarchive.org/dandiset/{DID}"})
    assert found.status_code == 200, found.data
    listing = c.get(f"/api/dandi/dandisets/{DID}/assets",
                    query_string={"version": found.get_json()["dandiset"]["version"],
                                  "q": "ses-1003321768"}).get_json()
    assert [a["asset_id"] for a in listing["results"]] == [SMALL]

    r = _import(c, SMALL, dandiset_id=DID)
    assert r.status_code == 200, r.data
    added = r.get_json()["added"][0]
    assert added["protocols"], "expected readable icephys protocols"
    job = _run_job(c, {"preset": "passive", "files": [added["name"]]}, timeout=600)
    assert job["sheets"]
