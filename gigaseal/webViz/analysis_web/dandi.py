"""Import NWB recordings from the DANDI Archive (https://dandiarchive.org).

Users paste a DANDI link (file, folder or dandiset); the server resolves it
through the public DANDI REST API and downloads the file into the session
directory via :meth:`SessionStore.add_upload`, so traces, jobs and exports
treat it exactly like an upload.

Security model (the public deploy is anonymous):

* The server never fetches a URL the user typed. :func:`parse_dandi_url`
  only extracts identifiers (asset UUID, 6-digit dandiset id, version, path),
  each validated by regex; every request goes to a URL built from the
  operator-configured API base.
* Downloads only go to the DANDI S3 bucket (``_S3_HOST_RE``) or the API's own
  ``/download/`` endpoint; redirects anywhere else are refused.
* Size and file-count quotas are checked before downloading, and again while
  streaming by ``add_upload``. A semaphore caps concurrent downloads.

Standard library only (no ``requests``).
"""

from __future__ import annotations

import http.client
import json
import logging
import math
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, Callable, Dict, Optional

from .session import FileEntry, QuotaError, SessionStore
from .traces import recording_protocols

logger = logging.getLogger(__name__)

DEFAULT_API_URL = "https://api.dandiarchive.org/api"
WEB_URL = "https://dandiarchive.org"

_UUID = r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
_UUID_RE = re.compile(rf"^{_UUID}$")
_DANDISET_RE = re.compile(r"^\d{6}$")
_VERSION_RE = re.compile(r"^(draft|\d+\.\d{6}\.\d{4})$")
_S3_HOST_RE = re.compile(r"^dandiarchive\.s3(\.[a-z0-9-]+)?\.amazonaws\.com$")

_WEB_HOSTS = {"dandiarchive.org", "www.dandiarchive.org", "gui.dandiarchive.org"}
_API_HOSTS = {"api.dandiarchive.org"}
_NEUROSIFT_HOSTS = {"neurosift.app", "www.neurosift.app", "v2.neurosift.app"}

_USER_AGENT = "gigaseal-web"
_MAX_JSON_BYTES = 2 * 1024 * 1024
_MAX_INPUT_CHARS = 2048
_MAX_PATH_CHARS = 1024
_PAGE_SIZE = 50
_NOT_A_LINK = (
    "not a DANDI link: paste a dandiarchive.org / api.dandiarchive.org /"
    " neurosift.app link, a dandiset id (e.g. 000020) or an asset id"
)


class DandiError(Exception):
    """A DANDI lookup or import failed; carries the HTTP status to return."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class DandiRef:
    """What a pasted DANDI link points at.

    ``kind == "asset"``: one file, named by ``asset_id`` or, failing that, by
    ``path`` inside ``dandiset_id``. ``kind == "dandiset"``: a dandiset,
    optionally narrowed to the folder ``path``.
    """

    kind: str
    dandiset_id: Optional[str] = None
    version: Optional[str] = None
    asset_id: Optional[str] = None
    path: str = ""


# ----------------------------------------------------------------------
# Identifier validation
# ----------------------------------------------------------------------


def validate_asset_id(value: Any) -> str:
    s = str(value or "").strip()
    if not _UUID_RE.match(s):
        raise DandiError("invalid DANDI asset id", 400)
    return s.lower()


def validate_dandiset_id(value: Any) -> str:
    s = str(value or "").strip()
    if not _DANDISET_RE.match(s):
        raise DandiError("invalid dandiset id (expected 6 digits, e.g. 000020)", 400)
    return s


def validate_version(value: Any) -> Optional[str]:
    s = str(value or "").strip()
    if not s:
        return None
    if not _VERSION_RE.match(s):
        raise DandiError(f"invalid dandiset version {s!r}", 400)
    return s


def clean_path(value: Any) -> str:
    """A dandiset-relative path. Only ever sent as a URL-encoded query value."""
    s = urllib.parse.unquote(str(value or "")).strip().lstrip("/")
    if len(s) > _MAX_PATH_CHARS or any(ord(c) < 32 for c in s):
        raise DandiError("invalid path", 400)
    return s


# ----------------------------------------------------------------------
# Link parsing
# ----------------------------------------------------------------------


def parse_dandi_url(text: str) -> DandiRef:
    """Turn a pasted DANDI link or identifier into a :class:`DandiRef`.

    Accepted forms::

        https://api.dandiarchive.org/api/assets/<uuid>/download/
        https://api.dandiarchive.org/api/dandisets/<id>/versions/<ver>/assets/<uuid>/
        https://dandiarchive.org/dandiset/<id>[/<ver>][/files?location=<path>]
        https://neurosift.app/...?url=<one of the API links above>&dandisetId=<id>
        dandi://dandi/<id>[@<ver>][/<path>]
        DANDI:<id>[/<ver>]
        <id>          (6 digits)
        <uuid>        (asset id)
    """
    return _parse(text, depth=0)


def _parse(text: str, depth: int) -> DandiRef:
    s = (text or "").strip()
    if not s:
        raise DandiError("paste a DANDI link, dandiset id or asset id", 400)
    if len(s) > _MAX_INPUT_CHARS:
        raise DandiError("link is too long", 400)

    if _UUID_RE.match(s):
        return DandiRef("asset", asset_id=s.lower())
    if _DANDISET_RE.match(s):
        return DandiRef("dandiset", dandiset_id=s)
    m = re.fullmatch(r"DANDI:(\d{6})(?:/([^/\s]+))?/?", s, flags=re.IGNORECASE)
    if m:
        return DandiRef("dandiset", dandiset_id=m[1], version=validate_version(m[2]))
    if s.lower().startswith("dandi://"):
        return _parse_dandi_scheme(s)

    if "://" not in s and re.match(r"^[A-Za-z0-9.-]+\.(org|app)/", s):
        s = "https://" + s  # pasted without a scheme
    u = urllib.parse.urlsplit(s)
    if u.scheme not in ("http", "https"):
        raise DandiError(_NOT_A_LINK, 400)
    host = (u.hostname or "").lower()
    if host in _API_HOSTS:
        return _parse_api_path(u.path)
    if host in _WEB_HOSTS:
        return _parse_web(u)
    if host in _NEUROSIFT_HOSTS and depth == 0:
        return _parse_neurosift(u, depth)
    if _S3_HOST_RE.match(host):
        raise DandiError(
            "raw S3 blob links can't be traced back to a DANDI file; copy the"
            " file's link from dandiarchive.org instead", 400
        )
    raise DandiError(_NOT_A_LINK, 400)


def _segments(path: str) -> list:
    return [urllib.parse.unquote(p) for p in path.split("/") if p]


def _parse_api_path(path: str) -> DandiRef:
    seg = _segments(path)
    if seg and seg[0] == "api":
        seg = seg[1:]
    # assets/<uuid>[/download|/info]
    if len(seg) >= 2 and seg[0] == "assets":
        return DandiRef("asset", asset_id=validate_asset_id(seg[1]))
    # dandisets/<id>[/versions/<ver>[/assets/<uuid>[...]]]
    if len(seg) >= 2 and seg[0] == "dandisets":
        did = validate_dandiset_id(seg[1])
        ver = None
        if len(seg) >= 4 and seg[2] == "versions":
            ver = validate_version(seg[3])
        if len(seg) >= 6 and seg[4] == "assets" and _UUID_RE.match(seg[5]):
            return DandiRef("asset", dandiset_id=did, version=ver, asset_id=seg[5].lower())
        return DandiRef("dandiset", dandiset_id=did, version=ver)
    raise DandiError(_NOT_A_LINK, 400)


def _parse_web(u: urllib.parse.SplitResult) -> DandiRef:
    path, query = u.path, u.query
    # The old GUI routed in the fragment: gui.dandiarchive.org/#/dandiset/...
    if u.fragment.startswith("/") and not path.strip("/"):
        frag = urllib.parse.urlsplit(u.fragment)
        path, query = frag.path, frag.query
    seg = _segments(path)
    if len(seg) < 2 or seg[0] != "dandiset":
        raise DandiError(_NOT_A_LINK, 400)
    did = validate_dandiset_id(seg[1])
    ver = None
    if len(seg) >= 3 and seg[2] != "files":
        ver = validate_version(seg[2])
    location = clean_path((urllib.parse.parse_qs(query).get("location") or [""])[0])
    if location.lower().endswith(".nwb"):
        return DandiRef("asset", dandiset_id=did, version=ver, path=location)
    return DandiRef("dandiset", dandiset_id=did, version=ver, path=location)


def _parse_neurosift(u: urllib.parse.SplitResult, depth: int) -> DandiRef:
    qs = urllib.parse.parse_qs(u.query)
    did = (qs.get("dandisetId") or [""])[0].strip()
    ver = (qs.get("dandisetVersion") or [""])[0].strip()
    did = validate_dandiset_id(did) if did else None
    ver = validate_version(ver) if ver else None
    inner = (qs.get("url") or [""])[0]
    if inner:
        ref = _parse(inner, depth + 1)
        if ref.kind == "asset" and ref.dandiset_id is None and did:
            return DandiRef("asset", dandiset_id=did, version=ver, asset_id=ref.asset_id, path=ref.path)
        return ref
    if did:
        return DandiRef("dandiset", dandiset_id=did, version=ver)
    raise DandiError(_NOT_A_LINK, 400)


def _parse_dandi_scheme(s: str) -> DandiRef:
    rest = s[len("dandi://"):]
    instance, _, tail = rest.partition("/")
    if instance.lower() != "dandi":
        raise DandiError("only the main DANDI archive (dandi://dandi/...) is supported", 400)
    head, _, path = tail.partition("/")
    did, _, ver = head.partition("@")
    did = validate_dandiset_id(did)
    ver = validate_version(ver)
    path = clean_path(path)
    if path.lower().endswith(".nwb"):
        return DandiRef("asset", dandiset_id=did, version=ver, path=path)
    return DandiRef("dandiset", dandiset_id=did, version=ver, path=path)


# ----------------------------------------------------------------------
# HTTP client
# ----------------------------------------------------------------------


def is_allowed_download_url(url: str) -> bool:
    """True for https URLs on the DANDI S3 bucket."""
    u = urllib.parse.urlsplit(url)
    return u.scheme == "https" and bool(_S3_HOST_RE.match((u.hostname or "").lower()))


class _AllowlistRedirect(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only when ``allowed(new_url)`` says so."""

    def __init__(self, allowed: Callable[[str], bool]):
        super().__init__()
        self._allowed = allowed

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not self._allowed(newurl):
            raise DandiError("DANDI redirected to an unexpected host; refusing to follow", 502)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class _DeadlineReader:
    """File-like wrapper that aborts a download once a wall-clock deadline passes."""

    def __init__(self, resp, deadline_s: float):
        self._resp = resp
        self._deadline = time.monotonic() + deadline_s

    def read(self, n: int = -1) -> bytes:
        if time.monotonic() > self._deadline:
            raise DandiError("download from DANDI took too long; try a smaller file", 504)
        return self._resp.read(n)

    def close(self) -> None:
        self._resp.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _size_mb(size: Optional[int]) -> Optional[float]:
    return None if size is None else round(size / (1024 * 1024), 1)


class DandiClient:
    """Minimal read-only client for the public DANDI REST API."""

    def __init__(
        self,
        api_url: str = DEFAULT_API_URL,
        timeout: float = 15.0,
        download_deadline_s: float = 240.0,
    ):
        self.api_url = api_url.rstrip("/")
        self.timeout = timeout
        self.download_deadline_s = download_deadline_s
        api_host = (urllib.parse.urlsplit(self.api_url).hostname or "").lower()

        def api_or_s3(url: str) -> bool:
            u = urllib.parse.urlsplit(url)
            return (u.hostname or "").lower() == api_host or is_allowed_download_url(url)

        self._api_opener = urllib.request.build_opener(_AllowlistRedirect(api_or_s3))
        self._download_opener = urllib.request.build_opener(_AllowlistRedirect(is_allowed_download_url))

    # -- low level ------------------------------------------------------

    def _get_json(self, path: str, params: Optional[Dict[str, Any]] = None) -> Any:
        url = f"{self.api_url}/{path.lstrip('/')}"
        if params:
            url += "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(
            url, headers={"User-Agent": _USER_AGENT, "Accept": "application/json"}
        )
        try:
            with self._api_opener.open(req, timeout=self.timeout) as resp:
                raw = resp.read(_MAX_JSON_BYTES + 1)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise DandiError("not found on DANDI (check the link)", 404) from None
            if exc.code in (401, 403):
                raise DandiError("this DANDI resource is not public (embargoed or restricted)", 403) from None
            raise DandiError(f"DANDI API error (HTTP {exc.code})", 502) from None
        except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
            reason = getattr(exc, "reason", exc)
            raise DandiError(f"could not reach the DANDI archive: {reason}", 502) from None
        if len(raw) > _MAX_JSON_BYTES:
            raise DandiError("DANDI response too large", 502)
        try:
            return json.loads(raw)
        except ValueError:
            raise DandiError("invalid response from the DANDI API", 502) from None

    # -- lookups --------------------------------------------------------

    def asset(self, asset_id: str) -> Dict[str, Any]:
        """Metadata of one asset, plus the URL to download it from."""
        asset_id = validate_asset_id(asset_id)
        meta = self._get_json(f"assets/{asset_id}/")
        if not isinstance(meta, dict):
            raise DandiError("invalid response from the DANDI API", 502)
        path = str(meta.get("path") or "")
        fmt = str(meta.get("encodingFormat") or "")
        if "zarr" in fmt.lower() or path.lower().endswith(".zarr"):
            raise DandiError("Zarr assets aren't supported; pick an .nwb file", 415)
        if not path.lower().endswith(".nwb"):
            raise DandiError(f"only .nwb files can be imported (got {PurePosixPath(path).name or 'unknown'})", 415)
        for access in meta.get("access") or []:
            if isinstance(access, dict) and "embargo" in str(access.get("status", "")).lower():
                raise DandiError("this DANDI file is embargoed", 403)
        try:
            size = int(meta.get("contentSize"))
        except (TypeError, ValueError):
            size = None
        urls = [u for u in meta.get("contentUrl") or [] if isinstance(u, str)]
        download_url = next((u for u in urls if is_allowed_download_url(u)), None)
        if download_url is None:
            # The API endpoint 302s to S3; the redirect handler checks the target.
            download_url = f"{self.api_url}/assets/{asset_id}/download/"
        return {
            "asset_id": asset_id,
            "path": path,
            "name": PurePosixPath(path).name,
            "size": size,
            "size_mb": _size_mb(size),
            "download_url": download_url,
        }

    def asset_by_path(self, dandiset_id: str, version: str, path: str) -> Dict[str, Any]:
        """The asset at exactly ``path`` in a dandiset version."""
        data = self._get_json(
            f"dandisets/{validate_dandiset_id(dandiset_id)}/versions/{validate_version(version)}/assets/",
            {"path": clean_path(path), "page_size": 10},
        )
        for row in (data or {}).get("results") or []:
            if row.get("path") == path and row.get("asset_id"):
                return self.asset(row["asset_id"])
        raise DandiError(f"{path} not found in dandiset {dandiset_id}", 404)

    def dandiset(self, dandiset_id: str, version: Optional[str] = None) -> Dict[str, Any]:
        """Summary of a dandiset version (default: latest published, else draft)."""
        did = validate_dandiset_id(dandiset_id)
        version = validate_version(version)
        info = self._get_json(f"dandisets/{did}/")
        if not isinstance(info, dict):
            raise DandiError("invalid response from the DANDI API", 502)
        status = str(info.get("embargo_status") or "OPEN").upper()
        if status != "OPEN":
            raise DandiError(f"dandiset {did} is not public ({status.lower()})", 403)
        if version is None:
            published = info.get("most_recent_published_version") or {}
            version = validate_version(published.get("version")) or "draft"
        v = self._get_json(f"dandisets/{did}/versions/{version}/info/")
        if not isinstance(v, dict):
            raise DandiError("invalid response from the DANDI API", 502)
        md = v.get("metadata") or {}
        licenses = [str(x).removeprefix("spdx:") for x in md.get("license") or []]
        return {
            "dandiset_id": did,
            "version": version,
            "name": str(v.get("name") or md.get("name") or ""),
            "license": licenses,
            "citation": str(md.get("citation") or ""),
            "asset_count": v.get("asset_count"),
            "size_mb": _size_mb(v.get("size")),
            "url": f"{WEB_URL}/dandiset/{did}/{version}",
        }

    def list_nwb(
        self,
        dandiset_id: str,
        version: str,
        path_prefix: str = "",
        query: str = "",
        page: int = 1,
        page_size: int = _PAGE_SIZE,
    ) -> Dict[str, Any]:
        """One page of the ``.nwb`` assets in a dandiset version, sorted by path."""
        did = validate_dandiset_id(dandiset_id)
        ver = validate_version(version) or "draft"
        q = re.sub(r"[*?\[\]\x00-\x1f]", "", query or "").strip()[:100]
        page = max(1, min(int(page), 10000))
        page_size = max(1, min(int(page_size), 100))
        params: Dict[str, Any] = {
            "glob": f"*{q}*.nwb" if q else "*.nwb",
            "order": "path",
            "page": page,
            "page_size": page_size,
        }
        prefix = clean_path(path_prefix)
        if prefix:
            params["path"] = prefix
        try:
            data = self._get_json(f"dandisets/{did}/versions/{ver}/assets/", params)
        except DandiError as exc:
            if exc.status_code == 404 and page > 1:  # paged past the end
                data = {"count": 0, "results": []}
            else:
                raise
        count = int((data or {}).get("count") or 0)
        results = []
        for row in (data or {}).get("results") or []:
            if not row.get("asset_id") or row.get("zarr"):
                continue
            path = str(row.get("path") or "")
            size = row.get("size")
            results.append(
                {
                    "asset_id": str(row["asset_id"]),
                    "path": path,
                    "name": PurePosixPath(path).name,
                    "size": size,
                    "size_mb": _size_mb(size),
                }
            )
        return {
            "count": count,
            "page": page,
            "page_size": page_size,
            "pages": max(1, math.ceil(count / page_size)),
            "results": results,
        }

    # -- download -------------------------------------------------------

    def open_download(self, asset: Dict[str, Any]):
        """Readable stream of an asset's bytes (S3 or the API's download endpoint)."""
        url = asset["download_url"]
        api_download = url.startswith(f"{self.api_url}/assets/")
        if not (is_allowed_download_url(url) or api_download):
            raise DandiError("refusing to download from an unexpected host", 502)
        req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        try:
            resp = self._download_opener.open(req, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise DandiError("DANDI refused the download (file not public?)", 403) from None
            raise DandiError(f"DANDI download failed (HTTP {exc.code})", 502) from None
        except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
            reason = getattr(exc, "reason", exc)
            raise DandiError(f"could not download from DANDI: {reason}", 502) from None
        return _DeadlineReader(resp, self.download_deadline_s)


# ----------------------------------------------------------------------
# Import orchestration
# ----------------------------------------------------------------------


def asset_view(asset: Dict[str, Any], max_bytes: Optional[int]) -> Dict[str, Any]:
    """The public (JSON) view of an asset, flagged when over the size cap."""
    size = asset.get("size")
    return {
        "asset_id": asset["asset_id"],
        "path": asset.get("path", ""),
        "name": asset.get("name", ""),
        "size_mb": asset.get("size_mb"),
        "too_large": bool(max_bytes is not None and size is not None and size > max_bytes),
    }


def import_asset(
    sessions: SessionStore,
    sid: str,
    client: DandiClient,
    asset: Dict[str, Any],
    dandiset: Optional[Dict[str, Any]] = None,
    semaphore: Optional[threading.Semaphore] = None,
) -> FileEntry:
    """Download one DANDI asset into the session dir and record where it came from."""
    cfg = sessions.config
    max_bytes = cfg.max_upload_bytes
    size = asset.get("size")
    if max_bytes is not None and size is not None and size > max_bytes:
        raise DandiError(
            f"{asset['name']} is {asset['size_mb']} MB; this server accepts files up to"
            f" {cfg.max_file_size_mb} MB", 413
        )
    max_files = cfg.max_files_per_session
    if max_files is not None and len(sessions.list_files(sid)) >= max_files:
        raise QuotaError(f"session is at file cap ({max_files}); delete one to import more", 400)
    if semaphore is not None and not semaphore.acquire(blocking=False):
        raise DandiError("the server is busy fetching other DANDI files; try again in a moment", 429)
    try:
        try:
            with client.open_download(asset) as stream:
                entry = sessions.add_upload(sid, asset["name"], stream)
        except (OSError, http.client.HTTPException) as exc:
            raise DandiError(f"download from DANDI failed: {exc}", 502) from None
    finally:
        if semaphore is not None:
            semaphore.release()

    if size is not None and entry.size_bytes != size:
        sessions.delete_file(sid, entry.name)
        raise DandiError("download from DANDI was incomplete; please try again", 502)
    if not recording_protocols(str(entry.path)):
        sessions.delete_file(sid, entry.name)
        raise DandiError(
            f"{asset['name']} has no intracellular sweeps gigaseal can read"
            " — is it an icephys NWB file?", 422
        )

    source = {
        "origin": "dandi",
        "asset_id": asset["asset_id"],
        "path": asset.get("path", ""),
        "dandiset_id": (dandiset or {}).get("dandiset_id"),
        "version": (dandiset or {}).get("version"),
        "url": (dandiset or {}).get("url") or f"{client.api_url}/assets/{asset['asset_id']}/",
        "license": (dandiset or {}).get("license") or [],
        "citation": (dandiset or {}).get("citation") or "",
    }
    sessions.write_source(sid, entry.name, source)
    entry.source = source
    return entry
