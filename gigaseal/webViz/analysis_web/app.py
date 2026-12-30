"""Flask application factory for the analysis web app."""

from __future__ import annotations

import gzip
import hashlib
import hmac
import io
import logging
import re
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from flask import (
    Flask,
    abort,
    jsonify,
    redirect,
    request,
    send_file,
    session as flask_session,
)
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge
from werkzeug.middleware.proxy_fix import ProxyFix

from . import atlas_view
from . import results as results_mod
from .config import WebConfig, get_config
from . import dandi as dandi_mod
from .dandi import DandiClient, DandiError
from .databases import DatabaseStore, ExistingRecordings
from .jobs import Job, JobManager, JobRejected
from .json_provider import SafeJSONProvider
from .param_help import MODULE_NOTES, describe
from .presets import get_preset, list_presets
from .session import QuotaError, SessionStore
from .traces import load_trace_payload, recording_protocols

logger = logging.getLogger(__name__)

_THIS = Path(__file__).resolve().parent
_TEMPLATES = _THIS / "templates"
_STATIC = _THIS / "static"

# Hard cap on rows returned by the JSON sheet endpoint (exports are uncapped).
_MAX_SHEET_ROWS = 20000

_EXPORT_MIMETYPES = {
    "csv": "text/csv",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "zip": "application/zip",
}


def create_app(config: Optional[WebConfig] = None) -> Flask:
    """Build a configured Flask app for the analysis web UI."""

    cfg = config or get_config()

    app = Flask(
        __name__,
        template_folder=str(_TEMPLATES),
        static_folder=str(_STATIC),
        static_url_path="/static",
    )
    app.config["SECRET_KEY"] = cfg.secret_key
    app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
    # Every response goes through a NaN-scrubbing provider: bare NaN /
    # Infinity tokens are invalid JSON and break the browser's JSON.parse.
    app.json = SafeJSONProvider(app)
    if cfg.trust_proxy:
        n = cfg.trust_proxy
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=n, x_proto=n, x_host=n)
    if cfg.profile == "public" and not cfg.secret_key_from_env:
        logger.warning(
            "GIGASEAL_SECRET_KEY is not set; sessions will reset on every"
            " restart/redeploy and cannot be shared between workers"
        )
    if cfg.max_upload_bytes is not None:
        # Flask checks this against the Content-Length header before reading
        # the body. Add a small fudge factor for multipart overhead.
        app.config["MAX_CONTENT_LENGTH"] = cfg.max_upload_bytes + (5 * 1024 * 1024)

    sessions = SessionStore(cfg)
    jobs = JobManager(cfg)
    databases = DatabaseStore(cfg, sessions)
    app.extensions["gigaseal_config"] = cfg
    app.extensions["gigaseal_sessions"] = sessions
    app.extensions["gigaseal_jobs"] = jobs
    app.extensions["gigaseal_databases"] = databases
    # Looked up per request so tests (or operators) can swap the client.
    app.extensions["gigaseal_dandi"] = DandiClient(cfg.dandi_api_url)
    app.extensions["gigaseal_dandi_slots"] = threading.BoundedSemaphore(
        max(1, cfg.dandi_max_concurrent)
    )

    _register_auth(app, cfg)
    _register_rate_limit(app, cfg)
    _register_error_handlers(app)
    _register_routes(app, cfg, sessions, jobs)
    _register_atlas_routes(app, sessions, jobs, databases)

    return app


# ----------------------------------------------------------------------
# Cross-cutting concerns
# ----------------------------------------------------------------------


def _register_auth(app: Flask, cfg: WebConfig) -> None:
    if not cfg.require_auth or not cfg.api_token:
        return

    expected = cfg.api_token.encode("utf-8")
    # What the signed cookie carries once a browser has shown the token: a digest, because the
    # cookie is readable, and one that changes with the token, so a new token logs everyone out.
    grant = hmac.new(str(cfg.secret_key).encode("utf-8"), expected, hashlib.sha256).hexdigest()

    @app.before_request
    def _check_token():
        # Static assets are public; the health probe must work without credentials.
        if request.path.startswith("/static/") or request.path == "/healthz":
            return None
        header = request.headers.get("Authorization", "")
        token = header.removeprefix("Bearer ").strip()
        if token:
            if hmac.compare_digest(token.encode("utf-8"), expected):
                return None
        elif "token" in request.args:
            if hmac.compare_digest(request.args["token"].encode("utf-8"), expected):
                flask_session["grant"] = grant
                flask_session.permanent = True
                if request.method == "GET" and request.path == "/":
                    return redirect("/")  # keep the token out of the address bar and history
                return None
        elif hmac.compare_digest(str(flask_session.get("grant", "")), grant):
            return None
        return jsonify({"error": "authentication required: open this site once with /?token=<your token>"}), 401


def _register_rate_limit(app: Flask, cfg: WebConfig) -> None:
    if not cfg.rate_limit:
        return
    try:
        from flask_limiter import Limiter
        from flask_limiter.util import get_remote_address
    except ImportError:  # pragma: no cover — optional dep
        logger.warning(
            "flask-limiter not installed; rate limiting disabled"
            " (install gigaseal[web] to enable)"
        )
        return

    def _key() -> str:
        sid = flask_session.get("sid")
        return sid or get_remote_address() or "anon"

    # No default limits — the JS polls /api/jobs/<id> twice a second, and a
    # global default would 429 the whole UI. Apply the cap only to write
    # endpoints (upload, demo load, job submit) via the .limit() decorator
    # in _register_routes.
    limiter = Limiter(
        app=app,
        key_func=_key,
        storage_uri="memory://",
    )
    app.extensions["gigaseal_limiter"] = (limiter, cfg.rate_limit)


def _register_error_handlers(app: Flask) -> None:
    @app.errorhandler(QuotaError)
    def _quota(exc: QuotaError):
        return jsonify({"error": str(exc)}), exc.status_code

    @app.errorhandler(DandiError)
    def _dandi(exc: DandiError):
        return jsonify({"error": str(exc)}), exc.status_code

    @app.errorhandler(JobRejected)
    def _busy(exc: JobRejected):
        return jsonify({"error": str(exc)}), 429

    @app.errorhandler(ExistingRecordings)
    def _existing(exc: ExistingRecordings):
        return jsonify({"error": str(exc), "existing": exc.names}), 409

    @app.errorhandler(RequestEntityTooLarge)
    def _too_big(_exc):
        return jsonify({"error": "upload exceeds size limit"}), 413

    @app.errorhandler(HTTPException)
    def _http(exc: HTTPException):
        return jsonify({"error": exc.description}), exc.code


# ----------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------


def _file_dicts(entries) -> list:
    """File entries for the UI, each with the protocols it holds."""
    return [{**f.to_dict(), "protocols": recording_protocols(str(f.path))} for f in entries]


def _current_sid(sessions: SessionStore) -> str:
    sid = flask_session.get("sid")
    if not sid:
        sid = sessions.new_id()
        flask_session["sid"] = sid
        flask_session.permanent = True
    return sid


def _maybe_limit(app: Flask):
    """Return a decorator that applies the configured rate limit, or a no-op."""

    pair = app.extensions.get("gigaseal_limiter")
    if not pair:
        return lambda fn: fn
    limiter, spec = pair
    return limiter.limit(spec)


def _list_modules() -> Dict[str, Dict[str, Any]]:
    """Snapshot of registered analysis modules for the UI."""

    from gigaseal.analysis import get_all

    out: Dict[str, Dict[str, Any]] = {}
    for name, module in get_all().items():
        if getattr(module, "hidden", False):
            continue
        try:
            raw_params = module.get_parameters()
        except Exception:  # noqa: BLE001
            raw_params = {}
        params = []
        for pname, info in raw_params.items():
            ptype = info.get("type", str)
            params.append(
                {
                    "name": pname,
                    "type": _type_name(ptype),
                    "default": _jsonable(info.get("default")),
                    "value": _jsonable(info.get("value")),
                    **describe(name, pname),
                }
            )
        out[name] = {
            "name": name,
            "display_name": getattr(module, "display_name", "") or name,
            "sweep_mode": getattr(module, "sweep_mode", "per_sweep"),
            "doc": (module.__class__.__doc__ or "").strip().split("\n\n")[0],
            "note": MODULE_NOTES.get(name, ""),
            "parameters": params,
        }
    return out


def _type_name(t) -> str:
    if t is bool:
        return "bool"
    if t is int:
        return "int"
    if t is float:
        return "float"
    if t is str:
        return "str"
    return getattr(t, "__name__", "str")


def _jsonable(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    try:
        return str(value)
    except Exception:  # noqa: BLE001
        return None


def _coerce_param(ptype: str, raw: Any) -> Any:
    if raw is None:
        return None
    if ptype == "bool":
        if isinstance(raw, bool):
            return raw
        return str(raw).strip().lower() in {"1", "true", "yes", "on"}
    if ptype == "int":
        return int(raw)
    if ptype == "float":
        return float(raw)
    return str(raw)


def _get_finished_job(sessions: SessionStore, jobs: JobManager, job_id: str) -> Job:
    job = jobs.get(_current_sid(sessions), job_id)
    if job is None:
        abort(404, description="job not found")
    if job.status != "done" or not job.sheets:
        abort(404, description="result not available")
    return job


def _register_routes(
    app: Flask, cfg: WebConfig, sessions: SessionStore, jobs: JobManager
) -> None:

    limit = _maybe_limit(app)

    # ------------------------------------------------------------------
    # UI shell + meta
    # ------------------------------------------------------------------

    @app.get("/")
    def index():
        from flask import render_template

        _current_sid(sessions)  # ensure cookie is set on first paint
        return render_template(
            "index.html",
            profile=cfg.profile,
            max_files=cfg.max_files_per_session,
            max_mb=cfg.max_file_size_mb,
            has_demo=bool(cfg.demo_dataset_path),
            allow_server_paths=cfg.allow_server_paths,
            allow_dandi=cfg.allow_dandi,
            shared_databases=cfg.database_root is not None,
        )

    @app.get("/about")
    def about():
        from flask import render_template

        return render_template("about.html", profile=cfg.profile)

    @app.get("/api/config")
    def api_config():
        return jsonify(
            {
                "profile": cfg.profile,
                "max_files_per_session": cfg.max_files_per_session,
                "max_file_size_mb": cfg.max_file_size_mb,
                "has_demo": bool(cfg.demo_dataset_path),
                "allow_server_paths": cfg.allow_server_paths,
                "allow_dandi": cfg.allow_dandi,
                "max_concurrent_jobs": cfg.max_concurrent_jobs,
            }
        )

    @app.get("/healthz")
    def healthz():
        return jsonify({"status": "ok"})

    @app.get("/api/modules")
    def api_modules():
        return jsonify(_list_modules())

    @app.get("/api/presets")
    def api_presets():
        return jsonify(list_presets(recommended=cfg.recommended_preset))

    # ------------------------------------------------------------------
    # Files
    # ------------------------------------------------------------------

    @app.get("/api/files")
    def api_files():
        sid = _current_sid(sessions)
        return jsonify(
            {
                "session_id": sid,
                "files": _file_dicts(sessions.list_files(sid)),
                "quota": sessions.quota_status(sid),
            }
        )

    @app.post("/api/files")
    @limit
    def api_upload():
        sid = _current_sid(sessions)
        sessions.prune_expired()
        added = []
        files = request.files.getlist("files") or list(request.files.values())
        if not files:
            return jsonify({"error": "no files in upload"}), 400
        for storage in files:
            if not storage or not storage.filename:
                continue
            entry = sessions.add_upload(sid, storage.filename, storage.stream)
            added.append(entry)
        return jsonify(
            {
                "added": _file_dicts(added),
                "files": _file_dicts(sessions.list_files(sid)),
                "quota": sessions.quota_status(sid),
            }
        )

    @app.delete("/api/files/<path:name>")
    def api_delete_file(name: str):
        sid = _current_sid(sessions)
        removed = sessions.delete_file(sid, name)
        if not removed:
            abort(404, description="file not found")
        return jsonify({"removed": name})

    @app.post("/api/files/demo")
    @limit
    def api_load_demo():
        if not cfg.demo_dataset_path:
            abort(404, description="demo dataset not configured")
        sid = _current_sid(sessions)
        added = sessions.copy_demo(sid)
        return jsonify(
            {
                "added": _file_dicts(added),
                "files": _file_dicts(sessions.list_files(sid)),
                "quota": sessions.quota_status(sid),
            }
        )

    # ------------------------------------------------------------------
    # DANDI Archive import
    # ------------------------------------------------------------------

    def _dandi_client() -> DandiClient:
        if not cfg.allow_dandi:
            abort(404, description="DANDI import is disabled on this server")
        return app.extensions["gigaseal_dandi"]

    @app.get("/api/dandi/resolve")
    @limit
    def api_dandi_resolve():
        """What a pasted DANDI link points at: one file, or a dandiset / folder."""
        client = _dandi_client()
        ref = dandi_mod.parse_dandi_url(request.args.get("url", ""))
        dandiset = client.dandiset(ref.dandiset_id, ref.version) if ref.dandiset_id else None
        if ref.kind == "asset":
            if ref.asset_id:
                asset = client.asset(ref.asset_id)
            else:
                asset = client.asset_by_path(ref.dandiset_id, dandiset["version"], ref.path)
            return jsonify(
                {
                    "kind": "asset",
                    "asset": dandi_mod.asset_view(asset, cfg.max_upload_bytes),
                    "dandiset": dandiset,
                }
            )
        return jsonify({"kind": "dandiset", "dandiset": dandiset, "path": ref.path})

    @app.get("/api/dandi/dandisets/<dandiset_id>/assets")
    @limit
    def api_dandi_assets(dandiset_id: str):
        """One page of a dandiset's .nwb files. ``?version=&path=&q=&page=``."""
        client = _dandi_client()
        version = dandi_mod.validate_version(request.args.get("version"))
        if version is None:
            version = client.dandiset(dandiset_id)["version"]
        try:
            page = int(request.args.get("page", 1))
        except ValueError:
            return jsonify({"error": "'page' must be an integer"}), 400
        listing = client.list_nwb(
            dandiset_id,
            version,
            path_prefix=request.args.get("path", ""),
            query=request.args.get("q", ""),
            page=page,
        )
        listing["results"] = [
            dandi_mod.asset_view(a, cfg.max_upload_bytes) for a in listing["results"]
        ]
        listing.update(
            dandiset_id=dandiset_id,
            version=version,
            max_file_size_mb=cfg.max_file_size_mb,
        )
        return jsonify(listing)

    @app.post("/api/dandi/import")
    @limit
    def api_dandi_import():
        """Download one DANDI asset into the session.

        Body: ``{"asset_id": <uuid>, "dandiset_id": <6 digits>?, "version": <str>?}``.
        Responds like an upload: ``{added, files, quota}``.
        """
        client = _dandi_client()
        sid = _current_sid(sessions)
        sessions.prune_expired()
        body = request.get_json(silent=True) or {}
        asset_id = dandi_mod.validate_asset_id(body.get("asset_id"))
        dandiset = None
        if body.get("dandiset_id"):
            dandiset = client.dandiset(
                dandi_mod.validate_dandiset_id(body["dandiset_id"]),
                dandi_mod.validate_version(body.get("version")),
            )
        asset = client.asset(asset_id)
        entry = dandi_mod.import_asset(
            sessions,
            sid,
            client,
            asset,
            dandiset=dandiset,
            semaphore=app.extensions["gigaseal_dandi_slots"],
        )
        return jsonify(
            {
                "added": _file_dicts([entry]),
                "files": _file_dicts(sessions.list_files(sid)),
                "quota": sessions.quota_status(sid),
            }
        )

    @app.get("/api/trace/<path:name>")
    def api_trace(name: str):
        """Sweeps of one recording; ``?protocol=`` picks the NWB protocol."""
        sid = _current_sid(sessions)
        path = sessions.file_path(sid, name)
        if path is None:
            abort(404, description="file not found")
        try:
            payload = load_trace_payload(str(path), protocol=request.args.get("protocol") or None)
        except Exception as exc:  # noqa: BLE001
            logger.exception("trace load failed for %s", path)
            return jsonify({"error": f"trace load failed: {exc}"}), 500
        return jsonify(payload)

    # ------------------------------------------------------------------
    # Jobs
    # ------------------------------------------------------------------

    @app.post("/api/jobs")
    @limit
    def api_submit_job():
        sid = _current_sid(sessions)
        body = request.get_json(silent=True) or {}
        preset_id = body.get("preset")
        module_name = body.get("module")
        raw_params = body.get("params") or {}
        if not isinstance(raw_params, dict):
            return jsonify({"error": "'params' must be an object"}), 400
        modules = _list_modules()

        if preset_id:
            preset = get_preset(preset_id)
            if preset is None:
                return jsonify({"error": f"unknown preset: {preset_id}"}), 400
            module_names = preset["modules"]
            # Presets take per-module overrides: {"spike": {...}, "rmp": {...}}.
            raw_by_module = raw_params
        elif module_name:
            if module_name not in modules:
                return jsonify({"error": f"unknown module: {module_name}"}), 400
            module_names = [module_name]
            raw_by_module = {module_name: raw_params}
        else:
            return jsonify({"error": "missing 'module' or 'preset'"}), 400

        # Coerce parameters using each module's declared types.
        params: Dict[str, Dict[str, Any]] = {}
        for name in module_names:
            raw = raw_by_module.get(name) or {}
            if not isinstance(raw, dict):
                return jsonify({"error": f"params for {name!r} must be an object"}), 400
            type_map = {p["name"]: p["type"] for p in modules.get(name, {}).get("parameters", [])}
            coerced: Dict[str, Any] = {}
            for pname, value in raw.items():
                if pname not in type_map:
                    continue
                try:
                    coerced[pname] = _coerce_param(type_map[pname], value)
                except (TypeError, ValueError) as exc:
                    return jsonify({"error": f"bad value for {name}.{pname}: {exc}"}), 400
            if coerced:
                params[name] = coerced

        requested_files = body.get("files") or []
        if not requested_files:
            requested_files = [f.name for f in sessions.list_files(sid)]
        if not requested_files:
            return jsonify({"error": "no files selected for analysis"}), 400

        resolved: list[str] = []
        for name in requested_files:
            path = sessions.file_path(sid, name)
            if path is None:
                return jsonify({"error": f"file not found: {name}"}), 404
            resolved.append(str(path))

        selected_sweeps = body.get("selected_sweeps")
        if selected_sweeps is not None:
            try:
                selected_sweeps = [int(s) for s in selected_sweeps]
            except (TypeError, ValueError):
                return jsonify({"error": "selected_sweeps must be ints"}), 400

        protocol = body.get("protocol") or None
        if protocol is not None and not isinstance(protocol, str):
            return jsonify({"error": "'protocol' must be a string"}), 400

        job = jobs.submit(
            session_id=sid,
            modules=module_names,
            file_paths=resolved,
            params=params,
            selected_sweeps=selected_sweeps,
            preset=preset_id or None,
            protocol=protocol,
        )
        return jsonify(job.to_dict()), 202

    def _finished_job(job_id: str) -> Job:
        return _get_finished_job(sessions, jobs, job_id)

    @app.get("/api/jobs/<job_id>")
    def api_job_status(job_id: str):
        sid = _current_sid(sessions)
        job = jobs.get(sid, job_id)
        if job is None:
            abort(404, description="job not found")
        return jsonify(job.to_dict())

    @app.get("/api/jobs/<job_id>/sheets/<path:sheet>")
    def api_job_sheet(job_id: str, sheet: str):
        """Rows of one result sheet. ``?filename=`` filters to one file."""
        job = _finished_job(job_id)
        df = job.sheet(sheet)
        if df is None:
            abort(404, description=f"unknown sheet: {sheet}")
        filename = request.args.get("filename")
        if filename and results_mod.KEY in df.columns:
            df = df[df[results_mod.KEY] == filename]
        total = int(len(df))
        df = df.head(_MAX_SHEET_ROWS)
        return jsonify(
            {
                "name": sheet,
                "columns": [str(c) for c in df.columns],
                "row_count": total,
                "truncated": total > len(df),
                "rows": df.to_dict(orient="records"),
            }
        )

    def _send_export(job: Job, fmt: str, sheets, sheet_name: Optional[str]):
        stem = f"gigaseal_{job.label}_{job.job_id}"
        if fmt == "csv":
            name = sheet_name or next(iter(sheets), None)
            if name is None or name not in sheets:
                abort(404, description=f"unknown sheet: {sheet_name}")
            safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "sheet"
            return send_file(
                io.BytesIO(results_mod.to_csv_bytes(sheets[name])),
                mimetype=_EXPORT_MIMETYPES["csv"],
                as_attachment=True,
                download_name=f"{stem}_{safe}.csv",
            )
        if fmt == "xlsx":
            buf = results_mod.to_xlsx(sheets)
        elif fmt == "zip":
            buf = results_mod.to_zip(sheets)
        else:
            abort(400, description=f"unsupported format: {fmt}")
        return send_file(
            buf,
            mimetype=_EXPORT_MIMETYPES[fmt],
            as_attachment=True,
            download_name=f"{stem}.{fmt}",
        )

    @app.get("/api/jobs/<job_id>/export.<fmt>")
    def api_job_export(job_id: str, fmt: str):
        """Full export. csv → one sheet (``?sheet=``, default first); xlsx / zip → all sheets."""
        job = _finished_job(job_id)
        return _send_export(job, fmt, job.sheets, request.args.get("sheet"))

    @app.get("/api/jobs/<job_id>/export/atlas.csv")
    def api_job_export_atlas(job_id: str):
        """The patchOTDA (DANDI atlas) CSV of a job's long square results: one row per cell,
        "Cell ID" then the atlas reference columns, feature_schema and qc_flags."""
        from gigaseal.database.atlas import find_atlas_table, to_atlas_frame

        job = _finished_job(job_id)
        df = find_atlas_table(job.sheets)
        if df is None:
            abort(404, description="this job has no long square results to export for patchOTDA")
        data = to_atlas_frame(df).to_csv().encode("utf-8")
        return send_file(
            io.BytesIO(data),
            mimetype=_EXPORT_MIMETYPES["csv"],
            as_attachment=True,
            download_name=f"gigaseal_{job.label}_{job.job_id}_atlas.csv",
        )

    @app.post("/api/jobs/<job_id>/export")
    def api_job_export_selection(job_id: str):
        """Export with a feature selection.

        Body: ``{"format": "xlsx"|"zip"|"csv", "sheet": <name>,
        "sheets": [<names>], "columns": {<sheet>: [<column>, ...]}}``.
        Sheets missing from ``columns`` are exported whole; ``filename`` is
        always kept.
        """
        job = _finished_job(job_id)
        body = request.get_json(silent=True) or {}
        fmt = str(body.get("format") or "xlsx")
        columns = body.get("columns") or {}
        only = body.get("sheets")
        if not isinstance(columns, dict) or (only is not None and not isinstance(only, list)):
            return jsonify({"error": "'columns' must be an object and 'sheets' a list"}), 400
        sheets = results_mod.apply_selection(job.sheets, columns=columns, only=only)
        return _send_export(job, fmt, sheets, body.get("sheet"))


def _register_atlas_routes(
    app: Flask, sessions: SessionStore, jobs: JobManager, databases: DatabaseStore
) -> None:
    """The DANDI atlas map and the cell databases."""

    limit = _maybe_limit(app)

    def _job_table(job_id: str):
        from gigaseal.database.atlas import find_atlas_table

        table = find_atlas_table(_get_finished_job(sessions, jobs, job_id).sheets)
        if table is None:
            abort(404, description="this job has no long square features to map")
        return table

    def _neighbours(table):
        try:
            row, k = int(request.args.get("row", 0)), int(request.args.get("k", 5))
        except ValueError:
            abort(400, description="'row' and 'k' must be integers")
        if not 0 <= row < len(table):
            abort(404, description="no such recording")
        k = min(max(k, 1), atlas_view.MAX_NEIGHBOURS)
        return jsonify({"row": row, "neighbours": atlas_view.neighbour_view(table, row, k)})

    @app.get("/api/atlas/reference")
    def api_atlas_reference():
        """Every atlas cell's map position and what it can be coloured by."""
        body = atlas_view.reference_payload()
        response = app.response_class(mimetype="application/json")
        response.headers["Vary"] = "Accept-Encoding"
        if "gzip" in request.accept_encodings:
            response.set_data(body)
            response.headers["Content-Encoding"] = "gzip"
        else:
            response.set_data(gzip.decompress(body))
        response.headers["Cache-Control"] = "private, no-cache"  # reuse the copy, after asking
        response.add_etag()
        return response.make_conditional(request)

    @app.get("/api/jobs/<job_id>/atlas-map")
    def api_job_map(job_id: str):
        return jsonify({"cells": atlas_view.map_view(_job_table(job_id))})

    @app.get("/api/jobs/<job_id>/atlas-map/neighbours")
    def api_job_neighbours(job_id: str):
        """The ``?k=`` atlas cells nearest to recording ``?row=``."""
        return _neighbours(_job_table(job_id))

    @app.get("/api/databases")
    def api_databases():
        sid = _current_sid(sessions)
        return jsonify({"shared": databases.shared, "databases": databases.list(sid)})

    @app.post("/api/databases")
    @limit
    def api_create_database():
        body = request.get_json(silent=True) or {}
        name = databases.create(_current_sid(sessions), str(body.get("name") or ""))
        return jsonify({"name": name}), 201

    @app.post("/api/databases/<name>/upload")
    @limit
    def api_upload_database(name: str):
        """Store an uploaded database workbook (form field ``file``) under a new name."""
        storage = request.files.get("file")
        if storage is None:
            return jsonify({"error": "no file in upload"}), 400
        name = databases.upload(_current_sid(sessions), name, storage.stream)
        return jsonify({"name": name}), 201

    @app.post("/api/databases/<name>/cells")
    @limit
    def api_add_to_database(name: str):
        """Add a job's long square results. Body: ``{"job_id": ..., "on_existing": "replace"|"skip"?}``.

        Responds 409 with ``existing`` (file names) when some are stored already and
        ``on_existing`` is not given."""
        body = request.get_json(silent=True) or {}
        table = _job_table(str(body.get("job_id") or ""))
        return jsonify(databases.add_long_square(
            _current_sid(sessions), name, table, on_existing=body.get("on_existing")))

    @app.delete("/api/databases/<name>/cells/<path:cell>")
    @limit
    def api_remove_from_database(name: str, cell: str):
        databases.remove_cell(_current_sid(sessions), name, cell)
        return jsonify({"removed": cell})

    @app.get("/api/databases/<name>/atlas-map")
    def api_database_map(name: str):
        table = databases.recordings(_current_sid(sessions), name)
        return jsonify({"cells": atlas_view.map_view(table)})

    @app.get("/api/databases/<name>/atlas-map/neighbours")
    def api_database_neighbours(name: str):
        return _neighbours(databases.recordings(_current_sid(sessions), name))

    @app.get("/api/databases/<name>/export.xlsx")
    def api_export_database(name: str):
        data = databases.read_bytes(_current_sid(sessions), name)
        return send_file(io.BytesIO(data), mimetype=_EXPORT_MIMETYPES["xlsx"], as_attachment=True,
                         download_name=f"{name}.xlsx")
