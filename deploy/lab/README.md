# Lab self-host

Runs the gigaseal analysis web app on a lab VM, no upload caps, with optional
token auth and cell databases that are kept and shared by the lab.

## Quick start

```bash
cd deploy/lab
cp .env.example .env
# edit .env: set GIGASEAL_API_TOKEN, GIGASEAL_SECRET_KEY, GIGASEAL_DATA_DIR
docker compose up -d
# open http://<host>:8000
```

Clients must send the token on every request:

```bash
curl -H "Authorization: Bearer $GIGASEAL_API_TOKEN" http://<host>:8000/api/config
```

In a browser, open `http://<host>:8000/?token=<your token>` once. The signed
session cookie then keeps you logged in (for a month, or until the token or
`GIGASEAL_SECRET_KEY` changes), so set `GIGASEAL_SECRET_KEY`: without it every
restart logs everyone out. For wider rollout, put the container
behind a reverse proxy (Caddy, nginx) and terminate TLS there.

## Bare-metal install (no Docker)

```bash
pip install 'gigaseal[server]'
export GIGASEAL_WEB_PROFILE=lab
export GIGASEAL_API_TOKEN=changeme
export GIGASEAL_DATABASE_DIR=/srv/gigaseal/databases
gunicorn --workers 1 --threads 8 -b 0.0.0.0:8000 gigaseal.webViz.analysis_web.wsgi:app
```

Use exactly one worker: running jobs and the database locks live in that
process's memory.

Or for development:

```bash
gigaseal web-analysis --profile lab --dev --host 0.0.0.0
```

## Databases

Analysed cells can be added to a named database from the *DANDI atlas map*
panel. Databases are Excel workbooks in `GIGASEAL_DATABASE_DIR` (the `databases`
volume with Docker; `~/gigaseal_databases` by default otherwise).

- Everyone with the token can open, extend and download every database, and
  remove cells from it. There are no per-user permissions and no undo, so back
  the folder up.
- They hold features, map positions and file names. The recordings themselves
  are deleted with the session.
- A recording is identified by its file name. Adding a name that is stored
  already asks whether to replace it.
- The workbook opens in the desktop database builder (`gigaseal gui
  database-builder`), and `gigaseal build-database FOLDER -o lab.xlsx` makes one
  from a folder.

## What's different vs the public profile

| Setting              | public        | lab               |
|----------------------|---------------|-------------------|
| Max files / session  | 5             | unlimited         |
| Max file size        | 50 MB         | unlimited         |
| Auth                 | none          | bearer token      |
| Databases            | per session   | kept and shared   |
| Server-path picker   | off           | not available yet |
| Rate limit           | 20/min        | none              |
| Session TTL          | 1 h           | 24 h              |
| Concurrent jobs cap  | 2             | configurable      |
