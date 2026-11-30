# Public deploy notes

This directory holds the manifests for hosting gigaseal as a **public demo**
with hard upload caps (5 files × 50 MB per session, anonymous, rate-limited).
Defaults are set in [`gigaseal/webViz/analysis_web/config.py`](../../gigaseal/webViz/analysis_web/config.py).

## Pick a host

| Host    | File             | Free tier   | Cold start | Notes |
|---------|------------------|-------------|------------|-------|
| Railway | [`railway.toml`](../../railway.toml) (repo root) | trial credit | none (always on) | Recommended. Auto-detected from the repo root. |
| Fly.io  | `fly.toml`       | 3 shared VMs | ~1–2 s     | `flyctl deploy` from this dir. |
| Render  | `render.yaml`    | 1 web svc    | ~10–30 s   | Blueprint deploy from the dashboard. Sleeps after 15 min idle. |

All reuse the repo-root [Dockerfile](../../Dockerfile), which defaults to the
`public` profile and binds to the host-provided `$PORT`.

## Railway

1. *New Project → Deploy from GitHub repo* → pick this repo. Railway finds
   `railway.toml` and builds the root `Dockerfile`; the `/healthz` check gates
   each deploy.
2. *Variables*: set `GIGASEAL_SECRET_KEY` to a random value
   (`openssl rand -hex 32`). Without it session cookies reset on every deploy.
3. *Settings → Networking → Generate Domain*.

Keep **one replica** and don't raise gunicorn workers: running jobs and their
results live in the single process's memory. Storage is the ephemeral
container disk — uploads and results are pruned after
`GIGASEAL_SESSION_TTL_H` (1 h) and lost on redeploy, which is intended for a
public demo. A Railway volume isn't needed.

Optional variables:

| Variable | Default | Meaning |
|---|---|---|
| `GIGASEAL_WEB_PROFILE` | `public` | `lab` lifts caps (see `deploy/lab`). |
| `GIGASEAL_SESSION_TTL_H` | `1` | Hours before idle uploads / results are deleted. |
| `GIGASEAL_TRUST_PROXY` | `1` (public) | Reverse-proxy hops to trust for client IP (rate limiting). |
| `WEB_THREADS` | `8` | gunicorn threads in the single worker. |
| `GIGASEAL_DEMO_DIR` | `/app/data` | Folder copied by “load demo data”. |
| `GIGASEAL_ALLOW_DANDI` | `1` | `0` hides the “import from DANDI” box and its `/api/dandi/*` routes. |
| `GIGASEAL_DANDI_API_URL` | `https://api.dandiarchive.org/api` | DANDI API base (e.g. the sandbox instance). |
| `GIGASEAL_DANDI_MAX_CONCURRENT` | `2` | Simultaneous DANDI downloads; more get HTTP 429. |

## Defense layers (all enabled by `PROFILE=public`)

1. **Session quota** — 5 files × 50 MB enforced in [`session.py`](../../gigaseal/webViz/analysis_web/session.py).
2. **Concurrency cap** — 2 simultaneous jobs ([`jobs.py`](../../gigaseal/webViz/analysis_web/jobs.py)); finished jobs expire with the session TTL.
3. **Rate limit** — 20 req/min/session on upload / job-submit / DANDI routes via `flask-limiter`.
4. **DANDI import** ([`dandi.py`](../../gigaseal/webViz/analysis_web/dandi.py)) — the server never
   fetches a user-supplied URL: links are parsed into validated DANDI ids and every request is
   built against the DANDI API; downloads only go to the `dandiarchive` S3 bucket. Size and
   file-count quotas are checked before downloading, and imported files must contain readable
   icephys sweeps. The host needs outbound HTTPS to `api.dandiarchive.org` and
   `dandiarchive.s3.amazonaws.com`.

## Smoke-test locally before deploying

```bash
docker build -t gigaseal-web .
docker run --rm -p 8000:8000 -e GIGASEAL_SECRET_KEY=dev gigaseal-web
# open http://localhost:8000, click "load demo data", pick a preset, "run all files"
# DANDI: paste 000020 into "import public data from DANDI", fetch, add a file
```
