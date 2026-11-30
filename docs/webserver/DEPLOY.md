# T2PW web server: deploy runbook (Docker kit)

Kit: `deploy/docker/` (`Dockerfile`, `compose.yaml`, `Caddyfile`, `t2pw_container.py`, `bundle_data.sh`).
Three containers: `web` (uvicorn), `worker` (one process, one job at a time), `caddy` (reverse proxy, automatic HTTPS).
Going live on any Linux host with Docker: copy the data bundle, write the secrets file, `docker compose up -d`.

## 1. Host requirements

| item | value |
|---|---|
| OS | any Linux with Docker Engine 24+ and the compose plugin |
| RAM | 8 GB recommended (4 GB minimum); one pipeline job at a time |
| CPU | 2 vCPU or more; no GPU (all LLM work goes to OpenRouter) |
| Disk | 20 GB free: image ~1 GB, data bundle ~200 MB, plus ~5 MB per job in `work/` |
| Ports in | 80 and 443 (443 needed for HTTPS; port 80 also serves the certificate challenge) |
| Ports out | HTTPS to OpenRouter (`openrouter.ai`), NCBI (`eutils.ncbi.nlm.nih.gov`, `www.ncbi.nlm.nih.gov`), the structure-picture service, PubMed Central; SMTP port if job emails are wanted |
| DNS | an A/AAAA record for the public name pointing at the host, set before first start |
| DB | outbound access to the PathBank MySQL server, read-only user (ask the PO for host and credentials) |

## 2. The secrets file

A file on the host, OUTSIDE the repo, mode 600 (default path `/etc/t2pw/secrets.env`, override with `T2PW_ENV_FILE`).
Plain `NAME=value` lines, no quotes. Names only here:

| name | needed | meaning |
|---|---|---|
| `OPENROUTER_API_KEY` | yes | LLM key |
| `PATHBANK_DB_HOST`, `PATHBANK_DB_PORT`, `PATHBANK_DB_USER`, `PATHBANK_DB_PASSWORD`, `PATHBANK_DB_SCHEMA` | yes | read-only PathBank MySQL user (id resolution) |
| `NCBI_EMAIL` | yes | contact address NCBI asks for; `NCBI_API_KEY` optional (faster) |
| `T2PW_RATE_KEY_SECRET` | yes | 64 hex chars, `openssl rand -hex 32`; salts the per-IP rate-limit keys, keep it stable across restarts |
| `T2PW_BASE_URL` | yes | public URL, e.g. `https://t2pw.example.org` (used in links and emails). Set it ONLY here: compose passes the file through and does not set this name itself, so nothing overrides it |
| `T2PW_SMTP_HOST`, `T2PW_SMTP_PORT`, `T2PW_SMTP_USER`, `T2PW_SMTP_PASSWORD`, `T2PW_SMTP_FROM`, `T2PW_SMTP_STARTTLS` | optional | job-finished emails; unset host = no emails |

Host-side settings (shell or a `.env` file next to `compose.yaml`; these are not secrets):
`T2PW_DOMAIN` (public host name; unset = plain HTTP on :80), `T2PW_DATA` (data dir, REQUIRED: compose refuses to start without it),
`T2PW_ENV_FILE`, `T2PW_HTTP_PORT`, `T2PW_HTTPS_PORT`, `T2PW_RATE_LIMIT` (default 2 submissions per IP per 24 h),
`T2PW_MAX_QUEUED` (default 5 open items), `T2PW_LLM_MODEL`.

## 3. First start

```
git clone <repo> t2pw && cd t2pw && git checkout <release branch or tag>
# on the old machine:  deploy/docker/bundle_data.sh /path/to/server-data bundle.tar.gz   (scp it over)
sudo mkdir -p /srv/t2pw-data && sudo tar -C /srv/t2pw-data -xzf bundle.tar.gz
sudo chown -R 10001:10001 /srv/t2pw-data              # the containers run as uid 10001
sudo install -d -m 700 /etc/t2pw && sudoedit /etc/t2pw/secrets.env   # section 2
export T2PW_DATA=/srv/t2pw-data T2PW_DOMAIN=t2pw.example.org        # or put both in deploy/docker/.env
docker compose -f deploy/docker/compose.yaml up -d --build
curl -I https://t2pw.example.org/
```

The bundle holds `pathbank_index.sqlite`, `pathbank-mirror/` and `structcache/`. It never holds the jobs DB or any secret.
`jobs.sqlite`, `work/` are created on first start. Without the bundle the site runs but smart search and PathBank pictures are missing.

## 4. Daily operations

- Logs: `docker compose -f deploy/docker/compose.yaml logs -f web worker caddy` (each job's own files are in `$T2PW_DATA/work/<job>/`).
- Status: `docker compose -f deploy/docker/compose.yaml ps`. All services restart on crash and on reboot (`unless-stopped`).
- Stopping a job: `docker compose ... stop worker` kills the job's whole process group. The interrupted job is re-queued when the worker next starts (`docker compose ... start worker`; the retry policy decides how often). Until then the site still shows it as running. There is no per-job cancel yet.
- Update: `git pull && docker compose -f deploy/docker/compose.yaml up -d --build`. A running job is cut off by the worker restart and retried; pick a quiet moment.
- Rollback: `git checkout <previous tag>` and the same `up -d --build`. The jobs DB schema is only ever extended, so older code reads it.
- Backups: copy `$T2PW_DATA/jobs.sqlite` with `sqlite3 jobs.sqlite ".backup /backup/jobs.sqlite"` (safe while running) and, if wanted, `work/`. The index and mirror are re-creatable from the bundle. Back up the Caddy certificates volume `caddy_data` only to avoid re-issuing (rate limits apply).
- Disk: `work/` grows by job; prune old job directories on a schedule that matches the retention shown on the site.

## 5. Client address and go-live check (rate limit)

One trust layer: uvicorn (the `web` command) accepts `X-Forwarded-For` only from Caddy's pinned address `172.29.88.2` on the pinned compose network `t2pw` (`172.29.88.0/24`; change both together in `compose.yaml` if it clashes with a host network). Caddy ignores any client-supplied `X-Forwarded-For` and sends the peer it saw. The app itself trusts no proxy (`T2PW_TRUSTED_PROXIES` is empty), so the per-IP limit (`T2PW_RATE_LIMIT`, default 2 per 24 h) is keyed on the address uvicorn resolved. Never use `--forwarded-allow-ips "*"`.

If Docker hides the real client, every visitor shares one key and the limit blocks everybody after two submissions. Before announcing the URL:
1. From a machine outside the host, over IPv4 (and IPv6 if the domain has an AAAA record): `curl -s https://<domain>/about`.
2. `docker compose -f deploy/docker/compose.yaml logs --tail 5 web caddy`. The `web` access line must show your public address, and the `caddy` line `remote_ip`/`client_ip` too. A `172.x`/`10.x` address means the address is lost.
3. IPv6 over Docker's userland proxy is the usual culprit. Fix: enable `"ip6tables": true` and `"ipv6": true` in `/etc/docker/daemon.json` (or `"userland-proxy": false`), or publish no AAAA record until it is verified.
4. Spoof check: `curl -H 'X-Forwarded-For: 1.2.3.4' https://<domain>/about`; the `web` log line must show your own address, not 1.2.3.4.

## 6. Container hardening and limits

All containers drop every Linux capability (Caddy keeps only `NET_BIND_SERVICE`), set `no-new-privileges`, and rotate logs (10 MB x 5 files each). `web` is capped at 1 GB and `worker` at 4 GB (`T2PW_WORKER_MEM`): the 4 GB is an assumption, not a measured job peak. If the kernel kills a job for memory it ends as a crash and is retried; raise the cap if that appears in `docker compose logs worker`. Caddy accepts bodies up to 64 MiB, above the app's own 61 MiB cap, so the app's message is what a visitor sees.
