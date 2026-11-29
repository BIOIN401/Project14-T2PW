# W9K: portable Docker deploy kit (RESULT)

Branch `ws/W9K-docker-kit`. Kit: `deploy/docker/` (Dockerfile, compose.yaml, Caddyfile, t2pw_container.py, bundle_data.sh),
`.dockerignore`, `docs/webserver/DEPLOY.md`, `tests/test_web_container_glue.py`. Nothing under `src/` or `deploy/local` changed.

## Numbers
- Image build (queued): BW_EXIT=0, 51.6 s, `t2pw-web` 773 MB, python:3.13-slim, requirements minus streamlit/pytest/ruff, uid 10001. Log: `evidence/W9K/build.log`.
- Glue test: 1 passed.
- Live stack (queued, project `t2pw-w9k`, port 8890, scratch data `C:/t/w9k-data`, dummy secrets file): `evidence/W9K/live_check.log`.
  `/` 200, `/help` 200, `/about` 200, `/examples` 200. `GET /search?q=TCA cycle` 200, page titled "TCA Cycle (PathBank)" with PW000779.
  `/pathbank/PW000779` 200 with `<img src=/pathbank/PW000779/diagram>`; the diagram returns 200 image/svg+xml, 558,977 bytes.
  `POST /search/run` (name + organism, no consent field) was accepted: 303 to `/job/<id>`. The request carried no cookies, so consent is evidently not required on that form.
  Browser-less curl; no email/LLM calls were made (dummy keys). BW_EXIT=0, 0 survivors.
- Linux stop path (queued, sleeper run-fn spawning a grandchild; `evidence/W9K/stop_path.log`): worker pid 7, child 14, grandchild 16, all alive.
  A) SIGTERM to the worker (what `docker stop` sends): worker, child and grandchild all gone within 3 s, container kept alive by the test wrapper. The item stays `running` in the DB (attempt 1 not finalised by the SIGTERM path).
  Restart: recovery marks attempt 1 `error/crash` ("the worker stopped while this item was running ... marked as a crash when the worker started again") and the retry policy re-queues it; attempt 2 starts (new child 8, grandchild 10).
  B) SIGKILL to the worker: worker, child and grandchild all gone within 3 s (the child's parent-watch kills its group), 0 sleeper processes; item stays `running` until the next worker start, as in A.
  BW_EXIT=0, 0 survivors. W3's POSIX kill path therefore works as designed.
- Teardown: `docker compose down -v` for project `t2pw-w9k`, image `t2pw-web` removed; no other containers touched.

## What failed / dead ends
- First stop-path run was void: the override's relative bind mount resolved against the first compose file, not the override, so Docker created an empty directory (removed) and the run-fn was never found (item correctly ended `error/crash` after 3 retries, which incidentally showed the retry cap). The slim image has no `kill` binary, so signals are sent with python (`probe.py`).
- The queue held the live job about 6 h behind free-RAM and other agents' locks; no rule was bypassed.

## Finding for the product owner
- After a SIGTERM the interrupted item remains `running` until the worker next starts, so a stopped worker shows a stale "running" job on the site until restart. Harmless for `compose restart/up`, visible if the worker stays down. Fixing it is a W3 change (src), out of scope here.

## Notes
- `run_pathway` in the container is the real `t2pw.service.pathway.run_pathway`; no wrapper, no heavy lock (one worker is the only heavy job).
- The image carries tracked `data/` caches (runtime writes are lost on rebuild) and `reference/PW000001.pwml`, `PW012926.pwml` (read by export). Host data dir must be `chown`ed to uid 10001.
- Not tested here: HTTPS issuance (needs a public domain and ports 80/443), real LLM/DB access, a real pipeline run in the container.

## Open questions
1. Bake the PathBank bundle (~200 MB) into the image? Pro: one artifact to ship. Con: rebuild and re-push per data refresh. Now: bind-mounted.
2. Host size: 4 vCPU / 8 GB recommended for one worker. Two workers would need a per-worker lock decision (the kit assumes one). No GPU needed.
3. Firewall: a university network may need IT to open 80/443 before Caddy can obtain certificates. Which host and domain?
4. Should the SIGTERM stale-`running` behaviour be fixed in W3 (finalise the item as crash on graceful stop)? Cost: a small src change plus tests; benefit: accurate status during planned worker downtime.

## Gate status (added at close)
`suite2.sh C:/t/ws-w9k w9k` was queued on the clean tree (head `322ac1bc`) at 05:16 and never started: free RAM stayed at 1-2 GB (floor 4 GB)
for about 3 hours. The queued chain was stopped by its own PIDs at 08:18; no lock was held. src, tests (existing) and deploy/local are
unchanged by this branch, so the suite result is expected to equal the base, but that is NOT proven. The reviewer/orchestrator must run
`suite2.sh` on the merge result before merging (merge gate 4).
