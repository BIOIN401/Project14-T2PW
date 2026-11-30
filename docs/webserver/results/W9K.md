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

## Review fixes (review of a2787c3a: CHANGES_REQUESTED)
PO answers: the PO picks host and size; the PathBank bundle stays bind-mounted (open question 1 closed).
- F1: `T2PW_BASE_URL` removed from compose `environment:`; it lives only in the secrets file (DEPLOY.md says so). Shown: both containers print the env-file value.
- F2: one trust layer. uvicorn accepts `X-Forwarded-For` only from caddy's pinned address `172.29.88.2` (network `t2pw`, subnet `172.29.88.0/24`, dynamic addresses from `.128/25` after a first attempt let `web` grab `.2`); the app trusts nothing (`T2PW_TRUSTED_PROXIES` empty); no `"*"`. Spoof test through Caddy with `X-Forwarded-For: 1.2.3.4`, `X-Real-IP: 5.6.7.8`: Caddy logged the incoming spoofed headers, the web access log shows only `172.29.88.128`; count of `1.2.3.4` in the web log is 0. DEPLOY.md section 5 has the go-live check (public IPv4 and IPv6 in the web and caddy logs, userland-proxy/ipv6 options, no AAAA until verified).
  Limit of this test: on Docker Desktop every client reaches Caddy as the NAT gateway (`172.29.88.128`), so the real-public-IP half of the check can only be done on the Linux host. That is why it is a go-live step, not a claim.
- F3: Caddy `max_size 64MiB` (app cap 61 MiB).
- F4: json-file log rotation 10m x 5; `cap_drop: [ALL]` (Caddy adds only `NET_BIND_SERVICE`); `no-new-privileges`; memory `web` 1 GB, `worker` 4 GB (`T2PW_WORKER_MEM`), an ASSUMPTION (no measured job peak). Shown by `docker inspect` in live_check.log. The stop-path proof was re-run under the hardened config: same result (SIGTERM and SIGKILL both leave 0 processes; attempt re-queued after restart).
- F5: `T2PW_DATA` is `${T2PW_DATA:?...}`.
- F6: live_check.sh saves the `/search?q=TCA+cycle` body; the log counts 5 x `PW000779` and the title "TCA Cycle (PathBank)" (body kept as `search_tca.html`).
- F7: DEPLOY.md wording: an interrupted job is re-queued when the worker next starts; the "mark it failed" advice is gone.
- F8: Dockerfile copies an allow-list: `enrichment_cache.json`, `id_mapping_cache.json`, `pathwhiz_id_db.json`, `pwc_id_skip.json`, `webserver/organisms.json`. Secrets split not done (web and worker share one env file).
- Oddity: one live run printed `diagram 200 image/svg+xml 0`; a re-check right after returned 558,977 bytes (`diagram_recheck.txt`) and two later curls matched. Not reproduced; cause unknown (suspect the first request after startup).
- Process slips: a stray stdin `python3 -` in one of my commands hung until I stopped it (no work lost); one `git commit -a` swept two docs files into a code commit, undone locally before pushing.

## Gate: suite2 at final head
`suite2.sh C:/t/ws-w9k w9k` through the queue on a clean tree at `ef7b0098`: SMOKE 511 passed; other chunks 2, 8, 4, 24, 8, 14, 6 passed, 370 passed / 1 skipped, 85 passed; no failures; BW_EXIT=0, 0 survivors (`evidence/W9K/suite2.log`). The earlier "not run" note is superseded.

## Review verdicts and merge (orchestrator, 2026-11-30)

- PO answers (2026-11-30): the PO picks the host and its size; the PathBank data bundle stays separate (bind-mounted).
- Independent security review (ws-reviewer, opus) on `a2787c3a`: **CHANGES_REQUESTED**. F1 (blocking) compose
  `environment:` blanked `T2PW_BASE_URL` from the env file (no job emails, host-less links); F2 (blocking) every client
  reached the app as the docker gateway, so all visitors would share one rate-limit key, and two trust layers were too
  wide; notes F3 Caddy 60MB < app cap, F4 no log rotation / cap_drop / no-new-privileges / memory limits, F5
  `T2PW_DATA` default, F6 search claim not in evidence, F7 runbook wording, F8 whole `data/` copied into the image.
- Fix round `8e661289`, `331585cb` (docs head `bd6aa71e`); re-review: **APPROVE WITH NOTES**. Single trust layer
  (uvicorn trusts only Caddy's pinned address; a spoofed X-Forwarded-For never reached the app); the real public client
  IP can only be proven on the Linux host (DEPLOY.md section 5, a go-live step). The one `diagram 200 ... 0` line was a
  test-script artifact (`MSYS_NO_PATHCONV` with `curl -o /dev/null`), not a product race: the mirror SVG is served as
  a static file and the PNG render is written to a temp file and renamed.
- Notes left open: N1 access logs keep client IPs and job URLs (the job URL is the user's credential) up to 50 MB per
  container: **PO question**, keep or drop per-request logs; N2 fixed network name `t2pw`; N3 one secrets file for
  web and worker, 4 GB worker cap unmeasured, SIGTERM leaves an item `running` until the worker restarts; N4 the
  live-check script's `MSYS_NO_PATHCONV`.
- Merged into `webserver/refactor` as `7891bda4` (`--no-ff`, branch head `bd6aa71e`) on top of the W11 merge
  `f8fab2d8`, in `C:/t/merge-w11`. Gates on the merge result, clean tree (`logs/merge-w9k.log`, script
  `logs/merge_w9k_inner.sh`): SMOKE 511, golden 2/8/4/24, equivalence 8/14/6, vision 370 + 1 skip, web 85, container
  glue 1; BW_EXIT 0, 0 survivors.
