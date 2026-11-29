# W9K: portable Docker deploy kit (RESULT, PARTIAL)

Status: kit written, image builds, unit test passes. Live container check and the Linux stop-path proof are NOT yet run:
the machine has 1-3 GB free RAM (Docker's vmmemWSL holds 4.7 GB; kernel-zombie leak, see memory notes), below the 4 GB floor
that `queue.sh` enforces, so the queued job `w9k-live` never started (no rule was bypassed).

## Done
- `deploy/docker/{Dockerfile,compose.yaml,Caddyfile,t2pw_container.py,bundle_data.sh}`, `.dockerignore`, `docs/webserver/DEPLOY.md`.
- Image `t2pw-web:latest` built through the queue: BW_EXIT=0, 51.6 s, 773 MB, 0 survivors. Python 3.13-slim, requirements minus streamlit/pytest/ruff, non-root uid 10001.
- `tests/test_web_container_glue.py`: 1 passed.
- Ready to run, not yet run: `docs/webserver/evidence/W9K/live_check.sh` (port 8890, project `t2pw-w9k`, scratch data `C:/t/w9k-data`, dummy env) and `sleeper_runfn.py` (stop-path run-fn, mount with `T2PW_RUN_FN`).

## Notes
- `run_pathway` in the container is the real `t2pw.service.pathway.run_pathway` re-exported; the worker already runs it in its own process group, so no wrapper or heavy lock.
- The image carries tracked `data/` caches (they are written at runtime inside the container and lost on rebuild) and `reference/PW000001.pwml`, `PW012926.pwml` (read by export).
- Data bundle chown to uid 10001 is required on the host (in DEPLOY.md).

## Open questions
1. Bake the PathBank bundle (~200 MB) into the image? Pro: one artifact. Con: image rebuild per data refresh, larger pushes. Current: bind-mounted.
2. Host size: 4 vCPU / 8 GB recommended (one job at a time). 16 GB if two workers are ever wanted (needs a per-worker lock decision; the kit assumes one).
3. No GPU is needed (all LLM calls via OpenRouter).
4. Certificates: Caddy needs ports 80/443 open and DNS set before first start; a university firewall may require IT to open them.
