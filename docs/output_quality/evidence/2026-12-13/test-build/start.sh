#!/usr/bin/env bash
# Test build: starts the web server and its worker on 127.0.0.1:8811 with its own data dir.
# Run it in a terminal and leave the window open.
# Stop it with stop.sh from a second window.
set -u
R=C:/t/oq/F4
G=C:/t/vis-runs/test-build/glue
D=C:/t/vis-runs/test-build/data
PY=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe
BR=$R/docs/pwml_recovery_sprint/evidence/bounded_run.py
PORT=8811

if [ -s "$D/pids" ]; then
  echo "already started (pids: $(tr '\n' ' ' < "$D/pids")); run stop.sh first" >&2
  exit 1
fi
mkdir -p "$D/logs" "$D/work"
[ -s "$D/rate_key_secret" ] || head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$D/rate_key_secret"

export PYTHONPATH="$R/src;$G" PYTHONUTF8=1
# The primary checkout's .env, by PATH only (no copy, never read here): $G/sitecustomize.py points every
# dotenv.load_dotenv(".../.env") in the server and worker processes at this file.
export T2PW_ENV_FILE=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.env
export T2PW_DB="$D/jobs.sqlite" T2PW_WORK_ROOT="$D/work"
export T2PW_RATE_KEY_SECRET="$(cat "$D/rate_key_secret")"
export T2PW_RATE_LIMIT=${T2PW_RATE_LIMIT:-50} T2PW_MAX_QUEUED=${T2PW_MAX_QUEUED:-20}
export T2PW_EXTRACTION_DRAWS=${T2PW_EXTRACTION_DRAWS:-3}
export T2PW_LLM_MODEL=${T2PW_LLM_MODEL:-google/gemma-4-31b-it}
export T2PW_REACTION_VERIFIER=1
export T2PW_RHEA_ANCHORING=1   # match steps to Rhea and complete them
export T2PW_POSSIBLE_STEPS=1   # F11: ask stage 1 to mark steps the paper calls unclear (drawn dashed, kept out of the SBML)
unset T2PW_COMPARTMENT_GAPS T2PW_SOURCE_ROUTER
export T2PW_CONSOLIDATION=1   # F12: merge duplicate steps
export T2PW_NCBI_FULLTEXT=1   # F13: NCBI PMC full text when Europe PMC fails
export T2PW_RHEA_EXPANSION=1  # F19: expand lumped steps into Rhea's own steps
export T2PW_ID_REJECT=1       # F24: an explicit reject-all from the id selector assigns no id
unset T2PW_INTERACTION_TYPING T2PW_VD18_SPAN_TEMPLATES T2PW_VERIFIER_GRANULARITY
export T2PW_KEEP_RAW_LLM=1
unset T2PW_AUDIT_NA_DECLARED T2PW_STAGE2_RESPECT_SCOPE
export T2PW_RESULT_RENDER=pathbank T2PW_STRUCTURE_CACHE="$D/structcache"
# The PathBank index and mirror of the main deployment are read-only inputs; point at them if they exist.
[ -f C:/t/t2pw-server-data/pathbank_index.sqlite ] && export T2PW_PATHBANK_INDEX=C:/t/t2pw-server-data/pathbank_index.sqlite
[ -d C:/t/t2pw-server-data/pathbank-mirror ] && export T2PW_PATHBANK_FILES=C:/t/t2pw-server-data/pathbank-mirror
cd "$R"
stamp=$(date +%Y%m%d-%H%M%S)

"$PY" "$BR" --timeout 86400 --label testbuild-web-uvicorn --json "$D/logs/uvicorn-$stamp.bounded.json" -- \
  "$PY" -m uvicorn --factory t2pw_deploy:create_app --host 127.0.0.1 --port "$PORT" \
  > "$D/logs/uvicorn-$stamp.log" 2>&1 &
cat /proc/$!/winpid > "$D/pids"

"$PY" "$BR" --timeout 86400 --label testbuild-web-worker --json "$D/logs/worker-$stamp.bounded.json" -- \
  "$PY" -m t2pw.web.worker --db "$T2PW_DB" --work-root "$T2PW_WORK_ROOT" \
  --run-fn t2pw_deploy:run_pathway --poll 5 \
  > "$D/logs/worker-$stamp.log" 2>&1 &
cat /proc/$!/winpid >> "$D/pids"

echo "started: http://127.0.0.1:$PORT  pids $(tr '\n' ' ' < "$D/pids") logs $D/logs/*-$stamp.*"
wait
echo "stopped at $(date)"
rm -f "$D/pids"
