#!/usr/bin/env bash
# W9K Linux stop-path proof (sleeper run-fn). Runs inside the queue.
export MSYS_NO_PATHCONV=1 T2PW_DATA=C:/t/w9k-data T2PW_ENV_FILE=C:/t/w9k-data/dummy.env T2PW_HTTP_PORT=8890 T2PW_HTTPS_PORT=8453 COMPOSE_PROJECT_NAME=t2pw-w9k
cd C:/t/ws-w9k
E=docs/webserver/evidence/W9K
C="docker compose -f deploy/docker/compose.yaml -f $E/compose.sleeper.yaml"
W=t2pw-w9k-worker-1
P="python /app/deploy/docker/probe.py"
$C down 2>&1 | tail -3
[ -d deploy/docker/sleeper_runfn.py ] && rmdir deploy/docker/sleeper_runfn.py
rm -rf C:/t/w9k-data/jobs.sqlite* C:/t/w9k-data/work C:/t/w9k-data/sleeper.pids
$C up -d 2>&1 | tail -3
docker cp $E/probe.py $W:/app/deploy/docker/probe.py
for i in $(seq 1 30); do curl -s -o /dev/null http://localhost:8890/ && break; sleep 2; done
echo "--- submit"; curl -s -i -X POST http://localhost:8890/search/run -d kind=name -d "name=Sleep test" -d "organism_1=Homo sapiens" | grep -i "^HTTP\|location"
for i in $(seq 1 30); do docker exec $W test -s /data/sleeper.pids && break; sleep 2; done
CH=$(docker exec $W $P pids | cut -d' ' -f1); GC=$(docker exec $W $P pids | cut -d' ' -f2)
WP=$(docker exec $W $P ppid $CH)
echo "worker=$WP child=$CH grandchild=$GC"; docker exec $W $P alive $WP $CH $GC
echo "--- A: SIGTERM to the worker (what docker stop sends)"
docker exec $W $P kill TERM $WP; sleep 3
docker exec $W $P alive $WP $CH $GC
docker exec $W $P jobs
docker logs $W 2>&1 | grep -c WORKER_EXITED
echo "--- restart worker (recover_running)"; docker exec $W rm -f /data/sleeper.pids; $C restart worker 2>&1 | tail -1
for i in $(seq 1 30); do docker exec $W test -s /data/sleeper.pids && break; sleep 2; done; sleep 5
docker exec $W $P jobs
CH=$(docker exec $W $P pids | cut -d' ' -f1); GC=$(docker exec $W $P pids | cut -d' ' -f2); WP=$(docker exec $W $P ppid $CH)
echo "attempt 2: worker=$WP child=$CH grandchild=$GC"; docker exec $W $P alive $WP $CH $GC
echo "--- B: SIGKILL to the worker (crash)"
docker exec $W $P kill KILL $WP; sleep 3
docker exec $W $P alive $WP $CH $GC
docker exec $W $P sleepers
echo "--- final state"; docker exec $W $P jobs
