#!/usr/bin/env bash
# W9K live check: bring the stack up on port 8890 with scratch data and a dummy secrets file, curl it.
cd C:/t/ws-w9k
export T2PW_DATA=C:/t/w9k-data T2PW_ENV_FILE=C:/t/w9k-data/dummy.env T2PW_HTTP_PORT=8890 T2PW_HTTPS_PORT=8453
export COMPOSE_PROJECT_NAME=t2pw-w9k
C="docker compose -f deploy/docker/compose.yaml"
B=http://localhost:8890
O=C:/t/w9k-data/ev
$C up -d 2>&1 | tail -8
for i in $(seq 1 30); do curl -s -o /dev/null $B/ && break; sleep 2; done
$C ps
for p in / /help /about /examples; do echo "$p -> $(curl -s -o /dev/null -w '%{http_code}' $B$p)"; done
echo "--- smart search (GET /search?q=TCA cycle)"
curl -s -i "$B/search?q=TCA+cycle" | head -6
echo "--- pathbank page"
curl -s "$B/pathbank/PW000779" -o $O/pw779.html -w "%{http_code} %{size_download}\n"
curl -s "$B/pathbank/PW000779/diagram" -o $O/pw779.svg -w "diagram %{http_code} %{content_type} %{size_download}\n"
head -c 120 $O/pw779.svg; echo
echo "--- submit without consent"
curl -s -X POST $B/search/run -d kind=name -d "name=Glycolysis" -d "organism_1=Homo sapiens" -w "\nHTTP %{http_code}\n" -o $O/submit_refused.html
grep -io "consent[^<]*" $O/submit_refused.html | head -3
echo "--- logs"; $C logs --tail 12 web worker 2>&1 | tail -30
