#!/usr/bin/env bash
# W9K live check: bring the stack up on port 8890 with scratch data and a dummy secrets file, curl it.
export MSYS_NO_PATHCONV=1
cd C:/t/ws-w9k
export T2PW_DATA=C:/t/w9k-data T2PW_ENV_FILE=C:/t/w9k-data/dummy.env T2PW_HTTP_PORT=8890 T2PW_HTTPS_PORT=8453
export COMPOSE_PROJECT_NAME=t2pw-w9k
C="docker compose -f deploy/docker/compose.yaml"
B=http://localhost:8890
O=docs/webserver/evidence/W9K
rm -rf C:/t/w9k-data/jobs.sqlite* C:/t/w9k-data/work
$C up -d 2>&1 | tail -8
for i in $(seq 1 30); do curl -s -o /dev/null $B/ && break; sleep 2; done
$C ps
for p in / /help /about /examples; do echo "$p -> $(curl -s -o /dev/null -w '%{http_code}' $B$p)"; done
echo "--- smart search (GET /search?q=TCA cycle)"
curl -s "$B/search?q=TCA+cycle" -o $O/search_tca.html -w "%{http_code} %{size_download}\n"
grep -o "PW000779\|TCA Cycle (PathBank)" $O/search_tca.html | sort | uniq -c
echo "--- pathbank page"
curl -s "$B/pathbank/PW000779" -o $O/pw779.html -w "%{http_code} %{size_download}\n"
grep -o '<img class="figure__img"[^>]*>' $O/pw779.html
curl -s "$B/pathbank/PW000779/diagram" -o /dev/null -w "diagram %{http_code} %{content_type} %{size_download}\n"
echo "--- submit"
curl -s -X POST $B/search/run -d kind=name -d "name=Glycolysis" -d "organism_1=Homo sapiens" -o /dev/null -w "HTTP %{http_code} -> %{redirect_url}\n"
echo "--- F2: spoofed X-Forwarded-For through caddy"
curl -s -o /dev/null -H "X-Forwarded-For: 1.2.3.4" -H "X-Real-IP: 5.6.7.8" $B/about
docker logs t2pw-w9k-web-1 2>&1 | grep "GET /about" | tail -2
echo "spoofed address seen by the app: $(docker logs t2pw-w9k-web-1 2>&1 | grep -c '1\.2\.3\.4')"
echo "--- F1: T2PW_BASE_URL reaches the containers from the env file"
docker exec t2pw-w9k-web-1 printenv T2PW_BASE_URL; docker exec t2pw-w9k-worker-1 printenv T2PW_BASE_URL
echo "--- F4: hardening as applied"
docker inspect t2pw-w9k-web-1 t2pw-w9k-worker-1 t2pw-w9k-caddy-1 --format '{{.Name}} capdrop={{.HostConfig.CapDrop}} capadd={{.HostConfig.CapAdd}} secopt={{.HostConfig.SecurityOpt}} mem={{.HostConfig.Memory}} log={{.HostConfig.LogConfig.Type}}{{.HostConfig.LogConfig.Config}}'
docker network inspect t2pw --format '{{range .IPAM.Config}}subnet {{.Subnet}}{{end}}'
echo "--- caddy access log (last line)"; docker logs t2pw-w9k-caddy-1 2>&1 | grep '"request"' | tail -1 | cut -c1-400
echo "--- web logs"; $C logs --tail 8 web worker 2>&1 | tail -16
