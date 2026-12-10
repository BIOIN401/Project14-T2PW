"""Fetch raw responses and save them unchanged: fetch.py <queries.json> <outdir>.

queries.json is a list of {"key": str, "url": str, "params": {..}, "ext": "tsv"|"json"}.
Each response body is written to <outdir>/<key>.<ext>; <outdir>/_index.tsv logs key, status, bytes, final URL.
Stdlib only. Used for the Rhea REST service (https://www.rhea-db.org/rhea) and the OLS4 ChEBI search.
"""
import json
import pathlib
import sys
import time
import urllib.parse
import urllib.request

MAX_BYTES = 8_000_000
HEAD = {"User-Agent": "reference-answer-builder/1.0", "Accept": "*/*"}

queries = json.load(open(sys.argv[1], encoding="utf-8"))
out = pathlib.Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
rows = []
for item in queries:
    key = item["key"]
    url = item["url"]
    if item.get("params"):
        url += "?" + urllib.parse.urlencode(item["params"])
    status, body = "error", b""
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=HEAD)
            with urllib.request.urlopen(req, timeout=60) as r:
                status, body = str(r.status), r.read(MAX_BYTES + 1)
            break
        except Exception as e:  # keep going; the index records the failure
            status = f"error:{type(e).__name__}:{e}"
            time.sleep(2)
    if len(body) > MAX_BYTES:
        status += ":TRUNCATED"
        body = body[:MAX_BYTES]
    if body:
        (out / f"{key}.{item.get('ext', 'tsv')}").write_bytes(body)
    rows.append(f"{key}\t{status}\t{len(body)}\t{url}")
    print(rows[-1], flush=True)
    time.sleep(0.5)
with open(out / "_index.tsv", "a", encoding="utf-8") as f:
    f.write("\n".join(rows) + "\n")
