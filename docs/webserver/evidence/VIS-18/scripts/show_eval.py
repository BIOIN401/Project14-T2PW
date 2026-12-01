"""Print eval18 rows: refused right/doubtful (stored mode) and bucket records missed by the signature."""
import json, sys
rows = json.load(open(sys.argv[1], encoding="utf-8"))
mode = sys.argv[2] if len(sys.argv) > 2 else "stored"
seen = set()
for x in rows:
    if x["sig"] and not x[mode] and x["verdict"] != "wrong":
        k = (x["name"], x["pid"])
        if k in seen:
            continue
        seen.add(k)
        print(x["verdict"], "|", x["name"], "->", x["pid"], x["cand"], "| rec", x["rec_ids"], "| cand", x["cand_ids"], "| syn", x["syn"][:4], "|", x["order_step"], "| newrun", x["newrun"])
print("-- bucket, not signature (non-novel):")
for x in rows:
    if x["bucket"] and not x["sig"]:
        print(x["file"], x["i"], x["name"], x["pid"])
