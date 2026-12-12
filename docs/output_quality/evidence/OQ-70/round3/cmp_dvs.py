import json, sys
sys.stdout.reconfigure(encoding="utf-8")
a = json.load(open("C:/t/vis-runs/scratch/oq/OQ-70/r3/dvs_int.json", encoding="utf-8"))
b = json.load(open("C:/t/vis-runs/scratch/oq/OQ-70/r3/dvs_OQ-70.json", encoding="utf-8"))
for slug in a:
    sa = {(f["where"], f["detail"]) for f in a[slug]["findings"]}
    sb = {(f["where"], f["detail"]) for f in b[slug]["findings"]}
    print("==", slug, "base", len(sa), "head", len(sb), "only base", len(sa - sb), "only head", len(sb - sa))
    for w, d in sorted(sa - sb)[:6]: print("  BASE-ONLY", w[:50], "|", d[:230])
    for w, d in sorted(sb - sa)[:14]: print("  HEAD-ONLY", w[:50], "|", d[:230])
