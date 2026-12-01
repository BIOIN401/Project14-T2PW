"""VIS-18 review round 1: eval18 with the reviewed rows DISABLED (rules alone) and ENABLED, on the same 83 fallback
records of the VIS-13 audit. usage: eval18b.py OUT.json"""
import collections, json, os, sys
sys.path.insert(0, os.environ.get("T18SRC", "C:/t/vis18/src"))
from pathlib import Path
from t2pw.mapping import compound_confirm as cc

rows = json.load(open("C:/t/vis18-work/eval5.json", encoding="utf-8"))  # eval18 rows (file, i, pid, verdict, sig)
irc, irs = "C:/t/vis17-work/replay/c17head/ir", "C:/t/vis17-work/show/head"
cache = {}
def rec_of(f, i):
    if f not in cache:
        p = (irc + "/" + f.split("/")[1] + ".pwml_ir.json") if f.startswith("corpus/") else (irs + "/" + f.split("/")[1] + "/pwml_ir.json")
        cache[f] = [r for r in json.load(open(p, encoding="utf-8"))["entities"]["compounds"] if isinstance(r, dict)]
    return cache[f][i]
out = {}
for mode in ("rules_only", "with_reviewed"):
    if mode == "rules_only":
        cc.CONFIRMATIONS_PATH = Path("C:/nonexistent/compound_confirmations.json")
    else:
        cc.CONFIRMATIONS_PATH = Path(os.environ.get("T18SRC", "C:/t/vis18/src")).parent / "data" / "compound_confirmations.json"
    cc.known_confirmations.cache_clear()
    t = collections.Counter(); res = []
    for x in rows:
        if not x["sig"]:
            continue
        rec = rec_of(x["file"], x["i"])
        cand = cc.fallback_candidate(rec, x["pid"])
        why = cc.confirm_candidate(rec, cand)
        t[(why or "REFUSED", x["verdict"])] += 1
        res.append({"file": x["file"], "name": x["name"], "pid": x["pid"], "cand": cand.get("name"), "verdict": x["verdict"], "why": why})
    out[mode] = res
    print("==", mode)
    for k in sorted(t):
        print(" ", k, t[k])
    for vv in ("right", "doubtful"):
        print("  refused", vv, sorted({(r["name"], r["cand"]) for r in res if not r["why"] and r["verdict"] == vv}))
    print("  kept wrong", sorted({(r["name"], r["cand"], r["why"]) for r in res if r["why"] and r["verdict"] == "wrong"}))
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
