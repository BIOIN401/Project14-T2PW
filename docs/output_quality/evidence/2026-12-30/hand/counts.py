"""Batch counts by code only. Title answer: the page's own (summary.json). The rest: count.py's functions."""
import json, re, sys
from pathlib import Path
src = open("C:/t/slimfetch/j307/count.py", encoding="utf-8").read().split("\nres = {}")[0]
exec(src)
D, out = Path(f"C:/t/plant50/ideas/{sys.argv[1]}"), Path(sys.argv[3])
L, tot = [], Counter()
for row in open(sys.argv[2], encoding="utf-8").read().split("\n"):
    if not row.strip(): continue
    n, _, name, _ = row.split("|")
    log = D / f"{n}.log"
    if not log.exists(): tot["not run"] += 1; continue
    m = re.findall(r"cost in credits ([0-9.e-]+)", log.read_text(encoding="utf-8", errors="replace"))
    c = float(m[-1]) if m else 0.0; tot["cost"] += c; tot["run"] += 1
    s = D / "runs" / n / "summary.json"; p = s.parent / "pathway.json"
    if not s.exists(): tot["no summary"] += 1; L.append(f"| {n} | {name} | no result |  |  |  |  |  |  |  | {c:.4f} |"); continue
    s = json.loads(s.read_text(encoding="utf-8")); st = s["status"]; tot["status " + st] += 1
    if not p.exists(): L.append(f"| {n} | {name} | {st} |  |  |  |  |  |  |  | {c:.4f} |"); continue
    r = one(p); t = s.get("title_molecule") or "-"
    tot["solid"] += r["solid"]; tot["faded"] += r["faded"]; tot["title " + t] += 1; tot["repeats"] += r["repeats"]; tot["noplace"] += r["noplace"]
    tot["has solid"] += r["solid"] > 0; tot["one piece"] += r["solid"] > 0 and r["pieces"] == 1; tot["more pieces"] += r["pieces"] > 1
    tot["with repeat"] += r["repeats"] > 0; tot["with noplace"] += r["noplace"] > 0; tot["no paper"] += not r["papers"]
    tot["title yes, one piece, no repeat"] += t == "yes" and r["pieces"] == 1 and not r["repeats"]
    L.append(f"| {n} | {name} | {st} | {r['solid']} | {r['faded']} | {t} | {r['pieces']} | {r['repeats']} | {r['noplace']} | {r['papers']} | {c:.4f} |")
head = "| Row | Pathway | Status | Confirmed | Faded | Title molecule made | Pieces | Repeats | No place | Papers | Cost $ |\n|" + "---|" * 11 + "\n"
out.write_text(head + "\n".join(L) + "\n", encoding="utf-8")
for k, v in sorted(tot.items()): print(f"{k}: {v:.4f}" if k == "cost" else f"{k}: {v}")
