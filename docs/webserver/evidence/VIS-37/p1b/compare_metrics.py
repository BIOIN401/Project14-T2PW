"""compare_metrics.py <base json> <adapter json> <out md>: per pathway x style, base (PWML IR drawing) vs adapter drawing."""
import json
import sys
from pathlib import Path

b, a = (json.loads(Path(p).read_text(encoding="utf-8")) for p in sys.argv[1:3])
outp = Path(sys.argv[3])
KEYS = ("crossings", "backward_products", "node_overlaps", "W", "H", "layout_score")
rows = ["| pathway | style | crossings | backward | overlaps | W | H | score | selfcheck | verdict |", "|---|---|---|---|---|---|---|---|---|---|"]
tally = {"better": 0, "same": 0, "worse": 0}
worse = []
for s in b:
    for name in ("auto", "bands", "cell", "spine"):
        x, y = b[s]["styles"][name], a[s]["styles"][name]
        if "error" in x or "error" in y:
            rows.append("| %s | %s | ERROR base=%s adapter=%s |||||||| |" % (s, name, x.get("error"), y.get("error")))
            continue
        cells, bad, good = [], 0, 0
        for k in KEYS:
            cells.append("%s -> %s" % (x[k], y[k]) if x[k] != y[k] else str(x[k]))
            if k in ("crossings", "backward_products", "node_overlaps", "layout_score") and x[k] is not None and y[k] is not None:
                bad += y[k] > x[k] * 1.0 + (0.5 if k == "layout_score" else 0)
                good += y[k] < x[k] - (0.5 if k == "layout_score" else 0)
        sc = "ok" if y["selfcheck_ok"] else "BAD"
        if x["selfcheck_ok"] != y["selfcheck_ok"]:
            sc = "%s -> %s" % ("ok" if x["selfcheck_ok"] else "BAD", sc)
        v = "worse" if bad > good else "better" if good > bad else "same"
        if bad and good:
            v = "mixed(%d worse, %d better)" % (bad, good)
        tally["worse" if v.startswith(("worse", "mixed")) and bad >= good else "better" if good > bad else "same"] += 1
        if v.startswith(("worse", "mixed")):
            worse.append((s, name, v))
        rows.append("| %s | %s | %s | %s |" % (s, name, " | ".join(cells), sc + " | " + v))
out = ["tally over %d cells: %s" % (sum(tally.values()), tally), ""] + rows + [""] + ["worse or mixed: %s" % worse]
outp.write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out[:1]) + "\n" + "\n".join(str(w) for w in worse))
