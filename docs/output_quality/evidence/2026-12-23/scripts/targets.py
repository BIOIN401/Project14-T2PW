import json
from kg import *
from rows import rows, missed
R = rows(); out = []
for m in missed():
    if m["cause"] != "MAP": continue
    o = CODE[R[m["row"]][1]]; h, A, B = hits(m["gold_step"])
    g = [r for r, _ in h if gene(r, o)]
    out.append({**m, "rn": [r for r, _ in h], "gene": g, "A": sorted(A), "B": sorted(B)})
json.dump(out, open(S / "targets.json", "w"), indent=1)
print(len(out), "with a KEGG reaction", sum(bool(x["rn"]) for x in out), "with organism gene", sum(bool(x["gene"]) for x in out))
for x in out:
    if not x["gene"]: print(x["row"], x["step_index"], x["gold_step"][:130], "|", x["rn"][:6], "| in", x["A"][:3], "out", x["B"][:3])
