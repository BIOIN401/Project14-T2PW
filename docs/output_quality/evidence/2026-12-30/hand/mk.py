"""t309 rows.txt, the next 10 names: rule of C:/t/plant100/mk2.py, continued. Extra exclusion lists: plant2.txt and Arabidopsis rows of the later small sets.
Held-out names are compared in memory only; nothing but counts is printed about what was left out."""
import csv, os, re
src = open("C:/t/plant100/mk2.py", encoding="utf-8").read()
ns = {}
rows = list(csv.DictReader(open("C:/Users/Angad/Downloads/D_request_primary_pathways.csv", encoding="utf-8-sig")))
exec("import re\n" + "\n".join(l for l in src.splitlines() if l.startswith(("strip =", "norm ="))), ns); norm = ns["norm"]
F = ["C:/t/plant100/plant100.txt", "C:/t/plant100/plant2.txt", "C:/t/plant50/plant50.txt"] + [f"C:/t/fast/{f}.txt" for f in ("plant100", "fast12", "base24", "hold10", "fresh24", "dev24")]
assert all(map(os.path.exists, F))
have = {norm(l.split("|")[2]) for f in F for l in open(f, encoding="utf-8") if l.count("|") >= 3}
small = {norm(l.split("|")[2]) for f in ("set32", "live215", "j218") for l in open(f"C:/t/fast/{f}.txt", encoding="utf-8") if l.count("|") >= 3 and "Arabidopsis" in l}
y = list(csv.DictReader(open("C:/t/slimfetch/j98/names.csv", encoding="utf-8-sig")))
hc = next(c for c in y[0] if {r[c].strip() for r in y} == {"X", "Y"}); nc = next(c for c in y[0] if "name" in c.lower())
Y = {norm(r[nc]) for r in y if r[hc].strip() == "Y"}
out, nY, dup, ns_, skip = [], 0, 0, 0, 0
for i, r in enumerate(rows):
    if i < 251 or "not in arabidopsis" in r["arabidopsis_now"].casefold(): skip += 1; continue
    k = {norm(r["compound"]), norm(r["requested_pathway"])}
    if k & Y: nY += 1; continue
    if k & have: dup += 1; continue
    if k & small: ns_ += 1; continue
    have |= k
    out.append((f"h_{i + 1}", re.sub(r"^([LD]|\([RS]\))-", "", r["compound"]) + " biosynthesis"))
print("rows", len(rows), "| half Y", nY, "| in a set, held out or repeated", dup, "| in a later small set", ns_, "| usable", len(out))

assert not any("|" in m for _, m in out)
open("C:/t/plant50/night/rows.txt", "w", encoding="utf-8", newline="\n").write("".join(f"{n}||{m}|Arabidopsis thaliana\n" for n, m in out))
print("skipped", skip)
from collections import Counter; print(Counter(r["arabidopsis_now"][:60] for r in rows[251:]).most_common(8))
