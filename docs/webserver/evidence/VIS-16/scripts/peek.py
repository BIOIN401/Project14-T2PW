"""Print rows by id or by short-name / name key from the saved compounds SELECT. usage: peek.py id|key ..."""
import json, re, sys
k = lambda s: re.sub(r"[\W_]+", "", str(s or "").casefold())
rows = json.load(open("C:/t/vis13-work/r1/all_compounds.json", encoding="utf-8"))
D = json.load(open("C:/t/vis16/data/pathbank_short_names.json", encoding="utf-8"))
L = {n: set(D[n]) for n in ("not_synonym", "owned", "shared", "curated")}
by = {int(r["id"]): r for r in rows}
def show(r, why=""):
    i = int(r["id"]); tags = "".join(t[0].upper() for t in L if i in L[t])
    syn = str(r.get("synonyms") or "")[:160]
    print(f'{why}{i} [{tags}] {r["name"]!r} short={r["short_name"]!r} hmdb={r.get("hmdb_id")} kegg={r.get("kegg_id")} chebi={r.get("chebi_id")} | {syn}'.encode("ascii", "replace").decode())
for a in sys.argv[1:]:
    if a.isdigit():
        show(by[int(a)]); continue
    ka = k(a)
    for r in rows:
        if k(r["short_name"]) == ka:
            show(r, "SHORT ")
    for r in rows:
        if k(r["name"]) == ka or ka in {k(s) for s in str(r.get("synonyms") or "").split(";")}:
            show(r, "NAME  ")
    print("--")
