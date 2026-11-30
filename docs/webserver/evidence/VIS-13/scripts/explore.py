"""Exploration: signals of wrongness for short-name-only matches, on the audit-wrong set and the reviewer's correct set."""
import json, re, sys, collections
sys.path.insert(0, "C:/t/vis13/src")
from t2pw.pwml.writer import _same_compound_name
k = lambda s: re.sub(r"[\W_]+", "", str(s or "").casefold())
rows = json.load(open("C:/t/vis13-work/r1/all_compounds.json", encoding="utf-8"))
by = {int(r["id"]): r for r in rows}
cur = set(json.load(open("C:/t/vis13-work/r1/curated_ids.json")))
ns = set(json.load(open("C:/t/vis13/data/pathbank_short_names.json"))["not_synonym"])
syn_ix, short_ix = collections.defaultdict(set), collections.defaultdict(set)
for r in rows:
    i = int(r["id"])
    for n in [r["name"]] + str(r["synonyms"] or "").split(";"):
        if k(n): syn_ix[k(n)].add(i)
    if k(r["short_name"]): short_ix[k(r["short_name"])].add(i)
def names(i):
    r = by[i]; return [r["name"]] + [s for s in str(r["synonyms"] or "").split(";") if s.strip()]
def same(i, j):
    a, b = by[i], by[j]
    for f in ("hmdb_id", "kegg_id", "chebi_id", "moldb_inchikey"):
        if a[f] and b[f] and a[f].strip() and a[f].strip().upper() == b[f].strip().upper(): return True
    return any(_same_compound_name(x, y) for x in names(i)[:1] + names(i) for y in names(j))
def sig(a, p):
    ka = k(a)
    others_syn = {q for q in syn_ix.get(ka, ()) if q != p}
    others_short = {q for q in short_ix.get(ka, ()) if q != p}
    d_syn = [q for q in others_syn if not same(p, q)]
    d_short = [q for q in others_short if not same(p, q)]
    return {"curated": p in cur, "ns": p in ns, "diff_syn": [(q, by[q]["name"][:30]) for q in d_syn][:3], "n_diff_syn": len(d_syn), "n_diff_short": len(d_short)}
WRONG = [("MK", 15980), ("Mg2", 58034), ("UMP", 41234), ("SAM", 14804), ("Pi", 629), ("KG", 6344), ("CDG", 15706)]
RIGHT = [("Gln", 500), ("Pro", 106), ("Man", 111), ("S1P", 188), ("aKG", 134), ("ACP", 104621), ("Arg", 281137), ("Orn", 108676), ("cAMP", 284410), ("CoA", 112813), ("CoA", 112818), ("PRPP", 108758), ("H+", 109267)]
for lab, S in (("WRONG", WRONG), ("RIGHT", RIGHT)):
    for a, p in S: print(lab, a, p, by[p]["name"][:40], sig(a, p))
