"""VIS-16 step 1: list every curated PathBank row whose short name is not its own name/synonym and that is `owned`
(short name = a different compound's name/synonym) or `shared` (short name = a different row's short name).
For each: the row, and the competing rows (owners / sharers) as refresh_short_names.build() sees them.
Offline: the saved full compounds SELECT of VIS-13 (C:/t/vis13-work/r1/all_compounds.json). usage: audit_rows.py OUT.json"""
import json, re, sys, collections
sys.path.insert(0, "C:/t/vis16/src")
from t2pw.mapping.refresh_short_names import _key, _own_keys, _different

D = json.load(open("C:/t/vis16/data/pathbank_short_names.json", encoding="utf-8"))
NS, OWN, SHR, CUR = (set(D[n]) for n in ("not_synonym", "owned", "shared", "curated"))
rows = json.load(open("C:/t/vis13-work/r1/all_compounds.json", encoding="utf-8"))
by = {int(r["id"]): r for r in rows}
index = {True: (collections.defaultdict(list), collections.defaultdict(list)), False: (collections.defaultdict(list), collections.defaultdict(list))}
for row in rows:
    for charged in (True, False):
        bn, bs = index[charged]
        for k in _own_keys(row, charged):
            bn[k].append(row)
        if _key(row.get("short_name"), charged):
            bs[_key(row.get("short_name"), charged)].append(row)

def brief(r):
    return {"id": int(r["id"]), "name": r["name"], "short": r["short_name"], "hmdb": r.get("hmdb_id"), "kegg": r.get("kegg_id"),
            "chebi": r.get("chebi_id"), "curated": int(r["id"]) in CUR}

out = []
for pid in sorted(CUR & NS & (OWN | SHR)):
    row = by[pid]
    charged = bool(re.search(r"[+-]\s*$", str(row.get("short_name"))))
    bn, bs = index[charged]
    k = _key(row.get("short_name"), charged)
    owners = [brief(o) for o in bn.get(k, []) if int(o["id"]) != pid and _different(row, o)]
    sharers = [brief(o) for o in bs.get(k, []) if int(o["id"]) != pid and _different(row, o)]
    syn = [s for s in str(row.get("synonyms") or "").split(";") if s][:6]
    out.append({**brief(row), "owned": pid in OWN, "shared": pid in SHR, "synonyms_head": syn,
                "owners": owners[:8], "n_owners": len(owners), "sharers": sharers[:8], "n_sharers": len(sharers)})
print("rows", len(out), "owned", sum(o["owned"] for o in out), "shared", sum(o["shared"] for o in out),
      "both", sum(o["owned"] and o["shared"] for o in out))
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
