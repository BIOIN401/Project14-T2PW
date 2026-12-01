"""VIS-16 audit table: every reviewed row with its verdict. usage: audit_tsv.py ROWS.json VERDICTS.json OUT.tsv"""
import json, sys
rows = {r["id"]: r for r in json.load(open(sys.argv[1], encoding="utf-8"))}
V = json.load(open(sys.argv[2], encoding="utf-8"))
allc = {int(r["id"]): r for r in json.load(open("C:/t/vis13-work/r1/all_compounds.json", encoding="utf-8"))}
D = json.load(open("C:/t/vis16/data/pathbank_short_names.json", encoding="utf-8"))
L = {n: set(D[n]) for n in ("not_synonym", "owned", "shared", "curated")}
with open(sys.argv[3], "w", encoding="utf-8", newline="\n") as f:
    f.write("pathbank_id\tshort_name\tname\tcurated\towned\tshared\tset\tverdict\twhy\towners (name/synonym = short)\tsharers (same short name)\n")
    for i in sorted(V, key=int):
        pid = int(i); r = allc[pid]; a = rows.get(pid, {})
        comp = lambda xs: "; ".join(f'{x["id"]}:{x["name"]}' for x in xs)
        f.write("\t".join(str(x) for x in [pid, r["short_name"], r["name"].strip(), pid in L["curated"], pid in L["owned"], pid in L["shared"],
                                             "260" if V[i]["in_260"] else "probe", V[i]["verdict"], V[i]["why"],
                                             comp(a.get("owners", [])), comp(a.get("sharers", []))]) + "\n")
print(len(V))
