"""Context of corpus runs for judging SBML-only refusals: run dir, reactions mentioning the given compound names."""
import json, sys
idx, names = sys.argv[1], sys.argv[2:]
p = json.load(open("C:/t/vis18-work/ab/replay/c18head/sbml/%s.payload.json" % idx, encoding="utf-8"))
runs = [x for x in json.load(open("C:/t/ev-cm/runlist.json", encoding="utf-8")) if x["q"]]
print(runs[int(idx)]["dir"])
for r in (p.get("processes") or {}).get("reactions") or []:
    blob = json.dumps(r, ensure_ascii=False)
    if any(n in blob for n in names):
        print(" RX", [i if isinstance(i, str) else i.get("name") for i in r.get("inputs") or []], "->",
              [i if isinstance(i, str) else i.get("name") for i in r.get("outputs") or []], "|", r.get("enzyme") or r.get("name"))
for c in p["entities"]["compounds"]:
    if c.get("name") in names:
        print(" CMP", c.get("name"), {k: c.get(k) for k in ("kegg_id", "chebi_id", "hmdb_id", "synonyms", "aliases")})
