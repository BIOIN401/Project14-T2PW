"""How many written pubchem-cid values are KEGG DBLINKS PubChem values (PubChem SUBSTANCE ids, SIDs) of the compound's
KEGG record, read from the run's final_mapped enrichment. usage: sid.py COLLECT.json DBROWS.json OUT.json"""
import json, sys, collections
rows = json.load(open(sys.argv[1], encoding="utf-8")); db = json.load(open(sys.argv[2], encoding="utf-8"))
dirs = {}
for line in open("C:/t/vis-pw8-work/replay/c12r/results.jsonl", encoding="utf-8"):
    r = json.loads(line); dirs["corpus/%s" % r["idx"]] = r["dir"]
for s in json.load(open("C:/t/vis-pw8-work/spec.json", encoding="utf-8")) + json.load(open("C:/t/vis-pw8-work/spec_item6.json", encoding="utf-8")):
    dirs["show/" + s["slug"]] = s["run_dir"]
cache = {}
def comps(f):
    if f not in cache:
        cache[f] = json.load(open(dirs[f] + "/final_mapped.json", encoding="utf-8"))["entities"]["compounds"]
    return cache[f]
out = []
c = collections.Counter()
for r in rows:
    pc = r["ids"].get("pubchem-cid")
    if not pc: continue
    fm = [x for x in comps(r["file"]) if isinstance(x, dict) and x.get("name") == r["ir_name"]]
    sids = set()
    for x in fm:
        e = ((x.get("enrichment") or {}).get("compound") or {})
        k = (e.get("kegg") or {}).get("cross_references") or {}
        if k.get("pubchem_id"): sids.add(str(k["pubchem_id"]))
    is_sid = pc in sids
    pb = [h["name"] for h in db["by_ext"]["pubchem-cid"].get(pc, [])]
    c[(is_sid, bool(pb))] += 1
    if is_sid: out.append({"file": r["file"], "name": r["name"], "pubchem": pc, "kegg": r["ids"].get("kegg-id"), "pathbank_rows_with_this_cid": pb})
print(c)
for o in out: print(o["file"], o["name"], o["pubchem"], o["kegg"], o["pathbank_rows_with_this_cid"])
json.dump(out, open(sys.argv[3], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
