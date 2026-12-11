"""Collect ChEBI ids that denote one molecule: chebi_family.py <rhea_dir> <names.json> <outdir>.

Seeds = every ChEBI id in the retrieved Rhea records (last TSV column) + exact label/synonym hits of the names in
names.json (OLS4 ChEBI search). For each seed the ChEBI compound record is fetched and saved unchanged under
<outdir>/chebi/<id>.json; related ids are followed through "is conjugate acid of", "is conjugate base of" and
"is tautomer of" (up to 3 hops). <outdir>/families.json maps each seed to its family {id: [label, formula, charge]}.
Stdlib only.
"""
import glob
import json
import pathlib
import sys
import time
import urllib.parse
import urllib.request

REL = {"is conjugate acid of", "is conjugate base of", "is tautomer of"}
SKIP = {15378, 15377, 16234}  # hydron, water, hydroxide: do not walk through them (they link unrelated molecules)
CHEBI = "https://www.ebi.ac.uk/chebi/backend/api/public/compound/"
OLS = "https://www.ebi.ac.uk/ols4/api/search"
HEAD = {"User-Agent": "reference-answer-builder/1.0"}
rhea_dir, names_file, outdir = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3])
(outdir / "chebi").mkdir(parents=True, exist_ok=True)
(outdir / "ols").mkdir(parents=True, exist_ok=True)


def get(url):
    for _ in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEAD), timeout=60) as r:
                return r.read()
        except Exception as e:
            err = e
            time.sleep(2)
    print("FAIL", url, err, flush=True)
    return None


def compound(cid):
    p = outdir / "chebi" / f"{cid}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    raw = get(f"{CHEBI}{cid}/")
    time.sleep(0.15)
    if raw is None:
        return None
    p.write_bytes(raw)
    return json.loads(raw)


seeds = []
for f in sorted(glob.glob(str(pathlib.Path(rhea_dir) / "RHEA_*.tsv"))):
    lines = open(f, encoding="utf-8").read().splitlines()
    if len(lines) > 1:
        seeds += [int(x[6:]) for x in lines[1].split("\t")[-1].split(";") if x.startswith("CHEBI:")]
ols_hits = {}
for name in json.load(open(names_file, encoding="utf-8")):
    q = urllib.parse.urlencode({"q": name, "ontology": "chebi", "exact": "true", "queryFields": "label,synonym",
                                "fieldList": "obo_id,label,synonym", "rows": "50"})
    raw = get(f"{OLS}?{q}")
    time.sleep(0.15)
    if raw is None:
        continue
    safe = "".join(c if c.isalnum() else "_" for c in name)
    (outdir / "ols" / f"{safe}.json").write_bytes(raw)
    docs = json.loads(raw)["response"]["docs"]
    ols_hits[name] = sorted({int(d["obo_id"][6:]) for d in docs if d.get("obo_id", "").startswith("CHEBI:")})
    seeds += ols_hits[name]
seeds = list(dict.fromkeys(seeds))


def info(c):
    cd = c.get("chemical_data") or {}
    return [c.get("name"), cd.get("formula"), cd.get("charge")]


families = {}
for s in seeds:
    fam, frontier = {}, [s]
    for _ in range(4):
        nxt = []
        for cid in frontier:
            if cid in fam:
                continue
            c = compound(cid)
            if c is None:
                continue
            fam[cid] = info(c)
            rel = c.get("ontology_relations") or {}
            for e in (rel.get("incoming_relations") or []) + (rel.get("outgoing_relations") or []):
                if e.get("relation_type") in REL and not ({e["init_id"], e["final_id"]} & SKIP):
                    nxt += [e["init_id"], e["final_id"]]
        frontier = [x for x in dict.fromkeys(nxt) if x not in fam]
    families[str(s)] = {str(k): v for k, v in sorted(fam.items())}
json.dump({"ols_hits": ols_hits, "families": families}, open(outdir / "families.json", "w", encoding="utf-8"),
          indent=1, ensure_ascii=False)
print("seeds", len(seeds), "fetched", len(list((outdir / "chebi").glob("*.json"))))
