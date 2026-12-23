"""Current KEGG frame on the 32 names that have a full PathBank list in the repo. argv: part of 6."""
import csv, json, sys, traceback
from fx import F, S
from t2pw_slim.model import Pathway
from t2pw_slim.lookup.kegg import frame
k = int(sys.argv[1]); f = F(); out = {}
R = list(csv.DictReader((S / "wt/slim/tests/set/set.csv").open(encoding="utf-8")))[k::6]
for r in R:
    pw = Pathway(name=r["name"], organism=r["organism"])
    try: frame(pw, f)
    except Exception: traceback.print_exc()
    nm = {c.id: (c.name, c.kegg) for c in pw.compounds}
    out[r["key"]] = {"name": r["name"], "org": r["organism"], "pw": r["pathbank"], "kegg": pw.run.get("kegg"), "map": pw.run.get("kegg_map"),
      "steps": [{"in": [nm[p.ref] for p in x.inputs], "out": [nm[p.ref] for p in x.outputs], "status": x.status,
                 "rn": [e.accession for e in x.evidence if e.db == "KEGG"]} for x in pw.reactions]}
    s = [x["status"] for x in out[r["key"]]["steps"]]
    print("ROW", r["key"], r["name"], "|", (out[r["key"]]["kegg"] or {}).get("id"), "| map", (out[r["key"]]["map"] or {}).get("id"), "| solid", s.count("filled"), "dashed", s.count("possible"))
(S / f"base32_{k}.json").write_text(json.dumps(out)); print("ROW live", F.live)
