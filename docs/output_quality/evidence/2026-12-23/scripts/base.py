"""The current KEGG frame (no model, no paper) on the 48 names. Saves every step with status, KEGG id, note."""
import json, traceback
from fx import F, S
from rows import rows
from t2pw_slim.model import Pathway
from t2pw_slim.lookup.kegg import frame
f = F(); out = {}
for n, (name, org) in rows().items():
    pw = Pathway(name=name, organism=org)
    try: frame(pw, f)
    except Exception: traceback.print_exc()
    nm = {c.id: (c.name, c.kegg) for c in pw.compounds}
    out[n] = {"name": name, "org": org, "kegg": pw.run.get("kegg"), "map": pw.run.get("kegg_map"),
      "steps": [{"in": [nm[p.ref] for p in r.inputs], "out": [nm[p.ref] for p in r.outputs], "status": r.status,
                 "rn": [e.accession for e in r.evidence if e.db == "KEGG"]} for r in pw.reactions]}
    s = [r["status"] for r in out[n]["steps"]]
    print(n, name, org, "|", (out[n]["kegg"] or {}).get("id"), (out[n]["kegg"] or {}).get("name"), "| map", (out[n]["map"] or {}).get("id"), "| solid", s.count("filled"), "dashed", s.count("possible"), flush=True)
(S / "base.json").write_text(json.dumps(out, indent=1)); print("live requests", F.live)
