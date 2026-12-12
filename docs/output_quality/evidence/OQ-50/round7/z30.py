import json, sys
tree, lab, slug, name = sys.argv[1:5]
sys.path.insert(0, tree + "/src")
from t2pw.vision import generate as G
from t2pw.vision.payload import build_big_payload
from t2pw.vision.view import DEFAULT, view
from t2pw.vision import drawing_model as D
d = "C:/t/vis-runs/out/oq/%s/%s/" % (lab, slug)
fm = json.load(open(d + "final_payload.json", encoding="utf-8"))
kept = G._kept(view(build_big_payload(fm), DEFAULT), {})
for s in kept.get("biological_states", []): print("STATE", s.get("name"), "|", s.get("subcellular_location"), "|", s.get("cell_type"), "|", s.get("aliases"))
for b, rows in (kept.get("element_locations") or {}).items():
    for r in rows:
        if name.lower() in json.dumps(r).lower()[:300]: print("LOC", b, {k: v for k, v in r.items() if k in ("protein","protein_complex","biological_state","compartment_source")})
for t in kept["processes"]["transports"]:
    if name.lower() in json.dumps(t).lower(): print("T", json.dumps({k: v for k, v in t.items() if k in ("name","cargo","transporters","from_biological_state","to_biological_state")}))
R = D.resolve_model(kept)
for t in R.transports:
    for x in t["transporters"]:
        if name.lower() in x["rec"]["name"].lower(): print("PLACE", x["rec"]["name"], x["place"].name, x["place"].basis, x["place"].why)
print("KNOWN", {R.ents.by_key[k]["name"]: [p.name for p in v.values()] for k, v in R.known.items() if name.lower() in R.ents.by_key[k]["name"].lower()})
