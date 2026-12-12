"""z32.py TREE LABEL slug... : every element_locations row the paper states whose place is not a compartment of one of the entity's SBML species."""
import json, sys
tree, lab = sys.argv[1:3]
sys.path.insert(0, tree + "/src")
from t2pw.vision import generate as G
from t2pw.vision.payload import build_big_payload
from t2pw.vision.view import DEFAULT, view
from t2pw.vision.checks import output_checks as O
from t2pw.vision import drawing_model as D
import re
tot = 0
NAMES = {"irino": "irinotecan", "urea": "urea_cycle"}
for name in sys.argv[3:]:
    slug = NAMES.get(name, name)
    d = "C:/t/vis-runs/out/oq/%s-%s/%s/" % (lab, name, slug)
    fm = json.load(open(d + "final_payload.json", encoding="utf-8"))
    kept = G._kept(view(build_big_payload(fm), DEFAULT), {})
    sbml = open(d + "served.sbml", encoding="utf-8").read()
    sf = O.sbml_facts(sbml)
    states = O._state_places(kept)
    R = D.resolve_model(kept)
    unused = re.findall(r'unusedEntit[^>]*>', sbml) and sbml
    n_rows = n_diff = 0
    for bucket, rows in kept.get("element_locations", {}).items():
        for i, row in enumerate(rows):
            if not isinstance(row, dict) or not O._paper_stated(row):
                continue
            nm = next((row[k] for k in ("protein", "protein_complex", "entity", "compound", "nucleic_acid", "element_collection") if O._c(row.get(k))), None)
            pl = states.get(O._k(row.get("biological_state")))
            if nm is None or not pl or O._place_tokens(pl[0]) in O._GENERIC_PLACES:
                continue
            n_rows += 1
            sps = [x for x in sf["species"].values() if O._k(x["name"]) == O._k(nm)]
            why = ""
            if not sps:
                rec = R.ents.resolve(nm, "interaction", make=False)
                shown = rec["name"] if rec else None
                sps2 = [x for x in sf["species"].values() if shown and O._k(x["name"]) == O._k(shown)]
                if sps2:
                    sps, why = sps2, "shown as %r" % shown
                else:
                    why = "entity %s; %s" % ("resolved as %r" % shown if rec else "NOT RESOLVED", "named in SBML unusedEntities" if shown and ('"%s"' % shown in unused or ">%s<" % shown in unused or shown in unused) else "NOT in unusedEntities")
            if sps and any(O._in_place(pl[0], x["comp"]) for x in sps):
                continue
            n_diff += 1
            kn = [x["known_place"] for x in sps if x["known_place"]]
            print("%s | %s | %s | stated %r (%s) | SBML %s | note %s" % (slug, bucket, nm, pl[0], pl[1], sorted({x["comp"] for x in sps}) or "NO SPECIES (%s)" % why, kn[:1] or "-"))
    print("SUMMARY %s: %d stated rows, %d not a compartment of the entity (%d findings)" % (slug, n_rows, n_diff, len(O.stated_place_kept(kept, sbml))))
    tot += n_diff
print("TOTAL", tot)
