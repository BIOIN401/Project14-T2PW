import json, sys
a = json.load(open("C:/t/vis-runs/scratch/oq/OQ-70/r3/trial/kit_r6/summary.json", encoding="utf-8"))
b = json.load(open("C:/t/oq/OQ-70/docs/output_quality/evidence/OQ-70/round3/export_kit_route_r6_plus_stages_summary.json", encoding="utf-8"))
for k in a:
    x, y = a[k], b.get(k, {})
    print(k, "species/reactions trial", x["species"], x["reactions"], "own", y.get("species"), y.get("reactions"),
          "| coef trial", x["coefficients"], "own", y.get("coefficients"),
          "| mods trial", x["modifiers_by_sbo"], "own", y.get("modifiers_by_sbo"),
          "| errors", x["libsbml_errors"], "| 10708/10713", x["libsbml_warnings"].get("10708", 0), x["libsbml_warnings"].get("10713", 0),
          "| glyphless", len(x["species_without_glyph"]), len(x["reactions_without_glyph"]))
