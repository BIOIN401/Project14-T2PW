import json
import sys

sys.stdout.reconfigure(encoding="utf-8")
R = "C:/t/vis-runs/scratch/oq/OQ-20/replay/"
for slug in ("biotin", "irinotecan", "urea_cycle", "artemisinin", "irinotecan_live"):
    b, a = (json.load(open(R + d + "/" + slug + ".json", encoding="utf-8")) for d in ("base", "after"))
    print("==", slug)
    for k in b["counts"]:
        if b["counts"][k] != a["counts"][k]:
            print("  %s %s -> %s" % (k, b["counts"][k], a["counts"][k]))
    print("  regulation links", len(b["dm_regulation"]), "->", len(a["dm_regulation"]), [x for x in a["dm_regulation"] if x not in b["dm_regulation"]])
    print("  no_database_id", a["dm_no_database_id"])
    print("  mentioned_not_placed", len(b["mentioned_not_placed"]), "->", len(a["mentioned_not_placed"]),
          [(m["name"], m.get("role"), m["source"].split("_")[0]) for m in a["mentioned_not_placed"]][:8],
          "with quote", sum(1 for m in a["mentioned_not_placed"] if m.get("evidence")))
    print("  sbml species", len(b["sbml"]["species"]), "->", len(a["sbml"]["species"]), "reactions", len(b["sbml"]["reactions"]), "->", len(a["sbml"]["reactions"]),
          "mods", b["sbml"]["modifier_refs"], "->", a["sbml"]["modifier_refs"], "Unknown", b["sbml"]["unknown_mentions"], "->", a["sbml"]["unknown_mentions"])
    print("  svg Unknown", b["svg_mentions"]["Unknown"], "->", a["svg_mentions"]["Unknown"], " svg 'complex'", b["svg_mentions"]["complex"], "->", a["svg_mentions"]["complex"])
    dm_names = set(a["dm_entities"]["protein"]) | set(a["dm_entities"]["complex"]) | set(a["dm_entities"]["nucleic_acid"])
    sp = set(a["sbml"]["species"])
    print("  drawing entities missing from SBML species names:", sorted(n for n in dm_names if n not in sp)[:6])
    print("  pwml", str(b.get("pwml_sha"))[:12], "->", str(a.get("pwml_sha"))[:12])
