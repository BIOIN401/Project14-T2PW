import json
import sys

sys.stdout.reconfigure(encoding="utf-8")
R = "C:/t/vis-runs/scratch/oq/OQ-20/replay/"
for slug in ("biotin", "irinotecan", "urea_cycle", "artemisinin", "irinotecan_live"):
    b, a = (json.load(open(R + d + "/" + slug + ".json", encoding="utf-8")) for d in ("after2", "after3"))
    print("==", slug)
    for k in b["counts"]:
        if b["counts"][k] != a["counts"][k]:
            print("  %s %s -> %s" % (k, b["counts"][k], a["counts"][k]))
    print("  no_db_id", b["dm_no_database_id"], "->", a["dm_no_database_id"])
    print("  mnp", len(b["mentioned_not_placed"]), "->", len(a["mentioned_not_placed"]), " quoted", sum(1 for m in b["mentioned_not_placed"] if m.get("evidence")), "->", sum(1 for m in a["mentioned_not_placed"] if m.get("evidence")))
    bm = {m["name"]: m for m in b["mentioned_not_placed"]}
    for m in a["mentioned_not_placed"]:
        o = bm.get(m["name"])
        if o is None or o.get("role") != m.get("role") or o.get("reason") != m.get("reason") or bool(o.get("evidence")) != bool(m.get("evidence")):
            print("   chg", m["name"], "|", m.get("role"), "|", m.get("reason"), "|", "Q" if m.get("evidence") else m.get("evidence_note"))
    gone = set(bm) - {m["name"] for m in a["mentioned_not_placed"]}
    if gone:
        print("   left the list:", sorted(gone))
    print("  enzymes", {k: v for k, v in a["dm_enzymes"].items() if any("BioX" in x for x in v)})
    print("  sbml species", len(b["sbml"]["species"]), "->", len(a["sbml"]["species"]), "mods", b["sbml"]["modifier_refs"], "->", a["sbml"]["modifier_refs"], "Unknown", a["sbml"]["unknown_mentions"])
    print("  pwml", b.get("pwml_sha", "")[:12], "->", a.get("pwml_sha", "")[:12], "SAME" if b.get("pwml_sha") == a.get("pwml_sha") else "DIFF")
