import json, glob, sys
for lab in sys.argv[1:]:
    print(lab)
    for f in sorted(glob.glob(f"C:/t/vis-runs/out/oq/{lab}/*/checks.json")):
        c = json.load(open(f, encoding="utf-8"))["counts"]
        g = lambda k: sum(c.get(k, {}).values())
        dup = sum(sum(v.values()) for k, v in c.items() if "duplicate_ent" in k or k == "invariants:repeated_row")
        err = sum(v.get("error", 0) for v in c.values())
        print(f.split("/")[-2], "dvs", g("drawing_vs_sbml"), "names", g("names"), "dupents", dup, "places", g("invariants:place_gap"), "errors", err)
    for f in sorted(glob.glob(f"C:/t/vis-runs/out/oq/{lab}/*/drawing.json")):
        d = json.load(open(f, encoding="utf-8"))["styles"]["auto"]
        print("  ", f.split("/")[-2], "auto cr/back/ovl", d.get("crossings"), d.get("backward_products"), d.get("node_overlaps"))
