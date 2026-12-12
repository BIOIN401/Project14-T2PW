"""placecheck.py <tree> <label-dir>...: run stated_place_kept of <tree> over the kit outputs (final_payload.json + served.sbml), print findings and the rows it judges."""
import glob
import json
import os
import sys
from pathlib import Path

tree = sys.argv[1]
sys.path.insert(0, tree + "/src")
os.environ["T2PW_OFFLINE_CURATOR"] = "1"
from t2pw.clean_model.builder import read_run_meta  # noqa: E402,F401
from t2pw.vision import generate as G  # noqa: E402
from t2pw.vision.checks import output_checks as OC  # noqa: E402
from t2pw.vision.payload import build_big_payload  # noqa: E402
from t2pw.vision.view import DEFAULT, view  # noqa: E402

runs = {}
for f in glob.glob("C:/t/vis-runs/scratch/oq/OQ-50/r3-*.tsv"):
    for line in Path(f).read_text(encoding="utf-8").splitlines():
        if line.strip():
            s, r = line.split("\t")[:2]
            runs[s] = r
tot = 0
for d in sys.argv[2:]:
    for sd in sorted(glob.glob(d + "/*/")):
        slug = Path(sd).name
        if slug not in runs or not Path(sd, "served.sbml").is_file():
            continue
        fm = json.loads(Path(sd, "final_payload.json").read_text(encoding="utf-8"))
        big = build_big_payload(fm)
        export = G.export_options_from_run(runs[slug])
        kept = G._kept(view(big, DEFAULT), export)
        sbml = Path(sd, "served.sbml").read_text(encoding="utf-8")
        states = OC._state_places(kept)
        judged = old = nosp = 0
        for bucket, rows in OC._dict(kept.get("element_locations")).items():
            for row in OC._list(rows):
                if not isinstance(row, dict) or not OC._paper_stated(row):
                    continue
                nm_ = next((row[k] for k in ("protein", "protein_complex", "entity", "compound", "nucleic_acid", "element_collection") if OC._c(row.get(k))), None)
                pl = states.get(OC._k(row.get("biological_state")))
                if nm_ is None or not pl or OC._place_tokens(pl[0]) in OC._GENERIC_PLACES:
                    continue
                judged += 1
                st = next((s for s in OC._list(kept.get("biological_states")) if isinstance(s, dict) and OC._k(s.get("name")) == OC._k(row.get("biological_state"))), None)
                if st and OC._place_tokens(st.get("subcellular_location")) not in OC._GENERIC_PLACES:
                    old += 1
                elif st is None:
                    old += 1  # an alias match: counted as old
                sps = [x for x in OC.sbml_facts(Path(sd, "served.sbml").read_text(encoding="utf-8"))["species"].values() if OC._k(x["name"]) == OC._k(nm_)]
                nosp += not sps
        fs = OC.stated_place_kept(kept, sbml)
        tp = OC.transporter_places(kept, sbml)
        print("== %s: old-judged %d, no-species-by-name rows %d; judged %d rows, stated_place_kept findings %d, transporter_places findings %d" % (slug, old, nosp, judged, len(fs), len(tp)))
        tot += len(fs) + len(tp)
        for f in fs + tp:
            print("   ", f["check"], f["where"], "::", f["detail"])
print("TOTAL FINDINGS", tot)
