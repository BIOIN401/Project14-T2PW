import json
import sys
from pathlib import Path
sys.path.insert(0, "C:/t/vr2-37/src")
from t2pw.vision import generate as G  # noqa: E402
from t2pw.vision.payload import build_big_payload  # noqa: E402
from t2pw.vision.view import DEFAULT, view  # noqa: E402

d = Path("C:/t/vis-pw12-work/show/d1203/menaquinone")
big = build_big_payload(json.load(open(d / "final_payload.json", encoding="utf-8")))
rd = json.load(open(d / "replay.json", encoding="utf-8")).get("run_dir")
kept = G._kept(view(big, DEFAULT), G.export_options_from_run(rd) if rd and Path(rd).is_dir() else {})
for r in kept["entities"]["compounds"]:
    print(r["name"], "| syn", r.get("synonyms"), "| short", r.get("short_name"), "| raw", r.get("raw_name"), "| ids", {k: r.get(k) for k in ("chebi_id", "kegg_id", "hmdb_id")}, r.get("mapped_ids"))
for rx in kept["processes"]["reactions"][-4:]:
    print(rx["name"], rx.get("inputs"), rx.get("outputs"), rx.get("biological_state"))
