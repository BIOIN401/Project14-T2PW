"""F5 (criterion A3): count the items with no database id and say how many of them the drawing and the SBML flag, and how many items
that HAVE the id are flagged by mistake (false flags).

Usage:  python count_f5.py <run folder> <runs.tsv> <out.json> [<F2 src folder>]
    <run folder>  an OQ-kit output folder (one folder per pathway: final_payload.json, served.sbml, auto/bands/cell/spine.svg)
    <runs.tsv>    slug<TAB>run_dir lines (the paper text is read from there); the kit's C:/t/vis-runs/oqkit/runs-study.tsv
    <F2 src>      only while branch oq/F2-source-count is not merged: its ``src`` folder, put first on sys.path

It reuses F2's rules unchanged (src/t2pw/vision/checks/source_count.py): which rows count as "has a ChEBI / UniProt id" (``has_id``,
a well-formed id on the row, in ``mapped_ids`` or in the lineage; an id the pipeline marks legacy_id_unverified still counts as an id,
reported apart by F2 as ``needed_id_only_unverified``) and what "flagged" means (``_svg_flagged`` / ``_sbml_flagged``). One change to
F2's reading only: a drawn node's name is the FIRST line of its hover title (the OQ-60 hover text adds database-name and provenance lines
below the name, which F2's ``_node_name`` reads as part of the name, so those nodes land under "undeclared").
"""
import json
import sys
from pathlib import Path

if len(sys.argv) > 4:
    sys.path.insert(0, sys.argv[4])
from t2pw.vision.checks import source_count as F2  # noqa: E402

_orig = F2._node_name
F2._node_name = lambda title, *a: _orig(title.split("\n")[0], *a)

folder, runs_file, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
res = F2.run_folder(folder, {}, F2._read_runs_file(runs_file), None, F2.STYLES)

summary = {"targets": 0, "flagged_drawing": 0, "flagged_sbml": 0, "not_drawn": 0, "not_in_sbml": 0, "false_flags_drawing": 0, "false_flags_sbml": 0}
detail = {}
for slug, p in res.items():
    rows, false = [], []
    for x in p["elements"]:
        if x["kind"] != "species":
            continue
        has = x["has_needed_id"]
        fd, fs = x["flagged_drawing"], x["flagged_sbml"]
        if not has:
            rows.append({"name": x["name"], "kind": x["subkind"], "needs": x["id_needed"], "flagged_drawing": fd, "flagged_sbml": fs})
        elif fd or fs:
            false.append({"name": x["name"], "kind": x["subkind"], "has": x["id_needed"], "flagged_drawing": fd, "flagged_sbml": fs})
    tg = [r for r in rows if r["kind"] in ("compound", "protein", "protein_complex")]  # the A3 targets: no ChEBI / no UniProt
    other = [r for r in rows if r["kind"] not in ("compound", "protein", "protein_complex")]
    detail[slug] = {"targets": tg, "other_no_id": other, "false_flags": false}
    summary["targets"] += len(tg)
    summary["flagged_drawing"] += sum(bool(r["flagged_drawing"]) for r in tg)
    summary["flagged_sbml"] += sum(bool(r["flagged_sbml"]) for r in tg)
    summary["not_drawn"] += sum(r["flagged_drawing"] is None for r in tg)
    summary["not_in_sbml"] += sum(r["flagged_sbml"] is None for r in tg)
    summary["false_flags_drawing"] += sum(bool(f["flagged_drawing"]) for f in false)
    summary["false_flags_sbml"] += sum(bool(f["flagged_sbml"]) for f in false)
out.write_text(json.dumps({"summary": summary, "pathways": detail}, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")
print(json.dumps(summary))
for slug, d in detail.items():
    for r in d["targets"] + d["other_no_id"]:
        print("%-12s %-16s %-45s drawing=%s sbml=%s" % (slug, r["kind"], r["name"][:45], r["flagged_drawing"], r["flagged_sbml"]))
    for f in d["false_flags"]:
        print("%-12s FALSE FLAG %-12s %-45s drawing=%s sbml=%s" % (slug, f["kind"], f["name"][:45], f["flagged_drawing"], f["flagged_sbml"]))
