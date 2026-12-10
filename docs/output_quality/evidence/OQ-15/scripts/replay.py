"""OQ-15 study replay. usage: replay.py OUTDIR   (PYTHONPATH selects the tree; no DB, no network, no LLM).

Per run: load final_mapped.json, rebuild the PRE-FREEZE compound rows (rule below), run
resolve_compounds_prefreeze(db_resolver=NO_DB_RESOLVER), write the payload to OUTDIR/<slug>/final_mapped.json and the
per-compound id table to OUTDIR/<slug>/compounds.json.

Rebuild rule: a row whose chosen_rule is legacy_pathwhiz_id_unverified and whose PathBank id (pathbank_compound_id,
pw_compound_id, pathwhiz_id) is in neither mapping_meta nor mapped_ids gets db_status, db_id, chosen_rule, pathwhiz_id and
pathbank_compound_id dropped. Every other row is left exactly as the saved run has it.
"""
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[2] + "/src")  # -I ignores PYTHONPATH
from t2pw.pwml.compound_resolution import NO_DB_RESOLVER
from t2pw.pwml.prefreeze_resolution import resolve_compounds_prefreeze

BASE = Path("C:/t/vis-runs/new1203-out/legs")
RUNS = {
    "biotin": "biotin/2026-12-04_1652/papers/PMC12642757/strict",
    "irinotecan": "irinotecan/2026-12-04_1856/papers/PMC13246723/strict",
    "urea_cycle": "urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/strict",
    "artemisinin": "artemisinin-r2/2026-12-04_2040/papers/PMC12022088/strict",
}
PB = ("pathbank_compound_id", "pw_compound_id", "pathwhiz_id")
DROP = ("db_status", "db_id", "chosen_rule", "pathwhiz_id", "pathbank_compound_id")
FIELDS = ("db_status", "db_id", "chosen_rule", "pathwhiz_id", "pathbank_compound_id", "pw_compound_id", "chebi_id",
          "kegg_id", "hmdb_id", "pubchem_cid", "cas", "drugbank_id", "mapped_ids")


def rebuild(row):
    if not isinstance(row, dict) or row.get("chosen_rule") != "legacy_pathwhiz_id_unverified":
        return row, False
    meta = row.get("mapping_meta") if isinstance(row.get("mapping_meta"), dict) else {}
    mapped = row.get("mapped_ids") if isinstance(row.get("mapped_ids"), dict) else {}
    if any(meta.get(k) not in (None, "") or mapped.get(k) not in (None, "") for k in PB):
        return row, False
    out = {k: v for k, v in row.items() if k not in DROP}
    return out, True


def main(outdir):
    out = Path(outdir)
    for slug, rel in RUNS.items():
        payload = json.loads((BASE / rel / "final_mapped.json").read_text(encoding="utf-8"))
        rows = payload["entities"]["compounds"]
        rebuilt = []
        new_rows = []
        for r in rows:
            nr, did = rebuild(r)
            new_rows.append(nr)
            rebuilt.append(did)
        payload["entities"]["compounds"] = new_rows
        report = {}
        summary = resolve_compounds_prefreeze(payload, db_resolver=NO_DB_RESOLVER, report=report)
        table = []
        for i, r in enumerate(payload["entities"]["compounds"]):
            table.append({"i": i, "name": r.get("name"), "rebuilt": rebuilt[i] if i < len(rebuilt) else None,
                          **{k: r.get(k) for k in FIELDS}})
        d = out / slug
        d.mkdir(parents=True, exist_ok=True)
        (d / "final_mapped.json").write_text(json.dumps(payload, indent=1, sort_keys=True), encoding="utf-8")
        (d / "compounds.json").write_text(json.dumps(
            {"summary": {k: summary.get(k) for k in ("rows", "renamed", "rename_map", "resolution_passes")},
             "refused_withheld": report.get("unresolved", {}).get("refused_identities_withheld", []),
             "rebuilt_count": sum(rebuilt), "rows": table}, indent=1, sort_keys=True), encoding="utf-8")
        print(slug, "rows", len(rows), "rebuilt", sum(rebuilt), "renamed", summary.get("renamed"))
    sys.stdout.flush()


if __name__ == "__main__":
    main(sys.argv[1])
