import copy, json, sys
from pathlib import Path

sys.path.insert(0, "C:/t/oq/OQ-11/src")
import t2pw.pwml.name_index as ni
from t2pw.pwml import compound_resolution as cr

ROOT = Path("C:/t/vis-runs/new1203-out/legs")
RUNS = {
    "biotin": "biotin/2026-12-04_1652/papers/PMC12642757/strict",
    "irinotecan": "irinotecan/2026-12-04_1856/papers/PMC13246723/strict",
    "urea_cycle": "urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/strict",
    "artemisinin": "artemisinin-r2/2026-12-04_2040/papers/PMC12022088/strict",
}
BASE_DATA = Path(sys.argv[1])   # data file at the base commit
NEW_DATA = Path(sys.argv[2])    # repaired data file
OUT = Path(sys.argv[3])


def compounds_of(payload):
    ent = payload.get("entities")
    if isinstance(ent, dict) and isinstance(ent.get("compounds"), list):
        return ent["compounds"]
    return payload.get("compounds", [])


def undo(row):
    """Recover the row as it was before the offline rename."""
    if row.get("db_status") == "matched_offline_name_index" and row.get("raw_name"):
        row["name"] = row.pop("raw_name")
        row.pop("db_row", None)
        row.pop("db_status", None)
        row.pop("db_id", None)


def replay(rows, index):
    out = []
    for r in rows:
        r = copy.deepcopy(r)
        undo(r)
        before = r.get("name")
        rep = {}
        cr._canonicalize_compound_offline(r, name_index=index, report=rep)
        out.append({"paper_name": before, "after_name": r["name"],
                    "renamed": r["name"] != before,
                    "refused": rep.get("name_canonicalization", {}).get("compounds_refused", [])})
    return out


orig = ni._record_carries
configs = {}
base_idx = ni.PathwhizNameIndex(json.loads(BASE_DATA.read_text(encoding="utf-8")))
new_idx = ni.PathwhizNameIndex(json.loads(NEW_DATA.read_text(encoding="utf-8")))
result = {}
for slug, rel in RUNS.items():
    payload = json.loads((ROOT / rel / "final_mapped.json").read_text(encoding="utf-8"))
    rows = compounds_of(payload)
    ni._record_carries = lambda *a, **k: True          # old behaviour: no guard
    old = replay(rows, base_idx)
    ni._record_carries = orig
    guard_only = replay(rows, base_idx)                # new code, old data
    new = replay(rows, new_idx)                        # new code, repaired data
    result[slug] = {"n_compounds": len(rows), "old": old, "guard_only": guard_only, "new": new}
    for label, lst in (("old", old), ("guard_only", guard_only), ("new", new)):
        ren = [(x["paper_name"], x["after_name"]) for x in lst if x["renamed"]]
        print(slug, label, "renames:", len(ren), ascii(ren))
    print(slug, "guard_only refused entries:", sum(len(x["refused"]) for x in guard_only))
OUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
