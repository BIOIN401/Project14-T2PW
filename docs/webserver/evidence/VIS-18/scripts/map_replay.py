"""VIS-18 live A/B, mapping half: every compound name of a live run's final_mapped.json through
PathBankDbResolver.map_compound_row of the tree on sys.path (base or head), read-only SELECTs only. Writes per name:
status, order step, stamped PathBank id, top candidates (id, name, synonyms held), and what the export would take as
the id: the stamped one, else the top candidate when the tree's fallback takes it (base: always; head: confirmed).
Run through C:/t/corr-assess/scripts/live_launch.py (loads the DB settings, never prints them).
usage: map_replay.py SRC FINAL_MAPPED.json OUT.json"""
import json, sys

src, inp, out = sys.argv[1:4]
sys.path.insert(0, src)
from t2pw.mapping.map_ids import PathBankDbResolver  # noqa: E402

try:
    from t2pw.mapping.compound_confirm import confirm_candidate  # head only
except ImportError:
    confirm_candidate = None

db = PathBankDbResolver.from_env()
assert db is not None, "PathBank DB not configured"
rows = [r for r in json.load(open(inp, encoding="utf-8"))["entities"]["compounds"] if isinstance(r, dict)]
res = {}
for r in rows:
    name = r.get("name")
    m = db.map_compound_row({"name": name})
    cands = [c for c in m.get("candidates") or [] if isinstance(c, dict)]
    stamped = m.get("pathbank_compound_id") if m.get("status") == "mapped" else None
    taken, why = stamped, "stamped" if stamped else None
    if not stamped and cands:
        if confirm_candidate is None:
            taken, why = cands[0].get("pathbank_compound_id"), "fallback(base)"
        else:
            why = confirm_candidate({"name": name}, cands[0])
            taken = cands[0].get("pathbank_compound_id") if why else None
    res[name] = {"status": m.get("status"), "step": (m.get("resolution") or {}).get("order_step"),
                 "stamped": stamped, "taken": taken, "why": why,
                 "cands": [[c.get("pathbank_compound_id"), c.get("name"), c.get("score"), bool(c.get("synonyms"))] for c in cands[:3]]}
json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("MAP_REPLAY_DONE", len(res), "last_error:", bool(getattr(db, "last_error", "")))
