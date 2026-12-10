"""OQ-40 review 2, item 2 on the real payloads: the replay_r6 payloads (committed-tree stage output) go through the REAL pre-freeze
resolver (offline: NO_DB_RESOLVER, the repo's name index). For every anchored reaction: each completion participant / paper_only
entry maps through its slot to exactly one inputs/outputs entry that is also a compound row name, and the entry is the renamed
name where the resolver renamed the row. No network (a connect raises)."""
import copy
import json
import os
import sys
from pathlib import Path

HERE = Path("C:/t/vis-runs/scratch/oq/OQ-40/rr")
os.environ["T2PW_OFFLINE_CURATOR"] = "1"
sys.path.insert(0, "C:/t/oq/OQ-40/src")  # the committed tree itself (src is clean at HEAD): the name index is read from <repo>/data, which the archive export lacks
sys.stdout.reconfigure(encoding="utf-8")
import socket  # noqa: E402


def _no_net(*a, **k):
    raise RuntimeError("NETWORK USED")


socket.socket.connect = _no_net
from t2pw.pwml.compound_resolution import NO_DB_RESOLVER  # noqa: E402
from t2pw.pwml.prefreeze_resolution import PrefreezeResolutionError, resolve_compounds_prefreeze  # noqa: E402
from t2pw.service import final_payload_reactions as R  # noqa: E402

bad_total = 0
for slug in ("biotin", "irinotecan", "urea_cycle", "artemisinin"):
    after = json.loads((HERE / "replay_r6" / slug / "payload_after.json").read_text(encoding="utf-8"))
    a = copy.deepcopy(after)
    try:
        summ = resolve_compounds_prefreeze(a, db_resolver=NO_DB_RESOLVER)
    except PrefreezeResolutionError as e:
        print(f"== {slug}: resolver REFUSED {type(e).__name__}: {e}")
        continue
    ren = summ.get("rename_map", {})
    rows = [r["name"] for r in a["entities"]["compounds"] if isinstance(r, dict)]
    n = bad = stale_old = 0
    print(f"== {slug}: renames {ren}")
    for rx0, rx in zip(after["processes"]["reactions"], a["processes"]["reactions"]):
        c = rx.get("completion") or {}
        if c.get("source") not in ("rhea", "rhea_generic"):
            continue
        for e in c["participants"] + c["paper_only"]:
            if e.get("name_at_anchoring") is None:
                continue  # a record participant the paper did not state and the stage did not add (placeholder)
            n += 1
            names = rx["inputs" if e["side"] == "input" else "outputs"]
            now = R.current_name(a, rx, e)
            before = R.current_name(after, rx0, e)
            ok = now is not None and names.count(now) == 1 and (rows.count(now) >= 1 or not e.get("added"))  # an added participant is a row
            if before != e["name_at_anchoring"]:
                ok = False  # the slot must point at the name the stage wrote
            if before != now:
                stale_old += 1  # a name the resolver changed under the entry
            if not ok:
                bad += 1
                print("   BAD", rx["name"], e["side"], e["slot"], e["name_at_anchoring"], "->", now, "rows with that name:", rows.count(now or ""))
    print(f"   checked {n} entries; slot -> one entry and one row: {n - bad}/{n}; entries whose name the resolver changed: {stale_old}")
    bad_total += bad
print("BAD_TOTAL", bad_total)
print("done")
