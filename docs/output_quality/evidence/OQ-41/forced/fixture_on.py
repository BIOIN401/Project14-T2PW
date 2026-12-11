"""OQ-41: what the stage does to the equivalence fixture's recorded live payload (the payload test_equivalence_default_path compares against).
usage: fixture_on.py <tree> <out.txt>   (run with PYTHONPATH=<tree>/src; sets the switch itself, no network, no LLM)"""
import copy
import io
import json
import os
import sys

tree, out = sys.argv[1], sys.argv[2]
os.environ["T2PW_CONSOLIDATION"] = "1"
os.environ.pop("T2PW_RHEA_ANCHORING", None)
sys.path.insert(0, tree)
sys.stdout.reconfigure(encoding="utf-8")
from tests.equivalence import harness  # noqa: E402
from t2pw.service import final_payload_reactions as R  # noqa: E402

live = harness.load_fixture()["recorded"]["canonical_payload"]
p = copy.deepcopy(live)
procs = p.get("processes", {})
rx0, tr0 = [r.get("name") for r in procs.get("reactions", [])], [t.get("name") for t in procs.get("transports", [])]
rep = R.consolidate_reactions(p, {"offline": True, "today": "2026-01-01"})
procs = p.get("processes", {})
rx1, tr1 = [r.get("name") for r in procs.get("reactions", [])], [t.get("name") for t in procs.get("transports", [])]
a, b = harness.leaves(live), harness.leaves(p)
buf = io.StringIO()
w = lambda *x: print(*x, file=buf)  # noqa: E731
w("fixture:", harness.FIXTURE)
w(f"error={rep.get('error')} skipped={rep.get('skipped')} rounds={rep.get('rounds')}")
w(f"reactions {len(rx0)} -> {len(rx1)}; transports {len(tr0)} -> {len(tr1)}")
w("reactions before:", rx0)
w("reactions after :", rx1)
w("transports before:", tr0)
w("transports after :", tr1)
for k in ("merged", "removed", "flagged", "participants_flagged", "transports_merged"):
    for e in rep.get(k, []):
        w(f"[{k}]", json.dumps({x: e.get(x) for x in ("item", "reaction", "transport", "into", "reason", "why", "flag", "name", "cargo", "from", "to") if x in e}, ensure_ascii=False)[:400])
only_a = sorted(set(a) - set(b))
only_b = sorted(set(b) - set(a))
changed = sorted(k for k in set(a) & set(b) if a[k] != b[k])
w(f"leaves: only in recorded {len(only_a)}, only in stage-ON {len(only_b)}, value changed {len(changed)}")
under = lambda ks, pre: sum(1 for k in ks if k.startswith(pre))  # noqa: E731
w("only in stage-ON under /final_payload_consolidation/:", under(only_b, "/final_payload_consolidation/"), "; other:", [k for k in only_b if not k.startswith("/final_payload_consolidation/")][:15])
w("only in recorded (rows merged away, by prefix):", sorted({"/".join(k.split("/")[:4]) for k in only_a})[:20])
w("changed leaves (first 20):", changed[:20])
open(out, "w", encoding="utf-8").write(buf.getvalue())
print(buf.getvalue()[:3000])
