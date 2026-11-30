"""Inventory: compound records of the corpus (c12r) + showcase (v12r) + item6 IRs; tally mapping rules."""
import json, glob, collections
irs = sorted(glob.glob("C:/t/vis-pw8-work/replay/c12r/ir/*.pwml_ir.json")) + sorted(glob.glob("C:/t/vis-pw12-work/show/v12r/*/pwml_ir.json")) + glob.glob("C:/t/vis-pw12-work/item6/v12r/*/pwml_ir.json")
print(len(irs))
c = collections.Counter(); n = 0
for p in irs:
    ir = json.load(open(p, encoding="utf-8"))
    for r in (ir.get("entities") or {}).get("compounds") or []:
        n += 1
        mm = r.get("mapping_meta") or {}
        pid = r.get("pathbank_compound_id") or r.get("pw_compound_id")
        c[(bool(pid), r.get("db_status"), mm.get("chosen_rule"), (mm.get("resolution") or {}).get("status"))] += 1
print(n)
for k, v in c.most_common(): print(v, k)
