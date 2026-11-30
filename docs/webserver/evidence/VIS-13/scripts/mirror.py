"""Offline mirror of the VIS-13 writer decision on the stored IRs: which written PathBank ids are refused."""
import glob, json, sys, collections
sys.path.insert(0, "C:/t/vis13/src")
from t2pw.pwml.writer import _short_name_only_pathbank_match, _to_positive_int
irs = [("corpus/" + p.replace("\\", "/").split("/")[-1].split(".")[0], p) for p in glob.glob("C:/t/vis-pw8-work/replay/c12r/ir/*.pwml_ir.json")]
irs += [("show/" + p.replace("\\", "/").split("/")[-2], p) for p in glob.glob("C:/t/vis-pw12-work/show/v12r/*/pwml_ir.json") + glob.glob("C:/t/vis-pw12-work/item6/v12r/*/pwml_ir.json")]
c = collections.Counter()
for label, p in sorted(irs):
    for r in json.load(open(p, encoding="utf-8"))["entities"].get("compounds") or []:
        pid = _to_positive_int(r.get("pw_compound_id") or r.get("pathbank_compound_id") or r.get("pathwhiz_id"))
        rows = _short_name_only_pathbank_match(r, r.get("db_row") if isinstance(r.get("db_row"), dict) else {}, pid)
        if rows is not None:
            c[(r["name"], pid, rows[0]["name"])] += 1
            print(label, "|", r["name"], "|", pid, "|", [x["name"] for x in rows][:2])
print(sum(c.values()), "records;", len(c), "distinct")
