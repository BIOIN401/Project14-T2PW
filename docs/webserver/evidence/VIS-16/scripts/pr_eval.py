"""Print an evalcand.py result file. usage: pr_eval.py EVAL.json"""
import json, sys
R = json.load(open(sys.argv[1], encoding="utf-8"))
for setname, res in R.items():
    print("==", setname)
    if setname.startswith("ii_"):
        print("  files", res["ir_files"], "records", res["compound_records"])
        for var in ("base", "a", "b", "c", "d", "b+d", "head"):
            print(f"  {var:5} refused {res[var]['refused']}: {res[var]['list'][:14]}")
        continue
    for var, x in res.items():
        print(f"  {var:5} {x['counts']} LOST={len(x['correct_lost'])} {x['correct_lost'][:10]} WRONG_KEPT={x['n_wrong_still_written']} {x['wrong_still_written'][:10]}")
