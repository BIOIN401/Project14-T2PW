"""Compare IR compound records (and tissues/states counts) of two pwml_ir.json files. usage: cmp_ir.py A B NAME..."""
import json, sys
A, B = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:3])
ca = {c.get("name"): c for c in A["entities"]["compounds"]}
cb = {c.get("name"): c for c in B["entities"]["compounds"]}
for n in sys.argv[3:]:
    x, y = ca.get(n) or {}, cb.get(n) or {}
    for k in sorted(set(x) | set(y)):
        if x.get(k) != y.get(k):
            print(n, k, "\n   A:", json.dumps(x.get(k), ensure_ascii=False)[:300], "\n   B:", json.dumps(y.get(k), ensure_ascii=False)[:300])
for k in ("tissues", "biological_states", "cell_types", "subcellular_locations"):
    print(k, json.dumps(A.get(k), ensure_ascii=False)[:300] == json.dumps(B.get(k), ensure_ascii=False)[:300], len(A.get(k) or []), len(B.get(k) or []))
