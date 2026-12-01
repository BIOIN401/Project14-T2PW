"""Compare two comp JSON files of the remap per compound name. usage: cmp_comp.py A B"""
import json, sys
a = {c["name"]: c for c in json.load(open(sys.argv[1], encoding="utf-8"))}
b = {c["name"]: c for c in json.load(open(sys.argv[2], encoding="utf-8"))}
for n in sorted(set(a) | set(b)):
    if a.get(n) != b.get(n):
        print(n, "\n  A:", json.dumps(a.get(n), ensure_ascii=False)[:400], "\n  B:", json.dumps(b.get(n), ensure_ascii=False)[:400])
