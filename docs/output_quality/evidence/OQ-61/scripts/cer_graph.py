"""cer_graph.py <tree> <ir.json>: the step graph (main substrates/products) and every cycle of any length >= 2 in it."""
import json
import sys
from collections import defaultdict

TREE, IR = sys.argv[1], sys.argv[2]
sys.path.insert(0, TREE + "/src")
sys.stdout.reconfigure(encoding="utf-8")
from t2pw.vision.diagram import render as R

m = R.build(json.load(open(IR, encoding="utf-8")))
J = {n.id: n for n in m.nodes.values() if n.kind == "junction"}
ins, outs = defaultdict(list), defaultdict(list)
for e in m.edges:
    if e.kind in ("sub", "xin") and e.b.id in J:
        ins[e.b.id].append((e.a.label, e.a.side))
    elif e.kind in ("prod", "xout") and e.a.id in J:
        outs[e.a.id].append((e.b.label, e.b.side))
for j in J.values():
    print(j.label, j.jkind, "comp=", j.comp, "|", [(a, "side" if s else "") for a, s in ins[j.id]], "->", [(a, "side" if s else "") for a, s in outs[j.id]])
# step graph on ALL non-side molecules
users = defaultdict(set)
for j, l in ins.items():
    for a, s in l:
        if not s:
            users[a].add(j)
nxt = {j: {k for a, s in outs[j] if not s for k in users[a] if k != j} for j in J}
found = set()


def dfs(s, path):
    for k in nxt[path[-1]]:
        if k == s and len(path) >= 2:
            found.add(tuple(sorted(J[x].label for x in path)))
        elif k not in path and str(k) > str(s) and len(path) < 12:
            dfs(s, path + [k])


for s in J:
    dfs(s, [s])
print("cycles (>=2 steps):", sorted(found))
print("find_loops:", [len(L["steps"]) for L in R.find_loops(m)])
