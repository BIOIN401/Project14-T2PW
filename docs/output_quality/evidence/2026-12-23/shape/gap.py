"""python gap.py <out dir> [csv]: the largest gap of each pathway: the longest chain of known steps in a row with nothing solid of ours in them.
A known step counts as present when a solid step matches it (score.py rules), or when our solid steps lead from the start to the end of a chain
that holds it, however few they are: a simpler form passes. Known steps come from the PathBank list, faults included until job 176 is in."""
import csv, sys, time
from collections import defaultdict
from pathlib import Path
import common, score
common.OUT = Path(sys.argv[1])
CUR = score.CUR_KEYS | score.CO_PRODUCT
def chains(miss, gl):
    nxt = {i: [j for j in miss if j != i and (gl[i][1] - CUR) & (gl[j][0] - CUR) and not (gl[i][0] - CUR) & (gl[j][1] - CUR)] for i in miss}
    return nxt
def longest(miss, nxt, gl, budget=4000):  # longest walk that comes back to no molecule; budget per start keeps nets finite
    best, cut = [], False
    for s in miss:
        left, stack = budget, [(s, [s], (gl[s][0] | gl[s][1]) - CUR)]
        while stack:
            i, path, seen = stack.pop(); left -= 1
            if len(path) > len(best): best = path
            if left < 0: cut = True; break
            for j in nxt[i]:
                if j not in path and not (gl[j][1] - CUR) & seen: stack.append((j, path + [j], seen | (gl[j][1] - CUR)))
    return best, cut
def reach(steps, start, depth=12):  # keys our solid steps lead to from a molecule
    got, front = set(), set(start)
    for _ in range(depth):
        new = set().union(*(b for a, b in steps if (a - CUR) & front), set()) - CUR - got
        if not new: break
        got |= new; front = new
    return got
rows = []
for name, d, pw, gold in common.rows():
    gl, run = score.gold_steps(gold, True), score.run_steps(pw, True)
    have = set(common.hits(pw, gold)); miss = [i for i in range(len(gl)) if i not in have]
    nxt, bridged = chains(range(len(gl)), gl), set()
    for s in range(len(gl)):  # breadth first over ALL known steps, so a newly found step never un-bridges a chain; ours joins its two ends -> all of it is bridged
        goal = reach(run, gl[s][0] - CUR)
        if not goal: continue
        prev, front = {s: None}, [s]
        for _ in range(8):
            front = [j for i in front for j in nxt[i] if j not in prev and not prev.update({j: i})]
        for j in prev:
            if (gl[j][1] - CUR) & goal:
                while j is not None: bridged.update({j} - have); j = prev[j]
    left = [i for i in miss if i not in bridged]
    path, cut = longest(left, chains(left, gl), gl)
    ours = set().union(*(a | b for a, b in run), set()) - CUR
    a, b = (bool(path) and bool((gl[path[0]][0]) & ours), bool(path) and bool((gl[path[-1]][1]) & ours))
    kind = "" if not path else "nothing found" if not have else "inside" if a and b else "start or end" if a or b else "apart"
    rows.append(dict(row=name, pathway=pw["name"], organism=pw["organism"], known=len(gl), present=len(have), bridged=len(bridged), largest_gap=len(path), where=kind, searched_whole=not cut,
                     gap=" | ".join(common.label(gold["steps"][i]) for i in path)))
if len(sys.argv) > 2:
    with open(sys.argv[2], "w", newline="", encoding="utf-8") as h: c = csv.DictWriter(h, rows[0]); c.writeheader(); c.writerows(rows)
G = [r["largest_gap"] for r in rows]
print("rows", len(rows), "known", sum(r["known"] for r in rows), "present", sum(r["present"] for r in rows), "bridged", sum(r["bridged"] for r in rows), "not searched whole", sum(not r["searched_whole"] for r in rows))
for lo, hi in ((0, 0), (1, 1), (2, 2), (3, 4), (5, 7), (8, 99)): print(f"largest gap {lo}-{hi}:", sum(lo <= g <= hi for g in G), "pathways")
w = defaultdict(int)
for r in rows: w[r["where"]] += r["largest_gap"] >= 3
print("gaps of 3 or more, by place in the chain:", dict(w))
for r in sorted(rows, key=lambda r: -r["largest_gap"]): print(r["row"], "|", r["pathway"][:52], "|", r["present"], "of", r["known"], "|gap", r["largest_gap"], r["where"], "" if r["searched_whole"] else "(at least)")
