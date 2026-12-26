"""python gap.py <out dir> [csv]: the largest gap of each pathway: the longest chain of known steps in a row with nothing solid of ours in them.
A known step counts as present when score.classify gives it found, as a class or other direction (a solid step of ours is
there), or when our solid steps lead from the start to the end of a chain that holds it, however few they are: a simpler
form passes. List faults and steps of other pathways are left out of the walk, and list steps written backwards are turned
(known_sort/labels.csv). score_real.py beside it prints the sizes for any output folder."""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import score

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
PRESENT = ("found", "as a class", "other direction")


def largest(pw, gold, classes, drop=frozenset()):
    """(longest gap as gold indexes, search cut short, bridged indexes). drop: known steps that are no part of the pathway."""
    gl, run = score.gold_steps(gold, True), score.run_steps(pw, True)
    ex = score.gold_steps(gold, keep_all=True)  # chains link known step to known step by their own exact names (n-3 stays n-3)
    keep = [i for i in range(len(gl)) if i not in drop]
    have = {i for i in keep if classes[i] in PRESENT}
    nxt, bridged = chains(keep, ex), set()
    for s in keep:  # breadth first over ALL known steps, so a newly found step never un-bridges a chain; ours joins its two ends -> all of it is bridged
        goal = reach(run, gl[s][0] - CUR)
        if not goal: continue
        prev, front = {s: None}, [s]
        for _ in range(8):
            front = [j for i in front for j in nxt[i] if j not in prev and not prev.update({j: i})]
        for j in prev:
            if (gl[j][1] - CUR) & goal:
                while j is not None: bridged.update({j} - have); j = prev[j]
    left = [i for i in keep if i not in have and i not in bridged]
    path, cut = longest(left, chains(left, ex), ex)
    return path, cut, bridged


def main(argv):
    import common
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "known_sort"))
    import score_real
    common.OUT = Path(argv[0])
    labels = defaultdict(list)
    for x in csv.DictReader((Path(score_real.__file__).with_name("labels.csv")).open(encoding="utf-8")):
        labels[x["set"] + "_" + x["row"]].append(x)
    rows = []
    for name, d, pw, gold in common.rows():
        lab = labels.get(name) or labels.get("set32_" + name, [])
        gold = score_real.turned(gold, lab)
        classes = score.classify(pw, gold)
        drop = {int(x["index"]) for x in lab if x["class"] not in score_real.KEEP}
        path, cut, bridged = largest(pw, gold, classes, drop)
        gl, run = score.gold_steps(gold, True), score.run_steps(pw, True)
        have = sum(c in PRESENT for i, c in enumerate(classes) if i not in drop)
        ours = set().union(*(a | b for a, b in run), set()) - CUR
        a, b = (bool(path) and bool((gl[path[0]][0]) & ours), bool(path) and bool((gl[path[-1]][1]) & ours))
        kind = "" if not path else "nothing found" if not have else "inside" if a and b else "start or end" if a or b else "apart"
        rows.append(dict(row=name, pathway=pw["name"], organism=pw["organism"], known=len(gl) - len(drop), present=have, bridged=len(bridged), largest_gap=len(path), where=kind, searched_whole=not cut,
                         gap=" | ".join(common.label(gold["steps"][i]) for i in path)))
    if len(argv) > 1:
        with open(argv[1], "w", newline="", encoding="utf-8") as h: c = csv.DictWriter(h, rows[0]); c.writeheader(); c.writerows(rows)
    G = [r["largest_gap"] for r in rows]
    print("rows", len(rows), "known", sum(r["known"] for r in rows), "present", sum(r["present"] for r in rows), "bridged", sum(r["bridged"] for r in rows), "not searched whole", sum(not r["searched_whole"] for r in rows))
    for lo, hi in ((0, 0), (1, 1), (2, 2), (3, 4), (5, 7), (8, 99)): print(f"largest gap {lo}-{hi}:", sum(lo <= g <= hi for g in G), "pathways")
    w = defaultdict(int)
    for r in rows: w[r["where"]] += r["largest_gap"] >= 3
    print("gaps of 3 or more, by place in the chain:", dict(w))
    for r in sorted(rows, key=lambda r: -r["largest_gap"]): print(r["row"], "|", r["pathway"][:52], "|", r["present"], "of", r["known"], "|gap", r["largest_gap"], r["where"], "" if r["searched_whole"] else "(at least)")


if __name__ == "__main__":
    main(sys.argv[1:])
