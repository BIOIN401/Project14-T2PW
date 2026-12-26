"""Found, missed and why, over the known steps of an output folder. One command, about a minute, no model call.

    python score_real.py <out dir> [<out dir> ...] [--csv steps.csv] [--tree <repo>]

<out dir> holds <set>_<row>/pathway.json (or <set>/runs/<row>/pathway.json); a later folder replaces a row of an earlier one.
Every known step is one of (tests/set/score.classify, first that holds): found, other direction, as a class, dashed, missing.
Only "found" counts as found. Last line: the largest gap of each row (shape/gap.py). covered today = found / all known steps. covered real = found / steps labelled real or cannot
tell (both sides of the ratio drop the list faults and the other-pathway steps). Labels: labels.csv beside this file
(job 176); its "turned" column names the record of a list step written backwards, which is scored the right way round.
Only the rows named in labels.csv are opened, so hold rows are never read. Run it through bounded_run.py."""
import argparse
import collections
import csv
import json
import sys
from pathlib import Path

KEEP = ("real", "cannot tell")
SETS = ("fresh24", "dev24", "set32", "pb36")
CLASSES = ("found", "other direction", "as a class", "dashed", "missing")


def gold_files(tree):
    out = {(m, r["n"]): Path("C:/t/fast/pbgold") / f"{r['pw']}.json" for m in ("fresh24", "dev24", "pb36")
           for r in csv.DictReader(open(f"C:/t/fast/{m}_map.csv", encoding="utf-8")) if r["pw"]}
    for r in csv.DictReader((tree / "set" / "set.csv").open(encoding="utf-8")):
        out["set32", "s_" + r["key"]] = tree / "gold" / f"{r['pathbank']}.json"
    return out


def pathway_file(dirs, s, row):
    for d in reversed(dirs):
        for p in (d / f"{s}_{row}" / "pathway.json", d / s / "runs" / row / "pathway.json"):
            if p.exists():
                return p
    return None


def turned(gold, rows):
    """The gold with the list steps written backwards turned round."""
    back = {int(x["index"]) for x in rows if x.get("turned")}
    swap = lambda g: {**g, "inputs": g.get("outputs", []), "outputs": g.get("inputs", []),  # noqa: E731
                      "input_chebi": g.get("output_chebi", []), "output_chebi": g.get("input_chebi", [])}
    return {**gold, "steps": [swap(g) if i in back else g for i, g in enumerate(gold["steps"])]}


def pct(a, b):
    return f"{a}/{b} ({100 * a / b:.1f}%)" if b else f"{a}/{b}"


def report(labels):
    for s in (*SETS, "ALL"):
        rows = [x for x in labels if s in ("ALL", x["set"])]
        keep = [x for x in rows if x["class"] in KEEP]
        n = collections.Counter(x["is"] for x in keep)
        print(f"{s}: covered today {pct(sum(x['is'] == 'found' for x in rows), len(rows))} | covered real {pct(n['found'], len(keep))}"
              + "".join(f" | {'missing or not matched by name' if c == 'missing' else c} {n[c]}" for c in CLASSES[1:]))


def gaps(sizes):
    """sizes: each row's longest chain of known steps of its own pathway with nothing solid of ours in them (shape/gap.py)."""
    print(f"largest gap over {len(sizes)} rows: none {sum(g == 0 for g in sizes)}, 1-2 {sum(0 < g < 3 for g in sizes)}, "
          f"3-4 {sum(2 < g < 5 for g in sizes)}, 5 or more {sum(g > 4 for g in sizes)}, sum {sum(sizes)}")


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--csv")
    ap.add_argument("--tree", type=Path, default=Path(__file__).resolve().parents[5])
    a = ap.parse_args(argv)
    tree = a.tree / "slim" / "tests"
    sys.path[:0] = [str(tree / "set"), str(tree.parent)]
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shape"))
    from gap import largest
    from score import classify
    labels = list(csv.DictReader(Path(__file__).with_name("labels.csv").open(encoding="utf-8")))
    gold, by_row = gold_files(tree), collections.defaultdict(list)
    for x in labels:
        by_row[x["set"], x["row"]].append(x)
    done, absent, sizes = [], [], {}
    for (s, row), rows in by_row.items():
        p = pathway_file(a.dirs, s, row)
        if not p:
            absent.append(f"{s}_{row}")
            continue
        pw = json.loads(p.read_text(encoding="utf-8"))
        g = turned(json.loads(gold[s, row].read_text(encoding="utf-8")), rows)
        cls = classify(pw, g)
        sizes[s, row] = len(largest(pw, g, cls, {int(x["index"]) for x in rows if x["class"] not in KEEP})[0])
        for x in rows:
            i = int(x["index"])
            st = g["steps"][i]
            done.append({**x, "is": cls[i], "gap": sizes[s, row], "step": " + ".join(st.get("inputs", [])) + " -> " + " + ".join(st.get("outputs", []))})
    if absent:
        print("NOT IN THE FOLDERS:", len(absent), "rows", " ".join(absent[:8]))
    report(done)
    gaps(list(sizes.values()))
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as h:
            w = csv.DictWriter(h, ["set", "row", "index", "class", "is", "gap", "step"], extrasaction="ignore")
            w.writeheader()
            w.writerows(done)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
