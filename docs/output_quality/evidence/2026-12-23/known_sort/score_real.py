"""Covered over the real known steps, per set, for one scored label. Frozen labels: labels.csv beside this file (job 176).

    python score_real.py C:/t/slimfetch/on/sc/<label> [scorer tree, default C:/t/frz-e988]

covered today = found / all known steps. covered real = found / known steps labelled real or cannot tell (both sides of
the ratio drop the list faults and the other-pathway steps). Found = the solid reactions match it (tests/set/score.match).
Only the rows named in labels.csv are opened, so hold rows are never read. Run it through bounded_run.py."""
import collections
import csv
import json
import sys
from pathlib import Path

KEEP = ("real", "cannot tell")
CLASSES = ("real", "cannot tell", "list fault", "other pathway")
SETS = ("fresh24", "dev24", "set32", "pb36")


def gold_files(tree):
    out = {(m, r["n"]): Path("C:/t/fast/pbgold") / f"{r['pw']}.json" for m in ("fresh24", "dev24", "pb36")
           for r in csv.DictReader(open(f"C:/t/fast/{m}_map.csv", encoding="utf-8")) if r["pw"]}
    for r in csv.DictReader((tree / "set" / "set.csv").open(encoding="utf-8")):
        out["set32", "s_" + r["key"]] = tree / "gold" / f"{r['pathbank']}.json"
    return out


def found_column(label_dir, tree, labels):
    """{(set, row, index): True/False} for every labelled step."""
    from score import match  # the frozen scorer, put on sys.path by main
    gold, out, cache = gold_files(tree), {}, {}
    for x in labels:
        k = (x["set"], x["row"])
        if k not in cache:
            pw = json.loads((label_dir / x["set"] / "runs" / x["row"] / "pathway.json").read_text(encoding="utf-8"))
            cache[k] = match(pw, json.loads(gold[k].read_text(encoding="utf-8")))[0]
        out[(*k, x["index"])] = int(x["index"]) in cache[k]
    return out


def pct(a, b):
    return f"{a}/{b} ({100 * a / b:.1f}%)" if b else f"{a}/{b}"


def report(labels, found):
    for s in (*SETS, "ALL"):
        rows = [x for x in labels if s in ("ALL", x["set"])]
        hit = [x for x in rows if found[x["set"], x["row"], x["index"]]]
        keep = [x for x in rows if x["class"] in KEEP]
        print(f"{s}: covered today {pct(len(hit), len(rows))} | covered real {pct(sum(x['class'] in KEEP for x in hit), len(keep))}")
        n, f = collections.Counter(x["class"] for x in rows), collections.Counter(x["class"] for x in hit)
        print("    " + "; ".join(f"{c}: found {f[c]}, missed {n[c] - f[c]}" for c in CLASSES))


def main(argv):
    if len(argv) not in (2, 3):
        print(__doc__)
        return 2
    tree = Path(argv[2] if len(argv) == 3 else "C:/t/frz-e988") / "slim" / "tests"
    sys.path[:0] = [str(tree / "set"), str(tree.parent)]
    labels = list(csv.DictReader((Path(__file__).with_name("labels.csv")).open(encoding="utf-8")))
    report(labels, found_column(Path(argv[1]), tree, labels))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
