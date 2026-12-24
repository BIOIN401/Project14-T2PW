"""Try dbcheck.py on steps that already carry a label. No run and no model needed, only KEGG and UniProt.

    python docs/output_quality/evidence/2026-12-24/checker/labelled.py        (writes labelled_result.csv beside it)

labelled_steps.csv: 108 UniProt reactions of 19 pathway names, each read by hand as on or off the pathway (copied from
branch research/rag-agent-techniques). All come from UniProt, so UniProt finding them proves only that the names are read
right. What this does test: whether KEGG finds the same step from its names alone, and whether the checker's
supported / neighbour / unrelated agrees with on / off. Rhea's written order is no direction, so none is judged.
labelled_ids.csv (ids.py beside it) gives the compounds their ids, which a run's compounds have and these names do not.
"""
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[4] / "slim" / "tests" / "set"))
import dbcheck as D  # noqa: E402

TAXA = {"Homo sapiens": 9606, "Escherichia coli": 562, "Saccharomyces cerevisiae": 4932, "Arabidopsis thaliana": 3702}
COEF = re.compile(r"^(?:\d+|n|\(n[+-]\d+\)) ")


def pathway(rows: list[dict], known: dict) -> dict:
    ids: dict[str, str] = {}
    part = lambda side: [{"ref": ids.setdefault(COEF.sub("", x.strip()), f"c{len(ids)}")} for x in side.split(" + ")]  # noqa: E731
    steps = []
    for i, r in enumerate(rows):
        left, _, right = r["equation"].partition(" = ")
        steps.append({"id": f"r{i}", "inputs": part(left), "outputs": part(right), "status": "filled", "reversible": True,
                      "evidence": [{"db": "Rhea", "accession": r["rhea"]}]})
    return {"name": rows[0]["pathway"], "organism": rows[0]["organism"], "taxon": TAXA[rows[0]["organism"]],
            "compounds": [{**known.get(n, {}), "id": i, "name": n} for n, i in ids.items()], "reactions": steps}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    groups = defaultdict(list)
    for r in csv.DictReader((HERE / "labelled_steps.csv").open(encoding="utf-8")):
        groups[r["row"]].append(r)
    with (HERE / "labelled_ids.csv").open(encoding="utf-8") as fh:
        known = {r["name"]: {k: r[k] for k in ("chebi", "kegg") if r[k]} for r in csv.DictReader(fh)}
    checker, out = D.Checker(), []
    for row, rows in groups.items():
        pw = pathway(rows, known)
        if pw["taxon"] not in checker.organisms:
            checker.organisms[pw["taxon"]] = D.by_compound(D.species(checker.rec.f, pw["taxon"]))
        steps = D.check(pw, checker.rec, checker.kegg, checker.organisms[pw["taxon"]])
        out += [{"row": row, "label": r["verdict"], "rhea": r["rhea"], **s} for r, s in zip(rows, steps)]
        print(row, pw["name"], dict(D.tally(steps)), flush=True)
    D.write(HERE / "labelled_result.csv", out, "row", "label", "rhea")
    table = Counter((s["label"], s["result"]) for s in out)
    print("\nlabel by result")
    for label in sorted({s["label"] for s in out}):
        print(f"  {label}: " + ", ".join(f"{table[label, k]} {k}" for k in D.RESULTS if table[label, k]))
    print("found by", dict(Counter(s["by"] or "nothing" for s in out)))


if __name__ == "__main__":
    main()
