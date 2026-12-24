"""Steps that cannot belong: each of the 19 pathways checked with the labelled steps of all other pathways of its species added.

The labelled steps were nearly all picked by UniProt's own filing, so the "off" ones are near misses and say little about a step
from somewhere else. Here such a step should come out unrelated. A few do belong to both pathways (nitrogen and allantoin).
"""
import csv
from collections import Counter, defaultdict

import labelled as L

D = L.D


def main() -> None:
    with (L.HERE / "labelled_ids.csv").open(encoding="utf-8") as fh:
        known = {r["name"]: {k: r[k] for k in ("chebi", "kegg") if r[k]} for r in csv.DictReader(fh)}
    groups = defaultdict(list)
    with (L.HERE / "labelled_steps.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            groups[r["row"]].append(r)
    checker, total = D.Checker(), Counter()
    for row, own in groups.items():
        have = {r["rhea"] for r in own}
        other = {r["rhea"]: r for q in groups.values() for r in q if r["organism"] == own[0]["organism"] and r["rhea"] not in have}
        pw = L.pathway(own + list(other.values()), known)
        if pw["taxon"] not in checker.organisms:
            checker.organisms[pw["taxon"]] = D.by_compound(D.species(checker.rec.f, pw["taxon"]))
        n = Counter(s["result"] for s in D.check(pw, checker.rec, checker.kegg, checker.organisms[pw["taxon"]])[len(own):])
        print(row, pw["name"], dict(n), flush=True)
        total += n
    print("\nall", sum(total.values()), dict(total))


if __name__ == "__main__":
    main()
