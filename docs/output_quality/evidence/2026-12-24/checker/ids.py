"""Write labelled_ids.csv: the ChEBI and KEGG id of each compound name in labelled_steps.csv. Real answers only.

UniProt lists the ChEBI ids of a reaction, but not which name has which. A name's id is the one that all its reactions
share and no other name of theirs has; a name left with several gets none. The KEGG id is KEGG's own link from that ChEBI id.
"""
import csv

import labelled as L

D = L.D


def solve(reactions: list[tuple[set, set]]) -> dict[str, str]:
    may: dict[str, set] = {}
    for names, ids in reactions:
        for n in names:
            may[n] = may[n] & ids if n in may else set(ids)
    todo = True
    while todo:
        todo = False
        for names, _ in reactions:
            sure = {n: next(iter(may[n])) for n in names if len(may[n]) == 1}
            for n in names - sure.keys():
                if may[n] & set(sure.values()):
                    may[n], todo = may[n] - set(sure.values()), True
    return {n: next(iter(x)) for n, x in may.items() if len(x) == 1}


def main() -> None:
    f = D.Checker().rec.f
    found = []
    for taxon in L.TAXA.values():
        for e in D.proteins(f, taxon):
            for c in e.get("comments") or []:
                rx = c.get("reaction") or {}
                names = {L.COEF.sub("", x.strip()) for side in rx.get("name", "").split(" = ") for x in side.split(" + ")}
                ids = {x["id"] for x in rx.get("reactionCrossReferences") or [] if x["database"] == "ChEBI"}
                if len(names) == len(ids):  # else a compound has no ChEBI id, or one has two
                    found.append((names, ids))
    chebi = solve(found)
    kegg = {b.upper(): a.removeprefix("cpd:") for a, _, b in (ln.partition("\t") for ln in f.get_text(D.BASE + "conv/chebi/compound").splitlines())}
    with (L.HERE / "labelled_steps.csv").open(encoding="utf-8") as fh:
        names = sorted({L.COEF.sub("", x.strip()) for r in csv.DictReader(fh) for side in r["equation"].split(" = ") for x in side.split(" + ")})
    with (L.HERE / "labelled_ids.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "chebi", "kegg"])
        w.writerows([n, chebi.get(n, ""), kegg.get(chebi.get(n, ""), "")] for n in names)
    print(len(names), "names,", sum(n in chebi for n in names), "with a ChEBI id,", sum(chebi.get(n) in kegg for n in names), "with a KEGG id")


if __name__ == "__main__":
    main()
