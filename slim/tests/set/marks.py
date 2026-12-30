"""One scorecard per run: nine separate marks, never one percentage (job 281). Today's score line stays beside it.

    python tests/set/marks.py <pathway.json> <gold.json> [<pathway.json> <gold.json> ...]

A mark is pass, fail or "not judged" (nothing to judge it on: counted apart, never a pass). Limits fixed 2026-12-29:
right enzyme on at least half of the found gold steps where both sides name one; organism equal; no repeat; no step
backwards; no more extra steps than gold steps; every confirmed step has a source naming that reaction; one piece.
Database records are read through the cache (backed_records.py). Whether it is true, pulls the literature together and
can be retold needs a person: code never passes those.
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SLIM = HERE.parents[1]
sys.path[:0] = [str(HERE), str(SLIM)]
import backed as B  # noqa: E402
from score import WATER, match, norm, reverse_hits, score  # noqa: E402

from t2pw_slim.inputs.target import _ate  # noqa: E402
from t2pw_slim.model import Compound, Pathway  # noqa: E402
from t2pw_slim.out.describe import _main, _Route, _solid  # noqa: E402
from t2pw_slim.out.describe_terms import _Text  # noqa: E402
from t2pw_slim.out.overview import ends  # noqa: E402
from t2pw_slim.out.sbml import shown  # noqa: E402
from t2pw_slim.out.title import title_matches  # noqa: E402

PASS, FAIL, NJ = "pass", "fail", "not judged"
MARKS = ("1 makes the title molecule", "2 main route ends at it", "3 right enzyme", "4 organism", "5 no repeats",
         "6 none backwards", "7 extra steps", "8 sources name the step", "9 one piece")
EC_ONLY = re.compile(r"EC \d+\.")
PERSON = "true or not, pulls the literature together, can be retold"
# PathBank writes the compartment after the enzyme's name
WHERE = re.compile(r",\s*(mitochondrial|cytoplasmic|cytosolic|chloroplastic\S*|peroxisomal|microsomal)\s*$", re.I)


def title_ids(pw: dict, gold: dict) -> set[str]:
    """The run's ids for the molecules the title names, judged by what the gold makes; empty: the gold makes none."""
    title = pw.get("name") or gold.get("name") or ""
    names = {n for g in gold["steps"] for n in g["inputs"] + g["outputs"]}
    named = title_matches(Pathway(title, "", compounds=[Compound(n, n, _ate(n)) for n in names]))[1]
    made = set(named) & {n for g in gold["steps"] for n in g["outputs"]}
    if not made:
        return set()
    want = {norm(x) for n in made for x in [n, *_ate(n)]}
    run = Pathway.from_dict({**pw, "name": title})
    # an id of its own stands for a molecule the run does not hold, so the mark is still judged
    return {"(absent)"} | set(title_matches(run)[1]) | {c.id for c in run.compounds if want & {norm(x) for x in [c.name, *c.synonyms]}}


def enzyme(name: str) -> str:
    return norm(WHERE.sub("", name or ""))


def named_source(r: dict, comp: dict, prot: dict, keys: dict, rec) -> bool | None:
    """backed.py part a: a quote or a record of the step is that reaction. None: a record could not be read."""
    ins, outs = B.mains(comp, r["inputs"]), B.mains(comp, r["outputs"])
    names = {i: [c.get("name")] + ([] if c.get("is_class") else c.get("synonyms", [])) for i, c in comp.items()}
    unread = False
    for e in r.get("evidence", []):
        if e.get("kind") == "paper" and e.get("quote"):
            said = B.mentions(e["quote"], names, [p["name"] for p in prot.values()])
            if said & set(ins) and said & set(outs):
                return True
        elif e.get("db"):
            try:  # one failed lookup costs this one record
                rec and e.get("accession") and rec.load({(e["db"], e["accession"])})
                got = rec.get(e) if rec else None
            except B.FetchError:
                got = None
            if got is None:
                unread = True
            elif B.same_reaction([keys[i] for i in ins], [keys[i] for i in outs], got[0], got[1]):
                return True
    return None if unread else False


def card(pw: dict, gold: dict, organism: str = "", rec=None) -> dict:
    """{mark: (verdict, detail)} of one run against its gold."""
    organism = organism or gold.get("organism") or ""
    comp = {c["id"]: {**c, "name": re.sub(r"^\d+ ", "", c.get("name") or "")} for c in pw.get("compounds", [])}
    prot = {p["id"]: p for p in pw.get("proteins", [])}
    keys = {i: B.compound_keys(c) for i, c in comp.items()}
    steps = [r for r in pw.get("reactions", []) if r.get("status") != "possible"]  # the order of score.run_steps
    model = Pathway.from_dict({**pw, "name": pw.get("name") or gold.get("name") or ""})
    solid = [r for r in model.reactions if shown(r) and _solid(r)]
    ids = {r.id for r in solid}
    confirmed = [r for r in steps if r["id"] in ids]
    per: dict = {}
    found, matched, nsteps = match(pw, gold, per)
    out = {}

    def mark(k: int, judged, ok, detail: str = "") -> None:
        out[MARKS[k]] = (NJ if not judged else PASS if ok else FAIL, detail)

    title = title_ids(pw, gold)
    text = _Text(model)
    route = _Route(text, solid)
    paths, ring, _ = _main(route)
    made = {p.ref for r in solid for p in r.outputs + (r.inputs if r.reversible else [])}
    mark(0, title, title & made, "" if title else "no gold step makes a molecule the title names")
    # a ring has no end: the molecule may come off any of its steps
    last = {m for p in paths for m in ([x.ref for i in p for x in route.by[i].outputs] if ring else ends(text, route.by[p[-1]].outputs))}
    mark(1, title, title & last, "ring" if ring else "")

    right = both = 0
    for gi in found:
        want = {enzyme(n) for n in gold["steps"][gi].get("enzymes", [])} - {"", "unknown"}
        have = [prot[e] for i in per[gi] for e in steps[i].get("enzymes", []) if e in prot]
        have += [prot[m] for p in have for m in p.get("members", []) if m in prot]
        have = [p for p in have if not EC_ONLY.match(p.get("name") or "")]  # "EC 1.2.3.4" names no enzyme: unknown
        if want and have:
            both += 1
            right += bool(want & {enzyme(p.get(f)) for p in have for f in ("name", "gene")})
    mark(2, both, 2 * right >= both, f"{right} right of {both} found steps with both enzymes; {len(found) - both} unknown apart")

    here = (pw.get("organism") or "").casefold().strip()
    mark(3, organism, here == organism.casefold().strip(), f"run {pw.get('organism')!r}, gold {organism!r}")

    # a repeat: the same main molecules each way, and the side molecules of one are all in the other (NAD and NADP stay two steps)
    seen, repeats = [], 0
    same = lambda i: comp[i].get("kegg") or comp[i].get("chebi") or comp[i]["name"].casefold()  # noqa: E731 - D- and L- stay two
    for r in confirmed:
        sides = [[p["ref"] for p in r[k] if p["ref"] in comp] for k in ("inputs", "outputs")]
        mains = [frozenset(same(i) for i in B.mains(comp, r[k])) for k in ("inputs", "outputs")]
        rest = {(k, same(i)) for k, side in enumerate(sides) for i in side if same(i) not in mains[k]}
        rest = {x for x in rest if x[1] not in WATER and norm(x[1]) not in WATER}
        repeats += any(mains == m and (rest <= o or o <= rest) for m, o in seen)
        seen.append((mains, rest))
    mark(4, confirmed, not repeats, f"{repeats} repeated")

    # backwards: a step that finds no gold step and reverses one. A step the run calls reversible has no wrong way round
    back = [r["id"] for i, r in enumerate(steps) if i not in matched and not r.get("reversible")
            and reverse_hits({**pw, "reactions": [r]}, gold)]
    mark(5, matched or back, not back, f"{len(back)} backwards")

    mark(6, gold["steps"], nsteps - len(matched) <= len(gold["steps"]), f"{nsteps - len(matched)} extra, {len(gold['steps'])} gold steps")

    said = [named_source(r, comp, prot, keys, rec) for r in confirmed]
    out[MARKS[7]] = (FAIL if False in said else NJ if None in said or not said else PASS,
                     f"{said.count(True)} of {len(said)} confirmed steps; {said.count(None)} not readable")

    n = route.pieces()
    mark(8, solid, n == 1, f"{n} pieces" if solid else "no confirmed step")
    return out


def headline(cards: list[dict]) -> str:
    every = sum(all(v == PASS for v, _ in c.values()) for c in cards)
    open_ = sum(all(v != FAIL for v, _ in c.values()) for c in cards) - every
    return (f"Pathways that pass every mark code can check: {every}/{len(cards)}; {open_} more fail none but have a mark not judged. "
            f"Needs a person: {PERSON}.")


def main(argv: list[str]) -> int:
    if not argv or len(argv) % 2:
        print(__doc__)
        return 2
    sys.stdout.reconfigure(encoding="utf-8")
    species = {r["pathbank"]: r["organism"] for r in csv.DictReader((HERE / "set.csv").open(encoding="utf-8"))}
    rec = B.Records(B.fetcher(os.environ.get("SLIM_CACHE_DIR") or SLIM / ".cache", B.UrllibFetcher(B.Throttle(), timeout=90)))
    cards = []
    for run, gf in zip(argv[::2], argv[1::2]):
        pw, gold = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (run, gf))
        s = score(pw, gold)
        print(f"{run}: found {s['found']}/{s['of']} ({s['percent_found']}%), extra steps {s['extra_steps']}, passed {s['passed']}")
        cards.append(card(pw, gold, species.get(gold.get("pw"), ""), rec))
        for name, (verdict, detail) in cards[-1].items():
            print(f"  {name}: {verdict}" + f" ({detail})" * bool(detail))
    print(headline(cards))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
