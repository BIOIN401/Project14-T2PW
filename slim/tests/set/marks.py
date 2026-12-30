"""One scorecard per run: nine separate marks and today's score beside them, never a sum or an overall pass (job 281).

    python tests/set/marks.py <pathway.json> <gold.json> [<pathway.json> <gold.json> ...]

A mark is pass, fail or "not judged" (nothing to judge it on: counted apart, never a pass). Limits fixed 2026-12-29:
right enzyme on half the found steps where both name one; organism equal; no repeat or backwards step; extra steps at
most the gold's; a source naming the reaction on every confirmed step; one piece. Records come through the cache.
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

PASS, FAIL, NJ, PERSON = "pass", "fail", "not judged", "true or not, pulls the literature together, can be retold"
MARKS = ("1 makes the title molecule", "2 main route ends at it", "3 right enzyme", "4 organism", "5 no repeats",
         "6 none backwards", "7 extra steps", "8 sources name the step", "9 one piece")
EC_ONLY = re.compile(r"EC \d+\.")
WARN = {MARKS[1]: " [warning: also fails complete keys whose route goes on past the title molecule]",
        MARKS[2]: " [warning: compares names only]"}
# PathBank writes the compartment after the enzyme's name
WHERE = re.compile(r",\s*(mitochondrial|cytoplasmic|cytosolic|chloroplastic\S*|peroxisomal|microsomal)\s*$", re.I)
enzyme = lambda name: norm(WHERE.sub("", name or ""))  # noqa: E731


def title_ids(pw: dict, gold: dict) -> set[str]:
    """The run's ids for the molecules the title names, judged by what the gold makes; empty: the gold makes none."""
    title = pw.get("name") or gold.get("name") or ""
    names = {n for g in gold["steps"] for n in g["inputs"] + g["outputs"]}
    run = Pathway.from_dict({**pw, "name": title})
    keys = lambda ns: {norm(x) for x in ns}  # noqa: E731
    held = [[c.name, *([] if c.is_class else c.synonyms)] for c in run.compounds]
    # a gold molecule also answers to what the run's file calls it
    gold_side = [Compound(n, n, _ate(n) + [x for ns in held if keys(ns) & keys([n, *_ate(n)]) for x in ns]) for n in names]
    made = set(title_matches(Pathway(title, "", compounds=gold_side))[1]) & {n for g in gold["steps"] for n in g["outputs"]}
    if not made: return set()  # noqa: E701
    want = keys(x for n in made for x in [n, *_ate(n)])
    # an id of its own stands for a molecule the run does not hold, so the mark is still judged
    return {"(absent)"} | set(title_matches(run)[1]) | {c.id for c in run.compounds if want & keys([c.name, *c.synonyms])}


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
    confirmed = [r for r in steps if r["id"] in {s.id for s in solid}]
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
    mark(2, both, 2 * right >= both, f"{right} right, {both - right} wrong, {len(found) - both} not known; "
         f"{len(found)} of {len(gold['steps'])} gold steps found")

    here = (pw.get("organism") or "").casefold().strip()
    mark(3, organism, here == organism.casefold().strip(), f"run {pw.get('organism')!r}, gold {organism!r}")

    # a repeat: the same main molecules each way, and the side molecules of one are all in the other (NAD and NADP stay two steps)
    seen, repeats = [], 0
    same = lambda i: comp[i].get("kegg") or comp[i].get("chebi") or comp[i]["name"].casefold()  # noqa: E731 - D- and L- stay two
    for r in confirmed:
        sides = [[p["ref"] for p in r[k] if p["ref"] in comp] for k in ("inputs", "outputs")]
        mains = [frozenset(same(i) for i in B.mains(comp, r[k])) for k in ("inputs", "outputs")]
        rest = {(k, x) for k, side in enumerate(sides) for i in side if (x := same(i)) not in mains[k] and x not in WATER and norm(x) not in WATER}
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


def report(runs: list[tuple[str, dict, dict, str]], rec=None) -> list[str]:
    """The printed lines of (label, run, gold, organism) runs: today's score beside the marks, then per mark counts."""
    out, cards, half = [], [], 0
    for label, pw, gold, organism in runs:
        half += (s := score(pw, gold))["passed"]
        cards.append(card(pw, gold, organism, rec))
        out.append(f"{label}: today's score: found {s['found']}/{s['of']} ({s['percent_found']}%), extra steps {s['extra_steps']}, "
                   f"half the gold steps found: {'yes' if s['passed'] else 'no'}")
        out += [f"  {m}: {v}" + f" ({d})" * bool(d) + WARN.get(m, "") for m, (v, d) in cards[-1].items()]
    if len(runs) > 1:
        out.append(f"{len(runs)} runs. Today's score, half the gold steps found: {half} yes, {len(runs) - half} no")
        for m in MARKS:
            got = [c[m][0] for c in cards]
            out.append(f"  {m}: " + ", ".join(f"{v} {got.count(v)}" for v in (PASS, FAIL, NJ)) + WARN.get(m, ""))
    return [*out, f"Needs a person: {PERSON}."]


def main(argv: list[str]) -> int:
    if not argv or len(argv) % 2:
        print(__doc__)
        return 2
    sys.stdout.reconfigure(encoding="utf-8")
    species = {r["pathbank"]: r["organism"] for r in csv.DictReader((HERE / "set.csv").open(encoding="utf-8"))}
    rec = B.Records(B.fetcher(os.environ.get("SLIM_CACHE_DIR") or SLIM / ".cache", B.UrllibFetcher(B.Throttle(), timeout=90)))
    load = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))  # noqa: E731
    runs = [(run, load(run), gold := load(gf), species.get(gold.get("pw"), "")) for run, gf in zip(argv[::2], argv[1::2])]
    print("\n".join(report(runs, rec)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
