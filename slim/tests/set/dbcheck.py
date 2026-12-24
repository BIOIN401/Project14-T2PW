"""Check every solid step of a finished run against UniProt and KEGG. Plain code: no model call, no paper text.

    python tests/set/dbcheck.py <run folder or pathway.json>... [--gold DIR] [--out steps.csv]

Result of a step, the first that holds:
  contradicted   UniProt writes the organism's own enzyme the other way only, or every record the step cites holds other
                 compounds and no other record joins the step's own
  supported      a record joins its main compounds, the organism has the enzyme, and it belongs to the pathway (backed.part_c)
  neighbour      as supported, but outside the pathway, with a main compound of a supported step (connected: no error)
  unrelated      as supported, outside the pathway and not connected
  not placed     as supported, but nothing says what the pathway holds
  no gene        a real reaction with a known enzyme that the organism has no gene for
  undecided      nothing found that joins the compounds, or no enzyme known for what was found

Who says so, column ``by``. UniProt: a reviewed protein of the organism has the reaction as its catalytic activity. KEGG: a
KEGG reaction found again from the step's compounds, never from its citation, with a gene of the organism for one of its
orthologs. ``outside`` is yes when one of them says so that the step does not cite. A step that cites KEGG and has only KEGG
behind it is the pipeline agreeing with itself, so it is counted apart. Rhea counts as UniProt: UniProt's reactions are Rhea's.

Not checked: the enzyme named on the step, its place, the stoichiometry, missing side compounds, copies of one step.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SLIM = HERE.parents[1]
sys.path[:0] = [str(HERE), str(SLIM)]
from backed import compound_keys, currency, has_id, mains, part_c, reference, same_reaction, unscored  # noqa: E402
from backed_records import Records, keys_of  # noqa: E402

from t2pw_slim.lookup.http import Throttle, UrllibFetcher  # noqa: E402
from t2pw_slim.lookup.kegg import organism_code  # noqa: E402
from t2pw_slim.lookup.kegg_link import links  # noqa: E402
from t2pw_slim.lookup.kegg_parse import ko_genes  # noqa: E402
from t2pw_slim.lookup.net import fetcher  # noqa: E402
from t2pw_slim.lookup.sources import UNIPROT  # noqa: E402
from t2pw_slim.lookup.uniprot_go import reactions  # noqa: E402

RESULTS = ("supported", "neighbour", "unrelated", "not placed", "no gene", "contradicted", "undecided")
REAL = {"supported", "neighbour", "not placed"}  # what counts as right; "undecided" counts as neither
KW = "KW-1185"  # UniProt's reference proteomes: one strain of a species, not every strain


def species(f, taxon) -> list[dict]:
    """Every reaction of the organism's reviewed proteins, one record per Rhea id, sides as compound keys. The direction
    (``turned``) is only read where all its proteins agree."""
    d = f.get_json(f"{UNIPROT}/stream", {"query": f"taxonomy_id:{taxon} AND reviewed:true AND cc_catalytic_activity:* AND keyword:{KW}",
                                         "fields": "accession,gene_names,protein_name,cc_catalytic_activity", "format": "json"})
    out: dict[str, dict] = {}
    for e in (d or {}).get("results") or []:
        for r in reactions([e])[0]:
            if (old := out.get(r["id"])) is None:
                out[r["id"]] = {**r, "ways": {r["turned"]}, "sides": [[keys_of([n]) for n in r[s]] for s in ("left", "right")]}
            else:
                old["ways"].add(r["turned"])
                old["genes"] += [g for g in r["genes"] if g not in old["genes"]]
    return list(out.values())


def by_compound(found: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in found:
        for k in set().union(*r["sides"][0], *r["sides"][1]):
            out.setdefault(k, []).append(r)
    return out


def written(ins: list[set], outs: list[set], left: list[set], right: list[set]) -> bool | None:
    """True: the step runs as the record is written. False: the other way. None: both readings fit."""
    on = lambda xs, side: all(any(x & y for y in side) for x in xs)  # noqa: E731
    a, b = on(ins, left) and on(outs, right), on(ins, right) and on(outs, left)
    return None if a == b else a


def at_uniprot(index: dict, ins: list[set], outs: list[set]) -> tuple[list[dict], bool]:
    """(the organism's reactions that are this step, whether every one of them is only written the other way)."""
    near = {id(r): r for k in set().union(*ins) for r in index.get(k, [])}.values()
    hit = [r for r in near if same_reaction(ins, outs, *r["sides"])]
    against = [len(r["ways"]) == 1 and None not in r["ways"] and written(ins, outs, *r["sides"]) == next(iter(r["ways"])) for r in hit]
    return hit, bool(hit) and all(against)


def at_kegg(rec: Records, code: str | None, ins: list[set], outs: list[set]) -> tuple[list[str], list[str], bool]:
    """(the KEGG reactions that are this step, the organism's genes for their orthologs, whether a gene could be looked for).
    A reaction KEGG calls spontaneous needs no gene."""
    a, b = rec.ids(set().union(*ins)), rec.ids(set().union(*outs))
    if not a or not b:
        return [], [], False
    rids = sorted(r for r, got in links(rec.f, sorted(a | b)).items() if got & a and got & b)
    rec.load({("KEGG", r) for r in rids})
    hit = [r for r in rids if (got := rec.memo.get(("KEGG", r))) and same_reaction(ins, outs, got[0], got[1])]
    free = [r for r in hit if rec.memo["KEGG", r][3]]
    if free:
        return hit, [f"{free[0]} is spontaneous"], True
    if not hit or not code:
        return hit, [], False
    ko, has = ko_genes(rec.f, code, hit)
    return hit, sorted({g for ks in ko.values() for k in ks for g in has.get(k, [])}), bool(ko)


def cites(r: dict) -> set[str]:
    return {{"Rhea": "UniProt"}.get(e["db"], e["db"]) for e in r.get("evidence", []) if e.get("db")}


def other_compounds(rec: Records, r: dict, ins: list[set], outs: list[set]) -> list[str]:
    """The KEGG records the step cites, when all of them could be read and none is the step."""
    ids = [e.get("accession") or "" for e in r.get("evidence", []) if e.get("db") == "KEGG"]
    rec.load({("KEGG", x) for x in ids})
    got = [rec.memo.get(("KEGG", x)) for x in ids]
    return ids if ids and all(got) and not any(same_reaction(ins, outs, g[0], g[1]) for g in got) else []


def check(pw: dict, rec: Records, index: dict, gold: dict | None = None) -> list[dict]:
    comp = {c["id"]: c for c in pw.get("compounds", [])}
    keys = {i: compound_keys(c) | (rec.cpd(c["kegg"]) if c.get("kegg") else set()) for i, c in comp.items()}
    code = organism_code(rec.f, pw.get("organism") or "")
    out = []
    for r in pw.get("reactions", []):
        if r.get("status") == "possible" or r.get("summary_of"):
            continue
        a, b = mains(comp, r["inputs"]), mains(comp, r["outputs"])
        ins, outs = [keys[i] for i in a], [keys[i] for i in b]
        s = {"id": r["id"], "a": a, "b": b, "step": " + ".join(comp[i]["name"] for i in a) + " -> " + " + ".join(comp[i]["name"] for i in b),
             "result": "undecided", "by": "", "outside": "", "why": "no record joins these compounds"}
        out.append(s)
        if not ins or not outs:
            s["why"] = "a side is empty"
            continue
        uni, against = at_uniprot(index, ins, outs)
        rids, genes, asked = at_kegg(rec, code, ins, outs)
        by = {"UniProt": uni, "KEGG": genes}
        s["by"] = " + ".join(k for k, v in by.items() if v)
        if against and not r.get("reversible"):
            s.update(result="contradicted", why=f"{uni[0]['genes'][0]} runs the other way ({uni[0]['id']})")
        elif s["by"]:
            s["result"] = "real"
            s["outside"] = "yes" if {k for k, v in by.items() if v} - cites(r) else "no"
            s["why"] = "; ".join([f"{x['id']} {', '.join(x['genes'][:3])}" for x in uni[:1]] + [f"{', '.join(rids[:2])} {', '.join(genes[:3])}"] * bool(genes))
        elif rids and asked:
            s.update(result="no gene", why=f"{', '.join(rids[:2])}: no {code} gene for its orthologs, no reviewed protein")
        elif rids:
            s["why"] = f"{', '.join(rids[:2])}: no ortholog or organism code to look a gene up with"
        elif all(has_id(comp[i]) for i in a + b) and (bad := other_compounds(rec, r, ins, outs)):
            s.update(result="contradicted", why=f"{', '.join(bad)} holds other compounds")
    place(pw, rec, gold, out, comp, keys)
    return out


def place(pw: dict, rec: Records, gold: dict | None, out: list[dict], comp: dict, keys: dict) -> None:
    """Turn each "real" step into supported, neighbour, unrelated or not placed."""
    real = [s for s in out if s["result"] == "real"]
    main = lambda ids: [i for i in ids if not currency(comp[i])]  # noqa: E731
    # known steps and KEGG titles only: Reactome is out of reach in the cloud, and the answer must not hang on the machine
    ref = reference(rec, pw, gold, curated=False) if real else set()
    known = {i for i, k in keys.items() if k & ref and not currency(comp[i])}
    joined, unnamed = [(set(s["a"]), set(s["b"])) for s in real], {i for i, c in comp.items() if not has_id(c)}
    for s in real:
        s["c"] = part_c(main(s["a"]), main(s["b"]), known, joined, unnamed) if ref else "cannot"
    inside = set().union(*(main(s["a"] + s["b"]) for s in real if s["c"] == "pass"))
    for s in real:
        tied = bool(inside & set(main(s["a"] + s["b"])))
        s["result"] = "supported" if s["c"] == "pass" else "neighbour" if tied else "not placed" if s["c"] == "cannot" else "unrelated"


def open_records() -> Records:
    return Records(fetcher(os.environ.get("SLIM_CACHE_DIR") or SLIM / ".cache", UrllibFetcher(Throttle(0.5), timeout=90)))  # 2 a second


def check_run(path: Path, rec: Records, memo: dict, gold: dict | None = None) -> list[dict]:
    """``memo`` keeps each organism's UniProt reactions between runs."""
    pw = json.loads((path / "pathway.json" if path.is_dir() else path).read_text(encoding="utf-8"))
    if (taxon := pw.get("taxon")) not in memo:
        memo[taxon] = by_compound(species(rec.f, taxon)) if taxon else {}
    return check(pw, rec, memo[taxon], gold)


def line(steps: list[dict]) -> str:
    n = Counter(s["result"] for s in steps)
    return f"{len(steps)} solid: " + ", ".join(f"{n[k]} {k}" for k in RESULTS if n[k]) + f" | outside source {sum(s['outside'] == 'yes' for s in steps)}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", nargs="+", type=Path)
    ap.add_argument("--gold", type=Path, help="a known-steps file for these runs; without it only database titles say what belongs")
    ap.add_argument("--out", help="write every step to this CSV")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    gold = json.loads(a.gold.read_text(encoding="utf-8")) if a.gold else None
    rec, memo, rows = open_records(), {}, []
    for path in a.run:
        if path.is_dir() and (why := unscored(path)):
            print(f"{path}: {why}")
            continue
        steps = check_run(path, rec, memo, gold)
        print(f"{path}: {line(steps)}")
        rows += [{"run": str(path), **s} for s in steps]
    if a.out:
        write(Path(a.out), rows, "run")
    return 0


def write(path: Path, rows: list[dict], *first: str) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, [*first, "id", "result", "by", "outside", "step", "why"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    sys.exit(main())
