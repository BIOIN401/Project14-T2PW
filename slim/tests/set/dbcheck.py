"""Check every solid step of a finished run against UniProt and KEGG. Plain code: no model call, no paper text.

    python tests/set/dbcheck.py <run folder>... [--gold DIR/PW.json] [--out steps.csv]

Result of a step, the first that holds:
  backwards        the organism's enzyme for it is written in UniProt the other way only. UniProt lists the ways that were
                   shown, not every way it can run, so this is a doubt and no proof
  supported        a record joins its main compounds, the organism has the enzyme, and it belongs to the pathway (backed.part_c)
  neighbour        as supported, but outside the pathway, with a main compound of a supported step (connected: no error)
  unrelated        as supported, outside the pathway and not connected
  not placed       as supported, but there is nothing to say what the pathway holds
  no gene          a real reaction whose orthologs KEGG knows, and the organism has none of them
  wrong compounds  every database record the step cites was read in KEGG and holds other compounds
  undecided        the rest: no record found, no enzyme known for it, a compound that source does not know decides where it belongs,
                   or KEGG leaves it out and UniProt files its enzyme under the pathway

Who says so, column ``by``. UniProt: a reviewed protein of the organism has the reaction as its catalytic activity. KEGG: a
KEGG reaction found again from the step's compounds, never from its citation, with a gene of the organism for one of its
orthologs. The pipeline keeps a step on KEGG's gene for its EC number, so KEGG alone behind a step that cites KEGG is the
pipeline agreeing with itself: ``outside`` is yes only when a source says so that the step does not cite. Rhea counts as
UniProt, whose reactions are Rhea's. What belongs is read from KEGG map titles, which the pipeline reads too, and the known steps;
with neither, from the reactions of the organism's proteins whose UniProt pathway line is about the name (``uniprot_reference``).

Not checked: the enzyme named on the step, its place, stoichiometry, missing side compounds, a main compound the step leaves
out (half of a transaminase reaction passes), copies of one step.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SLIM = HERE.parents[1]
sys.path[:0] = [str(HERE), str(SLIM)]
from backed import GENERIC, compound_keys, currency, mains, part_c, plain, reference, same_reaction, unscored  # noqa: E402
from backed_records import Records, keys_of  # noqa: E402
from score import GREEK  # noqa: E402

from t2pw_slim import config  # noqa: E402
from t2pw_slim.lookup.http import FetchError, Throttle, UrllibFetcher  # noqa: E402
from t2pw_slim.lookup.kegg import organism_code  # noqa: E402
from t2pw_slim.lookup.kegg_link import links  # noqa: E402
from t2pw_slim.lookup.kegg_parse import BASE, ko_genes  # noqa: E402,F401  (BASE for ids.py)
from t2pw_slim.lookup.net import fetcher  # noqa: E402
from t2pw_slim.lookup.sources import UNIPROT  # noqa: E402
from t2pw_slim.lookup.uniprot_go import reactions  # noqa: E402

RESULTS = ("supported", "neighbour", "not placed", "unrelated", "no gene", "wrong compounds", "backwards", "undecided")
HOLDS, FAILS = RESULTS[:3], RESULTS[3:6]  # the last two are in neither
REFERENCE = " AND keyword:KW-1185"  # UniProt's reference proteomes: one strain of a species, not every strain
GAP = 0.5  # seconds between two requests to one host; the machine-wide limit (lookup/limit.py) works on Windows only
HAND = re.compile(r"^(?:(?:alpha|beta)-(?=[dl]-))?(?:\(([rs])\)|([dl]))-")


def hand(name: str) -> str:
    """The d, l, r or s a name starts with; alpha-D- is d."""
    s = name.lower()
    for g, w in GREEK.items():
        s = s.replace(g, w)
    m = HAND.match(s)
    return (m[1] or m[2]) if m else ""


def folded(names: list[str]) -> set[str]:
    """backed_records.keys_of, which drops keys of one or two characters. Rhea writes a generic acceptor as "A", so a name
    left without a key keeps itself whole; else its reaction could never be found."""
    return set().union(*(keys_of([n]) or {n.strip().lower()} for n in names if n.strip()))


def record_keys(name: str) -> set[str]:
    return {f"{hand(name)}|{k}" for k in folded([name])}


def handed(names: list[str]) -> set[str]:
    """Keys of one compound's names that keep D- and L-, (R)- and (S)- apart, which backed_records.keys_of does not. A
    compound none of whose names tells the hand fits any."""
    if any(map(hand, names)):
        return set().union(*map(record_keys, names))
    return {f"{h}|{k}" for h in ("", *"dlrs") for k in folded(names)}


class Compounds:
    """KEGG's compounds under every name, read once."""

    def __init__(self, rec: Records):
        rec.cpd("")  # reads the list
        self.names, self.at = rec._cpd, {}
        for cid, names in self.names.items():
            for k in handed(names):
                self.at.setdefault(k, set()).add(cid)

    def of(self, c: dict) -> tuple[set[str], set[str]]:
        """(the keys of a run compound with KEGG's names for its id, the KEGG ids under any of them)."""
        names = [n for n in [c.get("name"), *([] if c.get("is_class") else c.get("synonyms", []))] if n]
        keys = handed(names + self.names.get(c.get("kegg"), []))
        return keys, {i for k in keys for i in self.at.get(k, ())} | ({c["kegg"]} if c.get("kegg") else set())


def proteins(f, taxon) -> list[dict]:
    """The organism's reviewed proteins that have a reaction."""
    def ask(more: str) -> list[dict]:
        d = f.get_json(f"{UNIPROT}/stream", {"query": f"taxonomy_id:{taxon} AND reviewed:true AND cc_catalytic_activity:*{more}",
                                             "fields": "accession,gene_names,protein_name,cc_catalytic_activity,cc_pathway", "format": "json"})
        return (d or {}).get("results") or []
    return ask(REFERENCE) or ask("")


def species(f, taxon) -> list[dict]:
    """Every reaction of the organism's reviewed proteins."""
    return merge(proteins(f, taxon))


def merge(entries: list[dict]) -> list[dict]:
    """One record per Rhea id, its sides as keys. ``ways``: every direction the proteins give it (``turned`` of
    uniprot_go.reactions), with None where one gives none. ``paths``: the parts of the proteins' pathway lines."""
    out: dict[str, dict] = {}
    for e in entries:
        paths = {p for c in e.get("comments") or [] if c.get("commentType") == "PATHWAY" for x in c["texts"] for p in x["value"].split(";")}
        for c in e.get("comments") or []:  # one at a time: an entry can list a reaction twice, once for each way
            for r in reactions([{**e, "comments": [c]}])[0]:
                got = out.setdefault(r["id"], {**r, "ways": set(), "paths": set(), "sides": [[record_keys(n) for n in r[s]] for s in ("left", "right")]})
                got["ways"].add(r["turned"])
                got["paths"] |= paths
                got["genes"] += [g for g in r["genes"] if g not in got["genes"]]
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
    """(the organism's reactions that are this step, whether every one of them is only given the other way)."""
    near = {id(r): r for k in set().union(*ins) for r in index.get(k, [])}.values()
    hit = [r for r in near if same_reaction(ins, outs, *r["sides"])]
    against = [len(r["ways"]) == 1 and None not in r["ways"] and written(ins, outs, *r["sides"]) == next(iter(r["ways"])) for r in hit]
    return hit, bool(hit) and all(against)


def at_kegg(rec: Records, code: str | None, ins: list[set], outs: list[set]) -> tuple[list[str], list[str], bool]:
    """(the KEGG reactions that are this step, the organism's genes for their orthologs, whether every one of them has
    orthologs to ask about). ``ins`` and ``outs`` are KEGG ids. A reaction KEGG calls spontaneous needs no gene."""
    a, b = set().union(*ins), set().union(*outs)
    if not all(ins + outs):
        return [], [], False
    rids = sorted(r for r, got in links(rec.f, sorted(a | b)).items() if got & a and got & b)
    rec.load({("KEGG", r) for r in rids})
    hit = [r for r in rids if (got := rec.memo.get(("KEGG", r))) and same_reaction(ins, outs, got[0], got[1])]
    if free := [r for r in hit if rec.memo["KEGG", r][3]]:
        return hit, [f"{free[0]} is spontaneous"], True
    if not hit or not code:
        return hit, [], False
    ko, has = ko_genes(rec.f, code, hit)
    return hit, sorted({g for ks in ko.values() for k in ks for g in has.get(k, [])}), all(r in ko for r in hit)


def cites(r: dict) -> set[str]:
    return {"UniProt" if e["db"] == "Rhea" else e["db"] for e in r.get("evidence", []) if e.get("db")}


def other_compounds(rec: Records, r: dict, ins: list[set], outs: list[set]) -> list[str]:
    """The records the step cites when it cites KEGG alone, all of them could be read and none is the step."""
    ids = [e.get("accession") or "" for e in r.get("evidence", []) if e.get("db")]
    if cites(r) != {"KEGG"}:
        return []
    rec.load({("KEGG", x) for x in ids})
    got = [rec.memo.get(("KEGG", x)) for x in ids]
    return ids if all(got) and not any(same_reaction(ins, outs, g[0], g[1]) for g in got) else []


def check(pw: dict, rec: Records, kegg: Compounds, index: dict, gold: dict | None = None) -> list[dict]:
    """``index``: by_compound(species(...)) of the run's organism."""
    comp = {c["id"]: c for c in pw.get("compounds", [])}
    keys = {i: kegg.of(c) for i, c in comp.items()}
    code = organism_code(rec.f, pw.get("organism") or "")
    out = []
    for r in pw.get("reactions", []):
        if r.get("status") == "possible" or r.get("summary_of"):
            continue
        a, b = mains(comp, r["inputs"]), mains(comp, r["outputs"])
        ins, outs = ([keys[i][1] for i in side] for side in (a, b))
        s = {"id": r["id"], "a": a, "b": b, "step": " -> ".join(" + ".join(comp[i]["name"] for i in side) for side in (a, b)),
             "result": "undecided", "by": "", "outside": "", "why": "no record joins these compounds"}
        out.append(s)
        if not a or not b:
            s["why"] = "a side is empty"
            continue
        uni, against = at_uniprot(index, [keys[i][0] for i in a], [keys[i][0] for i in b])
        rids, genes, asked = at_kegg(rec, code, ins, outs)
        by = {k for k, v in (("UniProt", uni), ("KEGG", genes)) if v}
        s["by"], s["filed"] = " + ".join(sorted(by)), any(filed(x, pw.get("name") or "") for x in uni)
        if against and not r.get("reversible"):
            s.update(result="backwards", why=f"{uni[0]['id']} {uni[0]['genes'][0]}: UniProt gives the other way only")
        elif by:
            s.update(result="real", outside="yes" if by - cites(r) else "no",
                     why="; ".join([f"{x['id']} {', '.join(x['genes'][:3])}" for x in uni[:1]] + [f"{', '.join(rids[:2])} {', '.join(genes[:3])}"] * bool(genes)))
        elif rids and asked:
            s.update(result="no gene", why=f"{', '.join(rids[:2])}: no {code} gene for its orthologs and no reviewed protein")
        elif rids:
            s["why"] = f"{', '.join(rids[:2])}: a reaction without orthologs, or no organism code, so no gene can be looked up"
        elif all(comp[i].get("kegg") for i in a + b) and (bad := other_compounds(rec, r, ins, outs)):
            s.update(result="wrong compounds", why=f"{', '.join(bad)} holds other compounds")
    place(pw, rec, gold, out, comp, keys, index)
    return out


def words(name: str) -> set[str]:
    """The main words of a pathway name; the route is none ("glycerol degradation via glycerol kinase pathway")."""
    found = re.findall(r"[a-z0-9]+", plain(re.sub(r"\([^)]*\)| (?:via|into) .*", " ", name)))
    return {re.sub(r"(?<=\w{3})s$", "", w) for w in found if w not in GENERIC}  # "sugars" is "sugar"


def filed(r: dict, name: str) -> bool:
    """A protein of the reaction has a pathway line about the name: all main words of one part of it are in the name, as
    backed.about asks of a KEGG title."""
    return any(w and w <= words(name) for w in map(words, r["paths"]))


def uniprot_reference(name: str, index: dict) -> set[str]:
    """Compounds of the reactions UniProt files under the name."""
    found = {id(r): r for rs in index.values() for r in rs}.values()
    return {k for r in found if filed(r, name)
            for n in r["left"] + r["right"] if not currency({"name": n}) for k in folded([n])}


def place(pw: dict, rec: Records, gold: dict | None, out: list[dict], comp: dict, keys: dict, index: dict) -> None:
    """Turn each "real" step into supported, neighbour, unrelated, not placed or undecided."""
    real = [s for s in out if s["result"] == "real"]
    main = lambda ids: [i for i in ids if not currency(comp[i])]  # noqa: E731
    # Reactome is out of reach in the cloud, and the answer must not hang on the machine
    ref = reference(rec, pw, gold, curated=False) if real else set()
    # a compound the source of ``ref`` does not know may be in it under another name, so it proves nothing
    unnamed = {i for i, (_, cids) in keys.items() if not cids}
    if real and not ref:
        ref = uniprot_reference(pw.get("name") or "", index)
        unnamed = {i for i, (names, _) in keys.items() if not names & index.keys()}
    known = {i for i, c in comp.items() if compound_keys(c) & ref and not currency(c)}
    joined = [(set(s["a"]), set(s["b"])) for s in real]
    for s in real:
        s["c"] = part_c(main(s["a"]), main(s["b"]), known, joined, unnamed)
    inside = set().union(*(main(s["a"] + s["b"]) for s in real if s["c"] == "pass"))
    for s in real:
        s["result"] = ("not placed" if not ref else "supported" if s["c"] == "pass" else "neighbour" if inside & set(main(s["a"] + s["b"]))
                       else "unrelated" if s["c"] == "fail" and not s["filed"] else "undecided")


class Checker:
    """One set of records for many runs. Set SLIM_CACHE_DIR, or it is in slim/.env, to share the pipeline's cache."""

    def __init__(self) -> None:
        self.rec = Records(fetcher(str(config.load().cache_dir), UrllibFetcher(Throttle(GAP), timeout=90)))
        self.kegg, self.organisms = Compounds(self.rec), {}

    def run(self, folder: Path, gold: dict | None = None) -> list[dict]:
        pw = json.loads((folder / "pathway.json").read_text(encoding="utf-8"))
        if (taxon := pw.get("taxon")) not in self.organisms:
            self.organisms[taxon] = by_compound(species(self.rec.f, taxon)) if taxon else {}
        return check(pw, self.rec, self.kegg, self.organisms[taxon], gold)


def tally(steps: list[dict]) -> Counter:
    n = Counter(s["result"] for s in steps)
    n["outside"] = sum(s["result"] in HOLDS and s["outside"] == "yes" for s in steps)
    return n


def write(path: Path, rows: list[dict], *first: str) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, [*first, "id", "result", "by", "outside", "step", "why"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", nargs="+", type=Path, help="run folder")
    ap.add_argument("--gold", type=Path, help="a known-steps file for these runs; without it only KEGG titles say what belongs")
    ap.add_argument("--out", type=Path, help="write every step to this CSV")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    gold = json.loads(a.gold.read_text(encoding="utf-8")) if a.gold else None
    checker, rows = Checker(), []
    for folder in a.run:
        if why := unscored(folder) or ("" if (folder / "pathway.json").exists() else "no pathway.json"):
            print(f"{folder}: {why}")
            continue
        steps = checker.run(folder, gold)
        n = tally(steps)
        print(f"{folder}: {len(steps)} solid: " + ", ".join(f"{n[k]} {k}" for k in RESULTS if n[k]) + f" | {n['outside']} hold by an outside source")
        rows += [{"run": str(folder), **s} for s in steps]
    if a.out:
        write(a.out, rows, "run")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except FetchError as err:
        sys.exit(f"stopped: {err}. Answers so far are cached; run it again.")
