"""BACKED and COVERED: the two scores of a finished run (job 91). No model call.

    python tests/set/backed.py <batch>... [--hold] [--detail out.json]   (<batch>/runs/<row>/pathway.json)

BACKED = solid reactions that pass all three parts / all solid reactions (transports and hidden summary steps left out).
Each part is pass, fail or cannot (never counted as backed). The run's solid/possible status only picks the steps scored.
  a  a record or quote on the step is that reaction. Record (KEGG, Rhea, Reactome, Plant Reactome: read again by its id;
     PlantCyc: the equation in the evidence note): every main compound of the inputs on one side and every main compound of
     the outputs on the other, either direction. Quote: it names a main input and a main output (a name inside a longer
     compound or enzyme name does not count); one side only is cannot, and so is a record that does not match a step with
     an unidentified main compound. A bracketed carrier protein is a side compound.
  b  the species: a record of that species (Reactome R-HSA, R-ATH, AraCyc), a quote or paper title that names it, a KEGG
     gene of the species for an EC of the matching record (else of the step's enzyme), or a spontaneous KEGG reaction. With
     no EC, or an EC only the step claims: a gene for a KEGG reaction of the step's compounds; with no EC at all, else the
     enzyme's UniProt entry. An EC with no gene is fail.
  c  the pathway: a main input and a main output are reference compounds of the named subject (a side that is all currency
     is not asked). Reference: the row's gold steps; KEGG maps and modules whose title is about the subject (no such map:
     the combined maps that name it); Reactome, Plant Reactome or AraCyc pathways about it. A compound outside it counts
     when steps that pass a join it to a second reference compound (a skipped intermediate). No reference is cannot.
     This is not the pipeline's scope rule: no scope label, no hub count, no connected part of the run's own graph.
COVERED = gold steps the solid reactions find (score.match) / gold steps; "dashed" counts possible ones too. Hold rows: --hold only, totals only.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
SLIM = HERE.parents[1]
sys.path[:0] = [str(HERE), str(SLIM)]
from score import CURRENCY, CURRENCY_IDS, GREEK, loose_name, match, norm  # noqa: E402

from t2pw_slim.inputs.target import target_of  # noqa: E402
from t2pw_slim.lookup import plantcyc, reactome, sources  # noqa: E402
from t2pw_slim.lookup.http import FetchError, Throttle, UrllibFetcher  # noqa: E402
from t2pw_slim.lookup.kegg import genes, organism_code  # noqa: E402
from t2pw_slim.lookup.kegg_link import links  # noqa: E402
from t2pw_slim.lookup.kegg_parse import BASE, entries, equation, ko_genes  # noqa: E402
from t2pw_slim.lookup.net import fetcher  # noqa: E402
from t2pw_slim.lookup.quote_judge import ABBREV, EPITHETS, target_terms  # noqa: E402
from t2pw_slim.vendor.currency import is_currency  # noqa: E402

FULL_EC = re.compile(r"\d+\.\d+\.\d+\.\d+")
GENERIC = set("biosynthesis synthesis metabolism degradation catabolism pathway cycle and of the d l acid from to".split())


def keys_of(names, ids=()) -> set[str]:
    out = {k for n in names if n for k in (norm(n), loose_name(n)) if len(k) > 2}
    return out | {str(i).upper() for i in ids if i}


def compound_keys(c: dict) -> set[str]:
    return keys_of([c.get("name")] + ([] if c.get("is_class") else c.get("synonyms", [])), [c.get("kegg"), c.get("chebi")])


def currency(c: dict) -> bool:
    name = (c.get("name") or "").lower().strip()
    ids = {str(c.get(f) or "").upper() for f in ("kegg", "chebi")}
    return (name[:1], name[-1:]) == ("[", "]") or name in CURRENCY or bool(ids & CURRENCY_IDS) or is_currency(name, chebi=c.get("chebi"), kegg=c.get("kegg"))


def mains(comp: dict, parts: list) -> list[str]:  # ids of a side's main compounds; all currency: all of it
    ids = [p["ref"] for p in parts if p["ref"] in comp]
    return [i for i in ids if not currency(comp[i])] or ids


def same_reaction(ins: list[set], outs: list[set], left: list[set], right: list[set]) -> bool:
    """Every input on one side of the record and every output on the other, either way round."""
    on = lambda xs, side: all(any(x & y for y in side) for x in xs)  # noqa: E731
    return bool(ins and outs) and (on(ins, left) and on(outs, right) or on(ins, right) and on(outs, left))


def plain(text: str) -> str:
    s = re.sub(r"<[^>]+>", "", str(text or "")).lower()
    for g, w in GREEK.items():
        s = s.replace(g, w)
    return re.sub(r"ic acid\b", "ate", re.sub(r"[\s\u2010-\u2015\-]+", " ", s)).strip()


def mentions(quote: str, names: dict[str, list[str]], enzymes: list[str]) -> set[str]:
    """The ids whose name the quote holds. Longest names first, each taking its text, so "glucose" is not read out of
    "glucose 6-phosphate"; an enzyme's name, or a name before an "...ase" word, is no mention."""
    text = plain(quote)
    words: dict[str, set[str]] = {plain(n): set() for n in enzymes}
    for i, ns in names.items():
        for n in ns:
            words.setdefault(plain(n), set()).add(i)
    hit: set[str] = set()
    for word, cids in sorted((w for w in words.items() if len(w[0]) > 2 or re.search(r"[a-z]\d", w[0])), key=lambda w: (-len(w[0]), w[0])):
        rx = re.compile(r"(?<![a-z0-9])" + re.escape(word) + r"(?:s\b)?(?![a-z0-9])")
        for m in list(rx.finditer(text)):
            if not re.match(r"[ ]?[a-z]*ases?\b", text[m.end():]):
                hit |= cids
            text = text[:m.start()] + "#" * (m.end() - m.start()) + text[m.end():]
    return hit


class Records:
    """The records a step cites, read once: {(db, accession): (left, right, ecs, spontaneous)} or None (unreadable)."""

    def __init__(self, f):
        self.f, self.memo, self._cpd, self._ids = f, {}, None, {}

    def text(self, path: str) -> str:
        return self.f.get_text(BASE + path) or ""

    def cpd(self, cid: str) -> set[str]:
        if self._cpd is None:
            rows = (ln.partition("\t") for ln in self.text("list/compound").splitlines())
            self._cpd = {a.split(":")[-1]: b.split("; ") for a, _, b in rows}
        return keys_of(self._cpd.get(cid, []), [cid])

    def ids(self, keys: set[str]) -> set[str]:
        """KEGG compounds under any of these names or ids."""
        if not self._ids:
            self.cpd("")
            for cid, names in self._cpd.items():
                for k in keys_of(names, [cid]):
                    self._ids.setdefault(k, set()).add(cid)
        return {c for k in keys for c in self._ids.get(k, ())}

    def load(self, want: set[tuple[str, str]]) -> None:
        kegg = sorted(a for d, a in want - set(self.memo) if d == "KEGG" and re.fullmatch(r"R\d{5}", a))
        for rid, e in entries(self.f, "rn", kegg).items():
            left, right = ([self.cpd(c) for c, _ in s] for s in equation(" ".join(e.get("EQUATION", []))))
            ecs = [x for ln in e.get("ENZYME", []) for x in ln.split()]
            spont = bool(re.search(r"(?i)spontaneous|non-?enzymatic", " ".join(e.get("COMMENT", []))))
            self.memo["KEGG", rid] = (left, right, ecs, spont)
        rhea = sorted(a for d, a in want - set(self.memo) if d == "Rhea")
        for i in range(0, len(rhea), 40):
            tsv = self.f.get_text(sources.RHEA, {"query": " OR ".join(a.lower() for a in rhea[i:i + 40]), "format": "tsv",
                                                 "columns": "rhea-id,equation,chebi-id,ec", "limit": 100}) or ""
            for row in csv.DictReader(tsv.splitlines(), delimiter="\t"):
                if len(eq := row["Equation"].split(" = ")) != 2:
                    continue
                sides = [[re.sub(r"^(\d+|n|\d*n[+-]\d+) ", "", p) for p in s.split(" + ")] for s in eq]
                chebi, n = (row["ChEBI identifier"] or "").split(";"), len(sides[0]) + len(sides[1])
                it = iter(chebi if len(chebi) == n else [""] * n)
                left, right = ([keys_of([n], [next(it)]) for n in s] for s in sides)
                self.memo["Rhea", row["Reaction identifier"]] = (left, right, FULL_EC.findall(row.get("EC number") or ""), False)

    def get(self, ev: dict):
        db, acc = ev.get("db"), ev.get("accession") or ""
        if db == "PlantCyc":
            eq = re.sub(r"^.*?data dump[^)]*\): ", "", ev.get("note") or "")
            if len(sides := plantcyc.ARROW.split(eq, maxsplit=1)) != 2:
                return None
            left, right = ([keys_of([n]) for n, _ in plantcyc._side(s)] for s in sides)
            return left, right, FULL_EC.findall(acc), False
        if db in reactome.SITES and (db, acc) not in self.memo:
            base = reactome.SITES[db]
            r = self.f.get_json(base + f"data/query/enhanced/{acc}") or {}
            left, right = ([keys_of(e["syns"] + [e["name"]], [e["chebi"]]) for x in r.get(k) or []
                            for e in [reactome._entity(self.f, base, x)]] for k in ("input", "output"))
            self.memo[db, acc] = (left, right, [], False) if left and right else None
        return self.memo.get((db, acc))


def names_species(organism: str, quote: str, title: str) -> bool:
    pat = target_terms(organism)
    if pat is None or pat.search(quote or ""):
        return pat is not None
    other = any(b in EPITHETS and not pat.search(f"{a}. {b}") for a, b in ABBREV.findall(quote or ""))
    return not other and bool(pat.search(title or ""))


def of_species(organism: str, db: str, acc: str) -> bool:  # curated for the species: R-HSA-, R-ATH-, AraCyc
    w = organism.split() + ["", ""]
    if db == "PlantCyc":
        return w[:2] == ["Arabidopsis", "thaliana"]
    return bool(w[1]) and db in reactome.SITES and acc.startswith(f"R-{(w[0][:1] + w[1][:2]).upper()}-")


def title_words(title: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", re.sub(r"\([^)]*\)", " ", title.split("=>")[0].split(",")[0]).lower())) - GENERIC


def about(name: str, title: str) -> bool:  # a map or module title is about the name: all its main words are in it
    words = title_words(title)
    return bool(words) and words <= title_words(name)


def curated_reference(rec: Records, pw: dict) -> set[str]:
    """Compounds of the Reactome, Plant Reactome and AraCyc pathways about the name, for the species they cover."""
    name, out = pw.get("name") or "", set()
    at = SimpleNamespace(taxon=pw.get("taxon"), lineage=pw.get("lineage"), organism=pw.get("organism"))
    if site := reactome.site_for(at):
        base = reactome.SITES[site]
        tree = rec.f.get_json(base + f"data/eventsHierarchy/{at.taxon}") or []
        nodes = [n for n in reactome._walk(tree) if n.get("type") == "Pathway" and about(name, n["name"])]
        rids = dict.fromkeys(x["stId"] for x in reactome._walk(nodes) if x.get("type") == "Reaction")
        for rid in list(rids)[:reactome.MAX_STEPS * 2]:
            got = rec.get({"db": site, "accession": rid})
            for keys in (got[0] + got[1]) if got else []:
                out |= keys
    if plantcyc.site_for(at):
        for steps in plantcyc.parse(rec.f.get_text(plantcyc.URL) or "", name).values():
            out |= keys_of(n for ins, outs, _ in steps for n, _ in ins + outs if not is_currency(n))
    return out


def reference(rec: Records, pw: dict, gold: dict | None) -> set[str]:  # the subject's compounds; empty: cannot judge
    out: set[str] = set()
    for g in (gold or {}).get("steps", []):
        for side, ids in (("inputs", "input_chebi"), ("outputs", "output_chebi")):
            names = [n for n in g.get(side, []) if not is_currency(n) and n.lower() not in CURRENCY]
            out |= keys_of(names, [i for i in g.get(ids, []) if str(i).upper() not in CURRENCY_IDS] if names else [])
    for listing, link in (("list/pathway", "link/compound/map"), ("list/module", "link/compound/md:M")):
        rows = [(re.sub(r"\D", "", mid), title) for mid, _, title in (ln.partition("\t") for ln in rec.text(listing).splitlines())]
        rows = [(n, t) for n, t in rows if not (listing == "list/pathway" and n.startswith(("011", "012")))]  # no overview maps
        fit = [n for n, t in rows if about(pw.get("name") or "", t)]
        if not fit and listing == "list/pathway":  # "Methionine metabolism" is KEGG's "Cysteine and methionine metabolism"
            fit = [n for n, t in rows if title_words(pw.get("name") or "") and title_words(pw["name"]) <= title_words(t)]
        for num in fit:
            for ln in rec.text(link + num).splitlines():
                cid = ln.split(":")[-1]
                if not is_currency("", kegg=cid):
                    out |= rec.cpd(cid)
    out |= curated_reference(rec, pw)
    if out:
        out |= keys_of(target_of(pw.get("name") or "").split(" and "))
    return out


def belongs(ins: list[str], outs: list[str], known: set[str], links: list[tuple[set, set]]) -> bool:
    """A main input and a main output are reference compounds (ids in ``known``). One that is not still counts when the
    ``links`` (the sides of steps that pass a) join it to a reference compound this step does not use."""
    here = set(ins) | set(outs)  # an empty side is one that is all currency: not asked
    bridge = lambda x: any(x in a and (b & known) - here or x in b and (a & known) - here for a, b in links)  # noqa: E731
    ok = lambda side: not side or any(x in known for x in side)  # noqa: E731
    return ok(ins) and (ok(outs) or any(map(bridge, outs))) or ok(outs) and any(map(bridge, ins))


def judge(pw: dict, rec: Records, gold: dict | None) -> list[dict]:
    comp = {c["id"]: {**c, "name": re.sub(r"^\d+ ", "", c.get("name") or "")} for c in pw.get("compounds", [])}
    prot = {p["id"]: p for p in pw.get("proteins", [])}
    titles = {p["id"]: p.get("title") or "" for p in pw.get("papers", [])}
    steps = [r for r in pw.get("reactions", []) if r.get("status") != "possible" and not r.get("summary_of")]
    keys = {i: compound_keys(c) for i, c in comp.items()}
    names = {i: [c.get("name")] + ([] if c.get("is_class") else c.get("synonyms", [])) for i, c in comp.items()}
    rec.load({(e["db"], e["accession"]) for r in steps for e in r.get("evidence", []) if e.get("db") and e.get("accession")})
    code = organism_code(rec.f, pw.get("organism") or "")
    out = []
    for r in steps:
        ins, outs = mains(comp, r["inputs"]), mains(comp, r["outputs"])
        enz = [prot[i] for i in r.get("enzymes", []) if i in prot]
        verdicts, used, ecs, spont = [], [], [], False
        of_sp = None
        for e in r.get("evidence", []):
            if e.get("kind") == "paper" and e.get("quote"):
                said = mentions(e["quote"], names, [p["name"] for p in prot.values()])
                sides = bool(said & set(ins)) + bool(said & set(outs))
                verdicts.append(["fail", "cannot", "pass"][sides])
                if sides == 2 and names_species(pw.get("organism") or "", e["quote"], titles.get(e.get("paper"), "")):
                    of_sp = of_sp or f"paper {e.get('paper')}"
            elif e.get("db") in ("KEGG", "Rhea", "PlantCyc", *reactome.SITES):
                got = None
                with contextlib.suppress(FetchError):
                    got = rec.get(e)
                if got is None:
                    verdicts.append("cannot")
                    continue
                left, right, rec_ecs, sp = got
                if same_reaction([keys[i] for i in ins], [keys[i] for i in outs], left, right):
                    verdicts.append("pass")
                    used.append(f"{e['db']} {e['accession']}")
                    ecs += rec_ecs
                    spont = spont or sp
                    if of_species(pw.get("organism") or "", e["db"], e["accession"]):
                        of_sp = of_sp or f"record {e['accession']}"
                else:  # a compound the run never identified may only go by another name
                    verdicts.append("fail" if all(comp[i].get("kegg") or comp[i].get("chebi") for i in ins + outs) else "cannot")
        a = next((v for v in ("pass", "cannot") if v in verdicts), "fail")
        b, why = species_part(rec, pw, code, of_sp, spont, ecs or r.get("ec", []) + [x for p in enz for x in p.get("ec", [])], bool(ecs),
                              [u.split()[1] for u in used if u.startswith("KEGG")], enz,
                              [keys[i] for i in ins], [keys[i] for i in outs])
        out.append({"id": r["id"], "ins": ins, "outs": outs, "a": a, "b": b, "b_why": why, "a_by": used,
                    "text": " + ".join(comp[i]["name"] for i in ins) + " -> " + " + ".join(comp[i]["name"] for i in outs),
                    "enzymes": [p["name"] for p in enz],
                    "evidence": [f"{e.get('db') or e.get('paper')} {e.get('accession') or e.get('quote') or ''}" for e in r["evidence"]]})
    known_keys = reference(rec, pw, gold)
    known = {i for i, k in keys.items() if k & known_keys and not currency(comp[i])}
    joined = [(set(s["ins"]), set(s["outs"])) for s in out if s["a"] == "pass"]
    for s in out:
        ins, outs = ([i for i in s.pop(side) if not currency(comp[i])] for side in ("ins", "outs"))
        s["c"] = "cannot" if not known_keys or not ins + outs else "pass" if belongs(ins, outs, known, joined) else "fail"
    return out


def by_compounds(rec: Records, ins: list, outs: list) -> list[str]:
    """ECs of the KEGG reactions that are this step, found by its compounds (their keys, a side each)."""
    a, b = (rec.ids(set().union(*side)) for side in (ins, outs))
    if not a or not b:
        return []
    rids = sorted(r for r, got in links(rec.f, sorted(a | b)).items() if got & a and got & b)
    rec.load({("KEGG", r) for r in rids[:60]})
    return [x for r in rids[:60] if (got := rec.memo.get(("KEGG", r)))
            and same_reaction(ins, outs, got[0], got[1]) for x in got[2]]


def species_part(rec: Records, pw: dict, code, of_sp, spont, ecs, recorded, rids, enz, ins, outs) -> tuple[str, str]:
    def gene(found: list) -> str:
        got = {k: v for k, v in genes(rec.f, code, found).items() if v} if found else {}
        return next((f"{code} gene {v[0]} for EC {k}" for k, v in got.items()), "")
    if of_sp:
        return "pass", of_sp
    if spont:
        return "pass", "spontaneous (KEGG)"
    full = sorted({x for x in ecs if FULL_EC.fullmatch(x)})
    of_compounds = lambda: gene(sorted({x for x in by_compounds(rec, ins, outs) if FULL_EC.fullmatch(x)}))  # noqa: E731
    try:
        if code and full:
            if hit := gene(full) or ("" if recorded else of_compounds()):
                return "pass", hit
            return "fail", f"{code} has no gene for EC {', '.join(full)}"
        if code and rids:
            ko, has = ko_genes(rec.f, code, sorted(rids))
            got = [g for k in ko.values() for x in k for g in has.get(x, [])]
            if got:
                return "pass", f"{code} gene {got[0]} by KEGG ortholog"
        # no EC on the step: a gene proves it, no gene proves nothing (another reaction of these compounds may be meant)
        if code and (hit := of_compounds()):
            return "pass", f"{hit} of the KEGG reaction of these compounds"
    except FetchError:
        return "cannot", "KEGG could not be reached"
    own = next((p for p in enz if p.get("uniprot") and p.get("taxon") == pw.get("taxon")), None)
    return ("pass", f"UniProt {own['uniprot']} of the species") if own else ("cannot", "no EC, ortholog or species enzyme to test")


def covered(pw: dict, gold: dict) -> tuple[int, int, int]:  # gold steps found: by solid, with dashed; all
    both = {**pw, "reactions": [{**r, "status": "filled"} if r.get("status") == "possible" else r for r in pw.get("reactions", [])]}
    return len(match(pw, gold)[0]), len(match(both, gold)[0]), len(gold.get("steps", []))


def tally(steps: list[dict]) -> Counter:
    t = Counter(solid=len(steps))
    for s in steps:
        parts = [s[p] for p in "abc"]
        t["backed"] += parts == ["pass"] * 3
        t["cannot"] += "fail" not in parts and "cannot" in parts
        for p in "abc":
            t["fail " + p] += s[p] == "fail"
    return t


def line(t: Counter) -> str:
    pct = lambda a, b: f"{a}/{b}" + (f" ({100 * a / b:.0f}%)" if b else "")  # noqa: E731
    return (f"BACKED {pct(t['backed'], t['solid'])}; failed a {t['fail a']}, b {t['fail b']}, c {t['fail c']}; cannot tell {t['cannot']}"
            f" | COVERED {pct(t['held'], t['known'])}, dashed counted {pct(t['dashed'], t['known'])}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("batch", nargs="+")
    ap.add_argument("--map", action="append", help="n,pw,set CSV (default: pb36, fresh24, dev24 in C:/t/fast)")
    ap.add_argument("--golds", default="C:/t/fast/pbgold", help="PathBank golds of the map rows")
    ap.add_argument("--hold", action="store_true", help="score only the held-out rows, totals only")
    ap.add_argument("--detail", help="write every step's verdicts to this JSON file (not with --hold)")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    maps = a.map or [f"C:/t/fast/{m}_map.csv" for m in ("pb36", "fresh24", "dev24")]
    pb = {r["n"]: r for m in maps for r in csv.DictReader(open(m, encoding="utf-8"))}
    sets = {r["key"]: r for r in csv.DictReader((HERE / "set.csv").open(encoding="utf-8"))}
    rec = Records(fetcher(os.environ.get("SLIM_CACHE_DIR") or SLIM / ".cache", UrllibFetcher(Throttle(), timeout=90)))  # Rhea can take 40 s
    detail = []
    for batch in map(Path, a.batch):
        total, rows = Counter(), 0
        for d in sorted((batch / "runs").iterdir(), key=lambda p: (len(p.name), p.name)):
            row = pb.get(d.name, {})
            if (row.get("set") == "hold") != a.hold or not (d / "pathway.json").exists():
                continue
            mine = sets.get(d.name[2:], {}).get("pathbank") if d.name.startswith("s_") else None
            gf = HERE.parent / "gold" / f"{mine}.json" if mine else Path(a.golds) / f"{row.get('pw')}.json"
            gold = json.loads(gf.read_text(encoding="utf-8")) if gf.exists() else None
            pw = json.loads((d / "pathway.json").read_text(encoding="utf-8"))
            steps = judge(pw, rec, gold)
            t = tally(steps)
            if gold:
                t["held"], t["dashed"], t["known"] = covered(pw, gold)
            total += t
            rows += 1
            if not a.hold:
                print(f"{d.name}: {line(t)}")
                detail += [{"batch": str(batch), "row": d.name, "pathway": pw.get("name"), "organism": pw.get("organism"), **s} for s in steps]
        print(f"ALL {batch} ({'hold, ' if a.hold else ''}{rows} rows): {line(total)}")
    if a.detail and not a.hold:
        Path(a.detail).write_text(json.dumps(detail, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
