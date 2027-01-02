"""Compound ids: ChEBI first, PubChem when ChEBI has no exact name, HMDB when ChEBI gave none, nucleic acids.

The paper's name stays the display name; database names go to synonyms. Several exact hits: chebi_pick picks one
form; when it cannot, the neutral form is taken, else the first hit, and the rest are suggestions. A failed call
writes a Check with verdict unknown. KEGG ids come only from ChEBI cross-references (P-17); nothing here calls
rest.kegg.jp.
# from src/t2pw/clean_model/fill/fill.py at 7d6d9dce: _chebi_details 151-165, _fill_compounds 168-205
#   (its refusal at 190-193 to give one ChEBI id to two names becomes a flag in checks/identity.py).
# same_molecule from src/t2pw/service/final_payload_reactions.py:147-184 (currency, id, ChEBI family, name;
#   the skeleton test is left out).
# nucleic wording from src/t2pw/service/final_payload_nucleic.py apply_paper_nucleic_types 135-187.
"""
from __future__ import annotations

import re
from typing import Any, Optional

from ..build.merge import name_key
from ..model import Compound, Evidence, Pathway
from ..vendor.currency import family, is_currency
from . import abbrev, chebi_pick
from . import sources as S
from . import sources_more as M
from .http import FetchError
from .sources import long_short

XREF = {"kegg": "kegg_compound", "hmdb": "hmdb", "pubchem": "pubchem", "cas": "cas", "drugbank": "drugbank"}
RNA_WORDS = re.compile(r"\b(m?RNA|miRNA|lncRNA|siRNA|tRNA|rRNA|snoRNA|transcripts?)\b|\bmiR-\d", re.I)
DNA_WORDS = re.compile(r"\b(DNA|gene|promoter|locus|cDNA)\b", re.I)
FORMULA = re.compile(r"(?:[A-Z][a-z]?\d*)+(?:\(\d*[+-]\)|\d*[+-])?")  # "SO4(2-)" too


def guarded(name: str, respelled: bool = False) -> bool:
    """A short name that must not take an id from a database alias alone (ASA is not aspirin, FAs is not ferrous
    ammonium sulfate). Currency molecules (ATP, CoA, Pi) and formulas with a digit or charge (H2O2, NO3-) are exempt.
    ``respelled``: a digit that was a subscript proves no formula (P4 may be progesterone); only a charge does."""
    if not abbrev.looks_abbrev(name) or is_currency(name):
        return False
    return not (FORMULA.fullmatch(name) and re.search(r"[+-]" if respelled else r"[\d+-]", name))


def chebi_num(v: Any) -> Optional[str]:
    m = re.search(r"\d+", str(v or ""))
    return m.group(0) if m else None


def family_near(families: dict[str, Any], n: str) -> set[str]:
    """ChEBI numbers within two family links of n, read both ways: ATP and ATP(4-) are both linked to ATP(3-)."""
    adj: dict[str, set[str]] = {}
    for a, bs in families.items():
        for b in bs:
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)
    one = adj.get(n, set())
    return (one | {y for x in one for y in adj.get(x, set())}) - {n}


def same_molecule(a: Compound, b: Compound, families: Optional[dict[str, set[str]]] = None) -> Optional[str]:
    """Why a and b are one molecule, or None. families: ChEBI number -> numbers of its conjugate acids,
    bases and tautomers (read from the ChEBI records already fetched)."""
    if is_currency(a.name) or is_currency(b.name):  # NADH and NADH(2-) are one; NAD+ and NADH are two
        return "currency_family" if family(a.name, a.chebi, a.kegg) == family(b.name, b.chebi, b.kegg) else None
    ia, ib = chebi_num(a.chebi), chebi_num(b.chebi)
    if ia and ia == ib:
        return "chebi_id"
    if families and ia and ib and ib in family_near(families, ia):
        return "chebi_family"
    na = {name_key(n) for n in [a.name] + a.synonyms if len(n) >= 3}
    nb = {name_key(n) for n in [b.name] + b.synonyms if len(n) >= 3}
    if na & nb and not (ia and ib):
        return "name"
    return None


def _details(pw: Pathway, c: Compound, info: dict[str, Any], families: dict[str, set[str]]) -> None:
    acc = "CHEBI:" + info["id"]
    for attr in ("formula", "inchikey", "smiles"):
        if info.get(attr) and not getattr(c, attr):
            setattr(c, attr, info[attr])
    if info.get("charge") is not None and c.charge is None:
        try:
            c.charge = int(info["charge"])
        except (TypeError, ValueError):
            pass
    for fld, key in XREF.items():
        vals = info["xrefs"].get(key) or []
        if vals and not getattr(c, fld):
            setattr(c, fld, vals[0])
            c.evidence.append(Evidence(kind="db", db="ChEBI", accession=acc, note=f"{fld} {vals[0]} from ChEBI cross-reference"))
            if len(vals) > 1:
                pw.note(c.id, "info", f"ChEBI lists {len(vals)} {fld} ids for {c.name}; the first ({vals[0]}) is used.")
    for s in [info.get("name")] + (info.get("synonyms") or [])[:10]:
        if s and s != c.name and s not in c.synonyms:
            c.synonyms.append(s)
    if info.get("is_r_group"):
        c.is_class = True
    families.setdefault(info["id"], set()).update(
        r["id"] for r in info.get("relations") or [] if r.get("type") in S.CHEBI_FAMILY_RELATIONS)


def _chebi(pw: Pathway, c: Compound, f: Any, families: dict[str, set[str]], table: dict[str, str],
           respell: bool = False) -> None:
    """``respell``: the second pass, after PubChem, which asks only for ChEBI's spelling of the names (job 137)."""
    if not c.chebi:
        long = (abbrev.expand(c.name, table) or abbrev.COMMON.get(c.name)) if guarded(c.name) else None
        if long and not respell:
            if long not in c.synonyms:
                c.synonyms.insert(0, long)
            pw.note(c.id, "info", f'The paper defines "{c.name}" as "{long}"; the long name is looked up first.')
        names = ([long] if long else []) + [c.name] + c.synonyms
        for name in dict.fromkeys([S.respelled(x) for x in names if S.respelled(x) != x] if respell else names):
            hits = S.chebi_by_name(f, name)
            if hits and guarded(name, respell):
                labels = [h for h in hits if h["match_type"] == "exact_label"]
                if len(labels) != 1:  # only an alias matched the short name: a suggestion, never the id
                    c.suggestions = list(dict.fromkeys(c.suggestions + ["CHEBI:" + h["id"] for h in hits]))
                    pw.note(c.id, "info", f'"{name}" is a short name that matches ChEBI only through an alias '
                                          f'({", ".join(h["label"] for h in hits[:3])}); kept as a suggestion.')
                    continue
                hits = labels
            if (mine := chebi_pick.unguessed(name, hits)) and len(hits) == 1:
                h = hits[0]
                kid = S.structured_child(f, h["id"])
                if kid and S.chebi_compound(f, h["id"])["is_r_group"]:  # job 218: a class is not its one listed member
                    c.suggestions = list(dict.fromkeys(c.suggestions + ["CHEBI:" + kid]))
                    pw.note(c.id, "info", f'"{name}" is CHEBI:{h["id"]} in ChEBI, a class with an R group; its one structured '
                                          f"child CHEBI:{kid} is one member of it and was kept as a suggestion.")
                elif kid:  # job 27: ChEBI's structureless parent entry loses to its one structured child
                    pw.note(c.id, "info", f'"{name}" is CHEBI:{h["id"]} in ChEBI, an entry with no structure; its one structured '
                                          f"child CHEBI:{kid} was taken instead.")
                    h = {**h, "id": kid, "match_type": h["match_type"] + ", the one structured child of the structureless exact hit"}
                c.chebi = "CHEBI:" + h["id"]
                c.evidence.append(Evidence(kind="db", db="ChEBI", accession=c.chebi,
                                           note=h["match_type"] + (" (charged form)" if h["charged"] else "")))
                break
            if hits:
                others = ["CHEBI:" + h["id"] for h in hits]
                chosen = _choose(f, hits, families) if mine else None
                if chosen:
                    c.chebi = "CHEBI:" + chosen[0]
                    h = next(x for x in hits if x["id"] == chosen[0])
                    c.evidence.append(Evidence(kind="db", db="ChEBI", accession=c.chebi,
                                               note=f"{h['match_type']}; one of {len(hits)} forms, chosen as {chosen[1]}"))
                    others.remove(c.chebi)
                    pw.note(c.id, "info", f'"{name}" matches {len(hits)} forms of one molecule in ChEBI; {c.chebi} '
                                          f"was chosen as {chosen[1]}, the others are suggestions.")
                elif real := [x for x in mine if S.structured(S.chebi_compound(f, x["id"]))]:
                    rec = lambda n: S.chebi_compound(f, n) or {}  # noqa: E731
                    h, why = chebi_pick.fallback(name, real, rec, chebi_pick.kegg_chebi(f, c.kegg, rec) if len(real) > 1 else frozenset())
                    c.chebi = "CHEBI:" + h["id"]
                    c.evidence.append(Evidence(kind="db", db="ChEBI", accession=c.chebi,
                                               note=f"{h['match_type']}; one of {len(hits)} exact hits, chosen because: {why}"))
                    others.remove(c.chebi)
                    pw.note(c.id, "info", f'"{name}" matches {len(hits)} ChEBI entries exactly; {c.chebi} '
                                          f"({h['label']}) was chosen because: {why}; the others are suggestions.")
                else:
                    pw.note(c.id, "info", f'"{name}" matches {len(hits)} ChEBI entries exactly, none safe to take; kept as suggestions, no id was set.')
                c.suggestions = list(dict.fromkeys(c.suggestions + others))
                if mine:
                    break  # else a short symbol: another name of the compound may say which molecule
    n = chebi_num(c.chebi)
    if n:
        info = S.chebi_compound(f, n)
        if info:
            _details(pw, c, info, families)
        else:
            pw.note(c.id, "warn", f"ChEBI has no record for {c.chebi}.")


def _choose(f: Any, hits: list[dict[str, Any]], families: dict[str, set[str]]) -> Optional[tuple[str, str]]:
    """Fetch the records of several exact hits and pick one form (chebi_pick); None when they are different molecules."""
    if len(hits) > chebi_pick.MAX_HITS:
        return None
    infos = {h["id"]: i for h in hits if (i := S.chebi_compound(f, h["id"]))}
    chosen = chebi_pick.pick(hits, infos, chebi_pick.pathbank_ids())
    if chosen:  # every charge form of the chosen stereo form counts as the chosen id for Rhea (pH 7.3 species)
        st = chebi_pick._stereo(infos[chosen[0]])
        same = {n: i for n, i in infos.items() if chebi_pick._stereo(i) in ("", st)}
        group = set(same) | {r["id"] for i in same.values() for r in i.get("relations") or []
                             if r.get("type") in S.CHEBI_FAMILY_RELATIONS}
        families.setdefault(chosen[0], set()).update(group - {chosen[0]})
    return chosen


def _pubchem(pw: Pathway, c: Compound, f: Any, families: dict[str, set[str]]) -> None:
    name = (long_short(c.name) or (c.name,))[0]
    if guarded(name):  # PubChem's synonym list is broad: "PA" is protactinium, "DHA" a heptulosaric acid
        name = next((s for s in c.synonyms if not guarded(s) and not s.startswith("CHEBI")), "")
        if not name:
            return
    rows = M.pubchem_by_name(f, name)
    chebis = M.pubchem_chebi_ids(f, rows[0]["cid"]) if len(rows) == 1 else []
    if len(rows) != 1 or chebi_pick.stranger(name, c.suggestions, chebis):
        c.suggestions = list(dict.fromkeys(c.suggestions + ["PUBCHEM:" + r["cid"] for r in rows[:5]]))
        return
    r = rows[0]
    c.pubchem = r["cid"]
    c.formula = c.formula or r.get("formula")
    c.inchikey = c.inchikey or r.get("inchikey")
    c.evidence.append(Evidence(kind="db", db="PubChem", accession=r["cid"], note="exact name"))
    if chebis and not c.chebi:  # PubChem lists ids by popularity: take the first with PubChem's own InChIKey
        ik = r.get("inchikey")
        same = [x for x in chebis if ik and (S.chebi_compound(f, chebi_num(x)) or {}).get("inchikey") == ik]
        pick = same[0] if same else chebis[0] if len(chebis) == 1 else None
        if pick:
            c.chebi = pick
            many = f"; first of {len(chebis)} listed with the same InChIKey" if len(chebis) > 1 else ""
            c.evidence.append(Evidence(kind="db", db="PubChem", accession=r["cid"], note=f"PubChem lists {pick}{many}"))
            info = S.chebi_compound(f, chebi_num(pick))
            if info:
                _details(pw, c, info, families)
        c.suggestions = list(dict.fromkeys(c.suggestions + [x for x in chebis if x != pick]))


def paper_nucleic(c: Compound) -> Optional[str]:
    """DNA or RNA from the paper's own name for the element (an "mRNA", a "gene"), else None."""
    if RNA_WORDS.search(c.name):
        return "rna"
    if DNA_WORDS.search(c.name):
        return "dna"
    return None


def _nucleic(pw: Pathway, c: Compound, f: Any) -> None:
    kind = paper_nucleic(c)
    if not kind:
        return
    c.nucleic = kind  # type: ignore[assignment]
    base = re.sub(RNA_WORDS.pattern + "|" + DNA_WORDS.pattern, "", c.name, flags=re.I).strip(" -")
    if not base or not pw.taxon:
        return
    ids = M.ncbi_gene_ids(f, base, pw.taxon)
    if len(ids) == 1:
        c.evidence.append(Evidence(kind="db", db="NCBI Gene", accession=ids[0], note=f"gene {base}"))
    if kind == "rna":
        rc = M.rnacentral_ids(f, base, pw.taxon)
        if len(rc) == 1:
            c.evidence.append(Evidence(kind="db", db="RNAcentral", accession=rc[0]))


def remerge_same_ids(pw: Pathway, families: dict[str, set[str]], isa: Optional[dict[str, set[str]]] = None) -> int:
    """Two compounds that got one ChEBI id, or ids within two conjugate/tautomer links, become one. The second's name goes to synonyms
    and every reference moves; nothing is lost. A class name never merges (checks flag the shared id instead).
    Then a general entry goes into its one exact form (_general_forms)."""
    by: dict[str, Compound] = {}
    before = len(pw.compounds)
    for c in sorted(pw.compounds, key=lambda c: (not family(None, None, c.kegg), not is_currency(c.name))):  # the plain side molecule is kept
        n = chebi_num(c.chebi)
        if not n or c.is_class:
            continue
        keep = by.get(n) or next((by[m] for m in sorted(family_near(families, n)) if m in by), None)
        if (keep is None or keep.is_class or not same_molecule(keep, c, families)
                or (keep.inchikey and c.inchikey and keep.inchikey[:25] != c.inchikey[:25])):  # D- vs L-, allo
            by.setdefault(n, c)
            continue
        if isa is not None and c.kegg and not keep.kegg:  # lookup stage: chebi_pick.family_kegg sets it next, or refuses (HSO3-)
            c.suggestions, c.kegg = c.suggestions + [f"KEGG:{c.kegg}"], None
        _one_compound(pw, c, keep, by_id=True)
    for g, x in _general_forms(pw, families, isa or {}):
        ng = chebi_num(g.chebi)  # Rhea and later joins read the general's forms as the exact one's
        families.setdefault(chebi_num(x.chebi), set()).update({ng} | set(families.get(ng, ())))
        said = lambda c: any(e.kind == "paper" for e in c.evidence)  # noqa: E731
        if said(g) and not said(x) or x.name.startswith("phys-ent-participant"):  # the paper's name stays the shown one
            g.name, x.name = x.name, g.name
        _one_compound(pw, g, x, by_id=True)
    return before - len(pw.compounds)


def _one_compound(pw: Pathway, a: Compound, b: Compound, by_id: bool = False) -> None:
    """``a`` joins ``b``: names, evidence, suggestions and every reference move. ``by_id``: the note says the ids, not the names."""
    same = "the same ChEBI id" if chebi_num(b.chebi) == chebi_num(a.chebi) else f"ChEBI ids of one molecule ({b.chebi}, {a.chebi})"
    b.synonyms = [s for s in dict.fromkeys([*b.synonyms, a.name, *a.synonyms]) if s != b.name]
    b.evidence += a.evidence
    for fld in (*XREF, "pathbank") if by_id else ():  # the other ids move too: into an empty field, else a suggestion
        if (v := getattr(a, fld)) and not getattr(b, fld):
            setattr(b, fld, v)
        elif v and v != getattr(b, fld):
            b.suggestions.append(f"{fld.upper()}:{v}")
    b.suggestions = list(dict.fromkeys(b.suggestions + a.suggestions + ([a.chebi] if a.chebi and a.chebi != b.chebi else [])))
    b.side = b.side or a.side
    pw.compounds.remove(a)
    _rewrite_refs(pw, {a.id: b.id})
    pw.note(b.id, "info", f'"{a.name}" and "{b.name}" have {same} and were joined.' if by_id
            else f'"{a.name}" was joined to "{b.name}": one compound under two names.')


def _general_forms(pw: Pathway, families: dict[str, set[str]], isa: dict[str, set[str]]):
    """Job 291: each (general entry, its one exact form). isa: ChEBI number -> direct "is a" parents, from records the run read.
    One "is a" link, each end with its charge and tautomer forms (a second link needs a record the run may not read), and one
    first InChIKey block, not two KEGG ids, and no general entry with its own parent in its family (an exact form that chebi_pick
    widened: L against D). Every other stereo form of that block is its parent or sibling and no form of it: alpha and beta stay."""
    up = lambda c: isa.get(chebi_num(c.chebi), set())  # noqa: E731
    near = lambda c: {n} | family_near(families, n) if (n := chebi_num(c.chebi)) else set()  # noqa: E731
    shaped = lambda: sorted((c for c in pw.compounds if c.inchikey and not c.is_class and not is_currency(c.name)),  # noqa: E731
                            key=lambda c: (chebi_num(c.chebi) or "", c.name))  # the order of the compounds decides nothing
    if {p.ref for r in pw.reactions for p in r.inputs + r.outputs} - {c.id for c in pw.compounds}:
        return  # some compounds are hidden (kegg_look.look_up_added), so "exactly one exact form" cannot be judged
    for g in shaped():
        others = [c for c in shaped() if c.inchikey[:14] == g.inchikey[:14] and c.inchikey[:25] != g.inchikey[:25]]
        x = next((c for c in others if up(c) & near(g) and not up(g) & near(g)
                  and (not c.kegg or not g.kegg or c.kegg == g.kegg)), None)
        if (x and all(y.inchikey[:25] == x.inchikey[:25] or not up(y) & near(g) and (up(g) & (near(y) | up(y)) or up(x) & near(y)) for y in others)
                and not any({g.id, x.id} <= {p.ref for p in r.inputs + r.outputs} for r in pw.reactions)):
            yield g, x


def _rewrite_refs(pw: Pathway, gone: dict[str, str]) -> None:
    for r in pw.reactions:
        for side in (r.inputs, r.outputs):
            seen: dict[str, Any] = {}
            for p in list(side):
                p.ref = gone.get(p.ref, p.ref)
                if p.ref in seen:  # the same molecule twice on one side: one participant, coefs added
                    if p.coef is not None:
                        seen[p.ref].coef = (seen[p.ref].coef or 1.0) + p.coef
                    side.remove(p)
                else:
                    seen[p.ref] = p
    for t in pw.transports:
        t.cargo = list(dict.fromkeys(gone.get(x, x) for x in t.cargo))
    for g in pw.regulations:
        g.regulator = gone.get(g.regulator, g.regulator)
    for ck in pw.checks:
        ck.about = gone.get(ck.about, ck.about)
    for n in pw.notes:
        n.about = gone.get(n.about, n.about)
    added = pw.run.get("rhea_added") or {}
    for rid, ids in added.items():
        added[rid] = [gone.get(x, x) for x in ids]


def check_joins(pw: Pathway, f: Any, families: dict[str, set[str]]) -> None:
    """A compound made from two names (build/name_join.py) whose names give two different molecules in ChEBI gets a
    warn note. The join stays; the note names both ids so a reviewer can split it."""
    for a, b, rule in pw.run.get("name_joins") or []:
        c = next((x for x in pw.compounds if {a, b} <= {x.name, *x.synonyms}), None)
        n = chebi_num(c.chebi) if c else None
        if not c or not n:
            continue
        for name in (a, b):
            hits = S.chebi_by_name(f, name) if not guarded(name) else []
            if len(hits) == 1 and hits[0]["id"] != n and hits[0]["id"] not in family_near(families, n):
                pw.note(c.id, "warn", f'"{a}" and "{b}" were joined ({rule}), but ChEBI gives "{name}" as '
                                      f"CHEBI:{hits[0]['id']} and the compound has {c.chebi}; check that they are one molecule.")
                break


def fill_compounds(pw: Pathway, f: Any, table: Optional[dict[str, str]] = None) -> dict[str, str]:
    """Look up every compound. ``table`` is the papers' {short: long} abbreviations.
    Returns {database: "answered" | "not reached: ..."}."""
    status: dict[str, str] = {}
    families: dict[str, set[str]] = {}
    table = table or {}
    for c in pw.compounds:  # "long name (SHORT)": the databases know the long name, not the paper's bracket
        if ls := long_short(c.name):
            c.synonyms = [ls[0]] + [x for x in c.synonyms if x != ls[0]]  # long only: a short form such as "CoA" finds the wrong id
            pw.note(c.id, "info", f'"{c.name}" ends in a short form; the long name "{ls[0]}" is looked up right after the full name.')
    for c in pw.compounds:
        for db, fn in (("chebi", lambda: _chebi(pw, c, f, families, table)),
                       ("pubchem", lambda: None if c.chebi else _pubchem(pw, c, f, families)),
                       ("chebi", lambda: None if c.chebi else _chebi(pw, c, f, families, table, respell=True)),
                       ("ncbi_gene", lambda: _nucleic(pw, c, f))):
            if status.get(db, "").startswith("not reached"):
                pw.add_check(f"{db}_lookup", c.id, "unknown", db, "the database could not be reached")
                continue
            try:
                fn()
                status.setdefault(db, "answered")
            except FetchError as e:
                status[db] = f"not reached: {e}"
                pw.add_check(f"{db}_lookup", c.id, "unknown", db, "the database could not be reached")
        if not c.hmdb and c.inchikey and not status.get("hmdb", "").startswith("not reached"):
            try:
                ids = S.hmdb_by_inchikey(f, c.inchikey)
                status.setdefault("hmdb", "answered")
                if len(ids) == 1:
                    c.hmdb = ids[0]
                    c.evidence.append(Evidence(kind="db", db="HMDB", accession=ids[0], note="InChIKey search"))
            except FetchError as e:
                status["hmdb"] = f"not reached: {e}"
                pw.add_check("hmdb_lookup", c.id, "unknown", "hmdb", "HMDB could not be reached")
    if pw.run.get("name_joins"):
        try:
            if status.get("chebi", "").startswith("not reached"):  # not asked again in this run
                raise FetchError(status["chebi"])
            check_joins(pw, f, families)
        except FetchError:  # job 137 (A124): an outage is not "the two names agree"
            pw.add_check("name_join_lookup", "pathway", "unknown", "chebi",
                         "ChEBI could not be reached, so compounds joined from two names were not checked")
    isa = {n: {r["id"] for r in (S.chebi_compound(f, n) or {}).get("relations") or [] if r.get("type") == "is a"}
           for c in pw.compounds if (n := chebi_num(c.chebi)) in families}  # only records read above, so nothing new is asked
    joined = remerge_same_ids(pw, families, isa)
    pw.run["chebi_families"] = {k: sorted(v) for k, v in families.items() if v}
    if joined:
        pw.run["compounds_joined_by_id"] = joined
    return status
