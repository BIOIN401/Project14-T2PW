"""Stage 7: Rhea fill-in. Adds what a paper leaves out (side molecules, coefficients), never removes or changes
what the paper stated, and never overwrites a paper coefficient.

Query order per reaction: uniprot:<acc> for each enzyme, ec:<ec>; only without either, the ChEBI ids of a main
input and a main output together. Each query asks for 100 records and asks again for more when the answer was
full (sources.rhea_all), which fixes the old 30-record cut that cost shikimate its NADPH.
A record matches when every main compound of the step that has a ChEBI id sits on the matching side of the
record (either orientation; Rhea answers with its undirected master records). Conjugate acid/base and tautomer
forms count as the same molecule, and so do the charge forms of a side molecule (ATP and ATP(4-), one currency family).
Score: matched parts minus stated parts with an id that the record lacks. Equal records go to the LLM ordered by how
many non-side parts the step does not state (fewest first). A record is refused when its chemistry clashes with the
enzyme names (a thioesterase on a record with no water). A single fit found only through a ChEBI pair also goes to the
LLM, which may answer "none". A record read so that it makes ATP/GTP/UTP/CTP adds no side molecules unless a kinase,
ligase or synthetase is named. When the step's enzyme has records and none fits, the step is flagged with what the
closest record expects (rhea_enzyme_expects), for example a kinase stated as making a semialdehyde.
# from src/t2pw/service/final_payload_reactions.py at 7d6d9dce: _queries 945-961, _orient 531-560 (cofactor
#   pair clash kept as a check in checks/rhea.py), _choose 687-724. Paging is new (lookup/sources.rhea_all).
#   Currency charge forms as one molecule: the idea of same_molecule "currency_family" (same file, 141-184). The enzyme
#   class check and the penalty for extra record parts are new (neither build had them).
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional

from ..llm.client import LLMError
from ..llm.schema import fill as fill_prompt
from ..llm.schema import load_prompt
from ..model import Compound, Evidence, Participant, Pathway, Reaction
from ..vendor import currency as CUR
from ..vendor.currency import is_currency
from . import sources as S
from .compounds import chebi_num
from .http import FetchError
from .rhea_id import left_over, write_left


def _ids(c: Optional[Compound], families: dict[str, list[str]]) -> set[str]:
    n = chebi_num(c.chebi) if c else None
    if not n:
        return set()
    return {n} | set(families.get(n, []))


def _side_ids(side: list[dict]) -> list[Optional[str]]:
    return [m.group(1) if (m := re.match(r"chebi:(\d+)", p.get("molid", ""), re.I)) else None for p in side]


_CLASSES = {"hydrolase": re.compile(r"esterase|hydrolase|lipase|phosphatase|peptidase|protease|amidase|glucosidase|"
                                    r"galactosidase", re.I),
            "ligase": re.compile(r"ligase|synthetase", re.I),
            "kinase": re.compile(r"kinase|atp synthase", re.I)}
_NTP = {"atp", "gtp", "utp", "ctp"}


def _fams(side: list[dict]) -> list[Optional[str]]:
    return [CUR.family(p.get("name"), i) for p, i in zip(side, _side_ids(side))]


def makes_ntp(ins: list[dict], outs: list[dict]) -> bool:
    """The record, read with ``ins`` as inputs, makes a nucleoside triphosphate it does not use."""
    return bool(set(_fams(outs)) & _NTP) and not set(_fams(ins)) & _NTP


def handles_ntp(names: list[str]) -> bool:
    """A named enzyme makes or uses ATP and its kin (a kinase, a ligase or synthetase, ATP synthase)."""
    return any(_CLASSES["ligase"].search(n) or _CLASSES["kinase"].search(n) for n in names)


def enzyme_clash(names: list[str], ins: list[dict], outs: list[dict]) -> Optional[str]:
    """Why the record cannot be the named enzymes' reaction, or None. A name's class fits when the record holds water
    (hydrolase) or a nucleoside triphosphate (ligase, kinase) on either side, so direction is left to the LLM and the
    rhea_direction check (succinyl-CoA synthetase makes GTP in the TCA cycle; a cyclohydrolase can release water). The
    record is refused only when every named enzyme has a class and none of them fits: a thioesterase is never matched
    to a CoA ligase record, which holds no water."""
    fams = set(_fams(ins)) | set(_fams(outs))
    fits = {"hydrolase": "h2o" in fams, "ligase": bool(fams & _NTP), "kinase": bool(fams & _NTP)}
    bad = []
    for n in names:
        classes = [k for k, rx in _CLASSES.items() if rx.search(n)]
        if not classes or any(fits[k] for k in classes):
            return None
        bad.append(f'"{n}" ({" or ".join(classes)})')
    return ("the record does not fit the enzyme class of " + ", ".join(bad)) if bad else None


def orient(pw: Pathway, r: Reaction, left: list[dict], right: list[dict], families: dict,
           why_not: Optional[list[str]] = None) -> Optional[dict]:
    """Try the record as left->right, then right->left. Returns the better orientation, or None. A record whose
    chemistry clashes with the named enzymes is refused, and the reason goes into ``why_not``."""
    names = [p.name for e in r.enzymes if (p := pw.protein(e))]
    clash = enzyme_clash(names, left, right)
    best = None
    for name, ins, outs in (("forward", left, right), ("reverse", right, left)):
        res = _fit(pw, r, ins, outs, families)
        if res and (best is None or res["score"] > best["score"]):
            best = {**res, "orientation": name, "in_side": ins, "out_side": outs}
    if best and clash:
        if why_not is not None:
            why_not.append(clash)
        return None
    return best


def _fit(pw: Pathway, r: Reaction, ins: list[dict], outs: list[dict], families: dict) -> Optional[dict]:
    matched: dict[tuple[str, str], int] = {}  # (side, compound): one compound may stand on both sides
    mains_with_id = {"in": 0, "out": 0}
    missing = extra = 0
    for side_name, parts, rec in (("in", r.inputs, ins), ("out", r.outputs, outs)):
        rec_ids, rec_fams = _side_ids(rec), _fams(rec)
        used: set[int] = set()
        for p in parts:
            c = pw.compound(p.ref)
            ids = _ids(c, families)
            fam = CUR.family(c.name, c.chebi) if c else None
            if not ids and not fam:
                continue
            hit = next((i for i, x in enumerate(rec_ids) if i not in used
                        and ((x and x in ids) or (fam and rec_fams[i] == fam))), None)
            main = c is not None and not c.side
            if hit is None:
                if main and ids:
                    return None  # a stated main compound with an id is not on this side of the record
                missing += 1
                continue
            used.add(hit)
            matched[side_name, p.ref] = hit
            if main:
                mains_with_id[side_name] += 1
        extra += sum(1 for i in range(len(rec)) if i not in used and not rec_fams[i])
    for s, parts in (("in", r.inputs), ("out", r.outputs)):
        # a side of side compounds only (SAM, or SAM with its phosphates) counts when every molecule the step names there matched
        if not mains_with_id[s] and not (parts and sum(1 for k in matched if k[0] == s) == len(parts)):
            return None
    if not mains_with_id["in"] and not mains_with_id["out"]:
        return None  # a step of side compounds only must still have a main compound with an id on one side
    return {"score": len(matched) - missing, "extra": extra, "matched": matched}


def queries(pw: Pathway, r: Reaction) -> list[str]:
    accs = [p.uniprot for e in r.enzymes if (p := pw.protein(e)) and p.uniprot]
    ecs = list(dict.fromkeys(r.ec + [ec for e in r.enzymes if (p := pw.protein(e)) for ec in p.ec]))
    ecs = [e for e in ecs if re.fullmatch(r"\d+\.\d+\.\d+\.\d+", e)]
    if accs or ecs:
        return [f"uniprot:{a}" for a in accs[:4]] + [f"ec:{e}" for e in ecs[:4]]
    return pair_query(pw, r)


def pair_query(pw: Pathway, r: Reaction) -> list[str]:
    """The ChEBI pair of a main input and a main output, for records that carry no EC or enzyme id."""
    a = next((chebi_num(c.chebi) for p in r.inputs if (c := pw.compound(p.ref)) and c.chebi and not c.side), None)
    b = next((chebi_num(c.chebi) for p in r.outputs if (c := pw.compound(p.ref)) and c.chebi and not c.side), None)
    return [f"chebi:{a} chebi:{b}"] if a and b else []


def _describe(pw: Pathway, r: Reaction) -> str:
    def side(ps: list[Participant]) -> str:
        return " + ".join(pw.compound(p.ref).name if pw.compound(p.ref) else p.ref for p in ps)
    return f"{side(r.inputs)} -> {side(r.outputs)}"


def choose(pw: Pathway, r: Reaction, tied: list[dict], llm: Any) -> Optional[dict]:
    version, template = load_prompt("rhea_pick")
    def read(t: dict) -> str:
        if not t.get("in_side"):
            return t["hit"]["equation"]
        return " -> ".join(" + ".join(x.get("name") or "?" for x in side) for side in (t["in_side"], t["out_side"]))
    cands = "\n".join(f"- {t['hit']['rhea_id']}: {read(t)}" for t in tied[:8])
    quote = next((e.quote for e in r.evidence if e.kind == "paper" and e.quote), "")
    prompt = fill_prompt(template, pathway=pw.name, organism=pw.organism, step=_describe(pw, r), quote=quote or "",
                         candidates=cands)
    try:
        rep = llm.ask_json(prompt, "Pick one.", version, require="pick")
    except LLMError as e:  # this step only: the later steps still get their turn
        pw.note(r.id, "info", f"The Rhea choice could not be asked ({e}).")
        return None
    pick = str((rep.data or {}).get("pick") or "none").strip().upper()
    for t in tied:
        if t["hit"]["rhea_id"].upper() == pick:
            return t
    return None


def _compound_for(pw: Pathway, part: dict, families: dict, rid: str = "") -> Compound:
    n = re.match(r"chebi:(\d+)", part.get("molid", ""), re.I)
    num = n.group(1) if n else None
    for c in pw.compounds:
        if num and num in _ids(c, families):
            return c
    fam = CUR.family(part.get("name"), num)
    for c in pw.compounds:
        if fam and CUR.family(c.name, c.chebi) == fam:
            return c  # ATP(4-) from Rhea is the pathway's ATP
    for c in pw.compounds:  # a paper compound with no id is the same molecule when the folded names agree
        if _fold(part.get("name") or "") in {_fold(n) for n in [c.name] + c.synonyms} - {""}:
            return c
    c = Compound(id=pw.next_id("c"), name=part.get("name") or (f"CHEBI:{num}" if num else "Rhea compound"),
                 chebi=f"CHEBI:{num}" if num else None, side=is_currency(part.get("name") or ""))
    c.evidence.append(Evidence(kind="db", db="Rhea", accession=f"CHEBI:{num}" if num else part.get("molid"),
                               note=f"from Rhea {rid}" if rid else "added from a Rhea record"))
    pw.compounds.append(c)
    return c


def apply(pw: Pathway, r: Reaction, best: dict, families: dict, how: str, sure: bool = False, picked: bool = False) -> None:
    """Write a chosen record onto the step. With ``sure`` (one fit, found through an enzyme id or EC number, no LLM
    tie-break) its molecules that are not common side molecules are added too, marked "from Rhea <id>"."""
    hit = best["hit"]
    r.rhea = hit["rhea_id"]
    r.evidence.append(Evidence(kind="db", db="Rhea", accession=hit["rhea_id"], note=how))
    if how.startswith("ec:") and not r.ec:
        r.ec.append(how[3:])
    added = pw.run.setdefault("rhea_added", {}).setdefault(r.id, [])
    matched = best["matched"]
    names = [p.name for e in r.enzymes if (p := pw.protein(e))]
    add_side = not makes_ntp(best["in_side"], best["out_side"]) or handles_ntp(names)
    if not add_side:
        pw.note(r.id, "info", f'{hit["rhea_id"]} read this way makes a nucleoside triphosphate and no kinase, ligase or '
                              "synthetase is named, so its side molecules were not added.")
    idle = {p.ref for p in r.inputs} == {p.ref for p in r.outputs}  # changes nothing: an added H+ or water must not hide that
    sides = (("in", r.inputs, best["in_side"]), ("out", r.outputs, best["out_side"]))
    # job 125: a database step and the one Rhea record of its enzyme each have a molecule the other lacks (NAD or NADP): the step takes the record's
    seen, solvent = {(s, i) for (s, _), i in matched.items()}, ("h+", "h2o")
    own = [(ps, p, c) for s, ps, _ in sides for p in ps if (s, p.ref) not in matched and (c := pw.compound(p.ref))]
    new = [n for s, _, rec in sides for i, (x, n) in enumerate(zip(rec, _side_ids(rec))) if (s, i) not in seen and CUR.family(x.get("name"), n) not in solvent]
    if (sure and add_side and not idle and new and all(new) and all(e.kind == "db" for e in r.evidence)
            and any(CUR.family(c.name, c.chebi) not in solvent for _, _, c in own) and all(_ids(c, families) or CUR.family(c.name, c.chebi) for _, _, c in own)):
        for ps, p, c in own:
            ps.remove(p)
            pw.note(r.id, "info", f'"{c.name}" was taken off: {hit["rhea_id"]}, the record of this enzyme, runs the step without it.')
    if not idle:  # job 300
        left_over(pw, hit["rhea_id"], own, [(ps, x, n) for s, ps, rec in sides
                  for i, (x, n) in enumerate(zip(rec, _side_ids(rec))) if (s, i) not in seen], picked)
    have = {CUR.family(c.name, c.chebi) for p in r.inputs + r.outputs if (c := pw.compound(p.ref))} - {None}
    stated = {_fold(n) for p in r.inputs + r.outputs if (c := pw.compound(p.ref)) for n in [c.name] + c.synonyms}
    for side_name, parts, rec in sides:
        used = {i for (s, _), i in matched.items() if s == side_name}
        # a stated molecule that Rhea could not match and that has no id or family may be the very one the record
        # names ("4-HPAA" for "(4-hydroxyphenyl)acetaldehyde"), so nothing new is added beside it
        unsure_side = any((side_name, p.ref) not in matched and (c := pw.compound(p.ref)) is not None
                          and not _ids(c, families) and not CUR.family(c.name, c.chebi) for p in parts)
        for p in parts:
            if (side_name, p.ref) in matched and p.coef is None:
                coef = rec[matched[side_name, p.ref]].get("coef")
                if coef:
                    p.coef = float(coef)
                    c = pw.compound(p.ref)
                    if c:
                        c.evidence.append(Evidence(kind="db", db="Rhea", accession=hit["rhea_id"],
                                                   note=f"coefficient {coef} in {r.id}"))
        for i, part in enumerate(() if idle else rec):
            if i in used:
                continue
            if not is_currency(part.get("name") or ""):
                has_id = _side_ids([part])[0] is not None  # a generic Rhea part ("an acceptor") has no ChEBI id
                why = ("the match is not sure enough" if not sure else
                       "it makes a nucleoside triphosphate and no kinase, ligase or synthetase is named" if not add_side else
                       "it has no ChEBI id" if not has_id else
                       "the step already names it" if _fold(part.get("name") or "") in stated else
                       "a molecule the paper states on this side has no id, so it may be the same one" if unsure_side
                       else "")
                if why:
                    pw.note(r.id, "info", f'{hit["rhea_id"]} also has "{part.get("name")}" on this side; '
                                          f"it was not added: {why}.")
                    continue
            if not add_side or CUR.family(part.get("name"), (_side_ids([part]) or [None])[0]) in have:
                continue
            c = _compound_for(pw, part, families, hit["rhea_id"] if sure else "")
            if any(p.ref == c.id for p in r.inputs + r.outputs):
                continue
            parts.append(Participant(ref=c.id, coef=float(part["coef"]) if part.get("coef") else None))
            added.append(c.id)
    pw.run.setdefault("rhea_matches", {})[r.id] = {
        "rhea_id": hit["rhea_id"], "equation": hit["equation"], "orientation": best["orientation"],
        "balanced": hit.get("balanced"), "in_side": best["in_side"], "out_side": best["out_side"], "query": how}


def _enzyme_label(pw: Pathway, r: Reaction, q: str) -> str:
    kind, _, val = q.partition(":")
    for e in r.enzymes:
        p = pw.protein(e)
        if p is not None and ((kind == "uniprot" and p.uniprot == val) or (kind == "ec" and val in p.ec)):
            return f"{p.name} ({'UniProt ' + val if kind == 'uniprot' else 'EC ' + val})"
    return f"EC {val}" if kind == "ec" else f"UniProt {val}"


def expects(pw: Pathway, r: Reaction, found: list[tuple[dict, str]], families: dict) -> None:
    """No record of the step's own enzyme fits: flag the step with what the closest record of that enzyme expects.
    Records found through a ChEBI pair say nothing about the enzyme and are not used. Flag only; nothing changes."""
    by_enz = [(h, q) for h, q in found if not q.startswith("chebi:")]
    main = lambda ps: [c for p in ps if (c := pw.compound(p.ref)) is not None and not c.side]  # noqa: E731
    ins = set().union(set(), *(_ids(c, families) for c in main(r.inputs)))
    outs = set().union(set(), *(_ids(c, families) for c in main(r.outputs)))

    known = {_fold(n) for c in main(r.inputs) + main(r.outputs) for n in [c.name] + c.synonyms}

    def overlap(h: dict) -> int:  # record parts that are the step's own compounds, by ChEBI id or by name
        return sum(1 for x, i in zip(h["left"] + h["right"], _side_ids(h["left"]) + _side_ids(h["right"]))
                   if (i and i in ins | outs) or _fold(x.get("name") or "") in known)
    if not by_enz or not (ins or outs):
        return  # with no ChEBI ids nothing can be compared, so nothing is claimed
    h, q = max(by_enz, key=lambda hq: (overlap(hq[0]), -len(hq[0]["left"]) - len(hq[0]["right"])))
    if overlap(h) == 0:
        return  # no record shares a compound with the step: too little to say what it expects
    a, b = h["left"], h["right"]
    if (set(_side_ids(b)) & ins and not set(_side_ids(a)) & ins) or (set(_side_ids(a)) & outs and not set(_side_ids(b)) & outs):
        a, b = b, a  # read the record from the step's own inputs
    new = lambda side: [x.get("name") or "?" for x, i in zip(side, _side_ids(side))  # noqa: E731
                        if i not in ins | outs and _fold(x.get("name") or "") not in known
                        and not CUR.family(x.get("name"), i)]
    uses, makes = new(a), new(b)
    read = " + ".join(x.get("name") or "?" for x in a) + " -> " + " + ".join(x.get("name") or "?" for x in b)
    what = [f"it makes {', '.join(makes)}, which the step does not name"] if makes else []
    what += [f"it uses {', '.join(uses)}, which the step does not name"] if uses else []
    n = sum(1 for _h, x in by_enz if x == q)
    pw.add_check("rhea_enzyme_expects", r.id, "flag", "rhea",
                 f"{_enzyme_label(pw, r, q)} has {n} Rhea record(s) and none fits this step. "
                 f"The closest, {h['rhea_id']}, reads {read}" + (": " + "; ".join(what) if what else "")
                 + f". The step states {_describe(pw, r)}.")


def _fold(name: str) -> str:
    """A name with case, stereo prefixes (L-, D-, (S)-) and punctuation taken off, to compare record and step names.
    Job 164: a fold of one letter names nothing ("H+" and a light written "h nu" both give "h"), so such a name stays whole."""
    whole = name.strip().casefold()
    short = re.sub(r"[^a-z0-9]", "", re.sub(r"^(?:\([rs]\)-|[ld]-)", "", whole))
    return short if len(short) > 1 else whole


def not_reached(pw: Pathway, what: str, missed: list[str], e: str) -> None:
    """One warning for a stage, naming all that Rhea gave no answer for."""
    if missed:
        pw.run.setdefault("databases", {})["rhea"] = f"not reached: {e}"
        pw.note("pathway", "warn", f"Rhea gave no answer for {len(missed)} {what}: {', '.join(missed)}. Last failure: {e}")


def fill(pw: Pathway, f: Any, llm: Any) -> None:
    families = pw.run.get("chebi_families") or {}
    db = pw.run.setdefault("databases", {})
    missed, err = [], ""
    for r in pw.reactions:
        if r.status == "possible" or r.rhea or r.summary_of:
            continue
        qs = queries(pw, r)
        if not qs:
            pw.note(r.id, "info", "Rhea was not asked: the step has no enzyme id, EC number, or ChEBI ids on both sides.")
            continue
        found: dict[str, tuple[dict, str]] = {}
        try:
            for q in qs:
                for h in S.rhea_all(f, q) or []:
                    if h.get("left") and h.get("right"):
                        found.setdefault(h["rhea_id"], (h, q))
            db["rhea"] = "answered"
            pw.run.setdefault("rhea_tried", []).append(r.id)
        except FetchError as e:
            missed.append(r.id)
            err = str(e)
            pw.add_check("rhea_lookup", r.id, "unknown", "rhea", "Rhea could not be reached")
            continue
        fits, why_not = [], []
        for h, q in found.values():
            o = orient(pw, r, h["left"], h["right"], families, why_not)
            if o:
                fits.append({**o, "hit": h, "query": q})
        pq = pair_query(pw, r)
        if not fits and pq and pq != qs:  # job 442: some records carry no EC; ask by the compounds
            try:
                for h in S.rhea_all(f, pq[0]) or []:
                    if h.get("left") and h.get("right") and h["rhea_id"] not in found:
                        found[h["rhea_id"]] = (h, pq[0])
                        if o := orient(pw, r, h["left"], h["right"], families, why_not):
                            fits.append({**o, "hit": h, "query": pq[0]})
            except FetchError as e:
                pw.note(r.id, "info", f"Rhea could not be asked by the compound pair ({e}).")
        if not fits:
            pw.note(r.id, "info", f"No Rhea record fits this step ({len(found)} records looked at)."
                    + (f" {len(why_not)} matched the compounds but were refused: {why_not[0]}." if why_not else ""))
            if not why_not:  # a refused record did match the compounds; its note already says why
                expects(pw, r, list(found.values()), families)
            continue
        top = max(x["score"] for x in fits)
        tied = sorted((x for x in fits if x["score"] == top), key=lambda x: x["extra"])  # fewest unstated parts first
        by_pair = len(tied) == 1 and tied[0]["query"].startswith("chebi:")
        best = tied[0] if len(tied) == 1 and not by_pair else choose(pw, r, tied, llm)
        if best is None:
            pw.note(r.id, "info", f"{tied[0]['hit']['rhea_id']} fits by its compounds only, and the check did not "
                                  "confirm it is this step's reaction." if by_pair else
                    f"{len(tied)} Rhea records fit equally and none was picked: "
                    + ", ".join(t["hit"]["rhea_id"] for t in tied[:6]))
            continue
        if len(tied) > 1:
            pw.note(r.id, "info", f"{best['hit']['rhea_id']} was picked from {len(tied)} equal Rhea records; the others: "
                                  + ", ".join(t["hit"]["rhea_id"] for t in tied if t is not best)[:300])
        apply(pw, r, best, families, best["query"], sure=len(tied) == 1 and not by_pair, picked=len(tied) > 1)
    write_left(pw, f)
    not_reached(pw, "step(s), which say unknown", missed, err)
    pw.run["rhea_added"] = {k: v for k, v in (pw.run.get("rhea_added") or {}).items() if v}
    json.dumps(pw.run.get("rhea_matches", {}))  # must stay JSON-safe for pathway.json
