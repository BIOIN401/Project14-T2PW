"""Stage 7: Rhea fill-in. Adds what a paper leaves out (side molecules, coefficients), never removes or changes
what the paper stated, and never overwrites a paper coefficient.

Query order per reaction: uniprot:<acc> for each enzyme, ec:<ec>; only without either, the ChEBI ids of a main
input and a main output together. Each query asks for 100 records and asks again for more when the answer was
full (sources.rhea_all), which fixes the old 30-record cut that cost shikimate its NADPH.
A record matches when every main compound of the step that has a ChEBI id sits on the matching side of the
record (either orientation; Rhea answers with its undirected master records). Conjugate acid/base and tautomer
forms count as the same molecule. Several equally good records go to the LLM, which may answer "none".
# from src/t2pw/service/final_payload_reactions.py at 7d6d9dce: _queries 945-961, _orient 531-560 (cofactor
#   pair clash kept as a check in checks/rhea.py), _choose 687-724. Paging is new (lookup/sources.rhea_all).
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional

from ..llm.schema import fill as fill_prompt
from ..llm.schema import load_prompt
from ..model import Compound, Evidence, Participant, Pathway, Reaction
from ..vendor.currency import is_currency
from . import sources as S
from .compounds import chebi_num
from .http import FetchError


def _ids(c: Optional[Compound], families: dict[str, list[str]]) -> set[str]:
    n = chebi_num(c.chebi) if c else None
    if not n:
        return set()
    return {n} | set(families.get(n, []))


def _side_ids(side: list[dict]) -> list[Optional[str]]:
    return [m.group(1) if (m := re.match(r"chebi:(\d+)", p.get("molid", ""), re.I)) else None for p in side]


def orient(pw: Pathway, r: Reaction, left: list[dict], right: list[dict], families: dict) -> Optional[dict]:
    """Try the record as left->right, then right->left. Returns the better orientation or None."""
    best = None
    for name, ins, outs in (("forward", left, right), ("reverse", right, left)):
        res = _fit(pw, r, ins, outs, families)
        if res and (best is None or res["score"] > best["score"]):
            best = {**res, "orientation": name, "in_side": ins, "out_side": outs}
    return best


def _fit(pw: Pathway, r: Reaction, ins: list[dict], outs: list[dict], families: dict) -> Optional[dict]:
    matched: dict[str, tuple[str, int]] = {}
    mains_with_id = {"in": 0, "out": 0}
    for side_name, parts, rec in (("in", r.inputs, ins), ("out", r.outputs, outs)):
        rec_ids = _side_ids(rec)
        used: set[int] = set()
        for p in parts:
            c = pw.compound(p.ref)
            ids = _ids(c, families)
            if not ids:
                continue
            hit = next((i for i, x in enumerate(rec_ids) if x and x in ids and i not in used), None)
            main = c is not None and not c.side
            if hit is None:
                if main:
                    return None  # a stated main compound with an id is not on this side of the record
                continue
            used.add(hit)
            matched[p.ref] = (side_name, hit)
            if main:
                mains_with_id[side_name] += 1
    if not mains_with_id["in"] or not mains_with_id["out"]:
        return None
    return {"score": len(matched), "matched": matched}


def queries(pw: Pathway, r: Reaction) -> list[str]:
    accs = [p.uniprot for e in r.enzymes if (p := pw.protein(e)) and p.uniprot]
    ecs = list(dict.fromkeys(r.ec + [ec for e in r.enzymes if (p := pw.protein(e)) for ec in p.ec]))
    ecs = [e for e in ecs if re.fullmatch(r"\d+\.\d+\.\d+\.\d+", e)]
    if accs or ecs:
        return [f"uniprot:{a}" for a in accs[:4]] + [f"ec:{e}" for e in ecs[:4]]
    a = next((chebi_num(c.chebi) for p in r.inputs if (c := pw.compound(p.ref)) and c.chebi and not c.side), None)
    b = next((chebi_num(c.chebi) for p in r.outputs if (c := pw.compound(p.ref)) and c.chebi and not c.side), None)
    return [f"chebi:{a} chebi:{b}"] if a and b else []


def _describe(pw: Pathway, r: Reaction) -> str:
    def side(ps: list[Participant]) -> str:
        return " + ".join(pw.compound(p.ref).name if pw.compound(p.ref) else p.ref for p in ps)
    return f"{side(r.inputs)} -> {side(r.outputs)}"


def choose(pw: Pathway, r: Reaction, tied: list[dict], llm: Any) -> Optional[dict]:
    version, template = load_prompt("rhea_pick")
    cands = "\n".join(f"- {t['hit']['rhea_id']}: {t['hit']['equation']}" for t in tied[:8])
    quote = next((e.quote for e in r.evidence if e.kind == "paper" and e.quote), "")
    prompt = fill_prompt(template, pathway=pw.name, organism=pw.organism, step=_describe(pw, r), quote=quote or "",
                         candidates=cands)
    rep = llm.ask_json(prompt, "Pick one.", version, require="pick")
    pick = str((rep.data or {}).get("pick") or "none").strip().upper()
    for t in tied:
        if t["hit"]["rhea_id"].upper() == pick:
            return t
    return None


def _compound_for(pw: Pathway, part: dict, families: dict) -> Compound:
    n = re.match(r"chebi:(\d+)", part.get("molid", ""), re.I)
    num = n.group(1) if n else None
    for c in pw.compounds:
        if num and num in _ids(c, families):
            return c
    c = Compound(id=pw.next_id("c"), name=part.get("name") or (f"CHEBI:{num}" if num else "Rhea compound"),
                 chebi=f"CHEBI:{num}" if num else None, side=is_currency(part.get("name") or ""))
    c.evidence.append(Evidence(kind="db", db="Rhea", accession=f"CHEBI:{num}" if num else part.get("molid"),
                               note="added from a Rhea record"))
    pw.compounds.append(c)
    return c


def apply(pw: Pathway, r: Reaction, best: dict, families: dict, how: str) -> None:
    hit = best["hit"]
    r.rhea = hit["rhea_id"]
    r.evidence.append(Evidence(kind="db", db="Rhea", accession=hit["rhea_id"], note=how))
    if how.startswith("ec:") and not r.ec:
        r.ec.append(how[3:])
    added = pw.run.setdefault("rhea_added", {}).setdefault(r.id, [])
    matched = best["matched"]
    for side_name, parts, rec in (("in", r.inputs, best["in_side"]), ("out", r.outputs, best["out_side"])):
        used = {i for ref, (s, i) in matched.items() if s == side_name}
        for p in parts:
            if p.ref in matched and p.coef is None:
                coef = rec[matched[p.ref][1]].get("coef")
                if coef:
                    p.coef = float(coef)
                    c = pw.compound(p.ref)
                    if c:
                        c.evidence.append(Evidence(kind="db", db="Rhea", accession=hit["rhea_id"],
                                                   note=f"coefficient {coef} in {r.id}"))
        for i, part in enumerate(rec):
            if i in used:
                continue
            if not is_currency(part.get("name") or ""):
                pw.note(r.id, "info", f'{hit["rhea_id"]} also has "{part.get("name")}" on this side; '
                                      "it was not added because it is not a common side molecule.")
                continue
            c = _compound_for(pw, part, families)
            if any(p.ref == c.id for p in r.inputs + r.outputs):
                continue
            parts.append(Participant(ref=c.id, coef=float(part["coef"]) if part.get("coef") else None))
            added.append(c.id)
    pw.run.setdefault("rhea_matches", {})[r.id] = {
        "rhea_id": hit["rhea_id"], "equation": hit["equation"], "orientation": best["orientation"],
        "balanced": hit.get("balanced"), "in_side": best["in_side"], "out_side": best["out_side"], "query": how}


def fill(pw: Pathway, f: Any, llm: Any) -> None:
    families = pw.run.get("chebi_families") or {}
    db = pw.run.setdefault("databases", {})
    for r in pw.reactions:
        if r.status == "possible" or r.rhea:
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
            db["rhea"] = f"not reached: {e}"
            pw.add_check("rhea_lookup", r.id, "unknown", "rhea", "Rhea could not be reached")
            continue
        fits = []
        for h, q in found.values():
            o = orient(pw, r, h["left"], h["right"], families)
            if o:
                fits.append({**o, "hit": h, "query": q})
        if not fits:
            pw.note(r.id, "info", f"No Rhea record fits this step ({len(found)} records looked at).")
            continue
        top = max(x["score"] for x in fits)
        tied = [x for x in fits if x["score"] == top]
        best = tied[0] if len(tied) == 1 else choose(pw, r, tied, llm)
        if best is None:
            pw.note(r.id, "info", f"{len(tied)} Rhea records fit equally and none was picked: "
                                  + ", ".join(t["hit"]["rhea_id"] for t in tied[:6]))
            continue
        if len(tied) > 1:
            pw.note(r.id, "info", f"{best['hit']['rhea_id']} was picked from {len(tied)} equal Rhea records; the others: "
                                  + ", ".join(t["hit"]["rhea_id"] for t in tied if t is not best)[:300])
        apply(pw, r, best, families, best["query"])
    pw.run["rhea_added"] = {k: v for k, v in (pw.run.get("rhea_added") or {}).items() if v}
    json.dumps(pw.run.get("rhea_matches", {}))  # must stay JSON-safe for pathway.json
