"""KEGG promote, one-sided (job 41, ERRORS.md A25): on a run with no paper, a gene-backed KEGG step that touches one solid step.

``promote`` wants a bridge between two STATED steps. A run with no paper has no stated step, so nothing is a bridge and every gene-backed
KEGG step stays `possible` (pantothenate, taurine, epoxysqualene). The run's own state decides, not a list of rows: no step is `stated`
and every paper kept is abstract-only (or there is none). Then a step that passed the organism gene test and KEGG's direction test goes
`filled` when its substrate is made by a solid step, or its product is used by one (a step the database or the search loop put in, not one
this rule or the free-step rule promoted: they never vouch for each other). The touching compound is never a currency, a carrier, a hub
(used by HUB solid steps) or one of GUARD (glutamate, 2-oxoglutarate, pyruvate, acetyl-CoA, glycine, serine ...: job 38 found SHMT, ALT and
GDH came in through them). The direction, copy, reverse and unresolved-neighbour checks of the bridge rule apply unchanged.
"""
from __future__ import annotations

from ..model import Pathway
from .kegg_look import reverse_of
from .kegg_solid import _kegg_ids, copy_of, hub_ids, make_solid, unresolved
from .kegg_split import CARRIERS

# glutamate, 2-oxoglutarate, pyruvate, acetyl-CoA, glycine, serine, glutamine, alanine, oxaloacetate, succinate, PEP, succinyl-CoA, aspartate
GUARD = CARRIERS | {"C00025", "C00026", "C00022", "C00024", "C00037", "C00065", "C00064", "C00041", "C00036", "C00042", "C00074", "C00091", "C00049"}
RULE = "KEGG promote (no paper: one side touches a solid step)"


def no_paper(pw: Pathway) -> bool:
    """No step is stated and no paper gave more than an abstract. A paper with no text_source (nothing fetched) is not a paper. The rule follows
    what the run holds: a setting that switches paper search off (SLIM_SEARCH_PAPERS=0) leaves no paper, and the note says so."""
    return not any(r.status == "stated" for r in pw.reactions) and all(p.text_source in ("", "abstract_only") for p in pw.papers)


def one_sided(pw: Pathway, out: dict, todo: dict, passed: dict, code: str, hubs: set, weak: set) -> None:
    """Promote the steps of ``todo`` (gene-backed, written in KEGG's direction) that touch one solid step."""
    out["no_paper"] = no_paper(pw)
    if not out["no_paper"] or not todo:
        return
    solid = [r for r in pw.reactions if r.status != "possible"]
    anchor = [r for r in solid if r.id not in weak]  # a step promoted without a paper or without a gene check vouches for nothing
    skip = hubs | GUARD | hub_ids(pw)
    made = {k for r in anchor for k in _kegg_ids(pw, r.outputs)[1]} - skip
    eaten = {k for r in anchor for k in _kegg_ids(pw, r.inputs)[1]} - skip
    done: list = []  # promoted in this pass: a copy or the reverse of one of them is refused, so A -> B and B -> A cannot both go solid

    def refuse(sid: str, why: str) -> None:
        out["refused"].append(sid)
        pw.note(sid, "info", f"KEGG promote (no paper): {passed[sid][0]} touches a solid step and has a gene in {code}, but it stays possible: {why}.")
    for sid in sorted(todo, key=lambda s: int(s[1:])):
        r = pw.by_id()[sid]
        (li, left), (ri, right) = _kegg_ids(pw, r.inputs), _kegg_ids(pw, r.outputs)
        left, right = left - skip, right - skip
        if li & ri or not (left & made or right & eaten) or (right & made and left & eaten):
            continue
        if reverse_of(pw, li, ri) is not None:
            refuse(sid, "a stated step runs it the other way")
        elif any((left & _kegg_ids(pw, x.outputs)[1] or right & _kegg_ids(pw, x.inputs)[1]) and unresolved(pw, x.inputs + x.outputs) for x in solid):
            refuse(sid, "a solid step next to it has a compound with no KEGG id, so its direction cannot be checked")
        elif copy_of(pw, li, ri, solid):
            continue  # a solid step is a copy of it, or runs it the other way
        elif copy_of(pw, li, ri, done):
            refuse(sid, "a step promoted in the same pass is a copy of it or runs it the other way")
        else:
            done.append(r)
            g = todo.pop(sid)
            if make_solid(pw, r, weak, f"KEGG promote: {passed[sid][0]} has a gene in {code} ({', '.join(g[:4])}) and touches a solid step of the pathway; the run holds no paper "
                       "text to state a step, so it is a filled step, not only a possible one. KEGG's written direction is kept.", passed[sid][0],
                       f"; {RULE}: organism genes {', '.join(g[:4])}"):  # kegg_promote.confirmed() skips RULE: such a step vouches for nothing
                out["promoted"].append({"step": sid, "reaction": passed[sid][0], "rule": "one side, no paper", "genes": g[:4]})

