"""KEGG promote (job 33, ERRORS.md A19; job 36 A20): the organism gene record for `possible` KEGG steps, and the spontaneous rule.

Every `possible` step whose whole evidence is a KEGG reaction is tested for an organism gene (the reaction's KEGG orthologs when it lists any,
else its EC numbers) and for KEGG's written direction, and run["kegg_promote"] records the verdicts (RULES.md rule 9). One rule makes a step
solid here: a reaction with no KO and no EC number that KEGG calls spontaneous, between compounds of confirmed steps, on the pathway's own map
(``make_solid``). The bridge and one-sided rules are gone (job 62: neither fired after job 58, nor on the reviewer's replay).
"""
from __future__ import annotations

import re
from typing import Any, Optional

from ..build.orient import _plain
from ..model import Pathway
from .http import FetchError
from .kegg import MAX_GENES, entries, equation, genes, organism_code
from .kegg_hold import NEVER_SOLID, REVERSED, unchemical
from .kegg_look import reverse_of, say_down
from .kegg_parse import ko_genes
from .kegg_solid import DEPTH, _kegg_ids, copy_of, hub_ids, make_solid, unresolved

HELD = set(NEVER_SOLID)  # R00220 is never solid (job 36); R02287 is judged like any step, in the direction kegg_hold gives it
SPONT = re.compile(r"spontaneous|non-?enzymatic", re.I)


def unchecked(entry: dict, ko: Any) -> bool:
    """No KO and no EC number at all: no gene can be looked for."""
    return bool(entry) and not ko and not any(x for ln in entry.get("ENZYME", []) for x in ln.split())


def spontaneous(entry: dict) -> Optional[str]:
    """The KEGG words that call the reaction spontaneous, or None."""
    m = SPONT.search(" ".join(entry.get("NAME", []) + entry.get("COMMENT", [])))
    return m[0] if m else None


def gene_test(f: Any, code: str, rids: list[str], taxon: Any = None) -> tuple[dict, dict, Any]:
    """(the reactions' KEGG entries, {reaction: its KOs}, has_gene) where has_gene(rid) lists the organism's genes for the reaction: its KOs'
    when it lists any, else those of its EC numbers; [] when there is none."""
    rn = entries(f, "rn", rids)
    ecs = sorted({x for e in rn.values() for ln in e.get("ENZYME", []) for x in ln.split()})
    gene = genes(f, code, ecs, taxon) if ecs else {}
    ko, has = ko_genes(f, code, rids)

    def has_gene(rid: str) -> list[str]:
        if ko.get(rid):
            return [g for k in ko[rid] for g in has.get(k, [])][:MAX_GENES]
        return [x for ln in rn.get(rid, {}).get("ENZYME", []) for x in ln.split() if gene.get(x)]
    return rn, ko, has_gene


def promote(pw: Pathway, f: Any) -> dict:
    """Promote and always record what happened in run["kegg_promote"]."""
    from ..build.orient import orient  # job 44 (ERRORS.md D8): turn a map step that runs against KEGG's arrow and the route, before it is judged
    orient(pw, f)
    cand: dict[str, list[str]] = {}  # our possible step -> the KEGG reaction ids it cites
    for r in pw.reactions:
        if r.status == "possible" and r.evidence and all(_plain(e) for e in r.evidence) and not HELD & {e.accession for e in r.evidence} \
                and not unchemical({c.kegg for p in r.outputs if (c := pw.compound(p.ref))}, set(r.ec)):  # job 56
            cand[r.id] = [e.accession for e in r.evidence if e.accession and e.accession[0] == "R"]
    out: dict = {"organism_code": None, "promoted": [], "no_gene": [], "wrong_direction": [], "refused": []}
    pw.run["kegg_promote"] = out
    rids = sorted({x for v in cand.values() for x in v})
    try:
        code = organism_code(f, pw.organism) if pw.organism and cand else None
        if not code:
            return out
        out["organism_code"] = code
        rn, ko, has_gene = gene_test(f, code, rids, pw.taxon)
    except FetchError as e:
        out["error"] = str(e)
        pw.note("pathway", "warn", f"KEGG promote: KEGG could not be reached ({e}), so no step was judged.")
        return out

    def written(r: Any, rid: str) -> bool:  # our main inputs on the left of KEGG's equation, our main outputs on the right
        lf, rt = equation(" ".join(rn.get(rid, {}).get("EQUATION", [])))
        if rid in REVERSED:
            lf, rt = rt, lf
        return _kegg_ids(pw, r.inputs)[1] <= {c for c, _ in lf} and _kegg_ids(pw, r.outputs)[1] <= {c for c, _ in rt}
    left_over = {sid: list(dict.fromkeys(g for x in v if written(pw.by_id()[sid], x) for g in has_gene(x))) for sid, v in cand.items()}
    out["no_gene"] = sorted(sid for sid, v in cand.items() if not any(has_gene(x) for x in v))
    out["wrong_direction"] = sorted(sid for sid, g in left_over.items() if not g and sid not in out["no_gene"])
    stated = [r for r in pw.reactions if r.status == "stated"]

    def blind(left: set, right: set) -> bool:  # a stated step that makes the substrate or uses the product, with a main compound that has no KEGG id
        return any((left & _kegg_ids(pw, x.outputs)[1] or right & _kegg_ids(pw, x.inputs)[1]) and unresolved(pw, x.inputs + x.outputs) for x in stated)
    free_steps(pw, out, cand, rn, ko, code, hub_ids(pw), set(pw.run.get("weak_direction", [])), blind, written)
    say_down(pw, f)  # job 154g: an outage that first came here is noted too (once per run)
    pw.note("pathway", "info", f"KEGG promote: {len(out['promoted'])} possible KEGG step(s) became filled"
            + (f" ({', '.join(p['step'] for p in out['promoted'])})" if out["promoted"] else "")
            + f"; {len(out['no_gene'])} have no gene or no ortholog or EC to check in {code}, {len(out['wrong_direction'])} are not written in KEGG's direction"
            + (f", {len(out['refused'])} were refused (a stated step runs them the other way or cannot be checked)" if out["refused"] else "") + ".")
    return out


FREE = "KEGG promote (no EC number or KO to check a gene against)"  # the note free_steps writes; such a step is never confirmed


def confirmed(pw: Pathway, code: str) -> set[str]:
    """KEGG ids of the main compounds on the steps the organism is known to run: stated steps, and filled ones whose evidence names an
    organism gene (``hsa genes``, ``hsa:10720``). A step ``free_steps`` promoted does not count: it would vouch for the next one."""
    out: set[str] = set()
    for r in pw.reactions:
        notes = [e.note or "" for e in r.evidence]
        if r.status == "stated" or (r.status == "filled" and any(m in n for n in notes for m in (f"{code} genes", f"{code}:")) and not any(FREE in n for n in notes)):
            out |= _kegg_ids(pw, r.inputs)[1] | _kegg_ids(pw, r.outputs)[1]
    return out


GENERIC = {"C00028", "C00030"}  # KEGG's "acceptor" (A) and "reduced acceptor" (AH2): they say nothing about which way a step runs


def _main(pw: Pathway, parts: Any) -> tuple[set[str], set[str]]:
    """``_kegg_ids`` without the generic acceptors (R04971 Uroporphyrinogen I + AH2 looked like the reverse of R03195 A + Uroporphyrinogen III)."""
    ids, ks = _kegg_ids(pw, parts)
    gen = {c.id for c in (pw.compound(p.ref) for p in parts) if c is not None and c.kegg in GENERIC}
    return ids - gen, ks - GENERIC


def free_steps(pw: Pathway, out: dict, cand: dict, rn: dict, ko: dict, code: str, hubs: set, weak: set, blind: Any, written: Any) -> None:
    """Job 36, ruling 1 (SPONT, unchecked): a possible step whose KEGG reactions have no KO and no EC number becomes `filled` when KEGG calls
    it spontaneous and its substrate and product sit on confirmed steps. It must run KEGG's written way, and no solid step may hold its main compounds or run it the other way. A step
    that spends the generic reduced acceptor (AH2) and makes the generic acceptor (A), KEGG's R04971 with the pair the wrong way round,
    stays possible: nothing here says which compound is oxidised. (The own-map branch of the ruling admitted nothing and is gone, job 55.)"""
    todo = [sid for sid in out["no_gene"] if all(unchecked(rn.get(x, {}), ko.get(x)) for x in cand[sid])]
    for _ in range(DEPTH):
        conf, solid, got = confirmed(pw, code) - hubs, [r for r in pw.reactions if r.status != "possible"], []
        for sid in todo:
            r = pw.by_id()[sid]
            (li, left), (ri, right) = _main(pw, r.inputs), _main(pw, r.outputs)
            left, right = left - hubs, right - hubs
            sp = next((w for x in cand[sid] if (w := spontaneous(rn.get(x, {})))), None)
            if not (sp and left and right and left <= conf and right <= conf) or li & ri or not all(written(r, x) for x in cand[sid]):
                continue
            if "C00030" in _kegg_ids(pw, r.inputs)[1] and "C00028" in _kegg_ids(pw, r.outputs)[1]:
                continue
            if reverse_of(pw, li, ri) is not None or blind(left, right):
                out["refused"].append(sid)
                continue
            if copy_of(pw, li, ri, solid, _main):
                continue  # a solid step is a copy of it, or runs it the other way
            got.append((sid, sp))
        for sid, sp in got:
            why = f'KEGG calls it "{sp}" and its substrate and product sit on confirmed steps'
            if make_solid(pw, pw.by_id()[sid], weak, f"KEGG promote: {', '.join(cand[sid])} has no KO and no EC number, so no gene can be checked; it is solid because {why}. KEGG's written direction is kept.",
                       cand[sid][0], f"; {FREE}: {why}"):
                out["promoted"].append({"step": sid, "reaction": cand[sid][0], "rule": "spontaneous", "genes": []})
            todo.remove(sid)
        if not got:
            break
