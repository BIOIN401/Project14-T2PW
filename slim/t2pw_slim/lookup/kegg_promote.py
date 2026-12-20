"""KEGG promote (job 33, ERRORS.md A19): a `possible` database step the organism has a gene for and that bridges two stated steps.

The frame (kegg.py) runs before the compound lookups, so it matches our compounds to KEGG's by name only, and a map reaction between
two compounds of the chain was never taken (`kegg_map.grow` wants exactly one side on the chain). By the time this runs the lookups have given
most compounds their KEGG id (a step next to one that has none is refused, rule 4). A `possible` step whose every evidence is a KEGG reaction (no paper, which would be a hedge) becomes
`filled` (not reversible: the direction is KEGG's) when
1. the organism has a gene for it: for a reaction that lists KEGG orthologs, one of them (the same test as ``ortho_steps``); else one
   of its EC numbers. A reaction with no ortholog and no EC (R03195, R06958) cannot be checked and stays possible, and
2. the step's main inputs are on the left of the reaction's EQUATION and its main outputs on the right (it is written in KEGG's
   direction, not the model's), and
3. it is a bridge between two compounds of the stated steps, in KEGG's written direction: its substrate is made by a stated step
   and its product is used by one (uroporphyrinogen III to coproporphyrinogen III), and the stated steps do not also make the
   product and use the substrate. A step that only touches the chain on one side is the frame's ``kegg_map.grow`` rule and is not decided here, and
4. no solid step runs it the other way (loosely: a step that makes its substrate from its product) or already has its main
   compounds (a copy), it does not make a compound out of itself (a name join gone wrong), and no stated step next to it has a main
   compound with no KEGG id (the reverse could not be checked: folate MTHFR with a methyleneTHF that has no id).
Hubs (compounds many steps use) decide nothing. Two hops. Nothing is added, deleted or turned; run["kegg_promote"] lists every step.
"""
from __future__ import annotations

import dataclasses
from typing import Any

from ..checks.shape import HUB
from ..model import Pathway
from ..vendor.currency import is_currency
from .http import FetchError
from .kegg import BATCH, MAX_GENES, _get, entries, equation, genes, organism_code
from .kegg_free import kgml_reactions, kos, own_map, spontaneous, unchecked
from .kegg_hold import NEVER_SOLID, REVERSED
from .kegg_look import reverse_of
from .kegg_map import DEPTH
from .kegg_onesided import RULE

HELD = set(NEVER_SOLID)  # R00220 is never solid (job 36); R02287 is promoted like any step, in the direction kegg_hold gives it

def _plain(e: Any) -> bool:
    """A KEGG reaction the frame (map or module) or the search loop cited, with no doubt written on it. The steps `connect` and
    `split` added possible on purpose (direction against the pathway's, no gene, middle compound unnamed) say "only possible"."""
    return (e.kind == "db" and e.db == "KEGG" and bool(e.accession) and (e.note or "").startswith(("KEGG map", "KEGG module", "from KEGG", "KEGG reaction"))
            and "only possible" not in (e.note or ""))


def _kegg_ids(pw: Pathway, parts: Any) -> tuple[set[str], set[str]]:
    """(our compound ids, their KEGG ids) of the main (not side, not currency) compounds of one side of a step."""
    cs = [c for p in parts if (c := pw.compound(p.ref)) is not None and not c.side and not is_currency(c.name, kegg=c.kegg)]
    return {c.id for c in cs}, {c.kegg for c in cs if c.kegg and c.kegg[0] in "CG"}


def ko_genes(f: Any, code: str, rids: list[str]) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """({reaction: its KOs}, {KO: the organism's genes for it}): the ortholog test of ``kegg_cpd.ortho_steps``, per reaction. It stands in
    for the EC check where the EC is partial or missing (R08754 EC 1.3.1.-, K10960 has an Arabidopsis gene); kegg_split.py uses it too."""
    ko = kos(f, rids)
    ks = sorted({k for v in ko.values() for k in v})
    has: dict[str, list[str]] = {}
    for i in range(0, len(ks), BATCH):
        for ln in _get(f, f"link/{code}/" + "+".join("ko:" + k for k in ks[i:i + BATCH])).splitlines():
            a, _, b = ln.partition("\t")
            if b:
                has.setdefault(a.removeprefix("ko:"), []).append(b.split(":", 1)[-1])
    return ko, has


def gene_test(f: Any, code: str, rids: list[str]) -> tuple[dict, dict, Any]:
    """(the reactions' KEGG entries, {reaction: its KOs}, has_gene) where has_gene(rid) lists the organism's genes for the reaction: its KOs'
    when it lists any, else those of its EC numbers; [] when there is none."""
    rn = entries(f, "rn", rids)
    ecs = sorted({x for e in rn.values() for ln in e.get("ENZYME", []) for x in ln.split()})
    gene = genes(f, code, ecs) if ecs else {}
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
        if r.status == "possible" and r.evidence and all(_plain(e) for e in r.evidence) and not HELD & {e.accession for e in r.evidence}:
            cand[r.id] = [e.accession for e in r.evidence if e.accession and e.accession[0] == "R"]
    out: dict = {"organism_code": None, "promoted": [], "no_gene": [], "wrong_direction": [], "refused": [], "not_chained": []}
    pw.run["kegg_promote"] = out
    rids = sorted({x for v in cand.values() for x in v})
    try:
        code = organism_code(f, pw.organism) if pw.organism and cand else None
        if not code:
            return out
        out["organism_code"] = code
        rn, ko, has_gene = gene_test(f, code, rids)
    except FetchError as e:
        out["error"] = str(e)
        pw.note("pathway", "warn", f"KEGG promote: KEGG could not be reached ({e}), so no step was promoted.")
        return out

    uses: dict[str, int] = {}
    for r in (r for r in pw.reactions if r.status != "possible"):  # a map's possible steps do not make a hub
        for p in r.inputs + r.outputs:
            uses[p.ref] = uses.get(p.ref, 0) + 1
    hubs = {c.kegg for c in pw.compounds if c.kegg and uses.get(c.id, 0) >= HUB}
    weak = set(pw.run.get("weak_direction", []))
    made, eaten = set(), set()  # the compounds that STATED steps (the paper's own) make and use: the chain a bridge must join
    for r in (r for r in pw.reactions if r.status == "stated" and r.id not in weak):
        eaten |= _kegg_ids(pw, r.inputs)[1]
        made |= _kegg_ids(pw, r.outputs)[1]
    made, eaten = made - hubs, eaten - hubs
    def written(r: Any, rid: str) -> bool:  # our main inputs on the left of KEGG's equation, our main outputs on the right
        lf, rt = equation(" ".join(rn.get(rid, {}).get("EQUATION", [])))
        if rid in REVERSED:
            lf, rt = rt, lf
        return _kegg_ids(pw, r.inputs)[1] <= {c for c, _ in lf} and _kegg_ids(pw, r.outputs)[1] <= {c for c, _ in rt}
    left_over = {sid: list(dict.fromkeys(g for x in v if written(pw.by_id()[sid], x) for g in has_gene(x))) for sid, v in cand.items()}
    out["no_gene"] = sorted(sid for sid, v in cand.items() if not any(has_gene(x) for x in v))
    out["wrong_direction"] = sorted(sid for sid, g in left_over.items() if not g and sid not in out["no_gene"])
    todo = {sid: g for sid, g in left_over.items() if g}
    passed = {sid: [x for x in v if written(pw.by_id()[sid], x) and has_gene(x)] for sid, v in cand.items()}  # the reactions that passed both tests
    stated = [r for r in pw.reactions if r.status == "stated"]
    refused: set[str] = set()

    def blind(left: set, right: set) -> bool:  # a stated step that makes the substrate or uses the product, with a main compound that has no KEGG id
        def unresolved(parts: Any) -> bool:
            return any((c := pw.compound(x.ref)) and not c.side and not is_currency(c.name, kegg=c.kegg) and not c.kegg for x in parts)
        return any((left & _kegg_ids(pw, x.outputs)[1] and unresolved(x.inputs + x.outputs)) or (right & _kegg_ids(pw, x.inputs)[1] and unresolved(x.inputs + x.outputs)) for x in stated)
    for _ in range(DEPTH):
        got = []
        solid = [r for r in pw.reactions if r.status != "possible"]  # the steps promoted in an earlier pass count
        for sid in sorted(todo, key=lambda s: int(s[1:])):
            r = pw.by_id()[sid]
            (li, left), (ri, right) = _kegg_ids(pw, r.inputs), _kegg_ids(pw, r.outputs)
            left, right = left - hubs, right - hubs
            tl, tr = left & (made | eaten), right & (made | eaten)
            # a bridge: the substrate is made by a stated step and the product is used by one, so KEGG's written direction runs with the
            # chain; when the chain also makes the product and uses the substrate it says nothing about the direction
            if li & ri or not (tl & made and tr & eaten) or (right & made and left & eaten):
                continue
            if reverse_of(pw, li, ri) is not None or blind(left, right):
                refused.add(sid)
                continue
            if any((_kegg_ids(pw, x.inputs)[0], _kegg_ids(pw, x.outputs)[0]) == (li, ri) for x in solid):
                continue  # a solid step already has these main compounds: the database step is a copy of it, not a gap
            if any(li & _kegg_ids(pw, x.outputs)[0] and ri & _kegg_ids(pw, x.inputs)[0] for x in solid):
                continue  # a solid step makes the substrate from the product (SHMT, cystathionine synthase): KEGG's direction is the other way
            got.append((sid, left, right))
        if not got:
            break
        for sid, left, right in got:
            r = pw.by_id()[sid]
            r.status, r.reversible = "filled", None  # KEGG's written direction, not a reversible step
            weak.add(sid)
            pw.run.setdefault("weak_direction", []).append(sid)
            eaten |= left
            made |= right
            g = todo.pop(sid)
            for i, e in enumerate(r.evidence):  # a new object: the evidence is shared with the step's compounds and protein
                if e.accession == passed[sid][0]:
                    r.evidence[i] = dataclasses.replace(e, note=(e.note or "") + f"; KEGG promote (bridge between two stated steps): {code} genes {', '.join(g[:4])}")
            pw.note(sid, "info", f"KEGG promote: {passed[sid][0]} is a step of a KEGG map or search that the organism ({code}) has a "
                    f"gene for ({', '.join(g[:4])}) and that joins the pathway's stated steps through a shared compound in KEGG's "
                    "written direction; it is a filled step, not only a possible one.")
            out["promoted"].append({"step": sid, "reaction": passed[sid][0], "genes": g[:4]})
    out["refused"] = sorted(refused)
    from .kegg_onesided import one_sided  # job 41: a run with no paper has no stated step to bridge
    one_sided(pw, out, todo, passed, code, hubs, weak, _kegg_ids)
    free_steps(pw, f, out, cand, rn, ko, code, hubs, weak, blind, written)
    out["not_chained"] = sorted(set(todo) - refused)
    pw.note("pathway", "info", f"KEGG promote: {len(out['promoted'])} possible KEGG step(s) became filled"
            + (f" ({', '.join(p['step'] for p in out['promoted'])})" if out["promoted"] else "")
            + f"; {len(out['no_gene'])} have no gene or no ortholog or EC to check in {code}, {len(out['not_chained'])} are not a bridge between stated steps"
            + (" (the run holds no paper text, so a step that touches one solid step counts: the one-sided rule)" if out.get("no_paper") else "")
            + (f", {len(refused)} were refused (a stated step runs them the other way or cannot be checked)" if refused else "") + ".")
    return out


FREE = "KEGG promote (no EC number or KO to check a gene against)"  # the note free_steps writes; such a step is never confirmed


def confirmed(pw: Pathway, code: str) -> set[str]:
    """KEGG ids of the main compounds on the steps the organism is known to run: stated steps, and filled ones whose evidence names an
    organism gene (``hsa genes``, ``hsa:10720``). A step ``free_steps`` or the one-sided rule promoted does not count: it would vouch for the next one."""
    out: set[str] = set()
    for r in pw.reactions:
        notes = [e.note or "" for e in r.evidence]
        if r.status == "stated" or (r.status == "filled" and any(m in n for n in notes for m in (f"{code} genes", f"{code}:")) and not any(FREE in n or RULE in n for n in notes)):
            out |= _kegg_ids(pw, r.inputs)[1] | _kegg_ids(pw, r.outputs)[1]
    return out


GENERIC = {"C00028", "C00030"}  # KEGG's "acceptor" (A) and "reduced acceptor" (AH2): they say nothing about which way a step runs


def _main(pw: Pathway, parts: Any) -> tuple[set[str], set[str]]:
    """``_kegg_ids`` without the generic acceptors (R04971 Uroporphyrinogen I + AH2 looked like the reverse of R03195 A + Uroporphyrinogen III)."""
    ids, ks = _kegg_ids(pw, parts)
    gen = {c.id for c in (pw.compound(p.ref) for p in parts) if c is not None and c.kegg in GENERIC}
    return ids - gen, ks - GENERIC


def free_steps(pw: Pathway, f: Any, out: dict, cand: dict, rn: dict, ko: dict, code: str, hubs: set, weak: set, blind: Any, written: Any) -> None:
    """Job 36, ruling 1 (kegg_free.py): a possible step whose KEGG reactions have no KO and no EC number becomes `filled` when the
    reaction is listed in the KGML of the organism's own map, or KEGG calls it spontaneous and its substrate and product sit on confirmed
    steps. The direction and copy checks of the bridge rule apply too. A step that spends the generic reduced acceptor (AH2) and makes
    the generic acceptor (A), KEGG's R04971 with the pair the wrong way round, stays possible: nothing here says which compound is oxidised."""
    todo = [sid for sid in out["no_gene"] if all(unchecked(rn.get(x, {}), ko.get(x)) for x in cand[sid])]
    kgml: dict[str, set[str]] = {}
    try:
        for _ in range(DEPTH):
            conf, solid, got = confirmed(pw, code) - hubs, [r for r in pw.reactions if r.status != "possible"], []
            for sid in todo:
                r = pw.by_id()[sid]
                (li, left), (ri, right) = _main(pw, r.inputs), _main(pw, r.outputs)
                left, right = left - hubs, right - hubs
                mp = own_map(r.evidence, code)
                via = mp if mp and any(x in kgml.setdefault(mp, kgml_reactions(f, mp)) for x in cand[sid]) else None
                sp = next((w for x in cand[sid] if (w := spontaneous(rn.get(x, {})))), None)
                if not (via or (sp and left and right and left <= conf and right <= conf)) or li & ri or not all(written(r, x) for x in cand[sid]):
                    continue
                if "C00030" in _kegg_ids(pw, r.inputs)[1] and "C00028" in _kegg_ids(pw, r.outputs)[1]:
                    continue
                if reverse_of(pw, li, ri) is not None or blind(left, right):
                    out["refused"].append(sid)
                    continue
                if any((_main(pw, x.inputs)[0], _main(pw, x.outputs)[0]) == (li, ri) or (li & _main(pw, x.outputs)[0] and ri & _main(pw, x.inputs)[0]) for x in solid):
                    continue  # a solid step is a copy of it, or runs it the other way
                got.append((sid, f"it is listed in {via}, the organism's own map (KGML)" if via else f"KEGG calls it \"{sp}\" and its substrate and product sit on confirmed steps"))
            for sid, why in got:
                r = pw.by_id()[sid]
                r.status, r.reversible = "filled", None
                weak.add(sid)
                pw.run.setdefault("weak_direction", []).append(sid)
                r.evidence = [dataclasses.replace(r.evidence[0], note=(r.evidence[0].note or "") + f"; {FREE}: {why}")] + r.evidence[1:]
                pw.note(sid, "info", f"KEGG promote: {', '.join(cand[sid])} has no KO and no EC number, so no gene can be checked; it is solid because {why}. KEGG's written direction is kept.")
                out["promoted"].append({"step": sid, "reaction": cand[sid][0], "rule": "own map" if via else "spontaneous", "genes": []})
                todo.remove(sid)
            if not got:
                break
    except FetchError as e:
        pw.note("pathway", "warn", f"KEGG promote: the KGML of the organism's map could not be read ({e}); no step without EC and KO was promoted.")
