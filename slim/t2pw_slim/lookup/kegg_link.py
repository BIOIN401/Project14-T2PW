"""KEGG connect (job 21, ERRORS.md B4): a KEGG reaction that joins two compounds the pathway already has.

The paper can name both compounds and give no step between them (DAHP and 3-dehydroquinate in shikimate, uroporphyrinogen III
and coproporphyrinogen III in heme). For every pair of our main compounds with a KEGG id, a KEGG reaction joins them when
one of its RCLASS lines (KEGG's main-pair field) lists the pair, so cofactor links stay out. It is added when no step of ours
already goes from one to the other, and the organism has a gene for one of its EC numbers. Our own steps decide the
direction the way lookup/rhea_ec.py does (a compound a step makes and none uses is upstream): `filled`. When they do not,
the step is `possible` in KEGG's written direction. At most CAP steps are added per run. Nothing of ours is changed.
Everything is fetched before the first step is added, so a FetchError leaves the pathway as it was.
"""
from __future__ import annotations

import re
from typing import Any

from ..build.merge import Merger, name_key
from ..build.name_join import pairs
from ..llm.schema import Enzyme, Part, Step
from ..model import Evidence, Pathway
from ..vendor.currency import is_currency
from .http import FetchError
from .kegg import BATCH, _get, entries, equation, genes, look_up_added, organism_code

CAP = 10
PAIR = re.compile(r"\b([CG]\d{5})_([CG]\d{5})\b")
CPD = re.compile(r"C\d{5}")


def connect(pw: Pathway, f: Any, texts: Any) -> dict:
    """Add the joining KEGG steps. Returns what was done ({} when nothing was looked for or KEGG was not reached)."""
    try:
        plan = _plan(pw, f)
    except FetchError as e:
        pw.note("pathway", "warn", f"KEGG connect: KEGG could not be reached ({e}), so no step was added.")
        return {}
    if not plan or not plan["picks"]:
        return {}
    old_c, old_p = {c.id for c in pw.compounds}, {p.id for p in pw.proteins}
    out = _add(pw, plan)
    if out["added"]:
        try:
            look_up_added(pw, f, texts, old_c, old_p)
        except FetchError as e:
            pw.note("pathway", "warn", f"KEGG connect: the lookups of the added elements stopped ({e}).")
    return out


def _plan(pw: Pathway, f: Any) -> dict:
    """Everything KEGG has to say, nothing changed. {} when there is no KEGG organism code or no candidate."""
    code = organism_code(f, pw.organism) if pw.organism else None
    if not code:
        pw.note("pathway", "info", f'KEGG connect: no KEGG organism code for "{pw.organism}", so it was not run.')
        return {}
    used = {p.ref for r in pw.reactions for p in r.inputs + r.outputs}
    ours: dict[str, Any] = {}  # KEGG id -> our compound, in our order
    for c in pw.compounds:
        if c.kegg and CPD.fullmatch(c.kegg) and not c.side and not is_currency(c.name) and c.id in used:
            ours.setdefault(c.kegg, c)
    linked: dict[str, set[str]] = {}  # reaction -> our compounds (KEGG ids) it is linked to
    ids = list(ours)
    for i in range(0, len(ids), BATCH):
        for line in _get(f, "link/rn/" + "+".join("cpd:" + x for x in ids[i:i + BATCH])).splitlines():
            cpd, _, rn = line.partition("\t")
            if rn:
                linked.setdefault(rn.removeprefix("rn:"), set()).add(cpd.removeprefix("cpd:"))
    both = sorted(r for r, cs in linked.items() if len(cs) >= 2)
    rn = entries(f, "rn", both)
    order = {k: i for i, k in enumerate(ours)}
    found = []  # (our order, reaction, A, B, left, right)
    for rid in both:
        eq = equation(" ".join(rn[rid].get("EQUATION", []))) if rid in rn else ([], [])
        left, right = ({c for c, _ in s} for s in eq)
        for line in rn.get(rid, {}).get("RCLASS", []):
            for a, b in PAIR.findall(line):
                if a in ours and b in ours and a != b and ((a in left and b in right) or (a in right and b in left)):
                    found.append((min(order[a], order[b]), rid, a, b, left, right))
    made = {p.ref for r in pw.reactions for p in r.outputs}
    eaten = {p.ref for r in pw.reactions for p in r.inputs}
    role = lambda c: (c in made and c not in eaten) - (c in eaten and c not in made)  # noqa: E731  +1: a step makes it
    goes = lambda a, b: any(a.id in {p.ref for p in r.inputs} and b.id in {p.ref for p in r.outputs}  # noqa: E731
                            for r in pw.reactions)
    seen, cand, skipped = set(), [], {"has_step": 0}
    for _, rid, a, b, left, right in sorted(found, key=lambda t: t[:2]):
        if frozenset((a, b)) in seen:
            continue
        if goes(ours[a], ours[b]) or goes(ours[b], ours[a]):
            skipped["has_step"] += 1
            continue
        seen.add(frozenset((a, b)))
        cand.append((rid, a, b, left, right))
    ecs = {rid: [x for ln in rn[rid].get("ENZYME", []) for x in ln.split()] for rid, *_ in cand}
    gene = genes(f, code, list(dict.fromkeys(x for v in ecs.values() for x in v))) if cand else {}
    picks, no_gene = [], []
    for rid, a, b, left, right in cand:
        got = [x for x in ecs[rid] if gene.get(x)]
        if not got:
            no_gene.append(rid)
            continue
        side = lambda s: sum(role(ours[c].id) for c in s if c in ours)  # noqa: E731
        turn = side(left) - side(right)  # > 0: the left side is what our steps make, so it is upstream
        frm, to = (left, right) if turn >= 0 else (right, left)
        picks.append({"rid": rid, "a": ours[a].name, "b": ours[b].name, "ecs": got, "from": frm, "to": to,
                      "sure": turn != 0, "genes": {x: gene[x] for x in got}, "pair": (a, b)})
    keep = picks[:CAP]
    cids = sorted({c for p in keep for c in p["from"] | p["to"]})
    names: dict[str, list[str]] = {}
    for pre, grp in (("cpd", [c for c in cids if c[0] == "C"]), ("gl", [c for c in cids if c[0] == "G"])):
        for cid, e in entries(f, pre, grp).items():
            names[cid] = [n.rstrip(";").strip() for n in e.get("NAME", []) if n.strip()]
    for p in keep:  # the equation again, with the stoichiometry and in the chosen direction
        lf, rt = equation(" ".join(rn[p["rid"]].get("EQUATION", [])))
        p["lf"], p["rt"] = (lf, rt) if p["from"] == {c for c, _ in lf} else (rt, lf)
    return {"code": code, "picks": keep, "more": [p["rid"] for p in picks[CAP:]], "no_gene": no_gene,
            "skipped": skipped, "names": names, "ours": ours}


def _add(pw: Pathway, plan: dict) -> dict:
    code, names, ours = plan["code"], plan["names"], plan["ours"]
    joins = [(a, b) for a, b, _ in pairs([n[0] for n in names.values() if n] + [c.name for c in pw.compounds])]
    joins += [(n[0], x) for n in names.values() for x in n[1:4]]
    m = Merger(pw, joins)
    for c in pw.compounds:
        for s in c.synonyms:
            m.comp_by_key.setdefault(m.keys.find(name_key(s)), c)
    known = lambda cid: ours.get(cid) or next((c for c in pw.compounds if c.kegg == cid), None) or next(  # noqa: E731
        (c for n in names.get(cid, []) if (c := m.comp_by_key.get(m.keys.find(name_key(n))))), None)
    part = lambda xs: [Part(k.name if (k := known(c)) else (names.get(c) or [f"KEGG {c}"])[0], v) for c, v in xs]  # noqa: E731
    done = []
    for p in plan["picks"]:
        a, b = p["pair"]
        gl = ", ".join(f"{code}:{g}" for x in p["ecs"] for g in p["genes"][x])
        why = (f"KEGG {p['rid']} (EC {' '.join(p['ecs'])}, {gl}) joins {p['a']} and {p['b']}, which the pathway already has")
        if not p["sure"]:
            why += "; the pathway does not say which way it runs, so KEGG's written direction is used and the step is only possible"
        ev = Evidence(kind="db", db="KEGG", accession=p["rid"], note=why)
        one = lambda x: p["genes"][x][0] if len(p["genes"][x]) == 1 and not p["genes"][x][0].isdigit() else None  # noqa: E731
        enz = [Enzyme(f"EC {x}", one(x), x) for x in p["ecs"]]
        main = lambda c: c in (a, b)  # noqa: E731
        lf = sorted(p["lf"], key=lambda t: not main(t[0]))
        rt = sorted(p["rt"], key=lambda t: not main(t[0]))
        was, n0 = {c.id for c in pw.compounds}, len(pw.reactions)
        m.add_step(Step(kind="reaction", inputs=part(lf), outputs=part(rt), enzymes=enz, place=None, from_place=None,
                        to_place=None, cargo=[], reversible=None, certainty="stated", quote="", scope="core"), ev)
        for c, _ in lf + rt:
            if (k := known(c)) is not None:
                k.kegg = k.kegg or c
                k.synonyms += [x for x in names.get(c, [])[1:4] if x != k.name and x not in k.synonyms]
                if k.id not in was and not main(c):
                    k.side = True  # a cofactor of the step, not a link of the chain
        if len(pw.reactions) == n0:
            continue  # the Merger found an old step with the same main compounds and place: it only gained the evidence
        r = pw.reactions[-1]
        r.status = "filled" if p["sure"] else "possible"
        pw.note(r.id, "info", why + ".")
        done.append({"reaction": p["rid"], "step": r.id, "from": p["a"] if a in p["from"] else p["b"], "to": p["b"] if a in p["from"] else p["a"],
                     "status": r.status, "ec": p["ecs"]})
    out = {"organism_code": code, "added": done, "not_added_cap": plan["more"], "no_gene": plan["no_gene"],
           "already_had_step": plan["skipped"]["has_step"]}
    pw.run["kegg_connect"] = out
    pw.note("pathway", "info", f"KEGG connect: {len(done)} step(s) joining compounds the pathway already has were added from "
            f"KEGG ({', '.join(d['reaction'] for d in done) or 'none'})"
            + (f"; {len(plan['more'])} more were found and not added (cap {CAP}): {', '.join(plan['more'])}" if plan["more"] else "")
            + (f"; {len(plan['no_gene'])} had no gene in {code}" if plan["no_gene"] else "") + ".")
    return out
