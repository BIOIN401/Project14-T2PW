"""PWML rules on structure: which steps PathWhiz can draw, complexes for every enzyme, states, and closure.

The closure rule runs after every phase and again until nothing changes, so a left-out element never
leaves a step pointing at nothing.
"""
from __future__ import annotations

import copy

from ..model import Evidence, Protein, Transport
from .ctx import Ctx, is_placeholder
from .rules_names import norm, wrapper_name

MAX_CARGO = 3  # from src/t2pw/pwml/ir.py:3936-3942 at 7d6d9dce


def possible_steps(ctx: Ctx) -> None:
    # slim rule: dashed "possible" steps are drawn on our page and in no export
    for st in list(ctx.pw.reactions) + list(ctx.pw.transports):
        if st.status == "possible":
            ctx.leave_out(st.id, "a possible step: unclear or unconfirmed (see its note)")
        elif getattr(st, "summary_of", None):
            ctx.leave_out(st.id, "a summary of " + ", ".join(st.summary_of) + ", which are exported instead")


def out_of_scope(ctx: Ctx) -> None:
    # from src/t2pw/pipeline/strict_quarantine.py:1541-1556 at 7d6d9dce
    ids = ctx.pw.by_id()
    for ck in list(ctx.pw.checks):
        if ck.name == "out_of_scope" and ck.verdict == "flag" and ck.about in ids:
            ctx.leave_out(ck.about, f"outside the pathway: {ck.detail}")


def reaction_sides(ctx: Ctx) -> None:
    # from src/t2pw/pwml/ir.py:3403-3416 at 7d6d9dce
    for r in list(ctx.pw.reactions):
        ins, outs = {p.ref for p in r.inputs}, {p.ref for p in r.outputs}
        if not ins or not outs:
            ctx.leave_out(r.id, "a PathWhiz reaction needs a left and a right side")
        elif ins == outs:
            ctx.leave_out(r.id, "both sides are the same compounds, so the step changes nothing")


def transport_state(ctx: Ctx) -> None:
    # from src/t2pw/pwml/ir.py:2410-2430, 2476-2495 at 7d6d9dce
    pw = ctx.pw
    for t in list(pw.transports):
        if not t.from_place or not t.to_place or pw.place(t.from_place) is None or pw.place(t.to_place) is None:
            ctx.leave_out(t.id, "a transport needs both a from and a to place")
        elif t.from_place == t.to_place:
            ctx.leave_out(t.id, "from and to are the same place")


def transport_size(ctx: Ctx) -> None:
    # from src/t2pw/pwml/ir.py:3936-3942 at 7d6d9dce
    pw = ctx.pw
    for t in list(pw.transports):
        if len(t.cargo) <= MAX_CARGO:
            continue
        chunks = [t.cargo[i:i + MAX_CARGO] for i in range(0, len(t.cargo), MAX_CARGO)]
        before = list(t.cargo)
        t.cargo = chunks[0]
        made = []
        for chunk in chunks[1:]:
            nt = Transport(id=pw.next_id("t"), cargo=chunk, from_place=t.from_place, to_place=t.to_place,
                           transporters=list(t.transporters), status=t.status, evidence=copy.deepcopy(t.evidence),
                           scope=t.scope)
            pw.transports.append(nt)
            made.append(nt.id)
        ctx.record(t.id, "split", "cargo", before, [chunks[0]] + chunks[1:],
                   f"PathWhiz draws at most {MAX_CARGO} cargo per transport; also made {', '.join(made)}")


def regulation_ends(ctx: Ctx) -> None:
    # PathWhiz interactions join two elements (src/t2pw/pwml/writer.py:2030-2060 at 7d6d9dce): a step
    # named as a target is replaced by its enzyme, the one element that carries the step.
    pw = ctx.pw
    steps = {r.id: r.enzymes for r in pw.reactions} | {t.id: t.transporters for t in pw.transports}
    for g in list(pw.regulations):
        if g.regulator in steps:
            ctx.leave_out(g.id, "a step cannot be the regulator in a PathWhiz interaction")
        elif g.target in steps:
            if steps[g.target]:
                ctx.set(g, "target", steps[g.target][0], "fill", "the step's enzyme stands for the step")
            else:
                ctx.leave_out(g.id, "the regulated step has no enzyme to point the interaction at")


def enzyme_complex(ctx: Ctx) -> None:
    # enzyme_complex: pwml/ir.py:2036-2051, 3483-3535, pipeline/strict_quarantine.py:3152-3264;
    # transporter_complex: pwml/writer.py:1944-1960 at 7d6d9dce. PathWhiz names complexes as enzymes,
    # transporters and interaction ends, so a single protein is wrapped in a one-part complex.
    pw = ctx.pw
    names = {norm(p.name) for p in pw.proteins}
    wrapped: dict[str, str] = {}
    for p in list(pw.proteins):
        if p.members or is_placeholder(p):
            continue
        acting = any(p.id in r.enzymes for r in pw.reactions) or any(p.id in t.transporters for t in pw.transports) \
            or any(p.id in (g.regulator, g.target) for g in pw.regulations)
        if not acting:
            continue
        name = wrapper_name(p.name)
        while norm(name) in names:
            name = f"{name} ({p.id})"
        names.add(norm(name))
        cx = Protein(id=pw.next_id("p"), name=name, taxon=p.taxon, members=[p.id], ec=list(p.ec),
                     evidence=[Evidence(kind="common_sense", note=f"one-part complex around {p.name} for PathWhiz")])
        pw.proteins.append(cx)
        wrapped[p.id] = cx.id
        ctx.record(cx.id, "add", reason=f"PathWhiz needs a complex as enzyme or transporter; wraps {p.name}")
    for r in pw.reactions:
        new = [wrapped.get(e, e) for e in r.enzymes]
        if new != r.enzymes:
            ctx.record(r.id, "wrap", "enzymes", list(r.enzymes), new)
            r.enzymes = new
    for t in pw.transports:
        new = [wrapped.get(e, e) for e in t.transporters]
        if new != t.transporters:
            ctx.record(t.id, "wrap", "transporters", list(t.transporters), new)
            t.transporters = new
    for g in pw.regulations:
        for f in ("regulator", "target"):
            if getattr(g, f) in wrapped:
                ctx.set(g, f, wrapped[getattr(g, f)], "wrap", "PathWhiz interactions name complexes, not proteins")


def biological_states(ctx: Ctx) -> None:
    # biological_states and visible_entity_state: pwml/ir.py:3322-3324, 3359-3384, 1803-1819, 1856-1873,
    # 3781-3791, 3590-3608 at 7d6d9dce. One state per place a step uses; the writer places each element
    # in the state of the step that names it.
    pw = ctx.pw
    used: list[str] = []
    for r in pw.reactions:
        used.append(r.place)
    for t in pw.transports:
        used += [t.from_place, t.to_place]
    for g in pw.regulations:
        used.append(_place_of(ctx, g.target) or _place_of(ctx, g.regulator))
    keys = [k for k in dict.fromkeys(used) if k and pw.place(k) is not None]
    ctx.pwml["states"] = [{"key": f"s_{k}", "place": k, "name": f"{pw.place(k).name} state"} for k in keys]


def _place_of(ctx: Ctx, eid: str) -> str | None:
    for r in ctx.pw.reactions:
        if eid == r.id or eid in r.enzymes or any(p.ref == eid for p in r.inputs + r.outputs):
            return r.place
    for t in ctx.pw.transports:
        if eid == t.id or eid in t.cargo:
            return t.to_place
    return None


def closure(ctx: Ctx) -> None:
    # from src/t2pw/pipeline/strict_quarantine.py:2810-2864, 2971+, 3097-3115, 4420-4436 at 7d6d9dce;
    # also enzyme_ref (ir.py:3537-3572), non_protein_catalyst (ir.py:2306-2315), complex_members
    # (ir.py:3190-3262) and the strict gates "a complex has at least one part", "no unknown reference".
    pw = ctx.pw
    while True:
        before = len(ctx.changes)
        comp = {c.id for c in pw.compounds}
        prot = {p.id for p in pw.proteins}
        for p in list(pw.proteins):
            if p.members:
                keep = [m for m in p.members if m in prot and m != p.id]
                if keep != p.members:
                    ctx.record(p.id, "leave_out", "members", list(p.members), keep, "a part was left out")
                    p.members = keep
                if not keep:
                    ctx.leave_out(p.id, "every part of the complex was left out")
        prot = {p.id for p in pw.proteins}
        for r in list(pw.reactions):
            for side in ("inputs", "outputs"):
                parts = getattr(r, side)
                keep = [x for x in parts if x.ref in comp]
                if len(keep) != len(parts):
                    ctx.record(r.id, "leave_out", side, [x.ref for x in parts], [x.ref for x in keep],
                               "a compound on this side was left out")
                    setattr(r, side, keep)
            keep = [e for e in r.enzymes if e in prot]
            if keep != r.enzymes:
                ctx.record(r.id, "leave_out", "enzymes", list(r.enzymes), keep,
                           "an enzyme was left out, or is not a protein")
                r.enzymes = keep
            if not r.inputs or not r.outputs:
                ctx.leave_out(r.id, "a whole side of the step was left out")
        for t in list(pw.transports):
            keep = [c for c in t.cargo if c in comp]
            if keep != t.cargo:
                ctx.record(t.id, "leave_out", "cargo", list(t.cargo), keep, "a cargo compound was left out")
                t.cargo = keep
            keep = [e for e in t.transporters if e in prot]
            if keep != t.transporters:
                ctx.record(t.id, "leave_out", "transporters", list(t.transporters), keep, "a transporter was left out")
                t.transporters = keep
            if not t.cargo:
                ctx.leave_out(t.id, "every cargo compound was left out")
        ids = pw.by_id()
        for g in list(pw.regulations):
            if g.regulator not in ids or g.target not in ids:
                ctx.leave_out(g.id, "the regulator or its target was left out")
        for el in list(pw.compounds) + list(pw.proteins):
            if not ctx.uses(el.id):
                ctx.leave_out(el.id, "no step that PathWhiz can draw uses it")
        if len(ctx.changes) == before:
            break
    known = set(pw.by_id()) | {p.key for p in pw.places} | {"pathway"}
    n = len(pw.checks) + len(pw.notes)
    pw.checks = [c for c in pw.checks if c.about in known]
    pw.notes = [x for x in pw.notes if x.about in known]
    ctx.dropped_checks += n - len(pw.checks) - len(pw.notes)
