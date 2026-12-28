"""The pathway's own main route (job 215): one question to the run's model over the solid core steps, then a check that cuts
where a step takes nothing the one before makes. It is data only, run["main_route"]; no step changes. With no usable answer it
is the longest chain (describe._Route.main_path). The description and the drawing read it."""
from __future__ import annotations

from typing import Any

from ..llm.schema import load_prompt
from ..model import Pathway, Reaction, clean
from .describe import _Route, _solid, chain_shape
from .describe_terms import _Text
from .sbml import shown


def _recycled(t: _Text, steps) -> set[str]:
    """A carrier by shape: one step takes it beside another molecule, and a step using that step's product gives it back."""
    main = {r.id: (set(t.main(r.inputs)), set(t.main(r.outputs))) for r in steps}
    free = lambda ids: {i for i in ids if not (i in t.comp and t.currency(i))}
    # what stands alone on some side is a molecule that gets converted, not a carrier
    alone = {next(iter(left)) for pair in main.values() for side in pair if len(left := free(side) - t.carriers) == 1}
    found = set()
    for a, (ins, outs) in main.items():
        for b, (ins2, outs2) in main.items():
            for x in free(ins) & free(outs2):
                if x not in alone and a != b and free(ins) - {x} and free(outs2) - {x} and len(free(ins2)) > 1 and (free(outs) - {x}) & (ins2 - {x}):
                    found.add(x)
    return found


def _links(t: _Text, by: dict[str, Reaction]) -> tuple[dict, dict]:
    """What joins two steps: main molecules without carriers, currency and molecules held on an enzyme."""
    keep = t.targets
    drop = (t.carriers | {c for c, v in t.comp.items() if t.pw.protein_named(v)} | _recycled(t, by.values())) - keep
    side = lambda parts: {i for i in t.main(parts) if i in keep or (i not in drop and not (i in t.comp and t.currency(i)))}
    ins = {i: side(r.inputs) for i, r in by.items()}
    outs = {i: side(r.outputs) for i, r in by.items()}
    for i, r in by.items():
        if r.reversible:
            ins[i] = outs[i] = ins[i] | outs[i]
    return ins, outs


def check(t: _Text, by: dict[str, Reaction], answer: Any) -> dict | None:
    """The model's ids, cut where a step does not exist or takes nothing the one before makes; the longest part stays."""
    said = answer.get("routes") if isinstance(answer, dict) else None
    if not isinstance(said, list):
        return None
    ins, outs = _links(t, by)
    cycle, out, rings = str(answer.get("shape")).strip().lower() == "cycle", [], 0
    joins = lambda a, b: a in by and b in by and bool(outs[a] & ins[b])
    for raw in said[:2]:
        if not isinstance(raw, list):
            continue
        ids = list(dict.fromkeys(str(x).strip().lower() for x in raw))
        if cycle and len(ids) > 2:
            broken = [k for k in range(len(ids)) if not joins(ids[k - 1], ids[k])]
            if not broken:
                if not out or not set(ids) <= set(out[0]):
                    out, rings = out + [ids], rings + 1
                continue
            ids = ids[broken[0]:] + ids[:broken[0]]
        parts: list[list[str]] = []
        for x in ids:
            if x not in by:
                parts.append([])
            elif parts and parts[-1] and joins(parts[-1][-1], x):
                parts[-1].append(x)
            else:
                parts.append([x])
        best = max(parts, key=len, default=[])
        # a second route with no step of its own is the first one again
        if (len(best) > 1 or (best and len(ids) == 1)) and not (out and set(best) <= set(out[0])):
            out.append(best)
    return {"routes": out, "shape": "cycle" if rings == len(out) else "line"} if out else None


def question(t: _Text, by: dict[str, Reaction]) -> str:
    side = lambda ps: " + ".join(t.name(p.ref) for p in ps)
    steps = "\n".join(f"{r.id}: {side(r.inputs)} -> {side(r.outputs)} {t.asked(r)}" for r in by.values())
    return f"Title: {clean(t.pw.name)}\nSpecies: {clean(t.pw.organism)}\nSteps:\n{steps}"


def choose(pw: Pathway, llm: Any) -> None:
    """Sets pw.run["main_route"]: routes (lists of step ids), shape, and "from" (model or longest chain)."""
    t = _Text(pw)
    route = _Route(t, [r for r in pw.reactions if shown(r) and _solid(r)])
    pw.run.pop("main_route", None)
    if not route.by:
        return
    version, system = load_prompt("route")
    got, why = None, "the model's answer did not fit the steps"
    try:
        got = check(t, route.by, llm.ask_json(system.rstrip("\n"), question(t, route.by), version, require="routes").data)
    except Exception as e:  # noqa: BLE001 - a refused key or a failed call costs the choice, never the run
        why = f"the model call failed ({type(e).__name__})"
    if got:
        pw.run["main_route"] = {**got, "from": "model"}
        return
    path = route.main_path(list(route.by))
    pw.run["main_route"] = {"routes": [path], "shape": chain_shape(route, path), "from": "longest chain"}
    pw.note("pathway", "info", f"Main route: {why}, so a chain picked by code is told.")
