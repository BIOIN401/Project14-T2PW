"""Which participants of a step KEGG's own map does not draw (jobs 253, 259), for drawing.py: the renderer draws them small."""
from __future__ import annotations

from ..model import Pathway
from .describe_terms import _solid, _Text


def off_map(pw: Pathway, steps: list) -> dict[str, set[str]]:
    """{step id: its compounds KEGG's map does not draw for it} (run["map_drawn"]), without the pathway's own molecule, what a
    confirmed step shares with a step that makes or uses it, and the two ends of the told route."""
    drawn = pw.run.get("map_drawn") or {}
    if not drawn:
        return {}
    from .route import _links  # late: route imports describe, which imports drawing

    t = _Text(pw)
    by = {r.id: r for r in steps if _solid(r)}
    ins, outs = _links(t, by)
    same = lambda r: (frozenset(p.ref for p in r.inputs), frozenset(p.ref for p in r.outputs))  # noqa: E731  copies are drawn as one
    every = {r.id: r for r in steps}
    i2, o2 = _links(t, every)  # job 259: a confirmed step and a dashed one share it too
    joined = {(same(every[x]), c) for i, o in ((ins, outs), (i2, o2)) for a in o for b in i if a != b and (a in by or b in by)
              for c in o[a] & i[b] for x in (a, b)}
    for ids in (pw.run.get("main_route") or {}).get("routes") or []:
        joined |= {(same(by[x]), c) for x, side in ((ids[0], ins), (ids[-1], outs)) if x in by for c in side[x]} if ids else set()
    return {r.id: {c.id for p in r.inputs + r.outputs if (c := t.comp.get(p.ref)) and c.kegg and c.kegg not in known
                   and c.id not in t.targets and (same(r), c.id) not in joined} for r in steps if (known := drawn.get(r.id))}
