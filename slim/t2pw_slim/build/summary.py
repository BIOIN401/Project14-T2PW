"""Summary steps: a stated step whose main inputs and outputs are already joined by a longer chain of stated steps.

Papers often sum up a chain in one sentence ("three enzymatic activities convert glutamate to proline") and the
model copies that sentence as a step of its own, next to the chain's own steps. Such a step is kept in pathway.json
with summary_of set to the chain, and left out of the SBML, the drawing and PWML, so the fleshed-out chain is what
is shown. A step stays when any of these holds, because then it says something the chain does not:
- it names an enzyme no chain step names (a real bypass);
- one of its inputs is not used, or one of its outputs not made, by the chain (A + B -> C + D), water and H+ aside
  (job 139: UDP is a side molecule, and thioredoxin alone led a chain to dUDP);
- the chain runs in another place (a missing place on either side matches any place).
Main compounds only: side molecules (ATP, water, NAD(P)H ...) never link a chain. Possible steps never form one.
"""
from __future__ import annotations

from collections import deque
from typing import Optional

from ..model import Pathway, Reaction
from ..vendor.currency import family

MAX_CHAIN = 10  # longer routes are not read as the same statement


def _main(pw: Pathway, parts) -> set[str]:
    return {p.ref for p in parts if (c := pw.compound(p.ref)) is not None and not c.side}


def _all(pw: Pathway, parts) -> set[str]:
    return {p.ref for p in parts if (c := pw.compound(p.ref)) is not None and family(c.name, c.chebi, c.kegg) not in ("h+", "h2o")}


def _chain(pw: Pathway, r: Reaction, steps: list[Reaction]) -> Optional[list[str]]:
    """The shortest run of two or more other steps, in r's place, from a main input of r to a main output of r
    that also uses every input of r and makes every output of r (``_all``). Returns step ids, or None."""
    ins, outs = _main(pw, r.inputs), _main(pw, r.outputs)
    if not ins or not outs:
        return None
    by = {s.id: s for s in steps}
    nxt: dict[str, list[tuple[str, str]]] = {}
    for s in steps:
        if s.id == r.id or (r.place and s.place and s.place != r.place):
            continue
        for a in _main(pw, s.inputs):
            for b in _main(pw, s.outputs):
                nxt.setdefault(a, []).append((s.id, b))
    seen = set(ins)
    todo = deque((c, []) for c in sorted(ins))
    while todo:
        c, path = todo.popleft()
        if len(path) >= MAX_CHAIN:
            continue
        for sid, b in nxt.get(c, []):
            if b in outs and path:
                chain = path + [sid]
                used = set().union(*(_all(pw, by[x].inputs) for x in chain))
                made = set().union(*(_all(pw, by[x].outputs) for x in chain))
                return chain if _all(pw, r.inputs) <= used and _all(pw, r.outputs) <= made else None
            if b not in seen and b not in outs:
                seen.add(b)
                todo.append((b, path + [sid]))
    return None


def _flat(sid: str, chains: dict[str, list[str]]) -> list[str]:
    """A chain with any summary step in it replaced by the chain that step sums up."""
    out: list[str] = []
    for x in chains[sid]:
        out += _flat(x, chains) if x in chains else [x]
    return out


def mark(pw: Pathway) -> list[str]:
    """Set summary_of on every summary step. Returns their ids."""
    steps = [r for r in pw.reactions if r.status != "possible"]
    by = {r.id: r for r in steps}
    chains: dict[str, list[str]] = {}  # the chain each summary step was checked against
    changed = True
    while changed:  # a summary of a summary: keep going until no stated step repeats a chain
        changed = False
        for r in steps:
            if r.id in chains:
                continue
            chain = _chain(pw, r, [s for s in steps if s.id not in chains])
            if chain is None:
                continue
            named = {e for sid in chain for e in by[sid].enzymes}
            if r.enzymes and not set(r.enzymes) <= named:
                continue  # its own enzyme: a bypass the paper states, not a summary
            chains[r.id] = chain
            changed = True
    for sid in chains:
        r = by[sid]
        r.summary_of = _flat(sid, chains)
        pw.note(r.id, "info", "Summary step: the paper's sentence sums up " + ", ".join(r.summary_of)
                + ", which are shown in its place.")
    for g in pw.regulations:
        if g.target in chains:
            pw.note(g.id, "warn", f"This regulation points at the summary step {g.target}, which is not drawn or "
                                  "exported; the regulation is kept in pathway.json only.")
    pw.run["summary_steps"] = sorted(chains)
    return sorted(chains)
