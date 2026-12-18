"""A place for a step the paper gives no place, taken from the stated steps on either side of it.

A step with no place that sits between steps the paper places in one compartment is very likely in that
compartment too (fatty acid synthesis steps in the plastid, for example). The step gets that place, marked
place_inferred, with a note. The drawing shows it in that group with a "place" badge; the SBML puts its species
in that compartment, so both stay one model. Rules:
- neighbours are the steps that make a main input of the step or use a main output of it, plus transports that
  bring a main input into a place or take a main output out of one;
- only stated neighbours with a stated place count; possible steps and transports never count, and an inferred
  place never spreads further;
- a busy compound links nothing: one that stated steps use in more than one place, or that more than BUSY other
  steps use (glutamate, for example, touches many steps that sit in different places);
- both sides must be heard: at least one counted neighbour makes a main input of the step AND at least one
  uses a main output of it, and all of them agree on one place (one side alone is not enough);
- a neighbour that runs the other way (it makes this step's input from this step's output, as the proline
  breakdown route does next to synthesis) is never counted;
- summary steps are skipped, both as the step and as neighbours.
Main compounds only: side molecules (ATP, water, NAD(P)H ...) are made and used everywhere.
"""
from __future__ import annotations

from ..model import Pathway

BUSY = 3


def _main(pw: Pathway, parts) -> set[str]:
    return {p.ref for p in parts if (c := pw.compound(p.ref)) is not None and not c.side}


def infer(pw: Pathway) -> list[str]:
    """Set place on the steps it can, and return their ids."""
    steps = [r for r in pw.reactions if not r.summary_of]
    stated = [r for r in steps if r.place and not r.place_inferred and r.status != "possible"]
    stated_ids = {s.id for s in stated}
    users: dict[str, set[str]] = {}
    places: dict[str, set[str]] = {}
    for s in steps:
        for c in _main(pw, s.inputs) | _main(pw, s.outputs):
            users.setdefault(c, set()).add(s.id)
            if s.id in stated_ids:
                places.setdefault(c, set()).add(s.place)  # type: ignore[arg-type]
    done: list[str] = []
    for r in steps:
        if r.place:
            continue
        quiet = {c for c in _main(pw, r.inputs) | _main(pw, r.outputs)
                 if len(places.get(c, ())) <= 1 and len(users.get(c, set()) - {r.id}) <= BUSY}
        ins, outs = _main(pw, r.inputs) & quiet, _main(pw, r.outputs) & quiet
        if not ins and not outs:
            continue
        up: dict[str, list[str]] = {}    # neighbours that make a main input of this step
        down: dict[str, list[str]] = {}  # neighbours that use a main output of this step
        for s in stated:
            made, used = _main(pw, s.outputs) & ins, _main(pw, s.inputs) & outs
            if s.id == r.id or (made and used):  # made and used: it runs the other way
                continue
            if made:
                up.setdefault(s.place, []).append(s.id)  # type: ignore[arg-type]
            if used:
                down.setdefault(s.place, []).append(s.id)  # type: ignore[arg-type]
        for t in pw.transports:
            if t.status == "possible":
                continue
            cargo = set(t.cargo)
            if t.to_place and cargo & ins:
                up.setdefault(t.to_place, []).append(t.id)
            if t.from_place and cargo & outs:
                down.setdefault(t.from_place, []).append(t.id)
        found = {k: up.get(k, []) + down.get(k, []) for k in up.keys() | down.keys()}
        if not up or not down or len(found) != 1:
            continue
        (place, by), = found.items()
        r.place, r.place_inferred = place, True
        pl = pw.place(place)
        pw.note(r.id, "info", f"Place inferred: the paper gives no place for this step; it is drawn in "
                              f"{pl.name if pl else place} because the steps next to it ({', '.join(sorted(set(by)))}) "
                              "are stated there.")
        done.append(r.id)
    return done
