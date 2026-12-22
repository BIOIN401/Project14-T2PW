"""A place for a step the paper gives no place, taken from the stated steps on either side of it.

A step with no place that sits between steps the paper places in one compartment is very likely in that
compartment too (fatty acid synthesis steps in the plastid, for example). The step gets that place, marked
place_inferred, with a note. The drawing shows it in that group with a "place" badge; the SBML puts its species
in that compartment, so both stay one model. Rules:
- neighbours are the steps that make a main input of the step or use a main output of it, plus transports that
  bring a main input into a place or take a main output out of one;
- only stated neighbours with a stated place count; possible steps and transports never count, and an inferred
  place never spreads further by these rules (spread(), below, is the one that passes places on);
- a busy compound links nothing: one that stated steps use in more than one place, or that more than BUSY other
  steps use (glutamate, for example, touches many steps that sit in different places);
- both sides must be heard: at least one counted neighbour makes a main input of the step AND at least one
  uses a main output of it, and all of them agree on one place (one side alone is not enough);
- except the first or last step of a route (job 14): when one side has no stated place or transport at all, exactly one
  stated neighbour on the other side gives its place, and a compound of the silent side must have no step continuing
  from it (else it is a middle step). That is a guess: place_inferred, place_from says so, and a note;
- a neighbour that runs the other way (it makes this step's input from this step's output, as the proline
  breakdown route does next to synthesis) is never counted;
- summary steps are skipped, both as the step and as neighbours;
- last (job 85, spread()): a step still without a place takes the one place all its placed neighbours have, a database's
  or an inferred one too (not a route-end guess), repeated until nothing changes. Only for the places in POOL, never
  through a compound that a transport moves. UniProt must list the place for the step's own enzyme; with no UniProt
  location only the cytosol and the plastid pass.
Main compounds only: side molecules (ATP, water, NAD(P)H ...) are made and used everywhere.
"""
from __future__ import annotations

import re

from ..model import Pathway, Place
from ..vendor.currency import is_currency
from . import places as P
from .rejoin import INSIDE

BUSY = 3
# job 85: the places that pass from step to step, the cell's own soluble compartments. A membrane is where one enzyme sits,
# not where its substrates are; outside the cell and names places.py does not know are never assumed.
POOL = ("cytosol", "mitochondrion", "chloroplast_stroma", "plastid", "endoplasmic_reticulum", "golgi", "peroxisome",
        "nucleus", "vacuole", "lysosome")

# job 47 (F5): membrane -> its two sides, as place keys (a side may have two keys for the same space). The sides of a
# transport that names one side are completed from this table: the other side is marked inferred.
MEMBRANES = (
    ("plasma membrane", r"plasma membrane|cell membrane|plasmalemma", ("cytosol",), ("extracellular",)),
    ("inner mitochondrial membrane", r"inner mitochondrial membrane|mitochondrial inner membrane",
     ("mitochondrion",), ("mitochondrial_intermembrane_space",)),
    ("chloroplast envelope", r"(chloroplast|plastid)\w* (inner |outer )?envelope",
     ("cytosol",), ("chloroplast_stroma", "plastid")),
    ("tonoplast", r"tonoplast|vacuolar membrane", ("cytosol",), ("vacuole",)),
    ("ER membrane", r"\ber membrane|endoplasmic reticulum membrane", ("cytosol",), ("endoplasmic_reticulum",)),
    ("peroxisomal membrane", r"peroxisom\w* membrane", ("cytosol",), ("peroxisome",)),
    ("lysosomal membrane", r"lysosom\w* membrane", ("cytosol",), ("lysosome",)),
)


def _main(pw: Pathway, parts) -> set[str]:
    return {p.ref for p in parts if (c := pw.compound(p.ref)) is not None and not c.side}


def _cell(pw: Pathway, key) -> bool:
    """A transport end a step can take as its place: a compartment, not the tissue or body fluid a transport may name."""
    return bool(key) and not P.is_context(pl.name if (pl := pw.place(key)) else key)


def _fits(pw: Pathway, rid: str, place: str) -> bool:
    """Whether a neighbour's place may be the step's. UniProt's places for the step's own enzymes (lookup/db_place.py keeps
    them) must name it; only the cytosol and the plastid are taken when UniProt says nothing."""
    seen = pw.run.get("uniprot_places", {}).get(rid)
    return (not seen and place in ("cytosol", "plastid", "chloroplast_stroma")) \
        or any(k == place or INSIDE.get(k) == place for k in seen or ())


def spread(pw: Pathway) -> list[str]:
    """Give each unplaced solid step the one place its placed neighbours share, until nothing changes; return their ids.
    Neighbours make a main input of the step or use a main output of it (not both: that one runs the other way). A busy
    compound, a currency compound and a transport's cargo link nothing."""
    steps = [r for r in pw.reactions if r.status != "possible" and not r.summary_of]
    users: dict[str, int] = {}
    for s in steps:
        for c in _main(pw, s.inputs) | _main(pw, s.outputs):
            users[c] = users.get(c, 0) + 1
    moved = {c for t in pw.transports if t.status != "possible" for c in t.cargo}

    def links(parts) -> set[str]:
        return {c for c in _main(pw, parts) if c not in moved and users[c] <= BUSY + 1
                and not is_currency((x := pw.compound(c)).name, kegg=x.kegg)}

    near: dict[str, list] = {}
    for r in steps:
        ins, outs = links(r.inputs), links(r.outputs)
        near[r.id] = [s for s in steps if s is not r and bool(links(s.outputs) & ins) != bool(links(s.inputs) & outs)]
    done: list[str] = []
    while True:  # a whole round at a time, so the order of the steps does not matter
        found = []
        for r in steps:
            if r.place:
                continue
            placed = [s for s in near[r.id] if s.place and not (s.place_from or "").startswith("the one step")]  # no guess passes on
            places = {s.place for s in placed}
            if len(places) == 1 and (place := places.pop()) in POOL and _fits(pw, r.id, place):
                found.append((r, place, ", ".join(s.id for s in placed)))
        if not found:
            return done
        for r, place, by in found:
            r.place, r.place_inferred, r.place_from = place, True, f"the steps next to it ({by})"
            pw.note(r.id, "info", f"Place inferred: the paper gives no place for this step; it is drawn in "
                                  f"{pw.place(place).name} because every placed step next to it ({by}) is there.")
            done.append(r.id)


def infer(pw: Pathway, guess: bool = True) -> list[str]:
    """Set place on the steps it can, and return their ids. guess=False leaves out the one-sided route-end guesses
    (run.py runs it that way first, so the UniProt place can come before a guess, then once more with guess=True)."""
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
            if _cell(pw, t.to_place) and cargo & ins:
                up.setdefault(t.to_place, []).append(t.id)
            if _cell(pw, t.from_place) and cargo & outs:
                down.setdefault(t.from_place, []).append(t.id)
        found = {k: up.get(k, []) + down.get(k, []) for k in up.keys() | down.keys()}
        one_side = bool(up) != bool(down)  # one side has no stated place at all: the first or last step of a route
        if one_side:
            if not guess:
                continue
            end = _main(pw, r.outputs if up else r.inputs)  # the silent side: nothing stated may touch it
            if not any(all(c not in _main(pw, s.inputs if up else s.outputs) for s in steps if s is not r) for c in end):
                continue  # a middle step: every compound on the silent side has a step continuing from it
            if not end or any(places.get(c) for c in end) or any(end & set(t.cargo) for t in pw.transports) \
                    or sum(map(len, found.values())) != 1:
                continue
        elif not up or len(found) != 1:
            continue
        (place, by), = found.items()
        if place == "extracellular" and not stated_ids & set(by):
            continue  # transports in and out of the cell do not say an enzyme works outside it
        r.place, r.place_inferred = place, True
        pl = pw.place(place)
        if one_side:
            r.place_from = "the one step next to it (a guess)"
        pw.note(r.id, "info", f"Place {'guessed' if one_side else 'inferred'}: the paper gives no place for this step; it is "
                              f"drawn in {pl.name if pl else place} because the step{'' if one_side else 's'} next to it "
                              f"({', '.join(sorted(set(by)))}) {'is' if one_side else 'are'} stated there"
                              + (", and it is the first or last step of the route, so that is the only neighbour." if one_side else "."))
        done.append(r.id)
    if guess:
        done += spread(pw)
        sides(pw)  # after the route-end guesses, so an inferred side never feeds them
    return done


def sides(pw: Pathway) -> list[str]:
    """F5: a transport with one stated side gets the other side of its membrane, marked inferred (inferred_side).
    The membrane is named in the transport's quote or transporter names, or it is the one membrane of the stated
    side's organelle (vacuole, peroxisome, ER, lysosome, stroma: the other side is the cytosol); the plasma membrane must be named. Cytosol or the
    vague "mitochondrion" with no membrane named stay one-sided: the other side could be several places."""
    done: list[str] = []
    for t in pw.transports:
        if bool(t.from_place) == bool(t.to_place) or t.inferred_side:
            continue
        known = t.from_place or t.to_place
        text = " ".join([e.quote or "" for e in t.evidence if e.kind == "paper"]
                        + [p.name for x in t.transporters if (p := pw.protein(x))]).casefold()
        named = [m for m in MEMBRANES if re.search(m[1], text) and (known in m[2] or known in m[3])]
        pick = named or [m for m in MEMBRANES[1:] if known in m[3] and m[2] == ("cytosol",)]  # [1:]: the plasma membrane must be named
        if not named and pick:  # the quote names another compartment (ER to Golgi, thylakoid lumen): the other side is not the cytosol
            if any(k not in pick[0][3] + ("cytosol",) and re.search(rf"\b{re.escape(sp)}\b", text)
                   for sp, k in P._BY_SPELLING.items() if len(sp) > 3 and k != known):
                continue
        if len(pick) != 1:
            continue
        label, _, a, b = pick[0]
        other = (b if known in a else a)[0]
        if pw.place(other) is None:
            pw.places.append(Place(key=other, name=P.display(other, other), go=P.seed_go(other), inferred=True))
        t.inferred_side = "to" if t.from_place else "from"
        setattr(t, t.inferred_side + "_place", other)
        pw.note(t.id, "info", f"Place inferred: the paper names one side of this transport ({known}); the other side "
                              f"({other}) is the other side of the {label}.")
        done.append(t.id)
    return done
