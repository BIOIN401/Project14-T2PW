"""Job 262: the legend says when a repeated molecule has no "also at" line, and a second drawing that raises keeps the first."""
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Place, Protein, Reaction
from t2pw_slim.out.drawing import to_drawing_model
from t2pw_slim.vendor.diagram import _draw

SAYS = "some repeats lack it"


def _ir(steps):
    """steps: (number, place, left names, right names, possible)"""
    names = sorted({x for s in steps for x in s[2] + s[3]})
    places = sorted({s[1] for s in steps})
    ref = lambda x: {"entity_type": "compound", "entity_key": x}  # noqa: E731
    return {"pathway": {"name": "t"}, "entities": {"compounds": [{"key": x, "name": x} for x in names]},
            "subcellular_locations": [{"key": p, "name": p} for p in places],
            "biological_states": [{"key": p, "name": p, "subcellular_location_key": p} for p in places],
            "processes": {"reactions": [{"key": f"rxn_{i}", "biological_state_key": p, "left": [ref(x) for x in a],
                                         "right": [ref(x) for x in b], **({"possible": True} if poss else {})}
                                        for i, p, a, b, poss in steps]}}


def _svg(*more):
    return _draw(_ir([(1, "cytosol", ["glucose"], ["pyruvate"], False), (2, "mitochondrion", ["pyruvate"], ["citrate"], False), *more]))[1]


def test_said_only_beside_a_molecule_without_the_line():
    assert SAYS not in _svg()
    assert SAYS in _svg((3, "cytosol", ["citrate"], ["malate"], True))  # citrate: cytosol at a dashed step only
    assert SAYS not in _draw(_ir([(1, "cytosol", ["a"], ["b"], False), (2, "mitochondrion", ["b"], ["c"], True)]))[1]  # no "also at" at all


def _loop():
    """The review's loop of 7 steps with 26 branches: with the larger boxes the ring layout has "no room next to R7"."""
    long = " 3-hydroxy-2-methylbutanoyl derivative of the long named kind"
    comp = [Compound(id=f"c{i + 1}", name=f"ring {i} acid{long}", formula="C6H8O6") for i in range(7)]
    rx, q = [], 100
    ev = [Evidence(kind="db", db="KEGG", accession="R90000", note="KEGG map map00000")]
    for i, branches in enumerate((0, 0, 0, 7, 0, 2, 17)):
        side = list(range(q, q + 2 * branches, 2))
        q += 2 * branches
        comp += [Compound(id=f"c{s + k}", name=(f"far {s}" if k else f"branch {s}{long}"), formula="C5H9NO4") for s in side for k in (0, 1)]
        rx.append(Reaction(id=f"r{i + 1}", inputs=[Participant(f"c{i + 1}")], outputs=[Participant(f"c{(i + 1) % 7 + 1}"), *(Participant(f"c{s}") for s in side)],
                           status="filled", enzymes=[f"p{i + 1}"], place="mito", evidence=ev))
        rx += [Reaction(id=f"r{s}", inputs=[Participant(f"c{s}")], outputs=[Participant(f"c{s + 1}")], status="filled", place="cyto", evidence=ev) for s in side]
    return Pathway(name="Example cycle", organism="Homo sapiens", compounds=comp, proteins=[Protein(id=f"p{i + 1}", name=f"enzyme {i + 1}") for i in range(7)],
                   places=[Place(key=k, name=n, kind="compartment") for k, n in (("mito", "Mitochondrion"), ("cyto", "Cytosol"))], reactions=rx)


def test_a_ring_with_no_room_for_the_captions_keeps_the_first_drawing():
    style, svg = _draw(to_drawing_model(_loop()), "ring")[:2]
    assert style == "ring" and "also at " not in svg
    assert 'data-kept="ValueError: no room next to R7"' in svg  # said, not silent
