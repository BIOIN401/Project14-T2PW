"""Job 257: a molecule drawn in two places says at which confirmed steps the other drawing stands."""
from t2pw_slim.vendor.diagram.render import also_at, build


def _ir(steps, captions=False):
    """steps: (number, place, left names, right names, possible)"""
    names = sorted({x for s in steps for x in s[2] + s[3]})
    places = sorted({s[1] for s in steps})
    ref = lambda x: {"entity_type": "compound", "entity_key": x}  # noqa: E731
    return {"pathway": {"name": "t"}, "captions": captions,
            "entities": {"compounds": [{"key": x, "name": x} for x in names]},
            "subcellular_locations": [{"key": p, "name": p} for p in places],
            "biological_states": [{"key": p, "name": p, "subcellular_location_key": p} for p in places],
            "processes": {"reactions": [{"key": f"rxn_{i}", "biological_state_key": p, "left": [ref(x) for x in a],
                                         "right": [ref(x) for x in b], **({"possible": True} if poss else {})}
                                        for i, p, a, b, poss in steps]}}


def _caps(ir):
    return sorted((n.ent, n.comp[0], t) for n, t in also_at(build(ir)).items())


def test_each_copy_names_the_steps_at_the_other():
    ir = _ir([(1, "cytosol", ["glucose"], ["pyruvate"], False), (2, "mitochondrion", ["pyruvate"], ["citrate"], False)])
    assert _caps(ir) == [("pyruvate", "cytosol", "also at R2"), ("pyruvate", "mitochondrion", "also at R1")]


def test_at_most_three_then_more():
    ir = _ir([(1, "cytosol", ["glucose"], ["pyruvate"], False)]
             + [(i, "mitochondrion", ["pyruvate"], [f"m{i}"], False) for i in (2, 3, 10, 11, 4)])
    assert ("pyruvate", "cytosol", "also at R2, R3, R4, +2 more") in _caps(ir)


def test_none_for_a_dashed_step_or_water():
    ir = _ir([(1, "cytosol", ["glucose", "H2O"], ["pyruvate"], False), (2, "mitochondrion", ["pyruvate"], ["citrate"], True),
              (3, "mitochondrion", ["H2O"], ["ethanol"], False)])
    assert _caps(ir) == []


def test_the_box_makes_room_and_only_when_asked():
    steps = [(1, "cytosol", ["glucose"], ["pyruvate"], False), (2, "mitochondrion", ["pyruvate"], ["citrate"], False)]
    size = lambda m: sorted((str(n.id), n.w, n.h) for n in m.nodes.values())  # noqa: E731
    plain, capped = build(_ir(steps)), build(_ir(steps, captions=True))
    grown = [b for a, b in zip(size(plain), size(capped)) if a != b]
    assert len(grown) == 2 and all("pyruvate" in g[0] for g in grown)
