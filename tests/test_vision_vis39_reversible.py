"""VIS-39: an exact reverse pair is laid out so the step that leads on reads forward and its reverse is the way back."""
import t2pw.vision.diagram as dg
from t2pw.vision.diagram import render as R


def _ir(steps, direction=">"):
    """steps: (substrate, product) pairs, each its own reaction R1, R2 ... on compounds named after the letters."""
    names = sorted({x for s in steps for x in s})
    return {
        "pathway": {"key": "pathway_1", "name": "Synthetic reverse pair", "subject": "Metabolic"},
        "species": [{"key": "sp_1", "name": "Testus"}],
        "subcellular_locations": [{"key": "scl_1", "name": "cytoplasm"}],
        "cell_types": [],
        "biological_states": [{"key": "bs_1", "name": "cytoplasmic state", "species_key": "sp_1", "subcellular_location_key": "scl_1"}],
        "entities": {"compounds": [{"key": f"c_{n}", "name": f"compound {n}", "class": "compound"} for n in names],
                     "proteins": [], "nucleic_acids": [], "protein_complexes": []},
        "processes": {"reactions": [
            {"key": f"rxn_{i}", "name": f"step {i}", "direction": direction, "biological_state_key": "bs_1",
             "left": [{"key": f"rxn_{i}_l", "entity_type": "compound", "entity_key": f"c_{a}", "stoichiometry": 1}],
             "right": [{"key": f"rxn_{i}_r", "entity_type": "compound", "entity_key": f"c_{b}", "stoichiometry": 1}],
             "enzymes": [], "spontaneous": False}
            for i, (a, b) in enumerate(steps, 1)], "transports": [], "interactions": []},
    }


def _layers(ir):
    m = R.build(ir)
    back = R.return_steps(m)
    R.assign_layers(m)
    return m, back, {n.label: n.layer for n in m.nodes.values() if n.kind == "junction"}


# A -> B -> C -> D, and C -> B stated again as step 4
PAIR = [("A", "B"), ("B", "C"), ("C", "D"), ("C", "B")]


def test_reverse_step_is_the_way_back():
    m, back, lay = _layers(_ir(PAIR))
    assert {m.nodes[i].label for i in back} == {"R4"}
    assert lay["R1"] < lay["R2"] < lay["R3"]  # the forward chain runs left to right
    assert lay["R4"] == lay["R2"]  # the return step sits beside the step it undoes
    assert [j.label for j in R.main_chain(m)] == ["R1", "R2", "R3"]  # ends on the end product's step


def test_reverse_pair_where_neither_leads_on_is_unchanged():
    m, back, _ = _layers(_ir([("A", "B"), ("B", "A")]))
    assert not back


def test_forward_only_is_unchanged():
    m, back, lay = _layers(_ir(PAIR[:3]))
    assert not back
    assert lay == {"R1": lay["R1"], "R2": lay["R1"] + 2, "R3": lay["R1"] + 4}


def test_reversible_step_gets_the_reversible_marker():
    ir = _ir(PAIR[:3], direction="<>")
    svg = dg.render_svg(ir)
    assert svg.count('marker-start="url(#arrs)"') >= 3
    assert 'marker-start="url(#arrs)"' not in dg.render_svg(_ir(PAIR[:3]))
    assert dg.selfcheck(ir, svg)["failures"] == []


def test_pair_drawing_passes_selfcheck_in_every_style():
    ir = _ir(PAIR)
    for st in (None, "bands", "cell", "spine"):
        _, svg, _, _ = dg._draw(ir, st)
        assert dg.selfcheck(ir, svg)["failures"] == []
