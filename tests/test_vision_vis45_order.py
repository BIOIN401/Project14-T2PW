"""VIS-45: with two or more cell types every band order draws each cell type's bands together (cytosol next to its
organelle), not sorted by compartment kind first."""
from t2pw.vision.diagram import render as R

# (state key, cell type, location): the flow visits t1 cytosol, t2 cytosol, t1 mitochondrion, t2 mitochondrion
STATES = [("s1", "t1", "cytosol"), ("s2", "t2", "cytosol"), ("s3", "t1", "mitochondrion"), ("s4", "t2", "mitochondrion")]


def _ir(states=STATES):
    cts = sorted({c for _, c, _ in states})
    locs = sorted({l for _, _, l in states})
    return {
        "pathway": {"key": "pathway_1", "name": "Synthetic two cell types", "subject": "Metabolic"},
        "species": [{"key": "sp_1", "name": "Testus"}],
        "subcellular_locations": [{"key": f"l_{l}", "name": l} for l in locs],
        "cell_types": [{"key": c, "name": f"cell type {c}"} for c in cts],
        "biological_states": [{"key": s, "name": s, "species_key": "sp_1", "subcellular_location_key": f"l_{l}", "cell_type_key": c}
                              for s, c, l in states],
        "entities": {"compounds": [{"key": f"c_{i}", "name": f"compound {i}", "class": "compound"} for i in range(len(states) + 1)],
                     "proteins": [], "nucleic_acids": [], "protein_complexes": []},
        "processes": {"reactions": [
            {"key": f"rxn_{i}", "name": f"step {i}", "direction": ">", "biological_state_key": s,
             "left": [{"key": f"rxn_{i}_l", "entity_type": "compound", "entity_key": f"c_{i - 1}", "stoichiometry": 1}],
             "right": [{"key": f"rxn_{i}_r", "entity_type": "compound", "entity_key": f"c_{i}", "stoichiometry": 1}],
             "enzymes": [], "spontaneous": False}
            for i, (s, _, _) in enumerate(states, 1)], "transports": [], "interactions": []},
    }


def _types(order, ir=None):
    m = R.render(ir or _ir(), "bands", "b", order=order)[1]
    return [b["key"][1] for b in m.bands if b["role"] != "iface"]


def _contiguous(seq):
    seen, prev = set(), object()
    for x in seq:
        if x != prev and x in seen:
            return False
        seen.add(x)
        prev = x
    return True


def test_each_cell_types_bands_are_together_in_every_order():
    for order in ("flow", "anat"):
        seq = _types(order)
        assert len(seq) == 4 and set(seq) == {"cell type t1", "cell type t2"}, seq
        assert _contiguous(seq), (order, seq)


def test_one_cell_type_keeps_the_old_order():
    one = [("s1", "t1", "cytosol"), ("s2", "t1", "mitochondrion"), ("s3", "t1", "cytosol")]
    assert _types("anat", _ir(one)) == ["cell type t1"] * 2


def _org_ir():
    ref = {"entity_type": "compound"}
    return {"pathway": {"name": "test pathway"}, "cell_types": [],
            "subcellular_locations": [{"key": "scl_0", "name": "cytosol"}, {"key": "scl_1", "name": "mitochondrion"}],
            "biological_states": [{"key": f"bs_{i}", "name": f"s{i}", "subcellular_location_key": f"scl_{i}", "cell_type_key": None} for i in (0, 1)],
            "entities": {"compounds": [{"key": f"c{i}", "name": f"compound {i}"} for i in (1, 2, 3)]},
            "processes": {"reactions": [
                {"key": "rxn_1", "name": "r1", "biological_state_key": "bs_0", "direction": ">", "enzymes": [],
                 "left": [dict(ref, entity_key="c1")], "right": [dict(ref, entity_key="c2")]},
                {"key": "rxn_2", "name": "r2", "biological_state_key": "bs_1", "direction": ">", "enzymes": [],
                 "left": [dict(ref, entity_key="c2")], "right": [dict(ref, entity_key="c3")]}],
                "transports": [{"key": "tr_1", "name": "tr_1", "transporters": [], "transport_elements": [
                    dict(ref, entity_key="c2", left_biological_state_key="bs_0", right_biological_state_key="bs_1")]}],
                "interactions": []}}


def test_cell_style_puts_the_organelle_line_next_to_the_organelle():
    m = R.render(_org_ir(), "cell", "b")[1]
    y = {r.role: r.y for r in m.regions}
    assert {"cytosol", "iface", "organelle"} <= set(y), y
    assert y["cytosol"] < y["iface"] < y["organelle"], y
