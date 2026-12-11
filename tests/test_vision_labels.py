"""VIS-25 (R1): compartment roles, boundary names, no jargon on the canvas, honest "same as" chips, new selfcheck rules."""
import re

import t2pw.vision.diagram as dg
from test_vision_diagram import _tiny

R = dg._R
JARGON = re.compile(r"unplaced|auto state|recorded|(?<!location )not stated|organelle boundary|cell type", re.I)


def _texts(svg):
    return " ".join(re.findall(r">([^<>]+)<", svg))


def test_comp_role_cytoplasm_synonyms_and_synapse():
    for n in ("cytoplasm", "cytosol", "intracellular", "Intracellular space", "cytoplasmic"):
        assert R.comp_role(n)[0] == "cytosol", n
    assert R.comp_role("synapse")[0] == "extra" and R.comp_role("synaptic cleft")[0] == "extra"
    assert R.comp_role("synaptic vesicles")[0] == "organelle" and R.comp_role("nucleus")[0] == "organelle"


def test_synonym_places_are_one_box_in_every_style():
    ir = _tiny(["cytoplasm", "intracellular", "extracellular"], [("a", "alpha"), ("b", "beta")],
               reactions=[("rxn_1", "bs_0", ["a"], ["b"]), ("rxn_2", "bs_1", ["b"], ["a"])],
               transports=[("tr_1", "a", "bs_0", "bs_1")])
    svg = R.render(ir, "cell", "b")[0]
    assert dg.selfcheck(ir, svg)["failures"] == [] and 'class="orgblob' not in svg
    assert svg.count("cytoplasm = intracellular") == 1 and not JARGON.search(_texts(svg))


def test_transport_membrane_is_one_named_for_an_end_else_a_plain_crossing():
    base = [("x", "cargo")]
    mid = _tiny(["cytosol", "inner membrane", "periplasm"], base, transports=[("tr_1", "x", "bs_0", "bs_2")])
    for style in ("bands", "cell"):  # cytosol -> periplasm: the pathway's inner membrane is no end of this move
        svg = R.render(mid, style, "b")[0]
        assert "data-mem=" not in svg and dg.selfcheck(mid, svg)["failures"] == []
        assert not JARGON.search(_texts(svg))
    ended = _tiny(["cytosol", "inner membrane", "periplasm"], base, transports=[("tr_1", "x", "bs_0", "bs_1")])
    svg = R.render(ended, "bands", "b")[0]
    assert 'data-mem="inner membrane"' in svg and dg.selfcheck(ended, svg)["failures"] == []
    assert "cytosol → periplasm" in R.render(mid, "bands", "b")[0]  # the crossing is captioned with the move


def test_no_cell_type_state_joins_the_named_cell_type_lane():
    ir = _tiny(["cell"], [("a", "alpha"), ("b", "beta")], reactions=[("rxn_1", "bs_0", ["a"], ["b"])])
    ir["cell_types"] = [{"key": "ct_1", "name": "Type III cells"}]
    ir["subcellular_locations"].append({"key": "scl_1", "name": "cell"})
    ir["biological_states"][0]["cell_type_key"] = "ct_1"
    ir["biological_states"].append({"key": "bs_1", "name": "cell state", "subcellular_location_key": "scl_1", "cell_type_key": None})
    ir["processes"]["reactions"].append({"key": "rxn_2", "name": "r2", "biological_state_key": "bs_1", "direction": ">",
                                         "left": [{"entity_type": "compound", "entity_key": "b"}],
                                         "right": [{"entity_type": "compound", "entity_key": "a"}], "enzymes": []})
    for style in ("bands", "cell"):
        svg = R.render(ir, style, "b")[0]
        assert dg.selfcheck(ir, svg)["failures"] == []
    m = R.build(ir)
    m._ent = {("compound", "a"): {"key": "a", "name": "alpha"}, ("compound", "b"): {"key": "b", "name": "beta"}}
    R.layout(m, "bands")
    cells = [r for r in m.regions if r.label == "cell"]
    assert len(cells) == 1 and cells[0].sub == "Type III cells"  # one lane, cell type under the title


def test_no_cell_type_state_stays_out_when_two_cell_types_are_named():
    ir = _tiny(["cytosol", "nucleus", "cytosol"], [("a", "alpha"), ("b", "beta"), ("c", "gamma")], reactions=[
        ("rxn_1", "bs_0", ["a"], ["a"]), ("rxn_2", "bs_1", ["c"], ["c"]), ("rxn_3", "bs_2", ["b"], ["b"])])
    ir["cell_types"] = [{"key": "ct_1", "name": "Type A"}, {"key": "ct_2", "name": "Type B"}]
    ir["biological_states"][0]["cell_type_key"] = "ct_1"
    ir["biological_states"][1]["cell_type_key"] = "ct_2"
    ent = {("compound", k): {"key": k, "name": n} for k, n in [("a", "alpha"), ("b", "beta"), ("c", "gamma")]}
    for style in ("bands", "cell"):
        m = R.build(ir)
        m._ent = ent
        R.layout(m, style)
        beta = next(n for n in m.nodes.values() if n.kind != "junction" and n.label == "beta")
        inside = [r for r in m.regions if r.x <= beta.x <= r.x + r.w and r.y <= beta.y <= r.y + r.h]
        assert [r.sub for r in inside] == [""]  # its own box (bands: lane), in neither named cell type, no subtitle


def test_unknown_place_and_unnamed_cell_use_plain_words():
    ir = _tiny(["cell"], [("a", "alpha"), ("b", "beta")], reactions=[("rxn_1", "bs_0", ["a"], ["b"])])
    ir["biological_states"].append({"key": "bs_9", "name": "__auto_state__", "subcellular_location_key": None, "cell_type_key": None})
    ir["biological_states"].append({"key": "bs_8", "name": "__auto_state__", "subcellular_location_key": "scl_0", "cell_type_key": None})
    ir["processes"]["reactions"].append({"key": "rxn_2", "name": "r2", "biological_state_key": "bs_9", "direction": ">",
                                         "left": [{"entity_type": "compound", "entity_key": "b"}],
                                         "right": [{"entity_type": "compound", "entity_key": "a"}], "enzymes": []})
    for style in ("bands", "cell", "spine"):
        svg = R.render(ir, style, "b")[0]
        assert dg.selfcheck(ir, svg)["failures"] == [] and not JARGON.search(_texts(svg)), style
    m = R.build(ir)  # an auto state that names its location is drawn there; one without a place is "location not stated" (OQ-50: the one name; was "location unknown")
    assert {c["name"] for c in m.comps.values()} >= {"cell", R.NOT_STATED}


def test_same_as_chip_needs_the_same_move():
    cp = [("h", "H+")]
    diff = _tiny(["a side", "b side", "c side"], cp, transports=[("tr_1", "h", "bs_0", "bs_1"), ("tr_2", "h", "bs_1", "bs_2")])
    same = _tiny(["a side", "b side"], cp, transports=[("tr_1", "h", "bs_0", "bs_1"), ("tr_2", "h", "bs_0", "bs_1")])
    assert "same as" not in dg.render_svg(diff) and R.build(diff).dups == []
    # OQ-13: the same move stated twice is one drawn step with an "xN in data" note, not two steps with a "same as" chip
    ms = R.build(same)
    assert ms.dups == [] and [n.merge_note for n in ms.nodes.values() if n.kind == "junction"] == ["×2 in data"] and "same as" not in dg.render_svg(same)


def test_opposite_moves_and_same_place_moves_get_no_boundary_or_chip():
    cp = [("h", "H+")]
    back = _tiny(["a side", "b side"], cp, transports=[("tr_1", "h", "bs_0", "bs_1"), ("tr_2", "h", "bs_1", "bs_0")])
    assert R.build(back).dups == []
    noop = _tiny(["cell", "extracellular"], cp, transports=[("tr_1", "h", "bs_0", "bs_0")])
    m = R.build(noop)
    R.place_transports(m, "cell")
    assert m.nodes[("J", "T1")].iface is None  # one place on both sides: no boundary is invented


def test_cell_boundary_is_the_outermost_line_of_the_cell():
    ir = _tiny(["cytosol", "nucleus", "extracellular"], [("x", "cargo")], transports=[
        ("tr_1", "x", "bs_2", "bs_0"), ("tr_2", "x", "bs_0", "bs_1")])
    assert dg.selfcheck(ir, R.render(ir, "cell", "b")[0])["failures"] == []
    m = R.build(ir)
    m._ent = {("compound", "x"): {"key": "x", "name": "cargo"}}
    R.layout(m, "cell")
    iface = {r.key[1]: r.y for r in m.regions if r.kind == "iface"}
    assert set(iface) == {"cell", "in"} and iface["cell"] < iface["in"]


def test_selfcheck_flags_cytoplasm_organelle_and_foreign_membrane():
    ir = _tiny(["cytosol", "inner membrane", "periplasm"], [("x", "cargo")], transports=[("tr_1", "x", "bs_0", "bs_1")])
    svg = R.render(ir, "bands", "b")[0]
    assert dg.selfcheck(ir, svg)["failures"] == []
    bad = svg.replace('data-role="cytosol"', 'data-role="organelle"', 1)
    assert any("cell interior" in f for f in dg.selfcheck(ir, bad)["failures"])
    bad = svg.replace('data-mem="inner membrane"', 'data-mem="periplasm"')
    assert any("not named for either end" in f for f in dg.selfcheck(ir, bad)["failures"])
    far = _tiny(["cytosol", "inner membrane", "periplasm"], [("x", "cargo")], transports=[("tr_1", "x", "bs_0", "bs_2")])
    bad = R.render(far, "bands", "b")[0].replace('<g class="jn transport"', '<g class="jn transport" data-mem="inner membrane"', 1)
    assert any("not named for either end" in f for f in dg.selfcheck(far, bad)["failures"])


def test_cell_view_counts_cell_types_like_eff_group():
    # VIS-26 nit: a cell type named only on an outside (extracellular) place still counts, so the untyped nucleus does not join Type A's cell
    ir = _tiny(["cytosol", "nucleus", "extracellular"], [("a", "alpha"), ("b", "beta"), ("c", "gamma")], reactions=[
        ("rxn_1", "bs_0", ["a"], ["a"]), ("rxn_2", "bs_1", ["b"], ["b"]), ("rxn_3", "bs_2", ["c"], ["c"])])
    ir["cell_types"] = [{"key": "ct_1", "name": "Type A"}, {"key": "ct_2", "name": "Type B"}]
    ir["biological_states"][0]["cell_type_key"] = "ct_1"
    ir["biological_states"][2]["cell_type_key"] = "ct_2"
    m = R.build(ir)
    m._ent = {("compound", k): {"key": k, "name": n} for k, n in [("a", "alpha"), ("b", "beta"), ("c", "gamma")]}
    R.layout(m, "cell")
    beta = next(n for n in m.nodes.values() if n.kind != "junction" and n.label == "beta")
    inside = [cb for cb in m.cell_boxes if cb["x"] <= beta.x <= cb["x"] + cb["w"] and cb["y"] <= beta.y <= cb["y"] + cb["h"]]
    assert inside and all(cb["name"] != "Type A" for cb in inside)
