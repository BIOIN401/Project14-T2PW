"""Restated steps are stacked behind one representative in the drawing; the data is untouched and selfcheck still counts every
reaction and re-derives, from the IR, that a stacked step repeats only what its representative draws (VIS-29b)."""
import xml.etree.ElementTree as ET

import pytest

import t2pw.vision.diagram as dg
from test_vision_diagram import _tiny

NS = "{http://www.w3.org/2000/svg}"
CPDS = [("u", "UDP-3-O-(R-3-hydroxymyristoyl)-glucosamine"), ("u2", "UDP-3-0-[(R)-3-hydroxymyristoyl]-D-glucosamine"),
        ("c10", "UDP-3-O-(R-3-hydroxydecanoyl)-glucosamine"), ("p", "UDP-2,3-diacylglucosamine"),
        ("p1", "2,3-diacylglucosamine-1-phosphate"), ("x", "other compound"), ("y", "unrelated product")]


def _ir(reactions, enzymes=None):
    ir = _tiny(["cytoplasm", "cytosol", "periplasm"], CPDS, reactions)
    ir["entities"]["proteins"] = [{"key": "e1", "name": "LpxD"}, {"key": "e2", "name": "LpxX"}]
    for r in ir["processes"]["reactions"]:
        r["enzymes"] = [{"entity_type": "protein", "entity_key": k} for k in (enzymes or {}).get(r["key"], [])]
    return ir


def _cards(svg):
    return [g for g in ET.fromstring(svg).iter(NS + "g") if "vjn" in (g.get("class") or "").split() and g.get("data-vof")]


def _drawn_steps(svg):
    return [g for g in ET.fromstring(svg).iter(NS + "g") if (g.get("class") or "").split()[:2] == ["jn", "reaction"] and g.get("data-k")]


def test_spelling_variants_in_a_synonym_compartment_are_stacked_and_checked():
    ir = _ir([("rxn_1", "bs_0", ["u"], ["p"]), ("rxn_2", "bs_1", ["u2"], ["p"])], {"rxn_1": ["e1"], "rxn_2": ["e1"]})
    for style in (None, "bands", "cell", "spine"):
        svg = dg.render_svg(ir, style=style)
        assert dg.selfcheck(ir, svg)["failures"] == []
        assert len(_drawn_steps(svg)) == 1 and len(_cards(svg)) == 1
        assert "2 variants in data" in svg
    c = _cards(svg)[0]
    assert c.get("data-comp") == "cytosol" and c.get("data-vs") == "compound:u2"


@pytest.mark.parametrize("second", [
    ("rxn_2", "bs_2", ["u"], ["p"]),     # another compartment
    ("rxn_2", "bs_0", ["u"], ["y"]),     # a different main product
    ("rxn_2", "bs_0", ["c10"], ["p"]),   # C10 versus C14 acyl chain: similar is not the same molecule
    ("rxn_2", "bs_0", ["u"], ["p1"]),    # a molecule and its 1-phosphate
])
def test_genuine_differences_stay_separate_steps(second):
    ir = _ir([("rxn_1", "bs_0", ["u"], ["p"]), second], {"rxn_1": ["e1"], "rxn_2": ["e1"]})
    svg = dg.render_svg(ir)
    assert len(_drawn_steps(svg)) == 2 and not _cards(svg) and dg.selfcheck(ir, svg)["failures"] == []


def test_a_step_that_lacks_or_adds_a_participant_is_not_grouped():
    for a, b in ((["u"], ["u", "x"]), (["u", "x"], ["u"])):
        ir = _ir([("rxn_1", "bs_0", a, ["p"]), ("rxn_2", "bs_0", b, ["p"])])
        svg = dg.render_svg(ir)
        assert len(_drawn_steps(svg)) == 2 and not _cards(svg) and dg.selfcheck(ir, svg)["failures"] == []


def test_enzymes_must_be_identical_to_group():
    base = [("rxn_1", "bs_0", ["u"], ["p"]), ("rxn_2", "bs_0", ["u2"], ["p"])]
    for enz, n in (({"rxn_1": ["e1"], "rxn_2": ["e2"]}, 2), ({"rxn_2": ["e1"]}, 2), ({"rxn_1": ["e1"]}, 2),
                   ({"rxn_1": ["e1"], "rxn_2": ["e1", "e2"]}, 2), ({"rxn_1": ["e1", "e2"], "rxn_2": ["e2", "e1"]}, 1), ({}, 1)):
        assert len(_drawn_steps(dg.render_svg(_ir(base, enz)))) == n, enz


def test_selfcheck_catches_a_stack_that_is_not_what_the_representative_draws():
    ir = _ir([("rxn_1", "bs_0", ["u"], ["p"]), ("rxn_2", "bs_1", ["u2"], ["p"])])
    svg = dg.render_svg(ir)
    assert dg.selfcheck(ir, svg)["failures"] == []
    assert dg.selfcheck(ir, svg.replace("2 variants in data", "x"))["failures"]
    assert dg.selfcheck(ir, svg.replace('data-vof="R1"', 'data-vof="R99"'))["failures"]
    other = _ir([("rxn_1", "bs_0", ["u"], ["p"]), ("rxn_2", "bs_1", ["c10"], ["p"])])  # same drawing, another molecule
    assert dg.selfcheck(other, svg)["failures"]


def _pair(cpds, a, b, enz=None):
    return _ir_with(cpds, [("rxn_1", "bs_0", *a), ("rxn_2", "bs_0", *b)], enz)


def _ir_with(cpds, reactions, enz=None):
    ir = _tiny(["cytoplasm"], cpds, reactions)
    ir["entities"]["proteins"] = [{"key": "e1", "name": "LpxD"}]
    for r in ir["processes"]["reactions"]:
        r["enzymes"] = [{"entity_type": "protein", "entity_key": k} for k in (enz or {}).get(r["key"], [])]
    return ir


@pytest.mark.parametrize("cpds, a, b", [
    ([("p", "pyruvate"), ("l", "L-lactate"), ("d", "D-lactate")], (["p"], ["l"]), (["p"], ["d"])),
    ([("l", "L-alanine"), ("d", "D-alanine")], (["l"], ["d"]), (["d"], ["l"])),                    # racemase both ways
    ([("a", "acetoacetyl-CoA"), ("r", "(R)-3-hydroxybutanoyl-CoA"), ("s", "(S)-3-hydroxybutanoyl-CoA")], (["a"], ["r"]), (["a"], ["s"])),
    ([("a", "X"), ("p", "3-methyl-2-oxobutanoate"), ("q", "2-methyl-3-oxobutanoate")], (["a"], ["p"]), (["a"], ["q"])),
    ([("a", "X"), ("p", "L-serine"), ("q", "D-serine")], (["a"], ["p"]), (["a"], ["q"])),
    ([("a", "X"), ("p", "alpha-D-glucose"), ("q", "beta-D-glucose")], (["a"], ["p"]), (["a"], ["q"])),
])
def test_stereo_and_positional_isomers_are_never_grouped(cpds, a, b):
    ir = _pair(cpds, a, b)
    svg = dg.render_svg(ir)
    assert len(_drawn_steps(svg)) == 2 and not _cards(svg) and dg.selfcheck(ir, svg)["failures"] == []


def test_a_name_without_a_descriptor_may_match_one_that_states_one():
    ir = _pair([("a", "X"), ("p", "serine"), ("q", "L-serine")], (["a"], ["p"]), (["a"], ["q"]))
    svg = dg.render_svg(ir)
    assert len(_drawn_steps(svg)) == 1 and len(_cards(svg)) == 1 and dg.selfcheck(ir, svg)["failures"] == []


def test_selfcheck_rejects_a_stack_of_d_and_l_forms():
    cpds = [("a", "X"), ("p", "L-serine"), ("q", "l-serine")]
    ir = _pair(cpds, (["a"], ["p"]), (["a"], ["q"]))
    svg = dg.render_svg(ir)
    assert len(_cards(svg)) == 1 and dg.selfcheck(ir, svg)["failures"] == []
    bad = _pair([("a", "X"), ("p", "L-serine"), ("q", "D-serine")], (["a"], ["p"]), (["a"], ["q"]))
    assert dg.selfcheck(bad, svg)["failures"]


def test_selfcheck_rejects_a_card_with_wrong_refs_or_compartment():
    ir = _ir([("rxn_1", "bs_0", ["u"], ["p"]), ("rxn_2", "bs_1", ["u2"], ["p"])], {"rxn_1": ["e1"], "rxn_2": ["e1"]})
    svg = dg.render_svg(ir)
    assert dg.selfcheck(ir, svg)["failures"] == []
    for old, new in (('data-vs="compound:u2"', 'data-vs="compound:u"'), ('data-vp="compound:p"', 'data-vp="compound:p1"'),
                     ('data-ve="protein:e1"', 'data-ve="protein:e2"'), ('data-comp="cytosol"', 'data-comp="cytoplasm"')):
        assert old in svg, old
        assert dg.selfcheck(ir, svg.replace(old, new, 1))["failures"], old


def test_the_representative_is_the_variant_whose_molecules_are_drawn_elsewhere():
    cpds = CPDS + [("z", "downstream")]
    # rxn_2 states u2, which rxn_3 also uses, so rxn_2 is drawn and rxn_1 is stacked behind it
    ir = _ir([("rxn_1", "bs_0", ["u"], ["p"]), ("rxn_2", "bs_1", ["u2"], ["p"]), ("rxn_3", "bs_0", ["x"], ["u2"])])
    ir["entities"]["compounds"] = [{"key": k, "name": n} for k, n in cpds]
    svg = dg.render_svg(ir)
    assert [c.get("data-p") for c in _cards(svg)] == ["R1"] and dg.selfcheck(ir, svg)["failures"] == []
