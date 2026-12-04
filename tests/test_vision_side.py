"""VIS-27: side molecules are drawn as stubs, but never when they are links of the pathway's own chain."""
import xml.etree.ElementTree as ET

import t2pw.vision.diagram as dg
from t2pw.vision import currency as cur
from t2pw.vision.diagram import render as R

from test_vision_diagram import _tiny  # same hand-made IR builder


def _build(ir):
    return R.build(ir)


def _drawn(ir, key):
    m = _build(ir)
    return [n for n in m.nodes.values() if n.kind == "compound" and n.ent == key]


def test_pyrimidine_chain_stays_linked():
    cpds = [("ump", "UMP"), ("udp", "UDP"), ("utp", "UTP"), ("atp", "ATP"), ("adp", "ADP")]
    rx = [("rxn_1", "bs_0", ["ump", "atp"], ["udp", "adp"]), ("rxn_2", "bs_0", ["udp", "atp"], ["utp", "adp"])]
    ir = _tiny(["cytosol"], cpds, rx)
    for k in ("udp", "ump", "utp"):  # one main drawing each, feeding both steps
        ns = _drawn(ir, k)
        assert len(ns) == 1 and not ns[0].side
    m = _build(ir)
    assert [e.a.ent for e in m.edges if e.kind == "prod" and e.b.ent == "udp"] == [None]  # made by step 1
    assert {e.b.label for e in m.edges if e.kind == "sub" and e.a.ent == "udp"} == {"R2"}
    assert dg.selfcheck(ir, dg.render_svg(ir))["failures"] == []


def test_sam_sah_stay_main_in_a_methionine_cycle():
    cpds = [("met", "L-methionine"), ("atp", "ATP"), ("sam", "S-adenosyl L-methionine"), ("sah", "S-adenosylhomocysteine"),
            ("acc", "acceptor"), ("me", "methylated acceptor"), ("hcy", "homocysteine")]
    rx = [("rxn_1", "bs_0", ["met", "atp"], ["sam"]), ("rxn_2", "bs_0", ["sam", "acc"], ["sah", "me"]),
          ("rxn_3", "bs_0", ["sah"], ["hcy"])]
    ir = _tiny(["cytosol"], cpds, rx)
    for k in ("sam", "sah"):
        ns = _drawn(ir, k)
        assert len(ns) == 1 and not ns[0].side, k
    assert dg.selfcheck(ir, dg.render_svg(ir))["failures"] == []


def test_main_chain_compound_with_a_wrong_id_stays_main():
    cpds = [("a", "alpha"), ("q", "NADH"), ("b", "lauroyl-lipid A"), ("r", "NAD+"), ("s", "H2O"), ("c", "gamma")]
    ir = _tiny(["cytosol"], cpds, [("rxn_1", "bs_0", ["a", "q"], ["b", "r"]), ("rxn_2", "bs_0", ["b", "s"], ["c"])])
    ir["entities"]["compounds"][2]["chebi_id"] = "15422"  # ATP, wrongly mapped
    ir["entities"]["compounds"][2]["kegg_id"] = "C00002"
    assert R.ent_family(ir["entities"]["compounds"][2], "test pathway") is None
    m = _build(ir)  # one main node, linking both steps (not a stub on each)
    assert [e.b.label for e in m.edges if e.kind == "sub" and e.a.ent == "b"] == ["R2"]
    assert [e.a.label for e in m.edges if e.kind == "prod" and e.b.ent == "b"] == ["R1"]
    assert cur.family("lauroyl-lipid A", "15422", "C00002") is None
    assert cur.family("ATP(4-)", "30616") == "atp"  # an id still counts when the name holds the spelling
    assert cur.family(None, "15422") == "atp"
    assert [n.side for n in _drawn(ir, "b")] == [False]


def test_a_side_molecule_is_main_only_on_the_steps_that_link_it():
    # catalase makes water from nothing but side molecules; two unrelated steps merely use water: stubs, not one hub
    cpds = [("h2o2", "hydrogen peroxide"), ("o2", "O2"), ("h2o", "H2O"), ("a", "alpha"), ("b", "beta"), ("c", "gamma"),
            ("d", "delta")]
    rx = [("rxn_1", "bs_0", ["h2o2"], ["o2", "h2o"]), ("rxn_2", "bs_0", ["a", "h2o"], ["b"]),
          ("rxn_3", "bs_0", ["c", "h2o"], ["d"])]
    m = _build(_tiny(["cytosol"], cpds, rx))
    mains = [n for n in m.nodes.values() if n.kind == "compound" and n.ent == "h2o" and not n.side]
    assert len(mains) == 1  # catalase's own product side (nothing but side molecules) is drawn as is
    assert {e.a.label for e in m.edges if e.kind == "prod" and e.b is mains[0]} == {"R1"}
    assert not [e for e in m.edges if e.kind == "sub" and e.a is mains[0]]  # and feeds no other step
    assert sum(1 for n in m.nodes.values() if n.kind == "compound" and n.ent == "h2o" and n.side) == 2
    # a step made only of side molecules does link: ATP + H2O -> ADP + Pi, then ADP + Pi -> ATP stay main
    cpds = [("atp", "ATP"), ("adp", "ADP"), ("h2o", "H2O"), ("pi", "phosphate")]
    rx = [("rxn_1", "bs_0", ["atp", "h2o"], ["adp", "pi"]), ("rxn_2", "bs_0", ["adp", "pi"], ["atp"])]
    m = _build(_tiny(["cytosol"], cpds, rx))
    assert [n.side for n in m.nodes.values() if n.kind == "compound" and n.ent == "adp"] == [False]


def test_side_molecules_get_a_stub_on_their_own_step_and_a_pair_one_arrow():
    cpds = [("a", "alpha"), ("b", "beta"), ("nadh", "NADH"), ("nad", "NAD+"), ("h2o", "H2O")]
    ir = _tiny(["cytosol"], cpds, [("rxn_1", "bs_0", ["a", "nadh"], ["b", "nad", "h2o"])])
    svg = dg.render_svg(ir, style="bands")
    assert dg.selfcheck(ir, svg)["failures"] == []
    root = ET.fromstring(svg)
    ns = "{http://www.w3.org/2000/svg}"
    side = [g for g in root.iter(ns + "g") if "side" in (g.get("class") or "").split()]
    assert {g.get("data-ent") for g in side} == {"compound:nadh", "compound:nad", "compound:h2o"}
    pair = [p for p in root.iter(ns + "path") if "pair" in (p.get("class") or "").split()]
    assert len(pair) == 2  # the in leg and the out leg of one curved arrow
