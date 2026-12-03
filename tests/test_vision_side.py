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
    ir = _tiny(["cytosol"], [("a", "alpha"), ("b", "lauroyl-lipid A"), ("c", "gamma")],
               [("rxn_1", "bs_0", ["a"], ["b"]), ("rxn_2", "bs_0", ["b"], ["c"])])
    ir["entities"]["compounds"][1]["chebi_id"] = "15422"  # ATP, wrongly mapped
    ir["entities"]["compounds"][1]["kegg_id"] = "C00002"
    assert cur.family("lauroyl-lipid A", "15422", "C00002") is None
    assert cur.family("ATP(4-)", "30616") == "atp"  # an id still counts when the name holds the spelling
    assert cur.family(None, "15422") == "atp"
    assert [n.side for n in _drawn(ir, "b")] == [False]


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
