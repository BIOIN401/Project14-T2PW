"""VIS-24 prototype styles (arcs, regions, cyclefan): they draw everything the IR says, and they leave the other styles alone."""
import json
from pathlib import Path

import pytest

import t2pw.vision.diagram as dg
from t2pw.vision.diagram import proto

DATA = Path(__file__).parent / "data" / "vision" / "diagram"
FIXTURES = sorted(DATA.glob("*.json"))
NS = "{http://www.w3.org/2000/svg}"


@pytest.fixture(autouse=True)
def _registered():  # test_vision_diagram reloads render.py, which empties its PROTO registry
    proto.register()


def _tiny(locs, compounds, reactions=(), transports=()):
    ref = lambda k: {"entity_type": "compound", "entity_key": k}  # noqa: E731
    return {"pathway": {"name": "test pathway"}, "cell_types": [],
            "subcellular_locations": [{"key": "scl_%d" % i, "name": n} for i, n in enumerate(locs)],
            "biological_states": [{"key": "bs_%d" % i, "name": n + " state", "subcellular_location_key": "scl_%d" % i,
                                   "cell_type_key": None} for i, n in enumerate(locs)],
            "entities": {"compounds": [{"key": k, "name": n} for k, n in compounds],
                         "proteins": [{"key": "e_%s" % k, "name": "enzyme %s" % k} for k, *_ in reactions]},
            "processes": {"reactions": [{"key": k, "name": k, "biological_state_key": s, "direction": ">",
                                         "left": [ref(x) for x in L], "right": [ref(x) for x in R_],
                                         "enzymes": [{"entity_type": "protein", "entity_key": "e_" + k}]}
                                        for k, s, L, R_ in reactions],
                          "transports": [{"key": k, "name": k, "transporters": [],
                                          "transport_elements": [dict(ref(c), left_biological_state_key=a, right_biological_state_key=b)]}
                                         for k, c, a, b in transports],
                          "interactions": []}}


@pytest.mark.parametrize("style", proto.STYLES)
@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_proto_styles_draw_everything(path, style):
    ir = json.loads(path.read_text(encoding="utf-8"))
    svg = dg.render_svg(ir, style=style)
    assert dg.selfcheck(ir, svg)["failures"] == []
    assert dg.render_svg(ir, style=style) == svg  # deterministic


def test_arcs_draw_a_cofactor_pair_as_one_arc_over_the_step():
    ir = _tiny(["cytosol"], [("a", "alpha"), ("b", "beta"), ("atp", "ATP"), ("adp", "ADP"), ("w", "H2O")],
               reactions=[("rxn_1", "bs_0", ["a", "atp", "w"], ["b", "adp"])])
    svg = dg.render_svg(ir, style="arcs")
    assert dg.selfcheck(ir, svg)["failures"] == []
    m = dg._R.render(ir, "arcs", "b")[1]
    assert sum(1 for e in m.edges if getattr(e, "fixed", None)) == 3  # ATP, H2O in and ADP out are the three arcs; alpha and beta keep routed arrows
    j = m.nodes[("J", "R1")]
    assert [(s.label if s else None, p.label if p else None) for s, p in j.arc_pairs] == [("ATP", "ADP"), ("H2O", None)]


def test_regions_put_the_transport_on_the_shared_edge():
    ir = _tiny(["extracellular", "cytosol"], [("a", "alpha"), ("b", "beta")], reactions=[("rxn_1", "bs_1", ["a"], ["b"])],
               transports=[("tr_1", "a", "bs_0", "bs_1")])
    svg = dg.render_svg(ir, style="regions")
    assert dg.selfcheck(ir, svg)["failures"] == []
    assert 'class="ifaceline"' in svg and svg.count('class="band ') >= 2


def test_cyclefan_draws_a_cycle_as_a_circle_and_fans_the_branch():
    cpds = [(c, c.upper()) for c in "abcdex"] + [("atp", "ATP"), ("adp", "ADP")]
    rx = [("rxn_1", "bs_0", ["a"], ["b"]), ("rxn_2", "bs_0", ["b", "atp"], ["c", "adp"]), ("rxn_3", "bs_0", ["c"], ["d"]),
          ("rxn_4", "bs_0", ["d"], ["a"]), ("rxn_5", "bs_0", ["c"], ["e"]), ("rxn_6", "bs_0", ["c"], ["x"])]
    ir = _tiny(["cytosol"], cpds, rx)
    svg = dg.render_svg(ir, style="cyclefan")
    assert dg.selfcheck(ir, svg)["failures"] == []
    assert "<circle" in svg
    m = dg._R.build(ir)
    m._ent = {}
    ring = proto.find_cycles(m, list(m.nodes.values()))
    assert len(ring) == 1 and len(ring[0]) == 8  # a, R1, b, R2, c, R3, d, R4; ATP/ADP are not links of the cycle


def test_default_style_is_not_a_prototype():
    ir = json.loads(FIXTURES[0].read_text(encoding="utf-8"))
    assert dg.diagram_metrics(ir)["style"] in ("bands", "cell", "spine")
