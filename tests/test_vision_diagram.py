import hashlib
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

import t2pw.vision.diagram as dg

DATA = Path(__file__).parent / "data" / "vision" / "diagram"
FIXTURES = sorted(DATA.glob("*.json"))


def _ir(p):
    return json.loads(p.read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_svg_valid_complete_and_checked(path):
    ir = _ir(path)
    svg = dg.render_svg(ir)
    root = ET.fromstring(svg)  # parses as XML
    assert root.tag.endswith("svg") and "<style>" in svg
    assert svg.count("data-ent=") >= 1  # one element per drawn molecule
    P = ir["processes"]
    for kind in ("reactions", "transports", "interactions"):
        for p in P.get(kind, []):  # every process key is carried by a drawn element or the hidden list
            assert p["key"] in svg
    assert dg.selfcheck(ir, svg)["failures"] == []


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_deterministic_and_metrics(path):
    ir = _ir(path)
    assert dg.render_svg(ir) == dg.render_svg(ir)
    m = dg.diagram_metrics(ir)
    assert m["style"] in ("bands", "cell", "spine") and m["drawings"] >= 1 and m["W"] > 0


def test_reaction_transport_fixture_counts_and_pin():
    ir = _ir(DATA / "ir_reaction_transport.json")
    P = ir["processes"]
    assert P["reactions"] and P["transports"] and any(r.get("enzymes") for r in P["reactions"])
    svg = dg.render_svg(ir)
    root = ET.fromstring(svg)
    ns = "{http://www.w3.org/2000/svg}"
    jn = [g for g in root.iter(ns + "g") if "jn" in (g.get("class") or "").split() and g.get("data-k")]
    assert sum("reaction" in g.get("class") for g in jn) == len(P["reactions"])
    assert sum("transport" in g.get("class") for g in jn) == len(P["transports"])
    drawn = [g for g in root.iter(ns + "g") if g.get("data-ent")]
    n_ent = sum(len(ir["entities"][k]) for k in ("compounds", "proteins", "protein_complexes"))
    assert len(drawn) >= n_ent
    assert {g.get("data-ent").split(":")[0] for g in drawn} >= {"compound", "protein_complex"}
    assert dg.selfcheck(ir, svg)["failures"] == []
    if "segoeui" in Path(str(getattr(dg._R._FONT, "path", ""))).name.lower():  # layout depends on the measuring font
        assert hashlib.sha256(svg.encode()).hexdigest() == "9aecfb6088edfec47c0370820acba6abd8a4206a229be653f3d6fb31b2213854"  # OQ-76 merge: re-pinned, the 22 dark-mode membrane CSS selectors lost their .dg (the drawing did not move; was dd383eee...7b30 with OQ-72); OQ-76: re-pinned, the 22 dark-mode membrane CSS selectors lost their ".dg" (the drawing itself did not move; was cfa6e64b...a090a); OQ-50 merge: re-pinned on the merged tree (OQ-50 + OQ-60 + OQ-61 + F5 css); was 352cb46b...3b51 (integration); OQ-F5: the two new .mark.noid CSS lines every drawing embeds (the drawing itself did not move); was 0bfd3752...062c9 (OQ-60: unoverlap nudged one stub, pin was e481da18...8a57)


def test_bad_font_env_falls_through(tmp_path):
    bad = tmp_path / "x.ttf"
    bad.write_text("not a font")
    import importlib
    import os
    os.environ["T2PW_DIAGRAM_FONT"] = str(bad)
    try:
        importlib.reload(dg._R)
    finally:
        del os.environ["T2PW_DIAGRAM_FONT"]
        importlib.reload(dg._R)


def test_html_is_self_contained():
    ir = _ir(FIXTURES[0])
    html = dg.render_html(ir, title="T <x>")
    assert html.startswith("<!doctype html>") and "<title>T &lt;x&gt;</title>" in html
    assert re.search(r"<svg [^>]*class=\"dg\"", html) and "src=" not in html and "http://" not in html.replace("http://www.w3.org/2000/svg", "")


# --------------------------------------------------------------------------- DRAW-RENDERER
@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_every_style_order_and_wrap_draws_everything(path):
    ir = _ir(path)
    for style in ("bands", "cell", "spine"):
        for tiers in (1, 2, 3):
            for order in ("flow", "anat"):
                svg = dg._R.render(ir, style, "b", tiers=tiers, order=order)[0]
                assert dg.selfcheck(ir, svg)["failures"] == [], (style, tiers, order)


def test_display_grouping_keeps_names_and_types_membranes():
    R = dg._R
    assert R.name_tokens("periplasmic leaflet of the inner membrane") == R.name_tokens("inner membrane periplasmic leaflet")
    fam = R.display_family
    assert fam("periplasmic leaflet of inner membrane", "membrane") == fam("inner membrane", "membrane") != fam("outer membrane", "membrane")
    assert fam("intracellular", "organelle") == fam("cytoplasm", "cytosol") and fam("nucleus", "organelle") != fam("cytosol", "cytosol")
    assert R.membrane_type("mitochondrial matrix") in R.DOUBLE and R.membrane_type("Golgi apparatus") == "mt-golgi"
    assert R.membrane_type("thylakoid lumen") not in R.DOUBLE and R.membrane_type("cytosol") == ""
    assert R.is_currency("Hydrogen Ion") and R.is_currency(" water ") and not R.is_currency("pyruvate")


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_line_bridges_only_where_lines_cross(path):
    from t2pw.vision.checks import layout_metrics as LM
    m = LM.svg_layout_metrics(dg.render_svg(_ir(path)))
    assert m["hops"] <= m["crossings"] and m["node_overlaps"] == 0


# --------------------------------------------------------------------------- DRAW-RENDERER review round 1
def _tiny(locs, compounds, reactions=(), transports=()):
    """A hand-made IR: one state per location name; reactions (key, state, [left], [right]); transports
    (key, compound, from state, to state)."""
    ref = lambda k: {"entity_type": "compound", "entity_key": k}  # noqa: E731
    return {"pathway": {"name": "test pathway"}, "cell_types": [],
            "subcellular_locations": [{"key": "scl_%d" % i, "name": n} for i, n in enumerate(locs)],
            "biological_states": [{"key": "bs_%d" % i, "name": n + " state", "subcellular_location_key": "scl_%d" % i,
                                   "cell_type_key": None} for i, n in enumerate(locs)],
            "entities": {"compounds": [{"key": k, "name": n} for k, n in compounds]},
            "processes": {"reactions": [{"key": k, "name": k, "biological_state_key": s, "direction": ">",
                                         "left": [ref(x) for x in L], "right": [ref(x) for x in R], "enzymes": []}
                                        for k, s, L, R in reactions],
                          "transports": [{"key": k, "name": k, "transporters": [],
                                          "transport_elements": [dict(ref(c), left_biological_state_key=a, right_biological_state_key=b)]}
                                         for k, c, a, b in transports],
                          "interactions": []}}


@pytest.mark.parametrize("name, double", [("nucleus", True), ("nucleoid", False), ("nucleolus", False)])
def test_double_membrane_only_for_real_envelopes(name, double):
    ir = _tiny([name], [("c1", "alpha"), ("c2", "beta")], reactions=[("rxn_1", "bs_0", ["c1"], ["c2"])])
    svg = dg.render_svg(ir, style="bands")
    assert dg.selfcheck(ir, svg)["failures"] == []
    assert ('class="mline2"' in svg) is double and (dg._R.membrane_type(name) in dg._R.DOUBLE) is double


def test_transported_currency_keeps_its_link_to_the_reactions_that_use_it():
    cpds = [("h", "H+"), ("a", "alpha"), ("b", "beta"), ("c", "gamma")]
    rx = [("rxn_1", "bs_1", ["a", "h"], ["b"]), ("rxn_2", "bs_1", ["b", "h"], ["c"])]
    pumped = _tiny(["cytosol", "mitochondrial matrix"], cpds, rx, transports=[("tr_1", "h", "bs_0", "bs_1")])
    alone = _tiny(["cytosol", "mitochondrial matrix"], cpds, rx)
    for ir, drawings in ((pumped, 1), (alone, 2)):  # cargo: one shared H+ in the matrix; otherwise a local copy per step
        svg = dg.render_svg(ir)
        assert dg.selfcheck(ir, svg)["failures"] == []
        core = svg.split('class="view-core"')[1] if 'class="view-core"' in svg else svg
        assert core.count('data-ent="compound:h" data-comp="mitochondrial matrix"') == drawings


def test_chained_transports_in_one_membrane_keep_flow_order():
    # tr_10 sorts before tr_2 but comes after it in the flow: the spreading edge must not close a cycle
    ir = _tiny(["cytosol", "inner membrane", "periplasm"], [("x", "cargo")],
               transports=[("tr_2", "x", "bs_0", "bs_1"), ("tr_10", "x", "bs_1", "bs_2")])
    m = dg._R.build(ir)
    m._ent = {("compound", "x"): {"key": "x", "name": "cargo"}}
    dg._R.layout(m, "bands")
    t2, t10 = m.nodes[("J", "T2")], m.nodes[("J", "T10")]
    assert t2.layer < t10.layer  # different columns, in flow order
    for style in ("bands", "cell"):
        assert dg.selfcheck(ir, dg._R.render(ir, style, "b")[0])["failures"] == []


# --------------------------------------------------------------------------- VIS-29a (compaction, wrap, labels, no-op)
def _chain(n, state="bs_0", locs=("cytosol",)):
    cpds = [("c%d" % i, "mol%d" % i) for i in range(n + 1)]
    return _tiny(list(locs), cpds, reactions=[("rxn_%d" % i, state, ["c%d" % i], ["c%d" % (i + 1)]) for i in range(n)])


def test_wrapped_tiers_read_left_to_right_and_repeat_titles_with_continued():
    ir = _chain(10)
    svg, m, lay = dg._R.render(ir, "bands", "b", tiers=2)
    assert lay["tiers"] == 2 and dg.selfcheck(ir, svg)["failures"] == []
    prod = [e for e in m.edges if e.kind in ("prod", "xout")]
    assert prod and all(e.pts[-1][0] >= e.pts[0][0] - 30 for e in prod)  # no product arrow runs backwards in a tier
    assert svg.count("(continued)") == 1
    assert "(continued)" not in dg._R.render(ir, "bands", "b", tiers=1)[0]


def test_continued_only_for_a_lane_already_drawn_in_an_earlier_tier():
    for ir in (_chain(10), _chain(10, state="bs_1", locs=("cytosol", "nucleus"))):
        m = dg._R.render(ir, "bands", "b", tiers=2)[1]
        for r in m.regions:
            earlier = any(o.key == r.key and o.y < r.y for o in m.regions if o is not r)
            assert bool(getattr(r, "cont", False)) is earlier


def test_noop_transport_is_one_small_loop_with_caption():
    ir = _tiny(["cytosol"], [("x", "cargo")], transports=[("tr_1", "x", "bs_0", "bs_0")])
    for style in ("bands", "cell", "spine"):
        svg, m, _ = dg._R.render(ir, style, "b")
        assert dg.selfcheck(ir, svg)["failures"] == [], style
        assert "same place on both sides" in svg
        loops = [e for e in m.edges if getattr(e, "noop", False)]
        assert len(loops) == 2 and all(min(y for _, y in e.pts) >= 0 for e in loops)  # drawn on the canvas


def test_noop_transport_loop_is_not_rerouted_by_the_port_router():
    ir = _tiny(["cytosol"], [("x", "cargo")], transports=[("tr_1", "x", "bs_0", "bs_0")])
    for style in ("bands", "cell", "spine"):
        m = dg._R.render(ir, style, "b")[1]
        loops = [e for e in m.edges if getattr(e, "noop", False)]
        assert len(loops) == 2, style
        for e in loops:
            assert not hasattr(e, "raw"), style  # route_edges never touched it
            ys = [y for _, y in e.pts]
            assert len(ys) == 3 and ys.count(min(ys)) == 2, style  # the loop shape: up, across or across, down


def test_lane_alias_list_is_one_line_with_the_full_text_in_a_tooltip():
    R = dg._R
    L = R.Region("k", "cytosol", "cytosol", "")
    L.names = ["cytosol", "cytoplasm", "intracellular space", "cell cytosol"]
    out = R.lane_text(L, 154)
    alias = [l for l, c in out if l.startswith("= ")]
    assert len(alias) == 1 and "+2 spellings" in alias[0] and R.tw(alias[0]) <= 154
    assert all(s in L.alias_tip for s in ("cytoplasm", "intracellular space", "cell cytosol"))


def test_noop_loop_and_caption_are_router_obstacles():
    # VIS-26 nit: the D14 loop and its caption are in `rects` before route_edges, so other lines route around them
    ir = _tiny(["cytosol"], [("x", "cargo")], transports=[("tr_1", "x", "bs_0", "bs_0")])
    seen = []
    real = dg._R.route_edges
    dg._R.route_edges = lambda order, W, H, rects, ports: (seen.append(list(rects)), real(order, W, H, rects, ports))[1]
    try:
        for style in ("bands", "cell", "spine"):
            seen.clear()
            m = dg._R.render(ir, style, "b")[1]
            loop = next(e for e in m.edges if getattr(e, "noop", False) and e.badge)
            mx, my, bw = loop.badge_at
            box = (mx - bw / 2, my - 8, mx + bw / 2, my + 8)
            assert seen and box in seen[0], style
            (xa, ya), (xb, yb) = loop.pts[0], loop.pts[1]
            assert (min(xa, xb) - 3, min(ya, yb) - 3, max(xa, xb) + 3, max(ya, yb) + 3) in seen[0], style
    finally:
        dg._R.route_edges = real


def test_noop_caption_never_sits_on_its_own_transport_junction():
    # VIS-26 review B1: sour-taste bands drew the T5 junction over its own "same place on both sides" caption
    ir = json.loads((Path(__file__).parent / "data" / "vision" / "nit" / "ir_sour_taste.json").read_text(encoding="utf-8"))
    for style in ("bands", "cell", "spine"):
        m = dg._R.render(ir, style, "b")[1]
        caps = [e for e in m.edges if getattr(e, "noop", False) and e.badge]
        assert caps, style
        for e in caps:
            mx, my, bw = e.badge_at
            box = (mx - bw / 2, my - 8, mx + bw / 2, my + 8)
            jr = e.a.rect(0)  # the transport junction
            assert not (box[0] < jr[2] and jr[0] < box[2] and box[1] < jr[3] and jr[1] < box[3]), (style, e.a.label)
