"""VIS-37 phase 2: the SBML carries our drawing as Layout v1 + Render v1 (always on, required=false). Offline, stored fixture."""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from t2pw.clean_model.export.sbml_layout import curve
from t2pw.vision import generate as G
from t2pw.vision.payload import build_big_payload
from t2pw.vision.view import DEFAULT

FIX = Path(__file__).parent / "data" / "vision" / "generate" / "run39_final_mapped.json"
OPTS = {"strict_db": True, "export_mode": "pathwhiz", "pathway_context": {"key_compounds": [
    "alas2 aminolevulinic acid synthase 2", "aminolevulinic acid ala", "glycine", "heme", "pyridoxal 5phosphate plp", "succinylcoa"]}}
S = "http://www.sbml.org/sbml/level3/version2/core"
L = "http://www.sbml.org/sbml/level3/version1/layout/version1"
R = "http://www.sbml.org/sbml/level3/version1/render/version1"
ROOT_ATTRS = [f' xmlns:layout="{L}"', f' xmlns:render="{R}"', ' layout:required="false"', ' render:required="false"']


@pytest.fixture(scope="module")
def sbml():
    G._MEMO.clear()
    G._KEPT.clear()
    return G.generate(build_big_payload(json.loads(FIX.read_text(encoding="utf-8"))), DEFAULT, "sbml", export=OPTS).decode("utf-8")


def strip(text):
    text = re.sub(r"^    <layout:listOfLayouts.*?^    </layout:listOfLayouts>\n", "", text, flags=re.S | re.M)
    for a in ROOT_ATTRS:
        text = text.replace(a, "", 1)
    return text


def test_strip_equals_the_layout_less_build(sbml):
    from t2pw.clean_model.builder import build_from_payload
    from t2pw.clean_model.export.sbml import sbml_text
    kept = G._KEPT[next(iter(G._KEPT))]
    assert strip(sbml) == sbml_text(build_from_payload(kept, {}, None))


def test_libsbml_reads_it_with_no_consistency_error(sbml):
    import libsbml
    d = libsbml.readSBMLFromString(sbml)
    d.checkConsistency()
    assert not [d.getError(i).getMessage() for i in range(d.getNumErrors()) if d.getError(i).getSeverity() >= 2]
    assert d.getModel().getPlugin("layout").getNumLayouts() >= 1


def test_every_species_and_reaction_has_a_glyph_and_only_empty_compartments_go_without(sbml):
    root = ET.fromstring(sbml)
    ids = {t: {e.get("id") for e in root.iter("{%s}%s" % (S, t))} for t in ("species", "reaction", "compartment")}
    gl = {t: {e.get("{%s}%s" % (L, t)) for e in root.iter("{%s}%sGlyph" % (L, t))} for t in ids}
    assert ids["species"] and ids["species"] == gl["species"] and ids["reaction"] == gl["reaction"]
    assert gl["compartment"] <= ids["compartment"]  # no glyph points at a compartment that does not exist
    holding = {e.get("compartment") for e in root.iter("{%s}species" % S)}
    assert holding <= gl["compartment"]  # every compartment that holds a species has a glyph


def test_unplaced_node_still_gives_its_sbml_compartment_a_glyph_around_its_species_glyph():
    from types import SimpleNamespace as NS
    from t2pw.clean_model.export.sbml_layout import PAD, _one
    ent = NS(n=7, name="x")
    sp = {"id": "s_7_1", "ent": ent, "lk": "k", "cid": "c_1"}
    ex = NS(comps={"k": {"id": "c_1", "members": []}}, parent_of={}, species={(7, None): sp}, rxrec={}, ck=lambda s: s,
            entity=lambda name, create=False, hint="": ent)
    node = {"kind": "compound", "label": "x", "name": "x", "comp": None, "et": "compound", "ent": "x", "side": False,
            "x": 100.0, "y": 200.0, "w": 50.0, "h": 20.0}  # a spine-style node: no drawing compartment, so no region and no box
    g = {"nodes": [node], "comps": [], "edges": [], "regions": [], "cell_boxes": [], "W": 1000, "H": 800, "style": "spine", "palette": {}}
    lay = _one(ex, g, 1)
    cgs = [e for lst in lay.kids if lst is not None and lst.tag == "layout:listOfCompartmentGlyphs" for e in lst.kids]
    assert [e.attrs["layout:compartment"] for e in cgs] == ["c_1"]
    assert ex.layout_stats["compartments"]["molecules"] == 1
    pos = cgs[0].kids[0].kids[0].attrs
    assert (float(pos["layout:x"]), float(pos["layout:y"])) == (100.0 - PAD, 200.0 - PAD)


def test_render_styles_carry_role_type_and_id_lists(sbml):
    root = ET.fromstring(sbml)
    styles = list(root.iter("{%s}style" % R))
    a = lambda s, k: s.get("{%s}%s" % (R, k))  # noqa: E731  render attributes are namespaced
    shape = [s for s in styles if a(s, "typeList") != "TEXTGLYPH"]  # the one text style is by type alone
    assert shape and all(a(s, "roleList") and a(s, "typeList") and a(s, "idList") for s in shape)
    assert any(a(s, "typeList") == "TEXTGLYPH" for s in styles)


def test_undrawn_compartment_gets_its_members_box_plus_padding_and_children_first():
    from t2pw.clean_model.export.sbml_layout import PAD, _auto_boxes
    held = {"a": [(10.0, 20.0, 30.0, 40.0), (100.0, 50.0, 10.0, 10.0)]}
    assert _auto_boxes(["a"], held, {}, []) == [("a", (10.0 - PAD, 20.0 - PAD, 100.0 + 2 * PAD, 40.0 + 2 * PAD), "molecules")]
    out = _auto_boxes(["p", "k"], {"k": [(0.0, 0.0, 10.0, 10.0)]}, {"k": "p"}, [])  # p holds nothing itself: it wraps its child k
    assert [o[0] for o in out] == ["k", "p"] and out[1][2] == "nested"
    kx, ky, kw, kh = out[0][1]
    px, py, pw, ph = out[1][1]
    assert px <= kx and py <= ky and px + pw >= kx + kw and py + ph >= ky + kh


def test_empty_compartment_has_no_glyph_and_a_drawn_box_is_left_alone():
    from t2pw.clean_model.export.sbml_layout import _auto_boxes
    drawn = [("d", (1.0, 2.0, 3.0, 4.0), "compartment-cellbox", "d")]
    assert _auto_boxes(["empty"], {}, {}, drawn) == []
    assert _auto_boxes([], {}, {}, drawn) == []  # nothing to do: the drawn glyph stays as it was


def test_curve_rounds_a_corner_into_a_cubic_between_lines():
    el = curve([(0, 0), (100, 0), (100, 100)])
    assert [s.attrs["xsi:type"] for s in el.kids[0].kids] == ["LineSegment", "CubicBezier", "LineSegment"]
    assert curve([(0, 0)]) is None
