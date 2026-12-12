"""OQ-76 (c): a transporter pill carries the same hover text as every other drawing of the entity: the known-place note the SBML writes
(sour-taste OTOP1: the SBML said "apical (Type III cells); apical membrane (Type III cells)", the tooltip said "OTOP1")."""
from __future__ import annotations

import re

from test_oq_50_one_model import _drawing, _root
from test_oq_50_r7_b3_transporter_cell import _p

from t2pw.vision import diagram

T2 = "urn:t2pw:clean-model:1"


def _sbml_note(p):
    return next(x.text for x in _root(p).iter("{%s}knownPlace" % T2))


def _pill_titles(svg):
    return re.findall(r'<g class="n protein[^"]*"[^>]*>\s*<title>([^<]*)</title>', svg)


def test_a_transporter_pill_says_the_known_place_the_sbml_writes():
    p = _p()
    note = _sbml_note(p)
    assert note and "apical" in note
    titles = [t for t in _pill_titles(diagram.render_svg(_drawing(p))) if t.startswith("T")]
    assert titles and all("known place: " + note in t for t in titles)


def test_entity_hover_is_one_text_for_every_drawing():
    from t2pw.vision.diagram import render as R
    e = {"fold_note": "×2 in data", "db_name": "Otopetrin-1", "place_note": "apical", "info": {"gene": "OTOP1", "ec": ["1.1.1.1"]}}
    assert R.entity_hover(e, "protein", "OTOP1") == "OTOP1 (×2 in data)\ndatabase name: Otopetrin-1\ngene: OTOP1\nEC 1.1.1.1\nknown place: apical"
    assert R.entity_hover({}, "protein", "OTOP1") == "OTOP1"
