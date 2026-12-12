"""OQ-72 (ruling): a two-way arrow says "stated by the paper" only for a step that has its quote; the drawing (legend, tooltip) and the SBML's
t2pw:directionStated read one rule (vision.drawing_model.direction_stated). Offline, no LLM, no network."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from xml.sax.saxutils import unescape

from t2pw.clean_model.builder import build_from_payload
from t2pw.clean_model.export import sbml as X
from t2pw.vision import drawing_model as DM
from t2pw.vision import generate as G

from test_oq_72_arrowheads import payload

STATED, NOT_STATED = "reversible step (stated by the paper)", "both ways, not stated by the paper"
QUOTE = {"reversible": True, "direction": "<>", "reversible_evidence": "A and B interconvert"}
BARE = {"direction": "<>"}  # two-way, no quote


def _svg(dirs):
    p = payload(dirs)
    kept = G._kept(p, {})
    return p, G._drawing(kept, "svg", {})


def _legend(svg):
    return unescape(" ".join(re.findall(r"<text[^>]*>([^<]*)</text>", svg)))


def _tips(svg):
    """{step name: its <title>} for the reaction junctions."""
    root = ET.fromstring(svg)
    out = {}
    for g in root.iter("{http://www.w3.org/2000/svg}g"):
        if g.get("data-p") and g.get("data-k") and "reaction" in (g.get("class") or ""):
            t = next((c.text for c in g if c.tag.endswith("title")), "")
            out.setdefault(t.split("  |")[0], t)
    return out


def _sbml_stated(p):
    m = build_from_payload(p, {"pmcid": "PMC1", "pmid": "1", "title": "t"})
    root = ET.fromstring(X.sbml_text(m).encode("utf-8"))
    return {r.get("name"): (r.get("reversible"), r.find("{%s}annotation/{%s}info/{%s}directionStated" % (X.SBML_NS, X.T2PW_NS, X.T2PW_NS)).text)
            for r in root.iter("{%s}reaction" % X.SBML_NS)}


def test_one_shared_rule():
    assert DM.direction_stated("<>", None, "q") is True and DM.direction_stated("<>", None, "") is False
    assert DM.direction_stated(">", True, "q") is True  # reversible: true with its quote is two-way
    assert DM.direction_stated(">", None, "q") is False  # one-way is nothing to state two-way
    assert DM.direction_stated("<>", False, "q") is False  # reversible: false beats "both"


def test_only_unquoted_two_way_steps_do_not_claim_the_paper():
    _, svg = _svg([BARE, {"direction": ">"}])
    leg = _legend(svg)
    assert NOT_STATED in leg and STATED not in leg


def test_only_quoted_two_way_steps_keep_the_claim():
    _, svg = _svg([QUOTE, {"direction": ">"}])
    leg = _legend(svg)
    assert STATED in leg and NOT_STATED not in leg


def test_both_kinds_give_two_rows():
    _, svg = _svg([QUOTE, BARE])
    leg = _legend(svg)
    assert STATED in leg and NOT_STATED in leg


def test_the_arrow_stays_two_way_and_the_tooltip_and_sbml_agree():
    p, svg = _svg([QUOTE, BARE, {"direction": ">"}])
    assert len(re.findall(r'data-dir="(?:<>|&lt;&gt;)"', svg)) == 2  # both are drawn two-way
    tips, sb = _tips(svg), _sbml_stated(p)
    assert "stated by the paper" in tips["step 1"] and "not stated" not in tips["step 1"]
    assert "both ways, not stated by the paper" in tips["step 2"]
    assert "both ways" not in tips["step 3"]
    assert sb["step 1"] == ("true", "true") and sb["step 2"] == ("true", "false") and sb["step 3"][0] == "false"
