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


# ---- review 3 -----------------------------------------------------------------------------------------------------------------------------

import copy  # noqa: E402

import pytest  # noqa: E402

from t2pw.vision import diagram  # noqa: E402
from t2pw.vision.checks import output_checks as OC  # noqa: E402

Q = "A and B interconvert, the paper says"
CTX = {"fetcher": None, "cache": None, "today": "2026-12-12", "chat_fn": None, "offline": True, "state": None, "organism": ""}


def _copies(order):
    """Three copies of A -> B through the real OQ-41 stage: a / b with enzyme E1 (b with a bare reversible: true), c without an enzyme, quoted two-way."""
    def act(n):
        return {"entity": n, "entity_type": "protein", "role": "catalyst", "evidence": n + " acts", "confidence": 1.0, "provenance": "extracted"}
    rows = {"a": dict(name="a E1", enzymes=[act("E1")], evidence="E1 converts A into B"),
            "b": dict(name="b E1 again", enzymes=[act("E1")], evidence="E1 makes B from A", reversible=True),
            "c": dict(name="c no enzyme", enzymes=[], evidence=Q, reversible=True, reversible_evidence=Q),
            "d": dict(name="d B to C", enzymes=[], evidence="B becomes C")}
    ins = {"d": ("B", "C")}
    rx = [dict({"inputs": [ins.get(k, ("A", "B"))[0]], "outputs": [ins.get(k, ("A", "B"))[1]], "biological_state": "cyt"}, **rows[k]) for k in order]
    p = payload([{}])  # the compounds A, B (and C below)
    p["entities"]["compounds"] = [{"name": n, "raw_name": n} for n in "ABC"]
    p["entities"]["proteins"] = [{"name": "E1", "ec_number": "1.1.1.1", "ec_numbers": ["1.1.1.1"]}]
    p["element_locations"]["compound_locations"] = [{"compound": n, "biological_state": "cyt"} for n in "ABC"]
    p["processes"]["reactions"] = rx
    p["reaction_order"] = [r["name"] for r in rx]
    return p


@pytest.mark.parametrize("order", ["abcd", "cabd", "acbd", "cbad", "abd"])
def test_a_drawn_step_is_stated_when_any_of_its_copies_is(order, monkeypatch):
    from t2pw.service import final_payload_reactions as R
    monkeypatch.setenv("T2PW_CONSOLIDATION", "1")
    p = _copies(order)
    R.consolidate_reactions(p, CTX)
    kept = G._kept(p, {})
    svg = G._drawing(kept, "svg", {})
    tips = [t for t in _tips(svg).values() if "both ways" in t]
    stated = [r for r in p["processes"]["reactions"] if r.get("reversible_evidence")]
    sb = _sbml_stated(kept)
    sb_says = any(v[1] == "true" for v in sb.values())
    assert sb_says == bool(stated)
    assert tips, "a two-way step is drawn"
    assert all(("not stated" not in t) == sb_says for t in tips)  # the tooltip claims the paper exactly when the SBML does
    # the drawing and the SBML never disagree, in any row order (the check compares per drawn step)
    dm, _ = DM.from_payload(kept, "t")
    g = diagram.drawing_geometry(dm)
    s = X.sbml_text(build_from_payload(kept, {}), layout=g)
    assert [f for f in OC.drawing_vs_sbml(dm, kept, g, s) if f["severity"] == "error"] == []


def test_identical_steps_drawn_once_one_quoted_copy_makes_the_step_stated():
    for rows in ([{"direction": "<>"}, dict(QUOTE)], [dict(QUOTE), {"direction": "<>"}]):
        svg = G._drawing(G._kept(_same_ab(rows), {}), "svg", {})
        tips = [t for t in _tips(svg).values() if "both ways" in t]
        assert len(tips) == 1 and "not stated" not in tips[0] and "stated by the paper" in tips[0]  # one drawn step, whatever the row order
        assert "both ways, not stated by the paper" not in _legend(svg)


def _same_ab(rows):
    p = payload([{}])
    p["processes"]["reactions"] = [dict({"name": "step %d" % (i + 1), "inputs": ["A"], "outputs": ["B"], "biological_state": "cyt"}, **d) for i, d in enumerate(rows)]
    return p


def test_the_check_compares_stated_and_would_catch_the_old_first_copy_rule():
    p = _same_ab([{"direction": "<>"}, dict(QUOTE)])
    kept = G._kept(p, {})
    dm, _ = DM.from_payload(kept, "t")
    g = diagram.drawing_geometry(dm)
    s = X.sbml_text(build_from_payload(kept, {}), layout=g)
    assert [f for f in OC.drawing_vs_sbml(dm, kept, g, s) if f["severity"] == "error"] == []
    old = copy.deepcopy(g)  # B1 put back: the drawn step takes "not stated" from its first copy
    for n in old["nodes"]:
        if n["kind"] == "junction":
            n["dq"] = True
    errs = [f for f in OC.drawing_vs_sbml(dm, kept, old, s) if f["severity"] == "error"]
    assert any("not stated by the paper" in f["detail"] and "directionStated=true" in f["detail"] for f in errs)
    # and the other way: the drawing claims the paper, the SBML does not
    p2 = _same_ab([{"direction": "<>"}])
    kept2 = G._kept(p2, {})
    dm2, _ = DM.from_payload(kept2, "t")
    g2 = diagram.drawing_geometry(dm2)
    s2 = X.sbml_text(build_from_payload(kept2, {}), layout=g2)
    for n in g2["nodes"]:
        if n["kind"] == "junction":
            n["dq"] = False
    assert any("is stated by the paper" in f["detail"] for f in OC.drawing_vs_sbml(dm2, kept2, g2, s2) if f["severity"] == "error")


@pytest.mark.parametrize("word", ["<->", "bidirectional", "<=>", "both", "reversible", "<>"])
def test_one_reader_of_direction_words(word):
    r = _sbml_stated(payload([{"direction": word, "reversible_evidence": Q}]))["step 1"]
    assert r == ("true", "true")  # the SBML of train-1 read all of these as reversible and stated; so does the drawing now
    assert DM.drawn_direction(word, None, Q) == "<>"
    assert _sbml_stated(payload([{"direction": word}]))["step 1"] == ("true", "false")  # without a quote: drawn two-way, not stated


def test_a_quoted_backward_step_does_not_say_the_paper_stated_no_direction():
    p = payload([{"direction": "<", "reversible_evidence": Q}])
    m = build_from_payload(p, {"pmcid": "PMC1", "pmid": "1", "title": "t"})
    root = ET.fromstring(X.sbml_text(m).encode("utf-8"))
    note = [e.text for e in root.iter("{%s}reversibleNote" % X.T2PW_NS)]
    assert note and not any("did not state a direction" in n for n in note)
    d = next(root.iter("{%s}direction" % X.T2PW_NS))
    assert d.get("value") == "<" and d.get("label") == "paper"
    ev = [e.text for e in root.iter("{%s}directionEvidence" % X.T2PW_NS)]
    assert ev == [Q]
    # an unquoted backward step keeps the placeholder note
    m2 = build_from_payload(payload([{"direction": "<"}]), {"pmcid": "PMC1", "pmid": "1", "title": "t"})
    n2 = [e.text for e in ET.fromstring(X.sbml_text(m2).encode("utf-8")).iter("{%s}reversibleNote" % X.T2PW_NS)]
    assert any("did not state a direction" in n for n in n2)


@pytest.mark.parametrize("word", ["<->", "bidirectional", "<>"])
@pytest.mark.parametrize("order", ["pq", "qp"])
def test_the_stage_reads_the_same_direction_words_whatever_the_row_order(word, order, monkeypatch):
    """A quoted "<->" copy listed after a plain copy of the step keeps its direction and its quote (the OQ-41 stage read only <> <=> both reversible)."""
    from t2pw.service import final_payload_reactions as R
    monkeypatch.setenv("T2PW_CONSOLIDATION", "1")
    rows = {"p": {}, "q": {"direction": word, "reversible_evidence": Q}}
    p = _same_ab([])
    p["processes"]["reactions"] = [dict({"name": "row " + k, "inputs": ["A"], "outputs": ["B"], "biological_state": "cyt", "evidence": "x " + k, "provenance": "extracted"}, **rows[k])
                                   for k in order]
    p["reaction_order"] = [r["name"] for r in p["processes"]["reactions"]]
    R.consolidate_reactions(p, CTX)
    (r,) = p["processes"]["reactions"]
    assert r.get("reversible_evidence") == Q
    assert DM.direction_stated(r.get("direction"), r.get("reversible"), r.get("reversible_evidence"))
