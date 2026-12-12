"""OQ-72: the arrowheads of a step match its stated direction (in the picture a viewer draws, not only in the attributes), and the SBML
says the same direction and carries the Rhea id of an anchored step. Offline, no LLM, no network."""
from __future__ import annotations

import copy
import importlib
import re
import xml.etree.ElementTree as ET

import pytest

from t2pw.clean_model.builder import build_from_payload
from t2pw.clean_model.export import sbml as X
from t2pw.clean_model.export.sbml import sbml_text
from t2pw.vision import diagram
from t2pw.vision.checks import output_checks as OC
from t2pw.vision.drawing_model import from_payload

SC = importlib.import_module("t2pw.vision.diagram.selfcheck")  # (the package's own `selfcheck` attribute is the function)

OLD_ARRS = '<marker id="arrs" viewBox="0 0 10 10" refX="1" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path class="mk-fill" d="M10,0 L0,5 L10,10 z"/></marker>'
SB = "{%s}" % X.SBML_NS
T2 = "{%s}" % X.T2PW_NS


def payload(dirs, extra=None):
    """A chain A -> B -> C -> D, step i stated with dirs[i] (a dict of fields: direction / reversible / completion ...)."""
    names = "ABCDEFGHIJ"[:len(dirs) + 1]
    rx = [dict({"name": "step %d" % (i + 1), "inputs": [names[i]], "outputs": [names[i + 1]], "biological_state": "cyt"}, **d) for i, d in enumerate(dirs)]
    return {"biological_states": [{"name": "cyt", "species": "Homo sapiens", "subcellular_location": "cytoplasm"}],
            "entities": {"species": [{"name": "Homo sapiens", "taxonomy_id": "9606"}],
                         "compounds": [{"name": n, "raw_name": n} for n in names], "proteins": []},
            "element_locations": {"compound_locations": [{"compound": n, "biological_state": "cyt"} for n in names]},
            "processes": {"reactions": rx, "transports": [], "interactions": []}}


THREE = payload([{"direction": ">"}, {"direction": "<>"}, {"direction": "<"}])


def heads(svg):
    """{(step tag, edge kind): (head at the path start, head at the path end)} as the marker geometry draws them."""
    root = ET.fromstring(svg)
    core = SC.view_of(root, "view-core")
    out = {}
    for e in core.iter(SC.NS + "path"):
        if e.get("data-ek") in ("sub", "prod"):
            out[(e.get("data-p"), e.get("data-ek"))] = (SC.head_of(root, e.get("marker-start"), True), SC.head_of(root, e.get("marker-end"), False))
    return out


@pytest.mark.parametrize("style", [None, "bands", "cell", "spine"])
def test_each_direction_draws_its_arrowheads_in_every_style(style):
    dm, _ = from_payload(THREE, "t")
    assert [r["direction"] for r in dm["processes"]["reactions"]] == [">", "<>", "<"]
    svg = diagram.render_svg(dm, style=style)
    h = heads(svg)
    # '>' : head at the product end only; '<>' : one at each end, both pointing outward; '<' : one at the substrate end, none at the product end
    assert h[("R1", "sub")] == (None, None) and h[("R1", "prod")] == (None, "out")
    assert h[("R2", "sub")] == ("out", None) and h[("R2", "prod")] == (None, "out")
    assert h[("R3", "sub")] == ("out", None) and h[("R3", "prod")] == (None, None)
    assert diagram.selfcheck(dm, svg)["failures"] == []


def test_the_legend_glyphs_point_outward():
    dm, _ = from_payload(THREE, "t")
    root = ET.fromstring(diagram.render_svg(dm, style="cell"))
    glyphs = [p for p in root.iter(SC.NS + "path") if p.get("marker-start") and "e" in SC._cls(p) and p.get("data-p") is None]
    assert len(glyphs) == 2  # the reversible and the backward glyph
    assert all(SC.head_of(root, p.get("marker-start"), True) == "out" for p in glyphs)
    assert sum(1 for p in glyphs if p.get("marker-end")) == 1


def test_selfcheck_fails_on_the_old_marker_and_passes_on_the_new():
    dm, _ = from_payload(THREE, "t")
    svg = diagram.render_svg(dm, style="cell")
    assert diagram.selfcheck(dm, svg)["failures"] == []
    new = re.search(r'<marker id="arrs".*?</marker>', svg, re.S).group(0)
    old_svg = svg.replace(new, OLD_ARRS)
    assert old_svg != svg
    fails = diagram.selfcheck(dm, old_svg)["failures"]
    # the attributes are the same (marker-start is present), so only the marker's drawn geometry tells: the tip points into the line
    assert any("R2 substrate line" in f and "wrong way" in f for f in fails) and any("R3 substrate line" in f and "wrong way" in f for f in fails)


def test_selfcheck_fails_on_a_missing_or_misplaced_head():
    dm, _ = from_payload(THREE, "t")
    svg = diagram.render_svg(dm, style="cell")
    no_start = svg.replace(' marker-start="url(#arrs)"', "", 1)  # the first (R2's) substrate head goes
    assert any("is missing" in f for f in diagram.selfcheck(dm, no_start)["failures"])
    both = svg.replace('data-ek="prod"', 'data-ek="prod" marker-start="url(#arrs)"', 1)
    assert any("an arrowhead is drawn at the step end" in f for f in diagram.selfcheck(dm, both)["failures"])


# ---- SBML ---------------------------------------------------------------------------------------------------------------------------
def reactions(p):
    root = ET.fromstring(sbml_text(build_from_payload(p, {})).encode("utf-8"))
    return {r.get("name"): r for r in root.iter(SB + "reaction")}


def facts(r):
    d = r.find(SB + "annotation/" + T2 + "info/" + T2 + "direction")
    st = r.find(SB + "annotation/" + T2 + "info/" + T2 + "directionStated").text
    return r.get("reversible"), (d.get("value") if d is not None else None), st


def test_sbml_direction_follows_the_drawing_for_every_case():
    q = {"reversible_evidence": "the reaction is reversible"}
    p = payload([{"direction": ">"}, {"direction": "<>"}, {"direction": "<"}, {}, {"reversible": True},
                 dict(q, reversible=True), dict(q, reversible=False, direction="<>")])
    names = "ABCDEFGH"
    p["entities"]["compounds"] = [{"name": n, "raw_name": n} for n in names]
    p["element_locations"] = {"compound_locations": [{"compound": n, "biological_state": "cyt"} for n in names]}
    for i, r in enumerate(p["processes"]["reactions"]):
        r["inputs"], r["outputs"] = [names[i]], [names[i + 1]]
    rx = reactions(p)
    dm, _ = from_payload(p, "t")
    drawn = [r["direction"] for r in dm["processes"]["reactions"]]
    assert drawn == [">", "<>", "<", ">", ">", "<>", ">"]  # an unquoted `reversible: true` stays one-way (never invent)
    got = [facts(rx["step %d" % i]) for i in range(1, 8)]
    assert got == [("false", ">", "false"),   # stated forward in the payload, no paper quote
                   ("true", "<>", "false"),   # direction both: drawn two-way, so reversible=true, not paper-quoted
                   ("false", "<", "false"),   # backward: roles keep the written order, the direction element says so
                   ("false", None, "false"),  # unstated: the placeholder, as before
                   ("false", ">", "false"),   # reversible without a quote: not stated, drawn and written one-way
                   ("true", "<>", "true"),    # reversible with the paper's quote
                   ("false", ">", "true")]    # reversible:false (quoted) beats a both direction in the drawing and the file
    back = rx["step 3"]
    assert [x.get("species") for x in back.iterfind(SB + "listOfReactants/" + SB + "speciesReference")] != []
    assert "backward" in back.find(SB + "annotation/" + T2 + "info/" + T2 + "direction").text


class World:
    def __init__(self, p):
        self.p = p
        self.dm, self.rep = from_payload(p, "t")
        self.geometry = diagram.drawing_geometry(self.dm)
        self.sbml = sbml_text(build_from_payload(p, {}), layout=self.geometry)

    def errs(self, sbml=None):
        return [f for f in OC.drawing_vs_sbml(self.dm, self.p, self.geometry, sbml or self.sbml) if f["severity"] == "error"]


def test_drawing_vs_sbml_passes_for_each_direction_and_fails_when_they_differ():
    w = World(THREE)
    assert w.errs() == []
    flat = copy.deepcopy(THREE)
    for r in flat["processes"]["reactions"]:
        r.pop("direction")
    found = w.errs(sbml_text(build_from_payload(flat, {}), layout=w.geometry))  # an SBML that knows no direction
    details = " | ".join(f["detail"] for f in found)
    assert "('<>'" not in details and "arrowheads say '<>' (two-way), the SBML reaction r_2 has reversible=false" in details
    assert "arrowheads say '<' (backward), the SBML reaction r_3 says t2pw:direction None" in details
    assert "r_1" not in details  # forward is what a silent SBML says


def test_the_sbml_render_section_draws_each_direction_with_its_heads():
    w = World(THREE)
    heads_ = OC.sbml_facts(w.sbml)["heads"]
    # (role, head at the line's start, head at its end): a substrate line runs species -> step, a product line step -> species
    assert heads_["r_1"] == [("substrate", False, False), ("product", False, True)]                   # >  one head, at the product
    assert heads_["r_2"] == [("substrate", True, False), ("product", False, True)]                    # <> a head at each end
    assert heads_["r_3"] == [("substrate", True, False), ("product", False, False)]                   # <  a head at the substrate only
    assert w.errs() == []
    flat = copy.deepcopy(THREE)
    for r in flat["processes"]["reactions"]:
        r.pop("direction")
    found = " | ".join(f["detail"] for f in w.errs(sbml_text(build_from_payload(flat, {}), layout=w.geometry)))  # heads on the product, as before
    assert "Render section draws" in found and "r_2" in found and "r_3" in found and "(r_1" not in found


# ---- Rhea ids -----------------------------------------------------------------------------------------------------------------------
def rhea_payload():
    p = payload([{"completion": {"source": "rhea", "rhea_id": "RHEA:12345", "participants": []}},
                 {"completion": {"source": "rhea_generic", "rhea_id": "RHEA:67890", "participants": []}},
                 {"completion": {"source": "none", "reason": "no_fitting_record"}}, {}])
    return p


def rheas(r):
    return sorted(x.get("{http://www.w3.org/1999/02/22-rdf-syntax-ns#}resource") for x in r.iter("{http://www.w3.org/1999/02/22-rdf-syntax-ns#}li")
                  if "rhea" in (x.get("{http://www.w3.org/1999/02/22-rdf-syntax-ns#}resource") or ""))


def test_an_anchored_step_carries_its_rhea_id_as_a_miriam_annotation():
    rx = reactions(rhea_payload())
    assert rheas(rx["step 1"]) == ["https://identifiers.org/rhea/12345"]
    assert rheas(rx["step 2"]) == ["https://identifiers.org/rhea/67890"]
    assert rheas(rx["step 3"]) == [] and rheas(rx["step 4"]) == []  # not anchored: nothing to claim
    q = rx["step 1"].find(".//{http://biomodels.net/biology-qualifiers/}is")
    assert q is not None


def test_drawing_vs_sbml_fails_when_an_anchored_step_has_no_rhea_id():
    p = rhea_payload()
    w = World(p)
    assert [f for f in w.errs() if "rhea" in f["detail"].lower()] == []
    stripped = re.sub(r'<rdf:li rdf:resource="https://identifiers.org/rhea/\d+"\s*/>', "", w.sbml)
    assert stripped != w.sbml
    found = [f for f in w.errs(stripped) if "carries no bqbiol:is identifiers.org/rhea/12345" in f["detail"]]
    assert found


def test_libsbml_reads_the_file_without_errors():
    libsbml = pytest.importorskip("libsbml")
    for p in (THREE, rhea_payload()):
        doc = libsbml.readSBMLFromString(sbml_text(build_from_payload(p, {})))
        assert doc.getNumErrors(libsbml.LIBSBML_SEV_ERROR) == 0 and doc.getNumErrors(libsbml.LIBSBML_SEV_FATAL) == 0
