"""OQ-00a: the output checks. One test per check: a tiny payload that passes and the same payload with one defect injected that fails.

Offline, deterministic, no LLM, no network. The tiny payload is run through the real drawing model, the real drawing and the real SBML export,
so a check that stops matching what the code produces fails here too.
"""
from __future__ import annotations

import copy
import json
import re

import pytest

from t2pw.clean_model.builder import build_from_payload
from t2pw.clean_model.export.sbml import sbml_text
from t2pw.vision import diagram
from t2pw.vision.checks import output_checks as OC
from t2pw.vision.drawing_model import from_payload


def state(name, place):
    return {"name": name, "species": "Homo sapiens", "subcellular_location": place}


def cmp_(name, chebi, **kw):
    return dict({"name": name, "raw_name": name, "chebi_id": chebi, "db_status": "matched"}, **kw)


def base():
    """A -> B (E, cytoplasm), B -> C (F, cytoplasm), C moves cytoplasm -> extracellular space (transporter T)."""
    return {
        "biological_states": [state("cyt", "cytoplasm"), state("ext", "extracellular space")],
        "entities": {"species": [{"name": "Homo sapiens", "taxonomy_id": "9606"}],
                     "compounds": [cmp_("alpha", "CHEBI:1001"), cmp_("beta", "CHEBI:1002"), cmp_("gamma", "CHEBI:1003")],
                     "proteins": [{"name": "Enz one"}, {"name": "Enz two"}, {"name": "Trans one"}]},
        "element_locations": {"compound_locations": [{"compound": c, "biological_state": "cyt"} for c in ("alpha", "beta", "gamma")]},
        "processes": {
            "reactions": [{"name": "alpha to beta", "inputs": ["alpha"], "outputs": ["beta"], "enzymes": ["Enz one"], "biological_state": "cyt"},
                          {"name": "beta to gamma", "inputs": ["beta"], "outputs": ["gamma"], "enzymes": ["Enz two"], "biological_state": "cyt"}],
            "transports": [{"name": "gamma export", "cargo": "gamma", "from_biological_state": "cyt", "to_biological_state": "ext",
                            "transporters": [{"protein": "Trans one", "biological_state": "cyt"}]}],
            "interactions": []}}


class World:
    """Every artifact of one tiny run."""

    def __init__(self, payload, kept=None, layout=True):
        self.payload = payload
        self.kept = payload if kept is None else kept
        self.dm, self.rep = from_payload(self.kept, "t")
        self.geometry = diagram.drawing_geometry(self.dm)
        self.svgs = {"bands": diagram.render_svg(self.dm, style="bands")}
        self.sbml = sbml_text(build_from_payload(self.kept, {}), layout=self.geometry if layout else None)

    def findings(self, check):
        return {"model_vs_drawing": lambda: OC.model_vs_drawing(self.payload, self.kept, self.dm, self.rep, self.svgs),
                "drawing_vs_sbml": lambda: OC.drawing_vs_sbml(self.dm, self.kept, self.geometry, self.sbml),
                "names": lambda: OC.names(self.kept, self.sbml),
                "invariants": lambda: OC.invariants(self.kept, self.dm, self.sbml)}[check]()


def errs(fs, prefix=""):
    return [f for f in fs if f["severity"] == "error" and f["check"].startswith(prefix)]


@pytest.fixture(scope="module")
def good():
    return World(base())


# ----------------------------------------------------------------------------------------------------------------- model_vs_drawing

def test_model_vs_drawing_passes_on_a_clean_payload(good):
    assert errs(good.findings("model_vs_drawing")) == []


def test_model_vs_drawing_fails_when_a_row_is_dropped_before_drawing():
    payload = base()
    kept = copy.deepcopy(payload)
    kept["processes"]["reactions"].pop()  # the payload has two reactions, the drawing is built from one
    w = World(payload, kept)
    found = errs(w.findings("model_vs_drawing"))
    assert any("beta to gamma" in f["detail"] and "dropped before drawing" in f["detail"] for f in found)


def test_model_vs_drawing_fails_when_the_drawing_model_names_a_transport_it_did_not_draw(good):
    rep = copy.deepcopy(good.rep)
    rep["withheld_transports"] = [{"name": "gamma export", "payload_index": 0, "failed_sides": [{"element": "gamma", "side": "left", "biological_state": "nowhere"}]}]
    found = errs(OC.model_vs_drawing(good.payload, good.kept, good.dm, rep, good.svgs))
    assert any("gamma export" in f["detail"] and "not drawn" in f["detail"] for f in found)


def test_model_vs_drawing_fails_when_the_svg_lacks_a_used_node(good):
    svg = good.svgs["bands"]
    i = svg.index('data-ent="compound:')
    j = svg.rindex("<g ", 0, i)
    k = svg.index("</g>", i) + 4
    found = errs(OC.model_vs_drawing(good.payload, good.kept, good.dm, good.rep, {"bands": svg[:j] + svg[k:]}))
    assert found  # the selfcheck, or "has no node in the drawing", names the missing node


# ----------------------------------------------------------------------------------------------------------------- drawing_vs_sbml

def test_drawing_vs_sbml_passes_when_both_say_the_same(good):
    assert errs(good.findings("drawing_vs_sbml")) == []


def test_drawing_vs_sbml_fails_when_a_reaction_sits_in_another_place():
    p = base()
    w = World(p)
    moved = copy.deepcopy(p)
    moved["processes"]["reactions"][0]["biological_state"] = "ext"  # the SBML is built from a payload that puts reaction 1 elsewhere
    for loc in moved["element_locations"]["compound_locations"]:
        if loc["compound"] in ("alpha", "beta"):
            loc["biological_state"] = "ext"
    sbml = sbml_text(build_from_payload(moved, {}))
    found = errs(OC.drawing_vs_sbml(w.dm, w.kept, w.geometry, sbml))
    assert any("payload 0" in f["where"] and "substrate 'alpha': the drawing places it in 'cytoplasm', the SBML (r_1) in 'extracellular space'" in f["detail"] for f in found)


def test_drawing_vs_sbml_fails_when_a_drawn_molecule_is_two_species(good):
    first = re.search(r'<species\b[^>]*name="alpha".*?</species>', good.sbml, re.S).group(0)
    clone = first.replace('id="s_1_cytoplasm"', 'id="s_99_cytoplasm"').replace('metaid="m_s_1_cytoplasm"', 'metaid="m_s_99_cytoplasm"').replace('name="alpha"', 'name="alfa"')
    found = errs(OC.drawing_vs_sbml(good.dm, good.kept, good.geometry, good.sbml.replace(first, first + "\n" + clone, 1)))
    assert any("is 2 SBML species" in f["detail"] or "SBML species" in f["detail"] for f in found)


# ----------------------------------------------------------------------------------------------------------------------------- names

def test_names_pass_when_the_name_is_the_papers_name(good):
    assert errs(good.findings("names")) == []


def test_names_fail_when_a_displayed_name_is_not_the_papers_nor_a_synonym():
    p = base()
    p["entities"]["compounds"][2]["raw_name"] = "biotin"  # displayed "gamma", the paper wrote "biotin", the record carries no such name
    found = errs(OC.names(p))
    assert len(found) == 1 and "'gamma'" in found[0]["detail"] and "'biotin'" in found[0]["detail"]


def test_names_pass_when_the_mapped_record_carries_the_displayed_name():
    p = base()
    p["entities"]["compounds"][2]["raw_name"] = "biotin"
    p["entities"]["compounds"][2]["synonyms"] = ["gamma"]
    assert errs(OC.names(p)) == []


# ------------------------------------------------------------------------------------------------------------------------ invariants

def test_invariants_pass_on_a_clean_payload(good):
    assert errs(good.findings("invariants")) == []


def test_invariants_duplicate_step_fails():
    p = base()
    dup = copy.deepcopy(p["processes"]["reactions"][0])
    dup["name"] = "the same step again"
    p["processes"]["reactions"].append(dup)
    found = errs(World(p).findings("invariants"), "invariants:duplicate_step")
    assert found and "alpha to beta" in found[0]["detail"] and "the same step again" in found[0]["detail"]


def test_invariants_duplicate_verified_identifier_fails():
    p = base()
    p["entities"]["compounds"].append(cmp_("alpha copy", "CHEBI:1001"))
    found = errs(OC.invariants(p), "invariants:shared_identifier")
    assert found and "chebi 1001" in found[0]["detail"]


def test_invariants_an_unverified_shared_identifier_is_only_a_warning():
    p = base()
    p["entities"]["compounds"].append(cmp_("alpha copy", "CHEBI:1001", db_status="legacy_id_unverified"))
    p["entities"]["compounds"][0]["db_status"] = "legacy_id_unverified"
    fs = OC.invariants(p)
    assert errs(fs, "invariants:shared_identifier") == [] and [f for f in fs if f["check"] == "invariants:shared_identifier"]


def test_invariants_transport_between_one_place_fails():
    p = base()
    p["processes"]["transports"][0]["to_biological_state"] = "cyt"
    found = errs(OC.invariants(p), "invariants:transport_same_place")
    assert found and "gamma" in found[0]["detail"]


def test_invariants_transport_without_transporter_is_flagged(good):
    p = base()
    p["processes"]["transports"][0]["transporters"] = []
    assert [f for f in OC.invariants(p) if f["check"] == "invariants:transport_without_transporter"]
    assert not [f for f in good.findings("invariants") if f["check"] == "invariants:transport_without_transporter"]


def test_invariants_a_molecule_made_in_one_place_and_used_in_another_without_transport_fails():
    p = base()
    p["processes"]["reactions"][1]["biological_state"] = "ext"  # beta is made in the cytoplasm, used in the extracellular space, nothing carries it
    found = errs(OC.invariants(p), "invariants:place_gap")
    assert found and "beta" in found[0]["where"]


def test_invariants_a_transport_closes_the_place_gap():
    p = base()
    p["processes"]["reactions"][1]["biological_state"] = "ext"
    p["processes"]["transports"].append({"name": "beta move", "cargo": "beta", "from_biological_state": "cyt", "to_biological_state": "ext",
                                         "transporters": [{"protein": "Trans one", "biological_state": "cyt"}]})
    assert errs(OC.invariants(p), "invariants:place_gap") == []


def test_invariants_a_place_nobody_states_fails():
    p = base()
    p["biological_states"][1]["provenance_lineage"] = [{"stage": "audit_repair", "origin": "audit_modified", "support": "unsupported"}]
    p["biological_states"][1]["subcellular_location"] = "vacuole"
    p["biological_states"][1]["evidence"] = "no place is named here"
    found = errs(OC.invariants(p), "invariants:place_label")
    assert found and "vacuole" in found[0]["detail"]


def test_invariants_a_place_marked_as_default_passes():
    p = base()
    p["biological_states"][1]["provenance_lineage"] = [{"stage": "audit_repair", "origin": "audit_modified", "support": "unsupported", "default": True}]
    p["biological_states"][1]["subcellular_location"] = "vacuole"
    assert errs(OC.invariants(p), "invariants:place_label") == []


def test_invariants_sbml_without_layout_fails(good):
    w = World(base(), layout=False)
    assert errs(w.findings("invariants"), "invariants:sbml_layout")
    assert not errs(good.findings("invariants"), "invariants:sbml_layout")


def test_invariants_broken_sbml_fails(good):
    broken = good.sbml.replace('compartment="', 'compartment="no_such_', 1)
    found = errs(OC.invariants(good.kept, good.dm, broken), "invariants:sbml_valid")
    assert found and "libsbml" in found[0]["detail"]


def test_invariants_stoichiometry_none_stated_is_flagged(good):
    fs = [f for f in good.findings("invariants") if f["check"] == "invariants:stoichiometry_not_stated"]
    assert fs and fs[0]["severity"] == "warning" and "0 of" in fs[0]["detail"]


def test_invariants_near_duplicate_names_are_flagged():
    p = base()
    p["entities"]["compounds"] += [cmp_("dethiobiotin", "CHEBI:2001"), cmp_("dethibiotin", "CHEBI:2002")]
    assert [f for f in OC.invariants(p) if f["check"] == "invariants:near_duplicate_names"]
    assert not [f for f in OC.invariants(base()) if f["check"] == "invariants:near_duplicate_names"]


# -------------------------------------------------------------------------------------------------------------------------------- score

REF = {"slug": "tiny", "pathway_place": {"value": "cytoplasm", "basis": "stated"},
       "molecules": [{"name": "alpha", "chebi": ["CHEBI:1001"]}, {"name": "beta", "chebi": ["CHEBI:1002"]}, {"name": "gamma", "chebi": ["CHEBI:1003"]}],
       "steps": [{"id": "s1", "kind": "reaction", "stated": {"in": ["alpha"], "out": ["beta"], "enzymes": ["Enz one"], "transporters": [], "place": "cytoplasm"}},
                 {"id": "s2", "kind": "reaction", "stated": {"in": ["beta"], "out": ["gamma"], "enzymes": ["Enz two"], "transporters": [], "place": "cytoplasm"}},
                 {"id": "s3", "kind": "transport", "stated": {"cargo": ["gamma"], "transporters": ["Trans one"], "place": "extracellular space"}}],
       "regulation": [], "must_not_appear": ["glycogen"]}


def test_score_full_recall_and_nothing_wrong():
    s = OC.score(base(), REF)
    assert s["available"] and s["totals"]["stated_recall_pct"] == 100.0 and s["totals"]["stated_wrong"] == 0
    assert s["completion"]["counts"]["missing"] == 0 and s["completion"]["wrongly_added"] == [] and s["must_not_appear"]["hits"] == []


def test_score_a_missing_participant_and_a_wrong_one_are_counted():
    p = base()
    p["processes"]["reactions"][1]["outputs"] = ["delta"]  # gamma is no longer made by step 2; delta is not in the paper
    p["entities"]["compounds"].append(cmp_("delta", "CHEBI:1004"))
    s = OC.score(p, REF)
    assert s["stated"]["participants"]["wrong"] == ["delta"]
    assert s["totals"]["stated_recall_pct"] < 100.0 or s["completion"]["counts"]["missing"] >= 1


def test_score_a_missing_enzyme_and_a_missing_transporter_lower_recall():
    p = base()
    p["processes"]["reactions"][0]["enzymes"] = []
    p["processes"]["transports"][0]["transporters"] = []
    s = OC.score(p, REF)
    assert s["stated"]["enzymes"]["missing"] == ["Enz one"] and s["stated"]["transporters"]["missing"] == ["Trans one"]


def test_score_a_wrong_added_participant_in_a_completed_step_is_counted():
    ref = copy.deepcopy(REF)
    ref["steps"][0]["complete"] = {"source": "RHEA:1", "in": [{"name": "alpha", "chebi": "CHEBI:1001"}], "out": [{"name": "beta", "chebi": "CHEBI:1002"}]}
    p = base()
    p["entities"]["compounds"].append(cmp_("intruder", "CHEBI:9999"))
    p["processes"]["reactions"][0]["inputs"] = ["alpha", "intruder"]
    s = OC.score(p, ref)
    assert any(x["participant"] == "intruder" for x in s["completion"]["wrongly_added"])


def test_score_must_not_appear_hit():
    p = base()
    p["entities"]["compounds"][2]["name"] = "glycogen"
    p["processes"]["reactions"][1]["outputs"] = ["glycogen"]
    p["processes"]["transports"][0]["cargo"] = "glycogen"
    s = OC.score(p, REF)
    assert [h["term"] for h in s["must_not_appear"]["hits"]] == ["glycogen"]


def test_score_skips_cleanly_without_a_reference(tmp_path):
    assert OC.score(base(), None) == {"available": False, "skipped": "no reference file"}
    assert OC.load_reference(tmp_path, "tiny") is None
    d = tmp_path / "docs" / "output_quality" / "reference"
    d.mkdir(parents=True)
    (d / "tiny.json").write_text(json.dumps(REF), encoding="utf-8")
    assert OC.load_reference(tmp_path, "tiny")["slug"] == "tiny"


# ------------------------------------------------------------------------------------------------------------------------- run_all

def test_run_all_is_deterministic_and_byte_identical(good):
    def once():
        r = OC.run_all(good.payload, good.kept, good.dm, good.rep, good.svgs, good.geometry, good.sbml, REF)
        return json.dumps({"findings": r["findings"], "counts": r["counts"], "meta": r["meta"], "score": r["score"]}, sort_keys=True)
    assert once() == once()


def test_run_all_orders_and_dedupes_findings():
    f = [OC._f("b", "warning", "x", "d"), OC._f("a", "error", "y", "e"), OC._f("b", "warning", "x", "d")]
    assert OC.finalize(f) == [OC._f("a", "error", "y", "e"), OC._f("b", "warning", "x", "d")]
