"""OQ-00a: the output checks. One test per check: a tiny payload that passes and the same payload with one defect injected that fails.

Offline, deterministic, no LLM, no network. The tiny payload is run through the real drawing model, the real drawing and the real SBML export,
so a check that stops matching what the code produces fails here too. A defect is injected into the payload, into the SBML built from a changed
payload, or into the drawing model or SVG text (never into the renderer's report, which the real drawing model produces).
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


def state(name, place, **kw):
    return dict({"name": name, "species": "Homo sapiens", "subcellular_location": place}, **kw)


def cmp_(name, chebi, **kw):
    return dict({"name": name, "raw_name": name, "chebi_id": chebi, "db_status": "matched"}, **kw)


def base():
    """alpha -> beta (Enz one), beta -> gamma (Enz two), all in the cytoplasm; gamma moves cytoplasm -> extracellular space (Trans one)."""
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


def sbml_of(payload, layout=None):
    return sbml_text(build_from_payload(payload, {}), layout=layout)


class World:
    """Every artifact of one tiny run."""

    def __init__(self, payload, kept=None, layout=True):
        self.payload = payload
        self.kept = payload if kept is None else kept
        self.dm, self.rep = from_payload(self.kept, "t")
        self.geometry = diagram.drawing_geometry(self.dm)
        self.svgs = {"bands": diagram.render_svg(self.dm, style="bands")}
        self.sbml = sbml_of(self.kept, self.geometry if layout else None)

    def findings(self, check):
        return {"model_vs_drawing": lambda: OC.model_vs_drawing(self.payload, self.kept, self.dm, self.rep, self.svgs),
                "drawing_vs_sbml": lambda: OC.drawing_vs_sbml(self.dm, self.kept, self.geometry, self.sbml),
                "names": lambda: OC.names(self.kept, self.sbml),
                "invariants": lambda: OC.invariants(self.kept, self.dm, self.sbml)}[check]()


def errs(fs, prefix=""):
    return [f for f in fs if f["severity"] == "error" and f["check"].startswith(prefix)]


def with_modifier(role, name="Regulator one"):
    p = base()
    p["entities"]["proteins"].append({"name": name})
    p["processes"]["reactions"][0]["modifiers"] = [{"protein": name, "role": role}]
    return p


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
    found = errs(World(payload, kept).findings("model_vs_drawing"))
    assert any("beta to gamma" in f["detail"] and "dropped before drawing" in f["detail"] for f in found)


def test_model_vs_drawing_fails_when_the_drawing_model_reports_a_withheld_transport():
    p = base()
    p["processes"]["transports"][0]["from_biological_state"] = "nowhere"  # F25: no such state is a side "not stated"; the transport is drawn
    w = World(p)
    assert not w.rep["withheld_transports"] and w.dm["processes"]["transports"]
    w.rep["withheld_transports"] = [{"name": "gamma export", "payload_index": 0, "failed_sides": [{"element": "gamma", "side": "left", "biological_state": "nowhere"}]}]
    found = errs(w.findings("model_vs_drawing"))
    assert any("gamma export" in f["detail"] and "not drawn" in f["detail"] for f in found)


def test_model_vs_drawing_fails_when_the_svg_lacks_a_used_node(good):
    svg = good.svgs["bands"]
    i = svg.index('data-ent="compound:')
    j = svg.rindex("<g ", 0, i)
    k = svg.index("</g>", i) + 4
    assert errs(OC.model_vs_drawing(good.payload, good.kept, good.dm, good.rep, {"bands": svg[:j] + svg[k:]}))  # the selfcheck or "has no node" names it


def test_model_vs_drawing_fails_for_a_drawn_node_that_is_in_no_entity(good):
    svg = good.svgs["bands"].replace('data-ent="compound:', 'data-ent="compound:ghost_', 1)
    found = errs(OC.model_vs_drawing(good.payload, good.kept, good.dm, good.rep, {"bands": svg}))
    assert any("is in no entity of the drawing model" in f["detail"] for f in found)


def test_model_vs_drawing_fails_for_a_junction_that_is_no_process(good):
    svg = re.sub(r'data-k="([^"]*)"', 'data-k="rxn_99"', good.svgs["bands"], count=1)
    found = errs(OC.model_vs_drawing(good.payload, good.kept, good.dm, good.rep, {"bands": svg}))
    assert any("is no process of the drawing model" in f["detail"] for f in found)


def test_model_vs_drawing_fails_when_the_counts_of_steps_differ(good):
    longer = copy.deepcopy(good.kept)
    longer["processes"]["reactions"].append(copy.deepcopy(longer["processes"]["reactions"][0]))  # payload and input agree, the drawing model has one fewer
    found = errs(OC.model_vs_drawing(longer, longer, good.dm, good.rep, good.svgs))
    assert any("3 reactions in the payload, 2 in the drawing model" in f["detail"] or "reactions in the payload" in f["detail"] for f in found)


def test_model_vs_drawing_fails_for_a_step_name_the_drawn_step_lacks(good):
    dm = copy.deepcopy(good.dm)
    dm["processes"]["reactions"][0]["left"] = []  # alpha is stated as an input, the drawn step has no substrate
    found = errs(OC.model_vs_drawing(good.payload, good.kept, dm, good.rep, good.svgs))
    assert any("input 'alpha' is not on the substrate side" in f["detail"] for f in found)


def test_model_vs_drawing_an_activator_is_an_error_when_the_drawing_drops_it_and_passes_when_it_draws_it():
    w = World(with_modifier("activator"))
    drawn = any(x.get("regulators") for x in w.dm["processes"]["reactions"])  # the OQ-13 drawing model carries them on the step
    found = [f for f in w.findings("model_vs_drawing") if "Regulator one" in f["detail"]]
    if drawn:
        assert not [f for f in found if f["severity"] == "error"]
    else:
        assert [f for f in found if f["severity"] == "error" and "activator 'Regulator one' is stated on the step" in f["detail"]]


def test_model_vs_drawing_an_inhibitor_and_a_role_less_modifier_are_checked_too():
    for role in ("inhibitor", ""):
        w = World(with_modifier(role))
        if not any(x.get("regulators") for x in w.dm["processes"]["reactions"]):
            assert [f for f in errs(w.findings("model_vs_drawing")) if "Regulator one" in f["detail"]], role


def test_model_vs_drawing_a_modifier_named_in_the_drawing_report_is_a_warning_not_an_error():
    w = World(with_modifier("activator"))
    rep = copy.deepcopy(w.rep)
    rep["modifiers_not_drawn"] = [{"reaction": "alpha to beta", "reaction_payload_index": 0, "name": "Regulator one", "role": "activator", "reason": "test reason"}]  # OQ-13 report shape
    found = [f for f in OC.model_vs_drawing(w.payload, w.kept, w.dm, rep, w.svgs) if "Regulator one" in f["detail"]]
    if not any(x.get("regulators") for x in w.dm["processes"]["reactions"]):
        named = [f for f in found if "named in the drawing report" in f["detail"]]
        assert [f["severity"] for f in named] == ["warning"] and "not drawn, named in the drawing report: test reason" in named[0]["detail"]
        assert not [f for f in found if f["severity"] == "error"]  # named, so not an error


def test_model_vs_drawing_a_regulator_on_the_drawn_step_passes(good):
    w = World(with_modifier("activator"))
    dm = copy.deepcopy(w.dm)
    ent = next(e for e in dm["entities"]["proteins"] if e["name"] == "Regulator one")
    dm["processes"]["reactions"][0]["regulators"] = [{"entity_type": "protein", "entity_key": ent["key"], "role": "activator", "key": "rxn_1.m1"}]  # OQ-13 dm shape
    assert not [f for f in OC._step_participants(w.kept, dm, w.rep) if "Regulator one" in f["detail"]]  # (the SVG is not redrawn: only the step check is asked)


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
    found = errs(OC.drawing_vs_sbml(w.dm, w.kept, w.geometry, sbml_of(moved)))
    assert any("payload 0" in f["where"] and "substrate 'alpha': the drawing places it in 'cytoplasm', the SBML (r_1) in 'extracellular space'" in f["detail"] for f in found)


def test_drawing_vs_sbml_fails_when_a_drawn_molecule_is_two_species():
    p = base()
    p["entities"]["compounds"][0]["raw_name"] = "alfa"  # a second spelling of the drawn row: a step in another file may use it
    # OQ-50: the displayed name is the row's raw_name, so the SBML species is "alfa" and the clone carries the row's other spelling "alpha"
    w = World(p)
    first = re.search(r'<species\b[^>]*name="alfa".*?</species>', w.sbml, re.S).group(0)
    clone = first.replace('id="s_1_cytoplasm"', 'id="s_99_cytoplasm"').replace('metaid="m_s_1_cytoplasm"', 'metaid="m_s_99_cytoplasm"').replace('name="alfa"', 'name="alpha"')
    found = errs(OC.drawing_vs_sbml(w.dm, w.kept, w.geometry, w.sbml.replace(first, first + "\n" + clone, 1)))
    assert any(f["where"] == "molecule alfa" and "is 2 SBML species" in f["detail"] for f in found)


def test_drawing_vs_sbml_fails_for_a_species_that_is_no_drawn_entity(good):
    first = re.search(r'<species\b[^>]*name="alpha".*?</species>', good.sbml, re.S).group(0)
    clone = first.replace('id="s_1_cytoplasm"', 'id="s_99_cytoplasm"').replace('metaid="m_s_1_cytoplasm"', 'metaid="m_s_99_cytoplasm"').replace('name="alpha"', 'name="stranger"')
    found = errs(OC.drawing_vs_sbml(good.dm, good.kept, good.geometry, good.sbml.replace(first, first + "\n" + clone, 1)))
    assert any("'stranger'" in f["detail"] and "is no entity of the drawing" in f["detail"] for f in found)


def test_drawing_vs_sbml_fails_when_the_sbml_lacks_the_catalyst_the_drawing_shows():
    p = base()
    w = World(p)
    no_enz = copy.deepcopy(p)
    no_enz["processes"]["reactions"][0]["enzymes"] = []
    found = errs(OC.drawing_vs_sbml(w.dm, w.kept, w.geometry, sbml_of(no_enz)))
    assert any("catalyst 'Enz one' is a catalyst in the drawing but absent in the SBML" in f["detail"] for f in found)


def test_drawing_vs_sbml_fails_when_the_sbml_gives_a_molecule_another_role():
    p = base()
    w = World(p)
    swapped = copy.deepcopy(p)
    swapped["processes"]["reactions"][1].update(inputs=["gamma"], outputs=["beta"])  # the SBML has beta as a product of step 2, the drawing as its substrate
    found = errs(OC.drawing_vs_sbml(w.dm, w.kept, w.geometry, sbml_of(swapped)))
    assert any("substrate 'beta' is a substrate in the drawing but a product in the SBML" in f["detail"] for f in found)


def test_drawing_vs_sbml_fails_when_a_step_is_missing_on_either_side():
    p = base()
    w = World(p)
    short = copy.deepcopy(p)
    short["processes"]["reactions"].pop()
    found = errs(OC.drawing_vs_sbml(w.dm, w.kept, w.geometry, sbml_of(short)))
    assert any("the drawing has this reaction; the SBML has no reaction r_2" in f["detail"] for f in found)
    longer = World(short)
    found = errs(OC.drawing_vs_sbml(longer.dm, longer.kept, longer.geometry, w.sbml))
    assert any("the SBML has reaction 'beta to gamma' that the drawing does not draw" in f["detail"] for f in found)


def test_drawing_vs_sbml_fails_when_a_regulation_link_is_in_only_one():
    p = base()
    p["processes"]["interactions"] = [{"name": "Enz one activates Enz two", "entity_1": "Enz one", "entity_2": "Enz two", "relationship": "activation", "biological_state": "cyt"}]
    w = World(p)
    assert w.dm["processes"]["interactions"]  # drawn
    found = errs(OC.drawing_vs_sbml(w.dm, w.kept, w.geometry, sbml_of(base())))
    assert any(f["where"] == "regulation" and "1 regulation links drawn, 0 in the SBML" in f["detail"] for f in found)
    assert not errs([f for f in w.findings("drawing_vs_sbml") if f["where"] == "regulation"])


# ----------------------------------------------------------------------------------------------------------------------------- names

def test_names_pass_when_the_name_is_the_papers_name(good):
    assert errs(good.findings("names")) == []


def test_names_fail_when_a_displayed_name_is_not_the_papers_nor_a_synonym(monkeypatch):
    # OQ-50: the displayed name is the row's raw_name (the paper's), so a row with a raw_name can no longer display the database name.
    # The check still catches a model that shows a name no row of the entity carries: here the drawing model is made to show "gamma".
    p = base()
    p["entities"]["compounds"][2]["raw_name"] = "biotin"
    assert errs(OC.names(p)) == []  # was: an error, "gamma" (the database name) was displayed
    from t2pw.vision import drawing_model as DM
    real = DM.Ents._display

    def display(self):
        real(self)
        for rec in self.by_key.values():
            if rec["name"] == "biotin":
                rec["name"] = "gamma"
    monkeypatch.setattr(DM.Ents, "_display", display)
    found = errs(OC.names(p))
    assert len(found) == 1 and "'gamma'" in found[0]["detail"] and "database name, not the paper's" in found[0]["detail"]


def test_names_pass_when_the_mapped_record_carries_the_displayed_name():
    p = base()
    p["entities"]["compounds"][2]["raw_name"] = "biotin"
    p["entities"]["compounds"][2]["synonyms"] = ["gamma"]
    assert errs(OC.names(p)) == []


def test_names_pass_when_the_displayed_name_is_the_resolved_name_of_the_record_and_fail_when_it_is_not():
    p = base()
    p["entities"]["compounds"][2].update(raw_name="H2O", mapping_meta={"resolved_name": "gamma"})  # urea 'Water' for 'H2O'
    assert errs(OC.names(p)) == []
    p["entities"]["compounds"][2].update(raw_name="biotin", name="glycogen", mapping_meta={"resolved_name": "Biotin"})  # biotin 'glycogen': the record is Biotin
    # OQ-50: the paper's name "biotin" is what both outputs show; the wrong database name "glycogen" stays hover text / annotation only.
    # Was: an error naming 'glycogen' and 'Biotin'.
    assert errs(OC.names(p)) == []
    assert "biotin" in [e["name"] for e in from_payload(p, "x")[0]["entities"]["compounds"]]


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


def test_invariants_duplicate_transport_fails():
    p = base()
    dup = copy.deepcopy(p["processes"]["transports"][0])
    dup["name"] = "gamma export again"
    p["processes"]["transports"].append(dup)
    found = errs(OC.invariants(p), "invariants:duplicate_step")
    assert found and "gamma export" in found[0]["detail"] and "gamma export again" in found[0]["detail"] and "move 'gamma'" in found[0]["detail"]


def test_invariants_a_repeated_row_is_flagged():
    p = base()
    p["entities"]["compounds"].append(cmp_("alpha", "CHEBI:7777"))
    found = [f for f in OC.invariants(p) if f["check"] == "invariants:repeated_row"]
    assert found and "all named 'alpha'" in found[0]["detail"]
    assert not [f for f in OC.invariants(base()) if f["check"] == "invariants:repeated_row"]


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


def test_invariants_the_sbml_of_a_transport_between_one_place_fails():
    w = World(base())
    same = base()
    same["processes"]["transports"][0]["to_biological_state"] = "cyt"
    found = errs(OC.invariants(w.kept, w.dm, sbml_of(same)), "invariants:transport_same_place")
    assert any(f["where"].startswith("sbml t_") for f in found)


def test_invariants_transport_without_transporter_is_flagged(good):
    p = base()
    p["processes"]["transports"][0]["transporters"] = []
    assert [f for f in OC.invariants(p) if f["check"] == "invariants:transport_without_transporter"]
    assert not [f for f in good.findings("invariants") if f["check"] == "invariants:transport_without_transporter"]


def moved_step():
    p = base()
    p["processes"]["reactions"][1]["biological_state"] = "ext"  # beta is made in the cytoplasm, used in the extracellular space, nothing carries it
    return p


def test_invariants_a_molecule_made_in_one_place_and_used_in_another_without_transport_fails():
    found = errs(OC.invariants(moved_step()), "invariants:place_gap")
    assert found and "beta" in found[0]["where"]


def test_invariants_the_sbml_level_place_gap_is_found_when_the_sbml_says_so():
    w = World(base())
    found = errs(OC.invariants(w.kept, w.dm, sbml_of(moved_step())), "invariants:place_gap")
    assert any(f["where"] == "sbml molecule beta" for f in found)


def test_invariants_a_transport_closes_the_place_gap():
    p = moved_step()
    p["processes"]["transports"].append({"name": "beta move", "cargo": "beta", "from_biological_state": "cyt", "to_biological_state": "ext",
                                         "transporters": [{"protein": "Trans one", "biological_state": "cyt"}]})
    assert errs(OC.invariants(p), "invariants:place_gap") == []


def test_invariants_a_molecule_no_reaction_makes_and_an_export_from_its_place_are_no_gap():
    p = base()  # irinotecan: used in the liver, exported liver -> bile, made by nothing
    p["processes"]["transports"] = [{"name": "alpha export", "cargo": "alpha", "from_biological_state": "cyt", "to_biological_state": "ext",
                                     "transporters": [{"protein": "Trans one", "biological_state": "cyt"}]}]
    w = World(p)
    assert errs(OC.invariants(p, w.dm, w.sbml), "invariants:place_gap") == []


def test_invariants_a_transport_from_where_the_molecule_is_not_does_not_close_the_gap():
    p = moved_step()
    p["processes"]["transports"].append({"name": "beta wrong way", "cargo": "beta", "from_biological_state": "ext", "to_biological_state": "cyt",
                                         "transporters": [{"protein": "Trans one", "biological_state": "ext"}]})
    assert errs(OC.invariants(p), "invariants:place_gap")


def audit_state(place, evidence="no place is named here", **kw):
    p = base()
    p["biological_states"][1].update(subcellular_location=place, evidence=evidence,
                                     provenance_lineage=[{"stage": "audit_repair", "origin": "audit_modified", "support": "unsupported"}], **kw)
    return p


def test_invariants_a_place_nobody_states_fails():
    found = errs(OC.invariants(audit_state("vacuole")), "invariants:place_label")
    assert found and "vacuole" in found[0]["detail"]


def test_invariants_a_place_the_paper_or_another_states_evidence_names_passes():
    assert errs(OC.invariants(audit_state("vacuole"), paper_text="The metabolite is stored in the vacuole of the leaf."), "invariants:place_label") == []
    p = audit_state("vacuole")
    p["biological_states"][0]["evidence"] = "stored in the vacuole"
    assert errs(OC.invariants(p), "invariants:place_label") == []
    p = audit_state("vacuole")
    p["element_locations"]["compound_locations"][0]["evidence"] = "the vacuole holds it"
    assert errs(OC.invariants(p), "invariants:place_label") == []


def test_invariants_the_default_place_cell_stays_flagged_even_when_the_paper_says_cell():
    assert errs(OC.invariants(audit_state("cell"), paper_text="each cell holds the enzyme"), "invariants:place_label")


def test_invariants_a_place_marked_as_default_passes():
    p = audit_state("vacuole")
    p["biological_states"][1]["provenance_lineage"] = [{"stage": "audit_repair", "origin": "audit_modified", "support": "unsupported", "default": True}]
    assert errs(OC.invariants(p), "invariants:place_label") == []


def test_invariants_sbml_without_layout_fails(good):
    w = World(base(), layout=False)
    assert errs(w.findings("invariants"), "invariants:sbml_layout")
    assert not errs(good.findings("invariants"), "invariants:sbml_layout")


def test_invariants_broken_sbml_fails(good):
    broken = good.sbml.replace('compartment="', 'compartment="no_such_', 1)
    found = errs(OC.invariants(good.kept, good.dm, broken), "invariants:sbml_valid")
    assert found and "libsbml" in found[0]["detail"]


def test_invariants_libsbml_missing_is_not_validated_not_valid(good, monkeypatch):
    monkeypatch.setattr(OC, "_libsbml", lambda text: (None, "libsbml is not installed"))
    found = [f for f in good.findings("invariants") if f["check"] == "invariants:sbml_valid"]
    assert [f["severity"] for f in found] == ["info"] and "not installed" in found[0]["detail"] and "NOT validated" in found[0]["detail"]


def test_invariants_second_reader_passes_a_clean_sbml_and_fails_dangling_references_without_libsbml(good, monkeypatch):
    monkeypatch.setattr(OC, "_libsbml", lambda text: (None, "libsbml is not installed"))
    assert OC._sbml_structure(good.sbml) == []
    assert not errs(good.findings("invariants"), "invariants:sbml_structure")
    ghost = good.sbml.replace('species="', 'species="no_such_', 1)
    nocomp = good.sbml.replace('compartment="', 'compartment="no_such_', 1)
    for broken, word in ((ghost, "refers to species"), (nocomp, "does not exist")):
        found = errs(OC.invariants(good.kept, good.dm, broken), "invariants:sbml_structure")
        assert found and word in found[0]["detail"]
    assert OC._sbml_structure("<sbml") and "well-formed" in OC._sbml_structure("<sbml")[0]


def test_invariants_stoichiometry_none_stated_is_flagged(good):
    fs = [f for f in good.findings("invariants") if f["check"] == "invariants:stoichiometry_not_stated"]
    assert fs and fs[0]["severity"] == "warning" and "0 of" in fs[0]["detail"]


def test_invariants_near_duplicate_names_are_flagged_unless_they_are_two_known_molecules():
    q = base()
    q["entities"]["compounds"] += [cmp_("dethiobiotin", "CHEBI:2001"), {"name": "dethibiotin"}]  # a misspelling no row carries an id for
    assert [f for f in OC.invariants(q) if f["check"] == "invariants:near_duplicate_names"]
    r = base()
    r["entities"]["compounds"] += [cmp_("Adenosine diphosphate", "CHEBI:16761"), cmp_("Adenosine triphosphate", "CHEBI:15422")]
    assert not [f for f in OC.invariants(r) if f["check"] == "invariants:near_duplicate_names"]  # ADP and ATP
    assert not [f for f in OC.invariants(base()) if f["check"] == "invariants:near_duplicate_names"]


def test_invariants_an_unbalanced_step_is_reported_as_info_and_a_balanced_one_is_not():
    p = base()
    p["entities"]["compounds"][0]["formula"] = "C2H4O"
    p["entities"]["compounds"][1]["formula"] = "C2H6O"
    p["entities"]["compounds"][2]["formula"] = "C2H6O"
    found = [f for f in OC.invariants(p) if f["check"] == "invariants:unbalanced_step"]
    assert [f["where"] for f in found] == ["reaction #0 'alpha to beta'"] and found[0]["severity"] == "info" and '"H": 2' in found[0]["detail"]
    assert not [f for f in OC.invariants(base()) if f["check"] == "invariants:unbalanced_step"]


# -------------------------------------------------------------------------------------------------------------------------------- score

REF = {"slug": "tiny", "pathway_place": {"value": "cytoplasm", "basis": "stated"},
       "molecules": [{"name": "alpha", "chebi": ["CHEBI:1001"]}, {"name": "beta", "chebi": ["CHEBI:1002"]}, {"name": "gamma", "chebi": ["CHEBI:1003"]}],
       "steps": [{"id": "s1", "kind": "reaction", "stated": {"in": ["alpha"], "out": ["beta"], "enzymes": ["Enz one"], "transporters": [], "place": "cytoplasm"}},
                 {"id": "s2", "kind": "reaction", "stated": {"in": ["beta"], "out": ["gamma"], "enzymes": ["Enz two"], "transporters": [], "place": "cytoplasm"}},
                 {"id": "s3", "kind": "transport", "stated": {"cargo": ["gamma"], "transporters": ["Trans one"], "place": "extracellular space"}}],
       "regulation": [], "must_not_appear": ["glycogen"]}


def completed_ref(source="RHEA:12345", generic=False):
    ref = copy.deepcopy(REF)
    add = [{"name": "water", "chebi": "CHEBI:15377"}]
    ref["molecules"].append({"name": "water", "chebi": ["CHEBI:15377"]})
    ref["steps"][0]["complete"] = ({"source": source, "in": add, "out": []} if generic else
                                   {"source": source, "in": [{"name": "alpha", "chebi": "CHEBI:1001"}] + add, "out": [{"name": "beta", "chebi": "CHEBI:1002"}]})
    return ref


def with_water(p, label=None):
    p["entities"]["compounds"].append(cmp_("water", "CHEBI:15377"))
    p["processes"]["reactions"][0]["inputs"] = ["alpha", "water"]
    if label:
        p["processes"]["reactions"][0]["completion"] = label
    return p


def test_score_full_recall_and_nothing_wrong():
    s = OC.score(base(), REF)
    assert s["available"] and s["totals"]["stated_recall_pct"] == 100.0 and s["totals"]["stated_wrong"] == 0
    assert s["completion"]["counts"]["missing"] == 0 and s["completion"]["wrongly_added"] == [] and s["must_not_appear"]["hits"] == []
    assert s["totals"]["completion_ok"] == s["totals"]["completion_steps"] == 3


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


def test_score_a_step_that_completes_nothing_is_not_ok_when_the_reference_has_a_completion():
    s = OC.score(base(), completed_ref())
    one = s["completion"]["steps"][0]
    assert one["status"] == "incomplete" and s["completion"]["counts"]["incomplete"] == 1
    assert s["totals"]["completion_ok"] == s["totals"]["completion_steps"] - 1  # a pipeline that completes nothing does not score 100%


def test_score_a_step_labelled_not_anchored_is_ok():
    p = base()
    p["processes"]["reactions"][0]["completion"] = {"source": "none", "reason": "no record"}
    s = OC.score(p, completed_ref())
    assert s["completion"]["steps"][0]["status"] == "not_anchored" and s["totals"]["completion_ok"] == s["totals"]["completion_steps"]


def test_score_the_right_completion_equals_and_a_wrong_added_participant_is_counted():
    s = OC.score(with_water(base()), completed_ref())
    assert s["completion"]["steps"][0]["status"] == "equals" and s["completion"]["wrongly_added"] == []
    p = with_water(base())
    p["entities"]["compounds"].append(cmp_("intruder", "CHEBI:9999"))
    p["processes"]["reactions"][0]["inputs"].append("intruder")
    s = OC.score(p, completed_ref())
    assert s["completion"]["steps"][0]["status"] == "wrong" and any(x["participant"] == "intruder" for x in s["completion"]["wrongly_added"])


def test_score_a_correct_completion_against_a_generic_record_is_equals_not_partial():
    ref = completed_ref("RHEA:12345 (generic)", generic=True)  # the generic record lists only the concrete molecules it adds
    assert OC.score(with_water(base()), ref)["completion"]["steps"][0]["status"] == "equals"
    assert OC.score(base(), ref)["completion"]["steps"][0]["status"] == "incomplete"  # adds nothing, says nothing
    p = base()
    p["processes"]["reactions"][0]["completion"] = {"source": "none"}
    assert OC.score(p, ref)["completion"]["steps"][0]["status"] == "not_anchored"
    p = with_water(base())
    p["entities"]["compounds"].append(cmp_("an alcohol", "CHEBI:30879"))
    p["processes"]["reactions"][0]["outputs"].append("an alcohol")  # a class placeholder the brief says is not added
    assert OC.score(p, ref)["completion"]["steps"][0]["status"] == "wrong"


def test_score_an_unverified_completion_is_not_compared():
    ref = completed_ref("unverified")
    assert OC.score(base(), ref)["completion"]["steps"][0]["status"] == "equals"


def test_score_an_invented_regulation_link_is_wrong_when_the_reference_lists_none():
    p = base()
    p["processes"]["interactions"] = [{"name": "Enz one inhibits Enz two", "entity_1": "Enz one", "entity_2": "Enz two", "relationship": "inhibition", "biological_state": "cyt"}]
    s = OC.score(p, REF)
    assert s["stated"]["regulation"]["total"] == 0 and s["stated"]["regulation"]["wrong"] == ["Enz one -> Enz two"] and s["totals"]["stated_wrong"] >= 1


def test_score_a_place_and_a_transporter_the_reference_does_not_list_are_wrong():
    ref = copy.deepcopy(REF)
    ref["steps"][2]["stated"]["transporters"] = []
    ref["steps"][2]["stated"]["place"] = None
    ref["steps"][0]["stated"]["place"] = ref["steps"][1]["stated"]["place"] = None
    ref["pathway_place"] = {"value": None, "basis": "not stated"}
    s = OC.score(base(), ref)
    assert s["stated"]["transporters"]["wrong"] == ["Trans one"] and s["stated"]["places"]["wrong"]


def test_score_a_chebi_given_as_a_string_is_one_id_not_characters():
    ref = copy.deepcopy(REF)
    for m in ref["molecules"]:
        m["chebi"] = m["chebi"][0]  # "CHEBI:1001", not ["CHEBI:1001"]
        m["aka"] = m["name"] + " aka"
    s = OC.score(base(), ref)
    assert s["stated"]["participants"]["recall_pct"] == 100.0 and s["stated"]["participants"]["wrong"] == []
    assert OC._as_list("CHEBI:1") == ["CHEBI:1"] and OC._as_list(None) == [] and OC._as_list(["a", 3]) == ["a"]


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
        r = OC.run_all(good.payload, good.kept, good.dm, good.rep, good.svgs, good.geometry, good.sbml, REF, "paper text")
        return json.dumps({"findings": r["findings"], "counts": r["counts"], "meta": r["meta"], "score": r["score"]}, sort_keys=True)
    assert once() == once()


def test_run_all_orders_and_dedupes_findings():
    f = [OC._f("b", "warning", "x", "d"), OC._f("a", "error", "y", "e"), OC._f("b", "warning", "x", "d")]
    assert OC.finalize(f) == [OC._f("a", "error", "y", "e"), OC._f("b", "warning", "x", "d")]


def test_svg_views_picks_the_view_that_draws_the_regulation_links():
    two = '<svg xmlns="http://www.w3.org/2000/svg" data-reg-default="%s"><g class="view-core" id="c"/><g class="view-full" id="f"/></svg>'
    assert OC._svg_views(two % "shown")[1].get("id") == "c"
    assert OC._svg_views(two % "hidden")[1].get("id") == "f"
    one = '<svg xmlns="http://www.w3.org/2000/svg"><g class="view-core" id="c"/></svg>'
    assert OC._svg_views(one)[1].get("id") == "c"
    assert OC._svg_views("<svg")[1] is None


# ------------------------------------------------------------------------------------------------------------ review 2 (fix round 2)

def with_unrelated_link(target):
    p = with_modifier("activator")
    p["processes"]["interactions"] = [{"name": "Regulator one activates %s" % target, "entity_1": "Regulator one", "entity_2": target,
                                       "relationship": "activation", "biological_state": "cyt"}]
    return p


def test_model_vs_drawing_a_link_to_another_target_does_not_count_as_drawing_the_modifier():
    w = World(with_unrelated_link("Enz two"))  # the modifier belongs to reaction 0 (Enz one); its link ends at Enz two
    found = [f for f in errs(w.findings("model_vs_drawing")) if "activator 'Regulator one' is stated on the step" in f["detail"]]
    if any(x.get("regulators") for x in w.dm["processes"]["reactions"]):  # a renderer that draws regulators on the step (OQ-13): then the step shows it
        assert not found
    else:  # the base renderer drops the step's regulation: the unrelated link must not hide that
        assert found


def test_model_vs_drawing_a_link_that_ends_at_the_steps_enzyme_counts_as_drawing_the_modifier():
    w = World(with_unrelated_link("Enz one"))
    assert not [f for f in errs(w.findings("model_vs_drawing")) if "activator 'Regulator one' is stated on the step" in f["detail"]]


def test_drawing_vs_sbml_regulation_effect_must_match():
    a = base()
    a["processes"]["interactions"] = [{"name": "Enz one acts on Enz two", "entity_1": "Enz one", "entity_2": "Enz two", "relationship": "activation", "biological_state": "cyt"}]
    b = copy.deepcopy(a)
    b["processes"]["interactions"][0]["relationship"] = "inhibition"
    wa = World(a)
    assert not [f for f in OC.drawing_vs_sbml(wa.dm, wa.kept, wa.geometry, wa.sbml) if f["where"] == "regulation"]
    flipped = [f for f in OC.drawing_vs_sbml(wa.dm, wa.kept, wa.geometry, sbml_of(b)) if f["where"] == "regulation"]
    assert flipped and "activation" in flipped[0]["detail"] and "inhibition" in flipped[0]["detail"]


def refined_cycle():
    u = base()
    u["biological_states"] = [state("mm hep", "mitochondrial matrix", cell_type="hepatocyte"), state("mm", "mitochondrial matrix"), state("ext", "extracellular space")]
    u["processes"]["reactions"] = [dict(u["processes"]["reactions"][0], biological_state="mm hep"),
                                   dict(u["processes"]["reactions"][0], biological_state="mm", name="again")]
    u["processes"]["transports"] = []
    u["element_locations"] = {}
    return u


def test_invariants_a_copy_in_the_same_place_without_its_cell_type_is_a_duplicate_step():
    found = [f for f in errs(OC.invariants(refined_cycle()), "invariants:duplicate_step") if "cell type" in f["detail"]]
    assert found and "#0" in found[0]["detail"] and "#1" in found[0]["detail"]
    other = refined_cycle()
    other["biological_states"][1]["cell_type"] = "macrophage"  # two different cell types: two places, no duplicate
    assert not [f for f in errs(OC.invariants(other), "invariants:duplicate_step") if "cell type" in f["detail"]]


def test_score_places_fold_mitochondria_and_mitochondrial():
    r = base()
    r["biological_states"][0]["subcellular_location"] = "mitochondrial matrix"
    ref = copy.deepcopy(REF)
    ref["steps"][0]["stated"]["place"] = ref["steps"][1]["stated"]["place"] = "mitochondria"
    ref["pathway_place"] = {"value": None, "basis": "not stated"}
    assert OC.score(r, ref)["stated"]["places"]["found"] >= 1 and "mitochondria" not in OC.score(r, ref)["stated"]["places"]["missing"]


def abbreviated_ref():
    ref = copy.deepcopy(REF)
    ref["molecules"] = [{"name": "alpha", "aka": ["AL", "alpha"], "chebi": ["CHEBI:1001"]}, {"name": "beta", "aka": ["BE"], "chebi": ["CHEBI:1002"]},
                        {"name": "gamma", "aka": ["GA"], "chebi": ["CHEBI:1003"]}]
    short = {"alpha": "AL", "beta": "BE", "gamma": "GA"}
    for s in ref["steps"]:
        for k in ("in", "out", "cargo"):
            if k in s["stated"]:
                s["stated"][k] = ["%s (%s)" % (n, short[n]) for n in s["stated"][k]]
    return ref


def test_score_a_stated_name_with_an_abbreviation_resolves_through_the_molecules_list():
    s = OC.score(base(), abbreviated_ref())
    assert s["totals"]["stated_recall_pct"] == 100.0 and s["completion"]["counts"]["missing"] == 0 and s["reference_problems"] == []
    assert s["stated"]["participants"]["wrong"] == []


def test_score_a_stated_name_that_matches_no_molecule_is_a_reference_problem_not_a_new_molecule():
    ref = copy.deepcopy(REF)
    ref["steps"][0]["stated"]["in"] = ["2 alpha"]  # a note written into a name
    s = OC.score(base(), ref)
    assert s["reference_problems"] == [{"step": "s1", "field": "in", "name": "2 alpha", "problem": "matches no name or aka of any entry of `molecules`"}]
    assert s["totals"]["reference_problems"] == 1
    assert "2 alpha" not in s["stated"]["participants"]["missing"]  # never scored as a molecule of its own


def test_score_a_complex_wrapped_enzyme_is_found_by_its_component_name():
    q = base()
    q["entities"]["protein_complexes"] = [{"name": "Enzyme one complex long name", "components": [{"name": "Enz one", "gene_name": "ENZ1"}]}]
    q["processes"]["reactions"][0]["enzymes"] = [{"entity": "Enzyme one complex long name", "entity_type": "protein_complex", "role": "catalyst"}]
    s = OC.score(q, REF)
    assert "Enz one" not in s["stated"]["enzymes"]["missing"] and s["stated"]["enzymes"]["wrong"] == []


def test_invariants_a_copy_without_its_cell_type_that_differs_only_by_a_cofactor_is_a_warning():
    u = refined_cycle()
    u["entities"]["compounds"].append(cmp_("water", "CHEBI:15377"))
    u["processes"]["reactions"][1]["inputs"] = ["alpha", "water"]
    fs = OC.invariants(u)
    found = [f for f in fs if f["check"] == "invariants:duplicate_step_main" and "cell type" in f["detail"]]
    assert [f["severity"] for f in found] == ["warning"]
    assert not [f for f in fs if f["check"] == "invariants:duplicate_step" and "cell type" in f["detail"]]  # not the same substrates: not an error


def test_drawing_vs_sbml_regulation_effect_is_read_from_the_relationship_text_too():
    a = base()
    a["processes"]["interactions"] = [{"name": "Enz one acts on Enz two", "entity_1": "Enz one", "entity_2": "Enz two", "relationship": "allosteric activation", "biological_state": "cyt"}]
    w = World(a)  # the exporter writes kind "other_unsigned" for this relationship (real urea_cycle data): the same effect, no finding
    assert not [f for f in OC.drawing_vs_sbml(w.dm, w.kept, w.geometry, w.sbml) if f["where"] == "regulation"]
    assert OC.sbml_facts(w.sbml)["interactions"][0]["relationship"] == "allosteric activation"


def test_score_molecule_names_fold_pyrophosphate_and_diphosphate():
    m = OC._Mols([{"name": "dimethylallyl diphosphate", "aka": ["DMAPP"], "chebi": ["CHEBI:57623"]}])
    assert m.find(["dimethylallyl pyrophosphate"]) == 0 and m.resolve("2-methylallyl pyrophosphate (DMAPP)") == 0
    assert m.resolve("farnesyl pyrophosphate") is None


# ------------------------------------------------------------------------------------------------------------ review 3 (fix round 3): score

def status_of(s, sid):
    return next(x for x in s["completion"]["steps"] if x["id"] == sid)["status"]


def test_score_the_reverse_of_a_stated_reaction_is_missing_not_a_candidate():
    ref = copy.deepcopy(REF)  # the payload makes alpha -> beta; the reference states beta -> alpha
    ref["steps"].append({"id": "s4", "kind": "reaction", "stated": {"in": ["beta"], "out": ["alpha"], "enzymes": ["Enz one"], "transporters": [], "place": "cytoplasm"}})
    s = OC.score(base(), ref)
    assert status_of(s, "s4") == "missing" and s["completion"]["wrongly_added"] == []
    ref["steps"][-1]["stated"]["reversible"] = True  # the paper says the step is reversible: the same payload step is the step
    assert status_of(OC.score(base(), ref), "s4") != "missing"


def test_score_an_export_is_not_the_import():
    ref = copy.deepcopy(REF)  # the payload exports gamma cytoplasm -> extracellular space
    ref["steps"][2]["stated"]["place"] = "extracellular space -> cytoplasm"
    assert status_of(OC.score(base(), ref), "s3") == "missing"
    ref["steps"][2]["stated"]["place"] = "cytoplasm -> extracellular space"
    assert status_of(OC.score(base(), ref), "s3") == "equals"


def test_score_a_payload_that_places_everything_in_cell_cannot_reach_full_place_recall():
    p = base()
    for st_ in p["biological_states"]:
        st_["subcellular_location"] = "cell"
    ref = copy.deepcopy(REF)
    ref["steps"][0]["stated"]["place"] = "cell"  # a reference place that contains 'cell', as biotin's
    s = OC.score(p, ref)
    assert s["stated"]["places"]["found"] == 0 and s["stated"]["places"]["recall_pct"] == 0.0
    assert OC.score(base(), REF)["stated"]["places"]["recall_pct"] == 100.0


def test_places_a_reference_string_is_several_places_and_cell_is_never_a_match():
    assert OC._split_places("environment -> cell") == ["environment", "cell"]
    assert OC._split_places("cytoplasm (biosynthesis); cell membrane and environment (transport)") == ["cytoplasm", "cell membrane", "environment"]
    assert not OC._place_eq("cell", "cell") and not OC._place_eq("cytoplasm", "cell") and not OC._place_eq("cytoplasm", "location unknown")
    assert OC._place_eq("cell", "cytosol (hepatocyte)") and OC._place_eq("mitochondria", "mitochondrial matrix (hepatocyte)")
    assert not OC._place_eq("mitochondrial matrix", "mitochondria")  # a payload place may be more specific than the reference, never less


def test_score_secondary_steps_are_scored_and_keep_their_tier():
    ref = copy.deepcopy(REF)
    ref["secondary_steps"] = [ref["steps"].pop(1) | {"tier": "branch"}]
    s = OC.score(base(), ref)
    one = next(x for x in s["completion"]["steps"] if x["id"] == "s2")
    assert one["tier"] == "branch" and one["status"] != "missing"
    assert s["stated"]["enzymes"]["missing"] == [] and s["stated"]["participants"]["wrong"] == []  # Enz two and gamma are stated by the secondary step
    assert not [x for x in s["reference_problems"] if x["field"] == "secondary_steps"]
    ref["secondary_steps"][0].pop("tier")
    assert next(x for x in OC.score(base(), ref)["completion"]["steps"] if x["id"] == "s2")["tier"] == "secondary"


def test_score_stated_cofactors_are_stated_participants():
    ref = copy.deepcopy(REF)
    ref["molecules"].append({"name": "water", "chebi": ["CHEBI:15377"]})
    p = with_water(base())
    assert "water" in OC.score(p, ref)["stated"]["participants"]["wrong"]
    ref["steps"][0]["stated"]["cofactors"] = ["water"]
    s = OC.score(p, ref)
    assert "water" not in s["stated"]["participants"]["wrong"] and s["reference_problems"] == []


def reg_payload():
    p = base()
    p["entities"]["proteins"].append({"name": "Regulator one"})
    p["processes"]["interactions"] = [{"name": "R1 inhibits %s" % t, "entity_1": "Regulator one", "entity_2": t, "relationship": "inhibition", "biological_state": "cyt"} for t in ("Enz one", "Enz two")]
    return p


def test_score_a_regulation_target_resolves_through_the_enzymes_of_its_step_and_every_link_counts():
    ref = copy.deepcopy(REF)
    ref["steps"][0]["stated"]["enzymes"] = ["Enz one", "Enz two"]
    ref["regulation"] = [{"regulator": "Regulator one", "target": "the enzyme group", "target_step": "s1", "effect": "inhibition"}]
    r = OC.score(reg_payload(), ref)["stated"]["regulation"]
    assert r["found"] == 1 and r["missing"] == [] and r["wrong"] == []  # both drawn links are the reference link: no break after the first
    ref["regulation"][0].pop("target_step")
    assert OC.score(reg_payload(), ref)["stated"]["regulation"]["missing"] == ["Regulator one -> the enzyme group"]


def test_score_a_parenthesised_list_in_a_name_answers_to_each_member():
    v = OC._name_variants("NOS (nNOS, iNOS, eNOS)")
    assert {"nnos", "inos", "enos", "nos"} <= v
    assert {"cyp3a4", "cyp3a5"} <= OC._name_variants("CYP3A4 and CYP3A5")


def test_score_keys_the_score_does_not_read_are_reference_problems():
    ref = copy.deepcopy(REF)
    ref["new_section"] = [1]
    ref["steps"][0]["stated"]["novel_field"] = "x"
    ref["steps"][0]["stated"]["stoichiometry"] = {"alpha": 1}  # known, not scored: not a problem
    s = OC.score(base(), ref)
    assert {(x["step"], x["field"]) for x in s["reference_problems"]} == {("(top level)", "new_section"), ("s1", "novel_field")}
    assert s["totals"]["reference_problems"] == 2 and s["reference_not_scored"] == ["stoichiometry (1)"]


def test_score_a_step_whose_names_resolve_to_nothing_is_a_reference_problem_not_missing_and_not_counted():
    ref = copy.deepcopy(REF)
    ref["steps"][0]["stated"]["in"] = ["gamma in the cytosol"]
    ref["steps"][0]["stated"]["out"] = ["delta in the lumen"]
    s = OC.score(base(), ref)
    assert status_of(s, "s1") == "reference_problem" and s["completion"]["counts"]["reference_problem"] == 1
    assert s["completion"]["counts"]["missing"] == 0 and s["totals"]["completion_steps"] == 2


def test_score_a_lumped_payload_step_is_not_accused_of_the_groups_other_molecules():
    ref = copy.deepcopy(REF)
    ref["steps"] = ref["steps"][:2]
    ref["steps"][1]["stated"]["in"] = ["beta"]
    for s_ in ref["steps"]:
        s_["lumped_group"] = "G"  # one paper sentence, two reference steps
    p = base()
    p["processes"]["reactions"] = [dict(p["processes"]["reactions"][0], outputs=["beta", "gamma"])]  # alpha -> beta + gamma, the paper's net
    s = OC.score(p, ref)
    assert s["completion"]["wrongly_added"] == [] and "wrong" not in {x["status"] for x in s["completion"]["steps"]}
    for s_ in ref["steps"]:
        del s_["lumped_group"]
    assert [x["participant"] for x in OC.score(p, ref)["completion"]["wrongly_added"]] == ["gamma"]  # the same payload, no group: an addition


def test_score_a_step_equal_to_the_records_own_sides_is_a_candidate_and_equals():
    ref = completed_ref()
    ref["steps"] = [ref["steps"][1]]
    ref["steps"][0]["stated"]["in"] = ["alpha"]  # the paper's net substrate; the record's is beta
    ref["steps"][0]["complete"] = {"source": "RHEA:1", "in": [{"name": "beta", "chebi": "CHEBI:1002"}], "out": [{"name": "gamma", "chebi": "CHEBI:1003"}]}
    st = OC.score(base(), ref)["completion"]["steps"][0]
    assert st["status"] == "equals" and st["matches"][0]["payload_step"].startswith("#1 ")


def test_score_carries_no_provisional_label():  # OQ-00c: the OQ-00b reference is merged, the label is gone
    assert "provisional" not in OC.score(base(), REF)
