"""OQ-00c: the check kit's follow-ups. One test per behaviour that OQ-00c changed; each fails on the OQ-00a code and passes on this one,
except the two marked "(guard)" which pin a behaviour that must stay.

(A) the merged OQ-00b reference format: list-valued ``target_step`` and ``stated.place``, ``implied``, ``complete_parts``, ``proteins[].aka``;
(B) review 4's findings 1 to 6 and 8; (C) anchor-aware invariants (PLAN 8.5, 8.6); (D) no provisional label.

Hand-made payloads and references, offline, no database, no network, no LLM.
"""
from __future__ import annotations

import copy
import re

import pytest

from t2pw.vision.checks import output_checks as OC


def state(name, place, **kw):
    return dict({"name": name, "species": "Homo sapiens", "subcellular_location": place}, **kw)


def cmp_(name, chebi, **kw):
    return dict({"name": name, "raw_name": name, "chebi_id": chebi, "db_status": "matched"}, **kw)


def base():
    """alpha -> beta (Enz one), beta -> gamma (Enz two), both in the cytoplasm; gamma moves cytoplasm -> extracellular space (Trans one)."""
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


REF = {"slug": "tiny", "pathway_place": {"value": "cytoplasm", "basis": "stated"},
       "molecules": [{"name": "alpha", "chebi": ["CHEBI:1001"]}, {"name": "beta", "chebi": ["CHEBI:1002"]}, {"name": "gamma", "chebi": ["CHEBI:1003"]}],
       "steps": [{"id": "s1", "kind": "reaction", "stated": {"in": ["alpha"], "out": ["beta"], "enzymes": ["Enz one"], "transporters": [], "place": "cytoplasm"}},
                 {"id": "s2", "kind": "reaction", "stated": {"in": ["beta"], "out": ["gamma"], "enzymes": ["Enz two"], "transporters": [], "place": "cytoplasm"}},
                 {"id": "s3", "kind": "transport", "stated": {"cargo": ["gamma"], "transporters": ["Trans one"], "place": "extracellular space"}}],
       "regulation": [], "must_not_appear": []}


def ref():
    return copy.deepcopy(REF)


def status_of(s, sid):
    return next(x for x in s["completion"]["steps"] if x["id"] == sid)["status"]


def step_of(s, sid):
    return next(x for x in s["completion"]["steps"] if x["id"] == sid)


def add_mol(p, name, chebi, **kw):
    p["entities"]["compounds"].append(cmp_(name, chebi, **kw))


# ------------------------------------------------------------------------------------------------------------ (A) the merged reference format

def test_a_a_list_valued_target_step_is_the_union_of_the_enzymes_of_its_steps():
    p = base()
    p["entities"]["proteins"].append({"name": "Regulator one"})
    p["processes"]["interactions"] = [{"name": "R1 inhibits %s" % t, "entity_1": "Regulator one", "entity_2": t, "relationship": "inhibition", "biological_state": "cyt"}
                                      for t in ("Enz one", "Enz two")]
    r = ref()
    r["regulation"] = [{"regulator": "Regulator one", "target": "the enzymes of the first two steps", "target_step": ["s1", "s2"], "effect": "inhibition"}]
    reg = OC.score(p, r)["stated"]["regulation"]  # on the OQ-00a code: TypeError, unhashable type 'list'
    assert reg["found"] == 1 and reg["missing"] == [] and reg["wrong"] == []  # both drawn links are the one reference link
    r["regulation"][0]["target_step"] = ["s2"]
    assert OC.score(p, r)["stated"]["regulation"]["wrong"] == ["Regulator one -> Enz one"]  # a target is the enzymes of ITS steps only


def test_a_a_list_valued_place_is_a_list_of_places():
    r = ref()
    r["steps"][0]["stated"]["place"] = ["cytoplasm", "extracellular space"]
    pl = OC.score(base(), r)["stated"]["places"]
    assert pl["total"] == 2 and pl["found"] == 2 and pl["missing"] == [] and pl["wrong"] == []  # OQ-00a read the list as the text "['cytoplasm', ...]"
    r["steps"][0]["stated"]["place"] = ["cytoplasm", "nucleus"]
    assert OC.score(base(), r)["stated"]["places"]["missing"] == ["nucleus"]
    assert OC._place_texts(None) == [] and OC._place_texts("a") == ["a"] and OC._place_texts(["a", None, " b "]) == ["a", "b"]


def test_a_implied_names_are_neither_a_recall_target_nor_wrong_and_they_identify_the_step():
    r = ref()
    r["steps"][0]["stated"]["in"] = []  # the paper names no substrate for the arrow; the sentence order implies alpha
    r["steps"][0]["implied"] = {"in": ["alpha"]}
    s = OC.score(base(), r)
    assert s["stated"]["participants"]["wrong"] == [] and "alpha" not in s["stated"]["participants"]["missing"]
    assert s["stated"]["participants"]["total"] == 2  # beta, gamma: alpha is no recall target (it is stated by no step)
    assert status_of(s, "s1") == "equals" and s["completion"]["wrongly_added"] == [] and s["reference_problems"] == []
    r["steps"][0]["implied"] = {"in": ["alpha"], "enzymes": ["Enz three"]}
    p = base()
    p["entities"]["proteins"].append({"name": "Enz three"})
    p["processes"]["reactions"][0]["enzymes"] = ["Enz one", "Enz three"]
    e = OC.score(p, r)["stated"]["enzymes"]
    assert e["wrong"] == [] and e["total"] == 2  # an implied enzyme is no wrong item, and no recall target


def test_a_an_unresolved_implied_name_is_a_reference_problem():
    r = ref()
    r["steps"][0]["implied"] = {"in": ["alpha in the liver"]}
    s = OC.score(base(), r)
    assert [(x["step"], x["field"]) for x in s["reference_problems"]] == [("s1", "implied.in")]


def complete_parts_ref():
    """One stated step alpha -> gamma, covered by two records: alpha + water -> beta, then beta -> gamma + phosphate (beta is the intermediate)."""
    r = ref()
    r["molecules"] += [{"name": "water", "chebi": ["CHEBI:15377"]}, {"name": "phosphate", "chebi": ["CHEBI:43474"]}]
    r["steps"] = [{"id": "t1", "kind": "reaction", "stated": {"in": ["alpha"], "out": ["gamma"], "enzymes": ["Enz one"], "transporters": [], "place": "cytoplasm"},
                   "complete": {"source": "unverified", "in": [], "out": []},
                   "complete_parts": [{"source": "RHEA:1", "in": [{"name": "alpha", "chebi": "CHEBI:1001"}, {"name": "water", "chebi": "CHEBI:15377"}],
                                       "out": [{"name": "beta", "chebi": "CHEBI:1002"}]},
                                      {"source": "RHEA:2", "in": [{"name": "beta", "chebi": "CHEBI:1002"}],
                                       "out": [{"name": "gamma", "chebi": "CHEBI:1003"}, {"name": "phosphate", "chebi": "CHEBI:43474"}]}]}]
    return r


def lumped_payload(*extra):
    p = base()
    add_mol(p, "water", "CHEBI:15377")
    add_mol(p, "phosphate", "CHEBI:43474")
    for n in extra:
        add_mol(p, n, "CHEBI:9%s" % len(n))
    p["processes"]["reactions"] = [{"name": "alpha to gamma", "inputs": ["alpha", "water"], "outputs": ["gamma", "phosphate"], "enzymes": ["Enz one"], "biological_state": "cyt"}]
    p["processes"]["transports"] = []
    return p


def test_a_complete_parts_the_union_of_the_records_is_the_completion():
    s = OC.score(lumped_payload(), complete_parts_ref())  # OQ-00a: 'unverified' and no molecules, so water and phosphate were wrong additions
    assert status_of(s, "t1") == "equals" and s["completion"]["wrongly_added"] == [] and s["completion"]["counts"]["wrong"] == 0
    assert step_of(s, "t1")["complete_source"] == "RHEA:1 + RHEA:2"
    p = lumped_payload("intruder")
    p["processes"]["reactions"][0]["outputs"].append("intruder")
    assert [x["participant"] for x in OC.score(p, complete_parts_ref())["completion"]["wrongly_added"]] == ["intruder"]
    q = lumped_payload()
    q["processes"]["reactions"][0]["inputs"] = ["alpha"]  # adds nothing the paper did not state, and does not say so
    q["processes"]["reactions"][0]["outputs"] = ["gamma"]
    assert status_of(OC.score(q, complete_parts_ref()), "t1") == "incomplete"
    assert OC.score(lumped_payload(), complete_parts_ref())["reference_problems"] == []


def test_a_proteins_aka_name_an_enzyme_a_transporter_and_a_regulator_case_insensitively():
    r = ref()
    r["steps"][0]["stated"]["enzymes"] = ["Reference enzyme one"]
    r["steps"][2]["stated"]["transporters"] = ["Reference transporter"]
    r["proteins"] = [{"name": "Reference enzyme one", "role": "enzyme", "aka": ["ENZ ONE"]}, {"name": "Reference transporter", "role": "transporter", "aka": ["trans one"]}]
    s = OC.score(base(), r)["stated"]
    assert s["enzymes"]["missing"] == [] and s["enzymes"]["wrong"] == [] and s["transporters"]["missing"] == [] and s["transporters"]["wrong"] == []
    del r["proteins"]
    s = OC.score(base(), r)["stated"]  # without the aka the same payload is missing both and carries two wrong ones
    assert s["enzymes"]["missing"] == ["Reference enzyme one"] and s["enzymes"]["wrong"] == ["Enz one"] and s["transporters"]["missing"] == ["Reference transporter"]
    p = base()
    p["entities"]["proteins"].append({"name": "Regulator one"})
    p["processes"]["interactions"] = [{"name": "R inhibits", "entity_1": "Regulator one", "entity_2": "Enz one", "relationship": "inhibition", "biological_state": "cyt"}]
    r["proteins"] = [{"name": "Reference regulator", "role": "regulation", "aka": ["regulator ONE"]}]
    r["regulation"] = [{"regulator": "Reference regulator", "target": "Enz one", "target_step": ["s1"], "effect": "inhibition"}]
    assert OC.score(p, r)["stated"]["regulation"]["found"] == 1


def test_a_every_key_of_the_merged_format_is_read_or_known_and_a_real_unknown_key_is_still_named():
    p = base()
    r = complete_parts_ref()
    r["steps"][0]["implied"] = {"in": ["alpha"]}
    r["steps"][0]["basis"] = "figure legend only"
    r["steps"][0]["quotes_extra"] = ["x"]
    r["steps"][0]["tier"] = "core"
    r["proteins"] = [{"name": "Enz one", "role": "enzyme", "aka": ["E1"]}]
    r["non_proteins"], r["non_molecules"], r["notes"], r["not_stated"], r["mentioned_not_placed"], r["text_limit"] = [], [], "n", [], [], "t"
    r["regulation"] = [{"regulator": "Enz one", "target": "Enz two", "target_step": ["t1"], "effect": "control", "note": "n", "quotes_extra": [], "tier": "x", "quote": "q"}]
    assert OC.score(p, r)["reference_problems"] == []  # on the OQ-00a code: implied, complete_parts, basis, proteins, non_proteins, non_molecules, note, quotes_extra
    r["steps"][0]["brand_new"] = 1
    r["steps"][0]["implied"]["novel"] = ["x"]
    r["proteins"][0]["colour"] = "red"
    r["regulation"][0]["flavour"] = "x"
    got = {(x["step"], x["field"]) for x in OC.score(p, r)["reference_problems"]}
    assert got == {("t1", "brand_new"), ("t1", "novel"), ("proteins 0", "colour"), ("regulation 0", "flavour")}


# --------------------------------------------------------------------------------------------------------------------- (B) review 4, findings

def test_b1_a_stated_cofactor_with_no_molecules_entry_is_named_not_scored():
    r = ref()
    r["steps"][0]["stated"]["cofactors"] = ["delta"]  # the paper states it; the reference forgot its `molecules` entry
    p = base()
    add_mol(p, "delta", "CHEBI:1004")
    p["processes"]["reactions"][0]["inputs"] = ["alpha", "delta"]
    s = OC.score(p, r)
    assert [(x["step"], x["field"], x["name"]) for x in s["reference_problems"]] == [("s1", "cofactors", "delta")]
    assert s["stated"]["participants"]["wrong"] == [] and s["completion"]["wrongly_added"] == [] and s["totals"]["stated_wrong"] == 0
    assert status_of(s, "s1") == "equals"  # the molecule is the reference's defect, so the step is not accused
    q = copy.deepcopy(p)  # a molecule the reference does NOT name stays wrong
    add_mol(q, "intruder", "CHEBI:9999")
    q["processes"]["reactions"][0]["inputs"].append("intruder")
    s = OC.score(q, r)
    assert s["stated"]["participants"]["wrong"] == ["intruder"] and [x["participant"] for x in s["completion"]["wrongly_added"]] == ["intruder"]


def test_b2_a_step_in_another_place_or_with_another_enzyme_is_not_the_reference_step():
    p = base()
    p["processes"]["reactions"][0]["biological_state"] = "ext"  # probe_b 1: s1 moved into the extracellular state
    s = OC.score(p, ref())
    assert status_of(s, "s1") == "missing" and "place" in step_of(s, "s1")["rejected"][0]["reason"]  # OQ-00a: equals
    assert any(x.startswith("#0 (reaction): s1: place") for x in s["stated"]["step_fit"]["wrong"]) and s["totals"]["stated_wrong"] >= 1
    q = base()
    q["processes"]["reactions"][0]["enzymes"] = ["Enz two"]  # probe_b 2: s1 given the other step's enzyme
    s = OC.score(q, ref())
    assert status_of(s, "s1") == "missing" and "enzyme" in step_of(s, "s1")["rejected"][0]["reason"] and status_of(s, "s2") == "equals"
    assert any("s1: enzyme" in x for x in s["stated"]["step_fit"]["wrong"])
    ok = OC.score(base(), ref())
    assert status_of(ok, "s1") == "equals" and ok["stated"]["step_fit"]["wrong"] == []


def test_b2_a_step_that_one_reference_step_accepts_is_not_wrong_for_the_one_that_refuses_it():
    r = ref()  # two reference steps with one chemistry: the payload's step is the first one's, and the second one is missing
    r["steps"].append({"id": "s4", "kind": "reaction", "stated": {"in": ["alpha"], "out": ["beta"], "enzymes": ["Enz four"], "transporters": [], "place": "extracellular space"}})
    s = OC.score(base(), r)
    assert status_of(s, "s1") == "equals" and status_of(s, "s4") == "missing" and s["stated"]["step_fit"]["wrong"] == []


def test_b2_two_candidates_the_one_with_the_stated_enzyme_is_the_step():
    p = base()
    p["entities"]["proteins"].append({"name": "Enz four"})
    p["processes"]["reactions"].append({"name": "alpha to beta again", "inputs": ["alpha"], "outputs": ["beta"], "enzymes": ["Enz four"], "biological_state": "cyt"})
    s = OC.score(p, ref())
    one = step_of(s, "s1")
    assert [m["payload_step"] for m in one["matches"]] == ["#0 alpha to beta"] and [x["payload_step"] for x in one["rejected"]] == ["#2 alpha to beta again"]
    assert any("#2 (reaction)" in x for x in s["stated"]["step_fit"]["wrong"])


def test_b2_guard_a_place_that_is_not_a_compartment_or_names_none_is_no_contradiction():
    for place in ("liver", "glandular trichomes", "activated hepatic stellate cells", "cell"):
        p = base()
        p["biological_states"][0]["subcellular_location"] = place
        s = OC.score(p, ref())
        assert status_of(s, "s1") == "equals" and s["stated"]["step_fit"]["wrong"] == [], place
    assert OC._place_conflict("mitochondria", "cytosol (hepatocyte)") and OC._place_conflict("cytoplasm", "extracellular space")
    assert not OC._place_conflict("mitochondria", "mitochondrial matrix (hepatocyte)") and not OC._place_conflict("cytoplasm", "glandular trichomes")
    assert not OC._place_conflict("nucleus", "nuclear") and not OC._place_conflict("liver", "cytosol")


def test_b3_cells_fold_to_cell():
    assert OC._place_eq("Kupffer cells", "Kupffer cell") and OC._place_eq("Kupffer cell", "Kupffer cells")
    assert OC._place_eq("hepatic stellate cells", "cytosol (hepatic stellate cell)") and OC._place_eq("stellate cells", "cytosol (hepatic stellate cell)")
    assert OC._place_eq("hepatocytes", "mitochondrial matrix (hepatocyte)")
    assert not OC._place_eq("cells", "cells")  # the default place says nothing, plural or not
    assert OC._place_eq("nucleus", "nucleus") and not OC._place_eq("nucleus", "cytosol")  # -us is not a plural
    r = ref()
    r["steps"][0]["stated"]["place"] = "hepatic stellate cells"
    p = base()
    p["biological_states"][0]["subcellular_location"] = "cytosol (hepatic stellate cell)"
    s = OC.score(p, r)["stated"]["places"]
    assert "hepatic stellate cells" not in s["missing"]  # OQ-00a: missing


def end_ref(place):
    r = ref()
    r["steps"][2]["stated"]["place"] = place
    return r


def test_b4_a_payload_cell_matches_a_reference_cell_at_the_end_of_a_transport():
    p = base()
    p["biological_states"][0]["subcellular_location"] = "cell"  # biotin's payload places the cell as 'cell'
    assert status_of(OC.score(p, end_ref("cell -> extracellular space")), "s3") == "equals"  # OQ-00a: missing
    assert status_of(OC.score(base(), end_ref("cell -> extracellular space")), "s3") == "equals"  # the same export from the cytoplasm
    assert status_of(OC.score(p, end_ref("cytoplasm -> extracellular space")), "s3") == "missing"  # a payload 'cell' is still no cytoplasm
    assert not OC._place_eq("cell", "cell") and OC._place_eq("cell", "cell", True) and not OC._place_eq("cytoplasm", "cell", True)


def test_b5_a_comma_qualifier_is_no_identity_key():
    def with_enzyme(name):
        p = base()
        p["entities"]["proteins"][0]["name"] = name
        p["processes"]["reactions"][0]["enzymes"] = [name]
        return p
    r = ref()
    r["steps"][0]["stated"]["enzymes"] = ["Ornithine carbamoyltransferase, mitochondrial"]
    e = OC.score(with_enzyme("Carbamoyl-phosphate synthase, mitochondrial"), r)["stated"]["enzymes"]
    assert e["found"] == 1 and e["missing"] == ["Ornithine carbamoyltransferase, mitochondrial"]  # (Enz two is found) OQ-00a: both, through the key 'mitochondrial'
    assert e["wrong"] == ["Carbamoyl-phosphate synthase, mitochondrial"]
    for ok in ("Ornithine carbamoyltransferase, mitochondrial", "Ornithine carbamoyltransferase"):
        assert OC.score(with_enzyme(ok), r)["stated"]["enzymes"]["found"] == 2, ok
    assert "mitochondrial" not in OC._name_variants("Ornithine carbamoyltransferase, mitochondrial")
    assert {"cyp3a4", "cyp3a5"} <= OC._name_variants("CYP3A4, CYP3A5") and {"ugt1a1", "ugt1a9"} <= OC._name_variants("UGT1A1 / UGT1A9")


def test_b6_a_colon_splits_a_place_and_a_note_with_a_step_id_or_an_enzyme_is_no_place():
    assert OC._split_places("whole body: blood") == ["whole body", "blood"]
    r = ref()
    r["steps"][1]["stated"]["place"] = "as s1"  # urea 'as A1'
    r["steps"][0]["stated"]["place"] = ["cytoplasm", "circulating Enz two"]  # irinotecan 'circulating CES1'
    s = OC.score(base(), r)
    names = {(x["step"], x["name"]) for x in s["reference_problems"] if x["field"] == "place"}
    assert names == {("s2", "as s1"), ("s1", "circulating Enz two")}
    assert s["stated"]["places"]["total"] == 2 and s["stated"]["places"]["missing"] == []  # cytoplasm and extracellular space; the notes are no places
    assert "as s1" not in s["stated"]["places"]["missing"] and "circulating Enz two" not in s["stated"]["places"]["missing"]


def test_b8_a_transport_is_a_candidate_only_through_the_move_of_the_stated_cargo():
    def swap(gamma_from, gamma_to):
        p = base()
        add_mol(p, "delta", "CHEBI:1004")
        p["processes"]["transports"] = [{"name": "swap", "transporters": [{"protein": "Trans one", "biological_state": "cyt"}], "transport_elements": [
            {"element": "gamma", "from_biological_state": gamma_from, "to_biological_state": gamma_to},
            {"element": "delta", "from_biological_state": "cyt" if gamma_from == "ext" else "ext", "to_biological_state": "ext" if gamma_from == "ext" else "cyt"}]}]
        return p
    r = end_ref("cytoplasm -> extracellular space")
    assert status_of(OC.score(swap("ext", "cyt"), r), "s3") == "missing"  # gamma is imported; delta is the one exported (OQ-00a: a candidate through delta's move)
    assert status_of(OC.score(swap("cyt", "ext"), r), "s3") != "missing"


# --------------------------------------------------------------------------------------------------------------- review 5: the lumped group

def test_r5_a_molecule_of_another_member_of_a_lumped_group_is_never_wrongly_added_even_a_currency_one_and_a_stranger_is():
    r = ref()
    r["molecules"] += [{"name": "water", "chebi": ["CHEBI:15377"]}, {"name": "ATP", "chebi": ["CHEBI:30616"]}, {"name": "ADP", "chebi": ["CHEBI:456216"]}]
    r["steps"] = r["steps"][:2]
    r["steps"][0]["complete"] = {"source": "RHEA:1", "in": [{"name": "alpha", "chebi": "CHEBI:1001"}, {"name": "ATP", "chebi": "CHEBI:30616"}],
                                 "out": [{"name": "beta", "chebi": "CHEBI:1002"}, {"name": "ADP", "chebi": "CHEBI:456216"}]}
    r["steps"][1]["complete"] = {"source": "RHEA:2", "in": [{"name": "beta", "chebi": "CHEBI:1002"}, {"name": "water", "chebi": "CHEBI:15377"}],
                                 "out": [{"name": "gamma", "chebi": "CHEBI:1003"}]}
    for s_ in r["steps"]:
        s_["lumped_group"] = "G"  # one paper sentence, two reference steps
    p = base()
    add_mol(p, "water", "CHEBI:15377")
    p["processes"]["reactions"][0]["inputs"] = ["alpha", "water"]  # the second half's water on the first half's step
    assert OC.score(p, r)["completion"]["wrongly_added"] == []
    add_mol(p, "intruder", "CHEBI:9999")
    p["processes"]["reactions"][0]["inputs"].append("intruder")
    assert [x["participant"] for x in OC.score(p, r)["completion"]["wrongly_added"]] == ["intruder"]
    for s_ in r["steps"]:
        del s_["lumped_group"]  # no group: the same water is an addition
    q = base()
    add_mol(q, "water", "CHEBI:15377")
    q["processes"]["reactions"][0]["inputs"] = ["alpha", "water"]
    assert [x["participant"] for x in OC.score(q, r)["completion"]["wrongly_added"]] == ["water"]


def test_r5_one_payload_step_for_two_reference_steps_is_not_accused_of_the_other_steps_molecules():
    r = ref()
    r["steps"] = r["steps"][:2]  # no lumped_group: the reference splits one paper sentence in two and says so by nothing
    p = base()
    p["processes"]["reactions"] = [{"name": "Enz one and Enz two", "inputs": ["alpha"], "outputs": ["beta", "gamma"],
                                    "enzymes": ["Enz one", "Enz two"], "biological_state": "cyt"}]
    s = OC.score(p, r)  # OQ-00a: gamma is a wrong addition to s1 (urea cycle U5 'ASS1 and ASL', fumarate)
    assert s["completion"]["wrongly_added"] == [] and status_of(s, "s1") == "not_anchored"
    p["processes"]["reactions"][0]["enzymes"] = ["Enz one"]  # the step no longer answers s2: gamma is an addition
    assert [x["participant"] for x in OC.score(p, r)["completion"]["wrongly_added"]] == ["gamma"]


def test_r5_two_steps_sharing_a_cofactor_pair_do_not_excuse_each_others_products():
    # review 1, the A4/A5 shape (spermidine and spermine synthase share dcSAM -> MTA): the records share a non-currency cofactor pair, so each step is a
    # LOOSE candidate on the other's payload step; that match must not make the payload step "answer" both reference steps
    r = ref()
    r["molecules"] += [{"name": "cofactor x", "chebi": ["CHEBI:2001"]}, {"name": "cofactor y", "chebi": ["CHEBI:2002"]}]
    r["steps"] = r["steps"][:2]
    r["steps"][0]["complete"] = {"source": "RHEA:1", "in": [{"name": "alpha", "chebi": "CHEBI:1001"}, {"name": "cofactor x", "chebi": "CHEBI:2001"}],
                                 "out": [{"name": "beta", "chebi": "CHEBI:1002"}, {"name": "cofactor y", "chebi": "CHEBI:2002"}]}
    r["steps"][1]["complete"] = {"source": "RHEA:2", "in": [{"name": "beta", "chebi": "CHEBI:1002"}, {"name": "cofactor x", "chebi": "CHEBI:2001"}],
                                 "out": [{"name": "gamma", "chebi": "CHEBI:1003"}, {"name": "cofactor y", "chebi": "CHEBI:2002"}]}
    p = base()
    add_mol(p, "cofactor x", "CHEBI:2001")
    add_mol(p, "cofactor y", "CHEBI:2002")
    p["processes"]["reactions"][0].update(inputs=["alpha", "cofactor x"], outputs=["beta", "cofactor y"])
    p["processes"]["reactions"][1].update(inputs=["beta", "cofactor x"], outputs=["gamma", "cofactor y"])
    assert OC.score(p, r)["completion"]["wrongly_added"] == []
    p["processes"]["reactions"][0]["outputs"].append("gamma")  # s2's product on s1's step: a real wrong addition
    s = OC.score(p, r)
    assert [(x["reference_step"], x["payload_step"], x["participant"]) for x in s["completion"]["wrongly_added"]] == [("s1", "#0 alpha to beta", "gamma")]
    assert status_of(s, "s1") == "wrong"


# ------------------------------------------------------------------------------------------------------------------- (C) anchor-aware checks

def anchored(p, idx, rid="RHEA:1", source="rhea", parts=None, **kw):
    p["processes"]["reactions"][idx]["completion"] = dict({"source": source, "rhea_id": rid, "participants": parts or []}, **kw)
    return p


def dup(fs):
    return [f for f in fs if f["check"] == "invariants:duplicate_step" and "Rhea record" in f["detail"]]


def test_c_two_steps_with_one_rhea_record_in_one_place_are_a_duplicate_error():
    p = anchored(anchored(base(), 0), 1)  # different substrates and products: no in / out duplicate, only the anchor says it
    found = dup(OC.invariants(p))
    assert len(found) == 1 and found[0]["severity"] == "error" and "#0" in found[0]["detail"] and "#1" in found[0]["detail"] and "RHEA:1" in found[0]["detail"]
    assert not [f for f in OC.invariants(base()) if f["check"] == "invariants:duplicate_step"]
    q = anchored(anchored(base(), 0), 1, rid="RHEA:2")  # two different records: no duplicate
    assert dup(OC.invariants(q)) == []
    n = anchored(anchored(base(), 0), 1)
    n["processes"]["reactions"][1]["biological_state"] = "ext"  # the same record in another place is not a duplicate
    assert dup(OC.invariants(n)) == []
    z = anchored(anchored(base(), 0, source="none"), 1, source="none")
    assert dup(OC.invariants(z)) == []  # not anchored: no record, nothing shared


def test_c_a_class_record_on_two_steps_is_only_a_warning():
    p = anchored(anchored(base(), 0, source="rhea_generic"), 1, source="rhea_generic")
    found = dup(OC.invariants(p))
    assert [f["severity"] for f in found] == ["warning"] and "class record" in found[0]["detail"]


def formulas(p, **f):
    for c in p["entities"]["compounds"]:
        if c["name"] in f:
            c["formula"] = f[c["name"]]
    return p


def part(side, name, coefficient):
    return {"side": side, "name": name, "payload_name": name, "coefficient": coefficient}


def unbalanced(fs):
    return [f for f in fs if f["check"] == "invariants:unbalanced_step"]


def test_c_an_unbalanced_anchored_step_is_an_error_and_says_so():
    p = formulas(base(), alpha="C2H4O", beta="C2H5O")  # one hydrogen too many on the right
    anchored(p, 0, parts=[part("input", "alpha", 1), part("output", "beta", 1)])
    found = unbalanced(OC.invariants(p))
    assert [(f["severity"], f["where"]) for f in found] == [("error", "reaction #0 'alpha to beta'")]
    assert "anchored to RHEA:1" in found[0]["detail"] and '"H": 1' in found[0]["detail"]
    g = formulas(base(), alpha="C2H4O", beta="C2H5O")
    anchored(g, 0, source="rhea_generic", parts=[], placeholders_not_added=[{"side": "input", "name": "an alcohol"}])
    found = unbalanced(OC.invariants(g))
    assert [f["severity"] for f in found] == ["error"] and "class record: 1 placeholder(s) not added" in found[0]["detail"]


def test_c_a_step_balanced_with_the_records_coefficients_is_not_unbalanced():
    p = formulas(base(), alpha="CH2", beta="C2H4")  # 2 alpha = beta
    assert [f["severity"] for f in unbalanced(OC.invariants(p))] == ["info"]  # not anchored: counted as 1, so it does not balance
    anchored(p, 0, parts=[part("input", "alpha", 2), part("output", "beta", 1)])
    assert unbalanced(OC.invariants(p)) == []  # OQ-00a: an 'info' for the false imbalance
    anchored(p, 0, parts=[part("input", "alpha", 3), part("output", "beta", 1)])  # a record that does not balance
    assert [f["severity"] for f in unbalanced(OC.invariants(p))] == ["error"]


def test_c_a_saved_runs_participants_have_a_slot_and_no_payload_name():
    """The shape of a real ``completion`` (urea CPS1, RHEA:18029): ``name`` is Rhea's, ``name_at_anchoring`` and ``slot`` find the payload name; there is no ``payload_name``."""
    p = formulas(base(), alpha="CH2", beta="C2H4")  # 2 alpha = beta
    real = [{"side": "input", "name": "Alpha (Rhea's spelling)", "coefficient": 2, "name_at_anchoring": "alpha", "slot": 0},
            {"side": "output", "name": "Beta (Rhea's spelling)", "coefficient": 1, "name_at_anchoring": "beta", "slot": 0}]
    anchored(p, 0, parts=real)
    assert unbalanced(OC.invariants(p)) == []  # OQ-00a-style lookup by payload_name finds no coefficient: coefficient 1 on both sides, a false error
    real[0]["coefficient"] = 3
    assert [f["severity"] for f in unbalanced(OC.invariants(p))] == ["error"]


def test_c_an_unanchored_step_stays_info_counted_as_one():
    p = formulas(base(), alpha="C2H4O", beta="C2H6O")
    found = unbalanced(OC.invariants(p))
    assert [f["severity"] for f in found] == ["info"] and "not anchored" in found[0]["detail"] and "counted as 1" in found[0]["detail"]
    anchored(p, 0, source="none", reason="no_candidate_record")
    found = unbalanced(OC.invariants(p))
    assert [f["severity"] for f in found] == ["info"] and "not anchored" in found[0]["detail"]


def test_c_a_participant_the_record_does_not_list_counts_as_one_and_the_detail_says_so():
    p = formulas(base(), alpha="C2H4O", beta="C2H5O")
    anchored(p, 0, parts=[part("output", "beta", 1)])  # alpha is the paper's only
    found = unbalanced(OC.invariants(p))
    assert found[0]["severity"] == "error" and "1 participant(s) the record does not list counted as 1" in found[0]["detail"]


# ----------------------------------------------------------------------------------------------------------------------------- (D) the label

def test_d_the_score_has_no_provisional_label():
    s = OC.score(base(), REF)
    assert "provisional" not in s and not hasattr(OC, "SCORE_PROVISIONAL")


# ---------------------------------------------------------------------------------------- (E) added by the orchestrator: the transporter role in the SBML

def _transporter_errors(edit):
    """Error findings about a transporter when the t_1 reaction's modifier block of the tiny SBML is rewritten by ``edit``."""
    from t2pw.clean_model.builder import build_from_payload
    from t2pw.clean_model.export.sbml import sbml_text
    from t2pw.vision import diagram
    from t2pw.vision.drawing_model import from_payload
    p = base()
    dm, _ = from_payload(p, "t")
    geo = diagram.drawing_geometry(dm)
    sbml = sbml_text(build_from_payload(p, {}), layout=geo)
    m = re.search(r'<reaction id="t_1".*?</reaction>', sbml, re.S)
    sbml = sbml[:m.start()] + edit(m.group(0)) + sbml[m.end():]
    return [f for f in OC.drawing_vs_sbml(dm, p, geo, sbml) if f["severity"] == "error" and "transporter" in f["detail"]]


def test_e_the_encoding_the_exporter_writes_today_is_a_transporter():  # (guard)
    assert _transporter_errors(lambda r: r) == []  # SBO:0000013 on the transport's modifier reference


TMARK = "<t2pw:transporter/>"  # what the OQ-70 exporter writes inside the reference's t2pw:info


def _as(sbo, marked):
    """An edit that gives the t_1 modifier reference exactly this sboTerm and this mark, whatever the exporter writes today (round 8: it writes
    SBO:0000019 plus the mark, so a plain replace of SBO:0000013 changed nothing)."""
    def block(m):
        b = re.sub(r'sboTerm="[^"]*"', 'sboTerm="%s"' % sbo, m.group(0), count=1).replace(TMARK, "")
        return b.replace("</t2pw:info>", TMARK + "</t2pw:info>", 1) if marked else b
    return lambda r: re.sub(r"<modifierSpeciesReference.*?</modifierSpeciesReference>", block, r, flags=re.S)


def test_e_oq70_sbo_0000019_with_a_transporter_element_is_a_transporter():
    assert _transporter_errors(_as("SBO:0000019", True)) == []


def test_e_the_older_sbo_0000013_without_a_mark_is_a_transporter():
    assert _transporter_errors(_as("SBO:0000013", False)) == []


def test_e_a_plain_modifier_is_still_not_a_transporter():  # (guard)
    assert _transporter_errors(_as("SBO:0000019", False))  # SBO:0000019 without the mark is a regulator


# ------------------------------------------------------------------ review 2: a sibling's product added to the other branch of a branch point

def mini(mols, steps, rxs, place="cytoplasm"):
    """A payload and a reference from {name: chebi}, [(id, in, out, enzyme)] and [(name, in, out, enzyme or None, place or None)]; all in one place unless a step says."""
    p = {"biological_states": [state("cyt", "cytoplasm"), state("nuc", "nucleus")],
         "entities": {"species": [{"name": "Homo sapiens", "taxonomy_id": "9606"}], "compounds": [cmp_(n, c) for n, c in mols.items()],
                      "proteins": [{"name": e} for e in sorted({x[3] for x in steps} | {x[3] for x in rxs if x[3]})]},
         "element_locations": {"compound_locations": [{"compound": n, "biological_state": "cyt"} for n in mols]},
         "processes": {"reactions": [dict({"name": n, "inputs": list(i), "outputs": list(o), "biological_state": "nuc" if pl == "nucleus" else "cyt"},
                                          **({"enzymes": [e]} if e else {})) for n, i, o, e, pl in rxs], "transports": [], "interactions": []}}
    r = {"slug": "mini", "pathway_place": {"value": place, "basis": "stated"}, "molecules": [{"name": n, "chebi": [c]} for n, c in mols.items()],
         "steps": [{"id": i, "kind": "reaction", "stated": {"in": list(a), "out": list(b), "enzymes": [e], "transporters": [], "place": place}} for i, a, b, e in steps],
         "regulation": [], "must_not_appear": []}
    return p, r


UREA_MOLS = {"ammonia": "CHEBI:1", "carbamoyl phosphate": "CHEBI:2", "ornithine": "CHEBI:3", "citrulline": "CHEBI:4", "putrescine": "CHEBI:5", "glutamine": "CHEBI:6",
             "glutamate": "CHEBI:7", "spermine": "CHEBI:8"}
# the urea cycle's branch points: ammonia feeds CPS1, glutamine synthetase and GDH2; ornithine feeds OTC and ODC1
UREA_STEPS = [("U2", ["ammonia"], ["carbamoyl phosphate"], "CPS1"), ("U3", ["carbamoyl phosphate", "ornithine"], ["citrulline"], "OTC"),
              ("A3", ["ornithine"], ["putrescine"], "ODC1"), ("A7", ["ammonia"], ["glutamine"], "GS"), ("A9", ["ammonia"], ["glutamate"], "GDH2")]
UREA_RXS = [("CPS1 reaction", ["ammonia"], ["carbamoyl phosphate"], "CPS1", None), ("OTC reaction", ["carbamoyl phosphate", "ornithine"], ["citrulline"], "OTC", None),
            ("ODC1 reaction", ["ornithine"], ["putrescine"], "ODC1", None), ("GS reaction", ["ammonia"], ["glutamine"], "GS", None),
            ("GDH2 reaction", ["ammonia"], ["glutamate"], "GDH2", None)]


def branch(idx, extra):
    p, r = mini(UREA_MOLS, UREA_STEPS, UREA_RXS)
    if extra:
        p["processes"]["reactions"][idx]["outputs"].append(extra)
    s = OC.score(p, r)
    return s, [(x["reference_step"], x["payload_step"].split()[0], x["participant"]) for x in s["completion"]["wrongly_added"]]


def test_review2_the_branch_point_payload_has_no_wrong_addition_as_run():
    assert branch(0, None)[1] == []


def test_review2_putrescine_added_to_the_otc_step_is_reported_for_u3():  # the ODC1 sibling made it unreported: ornithine is shared by OTC and ODC1
    s, wa = branch(1, "putrescine")
    assert wa == [("U3", "#1", "putrescine")] and status_of(s, "U3") == "wrong"
    assert "#1" in [x["payload_step"].split()[0] for x in step_of(s, "A3")["rejected"]]  # the sibling refuses it


def test_review2_glutamine_added_to_the_cps1_step_is_reported_for_u2():
    assert branch(0, "glutamine")[1] == [("U2", "#0", "glutamine")]


def test_review2_glutamate_added_to_the_cps1_step_is_reported_for_u2():  # the shape a mis-chosen anchor produces
    assert branch(0, "glutamate")[1] == [("U2", "#0", "glutamate")]


def test_review2_spermine_added_to_either_step_is_still_reported():  # no sibling makes spermine: control
    assert branch(0, "spermine")[1] == [("U2", "#0", "spermine")]
    assert branch(1, "spermine")[1] == [("U3", "#1", "spermine")]


def test_review2_two_steps_sharing_a_substrate_with_different_enzymes_do_not_excuse_each_others_product():
    mols = {"alpha": "CHEBI:1", "beta": "CHEBI:2", "gamma": "CHEBI:3"}
    steps = [("s1", ["alpha"], ["beta"], "E1"), ("s2", ["alpha"], ["gamma"], "E2")]
    p, r = mini(mols, steps, [("one", ["alpha"], ["beta", "gamma"], "E1", None), ("two", ["alpha"], ["gamma"], "E2", None)])
    wa = OC.score(p, r)["completion"]["wrongly_added"]
    assert [(x["reference_step"], x["participant"]) for x in wa] == [("s1", "gamma")]


def test_review2_a_sibling_in_another_place_does_not_excuse_either():
    mols = {"alpha": "CHEBI:1", "beta": "CHEBI:2", "gamma": "CHEBI:3"}
    steps = [("s1", ["alpha"], ["beta"], "E1"), ("s2", ["alpha"], ["gamma"], "E1")]
    p, r = mini(mols, steps, [("one", ["alpha"], ["beta", "gamma"], "E1", None), ("two", ["alpha"], ["gamma"], "E1", "nucleus")])
    r["steps"][1]["stated"]["place"] = "nucleus"  # s2 is the nuclear step: it refuses the cytoplasmic payload step by its place
    wa = OC.score(p, r)["completion"]["wrongly_added"]
    assert [(x["reference_step"], x["participant"]) for x in wa] == [("s1", "gamma")]


def test_review2_residual_a_payload_step_naming_no_enzyme_in_no_contradicting_place_answers_both_siblings():
    mols = {"alpha": "CHEBI:1", "beta": "CHEBI:2", "gamma": "CHEBI:3"}
    steps = [("s1", ["alpha"], ["beta"], "E1"), ("s2", ["alpha"], ["gamma"], "E2")]
    p, r = mini(mols, steps, [("one", ["alpha"], ["beta", "gamma"], None, None)])
    assert OC.score(p, r)["completion"]["wrongly_added"] == []  # genuinely ambiguous: it may be the lumped step of both (documented, not a defect)


# ------------------------------------------------------------------------- layout_metrics.duplicate_names: a coefficient stub of a currency molecule

def _dup_svg(*names):
    return ('<svg xmlns="http://www.w3.org/2000/svg"><g class="view-core">%s</g></svg>'
            % "".join('<g data-ent="compound:%s"><text>%s</text></g>' % (n.split()[-1].lower(), n) for n in names))


def test_duplicate_names_counts_a_drawn_duplicate_but_not_a_coefficient_stub_of_a_currency_molecule():
    from t2pw.vision.checks.layout_metrics import svg_layout_metrics as m
    assert m(_dup_svg("L-arginine", "L-arginine"))["duplicate_names"] == 1  # a real duplicate
    assert m(_dup_svg("NADPH", "NADPH"))["duplicate_names"] == 0  # currency: local copies on purpose
    assert m(_dup_svg("3 NADPH", "3 NADPH"))["duplicate_names"] == 0  # the same copies drawn as a stub with a coefficient (urea iNOS step; 24 -> 20)
    assert m(_dup_svg("2 L-arginine", "2 L-arginine"))["duplicate_names"] == 1  # a non-currency stub stays a duplicate


def test_duplicate_names_strips_the_count_of_the_full_name_currency_labels_oq60_draws():
    from t2pw.vision.checks.layout_metrics import svg_layout_metrics as m
    for label in ("2 adenosine triphosphate", "4 water", "2 H2O", "3 ATP"):
        assert m(_dup_svg(label, label))["duplicate_names"] == 0, label


def test_duplicate_names_strips_only_a_count_never_a_locant():
    from t2pw.vision.checks.layout_metrics import svg_layout_metrics as m
    assert m(_dup_svg("2-oxoglutarate", "2-oxoglutarate"))["duplicate_names"] == 1  # a locant with a hyphen stays whole
    assert m(_dup_svg("1,3-bisphosphoglycerate", "1,3-bisphosphoglycerate"))["duplicate_names"] == 1  # a locant with a comma stays whole
    assert m(_dup_svg("2 2-oxoglutarate", "2 2-oxoglutarate"))["duplicate_names"] == 1  # count stripped, name kept; 2-oxoglutarate is not currency


# ------------------------------------------------------------------ review 3: a molecule is no link to the sibling that makes it; a locant comma is no list separator

def _wa(s):
    return [(x["reference_step"], x["payload_step"].split()[0], x["participant"]) for x in s["completion"]["wrongly_added"]]


def test_review3_a_branch_product_added_to_a_step_of_a_multi_reaction_enzyme_is_reported():  # the artemisinin shape: ALDH1 does two reactions
    mols = {"AO": "CHEBI:1", "AA": "CHEBI:2", "DHAO": "CHEBI:3", "DHAA": "CHEBI:4"}
    steps = [("T7", ["AO"], ["AA"], "ALDH1"), ("T8", ["AO"], ["DHAO"], "DBR2"), ("T9", ["DHAO"], ["DHAA"], "ALDH1")]
    rxs = [("AO oxidation", ["AO"], ["AA"], "ALDH1", None), ("AO reduction", ["AO"], ["DHAO"], "DBR2", None), ("DHAO oxidation", ["DHAO"], ["DHAA"], "ALDH1", None)]
    p, r = mini(mols, steps, rxs)
    assert _wa(OC.score(p, r)) == []  # as built
    p["processes"]["reactions"][0]["outputs"].append("DHAO")  # T8's product, on the ALDH1 step: T8 refuses the step, T9 (ALDH1) must not excuse it
    s = OC.score(p, r)
    assert _wa(s) == [("T7", "#0", "DHAO")] and status_of(s, "T7") == "wrong"
    assert "#0" in [x["payload_step"].split()[0] for x in step_of(s, "T8")["rejected"]]
    p, r = mini(mols, steps, rxs)
    p["processes"]["reactions"][0]["outputs"].append("DHAA")  # the other branch's product: also reported
    assert _wa(OC.score(p, r)) == [("T7", "#0", "DHAA")]
    p, r = mini(mols, steps, rxs)
    p["processes"]["reactions"][2]["outputs"].append("AO")  # a substrate of T7 and T8 produced by the third step
    assert _wa(OC.score(p, r)) == [("T9", "#2", "AO")]


def test_review3_the_same_enzyme_on_two_steps_does_not_excuse_a_molecule_through_that_molecule():
    mols = {"a": "CHEBI:1", "b": "CHEBI:2", "c": "CHEBI:3", "d": "CHEBI:4"}
    steps = [("s1", ["a"], ["b"], "E1"), ("s2", ["a"], ["c"], "E2"), ("s3", ["c"], ["d"], "E1")]
    p, r = mini(mols, steps, [("one", ["a"], ["b"], "E1", None), ("two", ["a"], ["c"], "E2", None), ("three", ["c"], ["d"], "E1", None)])
    p["processes"]["reactions"][0]["outputs"].append("c")
    s = OC.score(p, r)
    assert _wa(s) == [("s1", "#0", "c")] and "#0" in [x["payload_step"].split()[0] for x in step_of(s, "s2")["rejected"]]
    p, r = mini(mols, [("s1", ["a"], ["b"], "E1"), ("s2", ["c"], ["d"], "E1")], [("one", ["a"], ["b"], "E1", None), ("two", ["c"], ["d"], "E1", None)])
    p["processes"]["reactions"][0]["outputs"].append("d")
    assert _wa(OC.score(p, r)) == [("s1", "#0", "d")]


def test_review3_a_lump_through_the_enzyme_and_a_second_shared_molecule_still_excuses_the_siblings_product():  # control: 'ASS1 and ASL'
    mols = {"a": "CHEBI:1", "b": "CHEBI:2", "c": "CHEBI:3"}
    steps = [("s1", ["a"], ["b"], "E1"), ("s2", ["b"], ["c"], "E2")]
    p, r = mini(mols, steps, [("lump", ["a"], ["b", "c"], "E2", None)])
    p["processes"]["reactions"][0]["enzymes"] = ["E1", "E2"]
    assert _wa(OC.score(p, r)) == []


def test_review3_a_locant_comma_inside_a_chemical_name_is_no_list_separator():
    ads, cyp = "Amorpha-4,11-diene synthase", "Amorpha-4,11-diene 12-monooxygenase"
    assert not OC._name_variants(ads) & OC._name_variants(cyp) and OC._k(ads) in OC._name_variants(ads)
    assert {"cyp3a4", "cyp3a5"} <= OC._name_variants("CYP3A4, CYP3A5") and "mitochondrial" not in OC._name_variants("X, mitochondrial")  # lists still split
    p = base()
    p["entities"]["proteins"][0]["name"] = cyp
    p["processes"]["reactions"][0]["enzymes"] = [cyp]
    r = ref()
    r["steps"][0]["stated"]["enzymes"] = [ads]
    s = OC.score(p, r)
    assert s["stated"]["enzymes"]["found"] == 1 and s["stated"]["enzymes"]["missing"] == [ads] and s["stated"]["enzymes"]["wrong"] == [cyp]
    assert any("s1: enzyme" in x for x in s["stated"]["step_fit"]["wrong"])
    p["entities"]["proteins"][0]["name"] = ads
    p["processes"]["reactions"][0]["enzymes"] = [ads]
    s = OC.score(p, r)
    assert s["stated"]["enzymes"]["found"] == 2 and status_of(s, "s1") == "equals"  # the right enzyme is still found


# ------------------------------------------------------------------ review 4: a step's OWN molecule is no evidence of a lump through the enzyme

def test_review4_a_sibling_product_added_to_a_step_of_the_same_enzyme_is_reported_on_either_side():  # a branch point of one enzyme
    mols = {"a": "CHEBI:1", "b": "CHEBI:2", "c": "CHEBI:3"}
    steps = [("s1", ["a"], ["b"], "E1"), ("s2", ["a"], ["c"], "E1")]
    rxs = [("one", ["a"], ["b"], "E1", None), ("two", ["a"], ["c"], "E1", None)]
    p, r = mini(mols, steps, rxs)
    assert _wa(OC.score(p, r)) == []  # as built
    for side in ("outputs", "inputs"):
        p, r = mini(mols, steps, rxs)
        p["processes"]["reactions"][0][side].append("c")  # s2's product, on s1's step: a and b are s1's own, no lump
        assert ("s1", "#0", "c") in _wa(OC.score(p, r)), side  # (s2 may accuse b too: the step now reads as a -> c as well)


def test_review4_a_cofactor_only_the_next_steps_record_lists_is_a_wrong_addition_not_partial():  # consecutive steps of one enzyme
    mols = {"a": "CHEBI:1", "b": "CHEBI:2", "c": "CHEBI:3", "cof": "CHEBI:4"}
    steps = [("s1", ["a"], ["b"], "E1"), ("s2", ["b"], ["c"], "E1")]
    p, r = mini(mols, steps, [("one", ["a"], ["b"], "E1", None), ("two", ["b", "cof"], ["c"], "E1", None)])
    r["steps"][1]["complete"] = {"source": "RHEA:2", "in": [{"name": "b", "chebi": "CHEBI:2"}, {"name": "cof", "chebi": "CHEBI:4"}], "out": [{"name": "c", "chebi": "CHEBI:3"}]}
    p["processes"]["reactions"][0]["inputs"].append("cof")  # s2's cofactor, on s1's step (a step is its own evidence only through its own record)
    s = OC.score(p, r)
    assert _wa(s) == [("s1", "#0", "cof")] and status_of(s, "s1") == "wrong"


def test_review4_a_literal_one_enzyme_lump_is_still_reported_for_the_first_step():  # the cost of the rule, as on integration
    mols = {"a": "CHEBI:1", "b": "CHEBI:2", "c": "CHEBI:3"}
    p, r = mini(mols, [("s1", ["a"], ["b"], "E1"), ("s2", ["b"], ["c"], "E1")], [("lump", ["a"], ["b", "c"], "E1", None)])
    assert _wa(OC.score(p, r)) == [("s1", "#0", "c")]


def test_review4_every_foreign_molecule_added_to_a_step_that_names_one_enzyme_is_reported_on_both_sides():
    """Mechanical: a small reference (a branch point and two consecutive steps of one enzyme, a third enzyme, a cofactor pair on one record) and two invented
    molecules; each molecule that is no part of the step's own reference step, added on either side of any step, must be a wrong addition of that step."""
    names = ["a", "b", "c", "d", "e", "cof", "cof2"]
    mols = {n: "CHEBI:%d" % (i + 1) for i, n in enumerate(names)}
    steps = [("s1", ["a"], ["b"], "E1"), ("s2", ["a"], ["c"], "E1"), ("s3", ["c"], ["d"], "E1"), ("s4", ["d"], ["e"], "E2")]
    rxs = [("r1", ["a"], ["b"], "E1", None), ("r2", ["a"], ["c"], "E1", None), ("r3", ["c", "cof"], ["d", "cof2"], "E1", None), ("r4", ["d"], ["e"], "E2", None)]
    comp = {"s3": (["c", "cof"], ["d", "cof2"])}  # s3's record lists the pair, s3's step carries it
    undone = []
    for i, (sid, a_, b_, _e) in enumerate(steps):
        for x in list(mols) + ["invented", "other"]:
            for side in ("inputs", "outputs"):
                p, r = mini(mols, steps, rxs)
                for sid2, (ci, co) in comp.items():
                    r["steps"][[s[0] for s in steps].index(sid2)]["complete"] = {"source": "RHEA:3", "in": [{"name": n, "chebi": mols[n]} for n in ci],
                                                                                 "out": [{"name": n, "chebi": mols[n]} for n in co]}
                if x in ("invented", "other"):
                    add_mol(p, x, "CHEBI:99%d" % len(x))
                rx = p["processes"]["reactions"][i]
                own = set(rx["inputs"]) | set(rx["outputs"]) | set(comp.get(sid, ([], []))[0]) | set(comp.get(sid, ([], []))[1])
                if x in own:
                    continue
                rx[side].append(x)
                got = [w for w in _wa(OC.score(p, r)) if w[1] == "#%d" % i and w[2] == x]
                if not got:
                    undone.append((sid, side, x))
    assert undone == []


def test_review4_a_parenthesised_qualifier_is_no_identity_key_either():
    assert "mitochondrial" not in OC._name_variants("Ornithine carbamoyltransferase (mitochondrial)")
    assert not OC._name_variants("E1 (mitochondrial)") & OC._name_variants("E3 (mitochondrial)")
    assert {"nnos", "inos"} <= OC._name_variants("NOS (nNOS, iNOS)") and "e1" in OC._name_variants("E1 (mitochondrial)")
    assert OC._split_names("CYP3A4,3A5") == ["CYP3A4,3A5"] and OC._split_names("CYP3A4, 3A5") == ["CYP3A4", "3A5"]


# ------------------------------------------------------------------ wave A row 5: step 1 of model_vs_drawing reads the OQ-20 rewrite (a wrapper complex is its protein)

def _w5(members=("BioA",), kept_proteins=("BioA",), kept_enzyme="BioA", with_sentinel=False, meta=None, name="BioA complex"):
    """(payload, kept): one step catalysed by the generated wrapper complex `name`; kept has the protein(s) and the step names `kept_enzyme`."""
    wrap = {"name": name, "generation_reason": "single_protein_pathwhiz_wrapper", "components": [{"name": m} for m in members]}
    if meta:
        wrap["mapping_meta"] = meta
    ent = {"compounds": [cmp_("a", "CHEBI:1"), cmp_("b", "CHEBI:2")], "proteins": [{"name": m} for m in members if m != "Unknown"] + ([{"name": "Unknown", "pathbank_protein_id": 9659}] if with_sentinel else []),
           "protein_complexes": [wrap]}
    p = {"entities": ent, "processes": {"reactions": [{"name": "r", "inputs": ["a"], "outputs": ["b"], "enzymes": [{"entity": name, "entity_type": "protein_complex"}]}],
                                         "transports": [], "interactions": []}}
    k = copy.deepcopy(p)
    k["entities"]["protein_complexes"] = []
    k["entities"]["proteins"] = [{"name": x} for x in kept_proteins]
    k["processes"]["reactions"][0]["enzymes"] = [{"entity": kept_enzyme, "entity_type": "protein"}]
    return p, k


def _step1(p, k):
    return [x["detail"] for x in OC._unwrapped_findings(p, k)]


def test_row5_a_wrapper_complex_that_is_now_its_protein_is_no_loss():
    p, k = _w5()
    assert _step1(p, k) == []


def test_row5_the_unknown_placeholder_is_dropped_by_design_and_its_wrapper_is_the_protein_of_its_functional_name():
    p, k = _w5(members=("Unknown",), kept_proteins=("BioD",), kept_enzyme="BioD", name="BioD complex", with_sentinel=True)
    assert _step1(p, k) == []  # protein 'Unknown' gone, wrapper over it is protein BioD (the name without ' complex')
    p, k = _w5(members=("Unknown",), kept_proteins=("DAPA aminotransferase",), kept_enzyme="DAPA aminotransferase", name="BioA complex", with_sentinel=True,
               meta={"functional_enzyme_name": "DAPA aminotransferase"})
    assert _step1(p, k) == []
    p, k = _w5(members=("Unknown",), kept_proteins=("Other",), kept_enzyme="Other", name="BioD complex", with_sentinel=True)
    assert [x for x in _step1(p, k) if "BioD complex" in x]  # another protein in its place is no rewrite
    p, k = _w5()
    p["entities"]["proteins"].append({"name": "Ghost"})
    assert [x for x in _step1(p, k) if "protein 'Ghost'" in x]  # a real protein that is gone is still a loss


def test_row5_a_wrapper_whose_protein_is_gone_or_replaced_is_still_a_loss():
    p, k = _w5(kept_proteins=(), kept_enzyme="Other")  # the protein vanished
    assert any("protein complex 'BioA complex'" in x and "dropped before drawing" in x for x in _step1(p, k))
    p, k = _w5(kept_proteins=("Other",), kept_enzyme="Other")  # a different molecule in its place
    assert any("protein complex 'BioA complex'" in x and "dropped before drawing" in x for x in _step1(p, k))
    p, k = _w5()
    k["entities"]["protein_complexes"] = copy.deepcopy(p["entities"]["protein_complexes"])  # kept the complex too: nothing was rewritten, nothing lost
    assert _step1(p, k) == []


def test_row5_the_protein_must_stand_in_the_same_role_of_the_same_step():
    p, k = _w5()
    k["processes"]["reactions"][0]["enzymes"] = []
    k["processes"]["reactions"][0]["modifiers"] = [{"entity": "BioA", "entity_type": "protein"}]  # the catalyst became a modifier
    assert any("became the protein 'BioA'" in x and "enzymes" in x for x in _step1(p, k))
    p, k = _w5(kept_enzyme="Other")  # the protein is in the model but the step names another
    assert any("became the protein 'BioA'" in x for x in _step1(p, k))


def test_row5_a_wrapper_complex_of_two_proteins_that_vanishes_is_still_an_error():
    p, k = _w5(members=("BioA", "BioB"), kept_proteins=("BioA", "BioB"), kept_enzyme="BioA")
    assert any("protein complex 'BioA complex'" in x for x in _step1(p, k))  # two members: not a wrapper rewrite, even with both proteins in kept
    p, k = _w5(members=("BioA",))
    p["entities"]["protein_complexes"][0].pop("generation_reason")  # a complex the paper names, not a generated wrapper
    assert any("protein complex 'BioA complex'" in x for x in _step1(p, k))


def test_row5_model_vs_drawing_reports_no_step1_error_for_the_rewrite():
    from t2pw.vision.drawing_model import from_payload
    p, k = _w5()
    dm, rep = from_payload(k, "t")
    assert not [x for x in OC.model_vs_drawing(p, k, dm, rep, {}) if x["where"] == "payload->drawing input"]
    p, k = _w5(kept_proteins=())
    dm, rep = from_payload(k, "t")
    assert [x for x in OC.model_vs_drawing(p, k, dm, rep, {}) if x["where"] == "payload->drawing input"]


# ---- round 7: _effect must not read "inactivates" / "deactivates" as an activation ("activat" is a substring of both) ----

@pytest.mark.parametrize("text, want", [
    ("inactivates", "inhibition"), ("piperonylic acid inactivates cinnamate 4-hydroxylase", "inhibition"), ("deactivates", "inhibition"),
    ("inactivation", "inhibition"), ("deactivation", "inhibition"), ("is inactivated by", "inhibition"), ("Inactivated", "inhibition"),
    ("inhibits", "inhibition"), ("represses", "inhibition"), ("downregulates", "inhibition"), ("disinhibits", "activation"), ("derepresses", "activation"),
    ("activates", "activation"), ("activation", "activation"), ("activator", "activation"), ("allosteric activation", "activation"),
    ("reactivates", "activation"), ("stimulates", "activation"), ("induces", "activation"), ("upregulates", "activation"), ("up-regulates", "activation"),
    ("", "unspecified"), (None, "unspecified"),
    # round 8 (review 6 S1): "in"/"de" count only at a word start; inside a compound the noun and the verb are separate words
    ("calmodulin-activated", "activation"), ("protein-activated", "activation"), ("cyclin-activating", "activation"), ("peptide-activated", "activation"),
    ("peptide-repressed", "inhibition"), ("nucleotide-repressed", "inhibition"), ("de-activates", "inhibition"), ("de-repressed", "activation"),
    ("light-inactivated", "inhibition"), ("autoinactivation", "inhibition"),
])
def test_round7_effect_reads_inactivation_as_inhibition(text, want):
    assert OC._effect(text) == want
