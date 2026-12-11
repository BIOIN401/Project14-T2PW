"""OQ-20: the drawing and the SBML are built under output rules, not the PathWhiz format rules.

An unidentified protein, the steps it catalyses and the regulation it takes part in survive; a generated single-protein wrapper is
its protein; the "Unknown" placeholder never appears; what the paper names and no step uses goes to ``mentioned_not_placed``;
the PWML export of the same payload is not changed. No network, no LLM.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from t2pw.pipeline.process_normalizer import drop_process_orphan_proteins  # noqa: E402
from t2pw.pipeline.strict_quarantine import quarantine_and_close  # noqa: E402
from t2pw.vision import generate as G  # noqa: E402
from t2pw.vision.payload import build_big_payload, recover_for_output  # noqa: E402
from t2pw.vision.view import DEFAULT, view  # noqa: E402

LINEAGE = [{"stage": "paper_extraction", "origin": "paper_stated", "support": "unsupported", "paper_explicit": "explicit",
            "reason": "x", "review_required": False, "uncertainty": "", "sources": []}]


def _payload() -> dict:
    """Two-step pathway whose second enzyme (BioF) has a database id but whose first (BioX) has none."""
    return {
        "metadata": {"pathway_name": "Demo", "pathway_subject": "Metabolic", "organism": "Homo sapiens",
                     "key_compounds": ["A", "B", "C"], "key_proteins": ["BioF"]},
        "entities": {
            "species": [{"name": "Homo sapiens", "taxonomy_id": "9606"}],
            "subcellular_locations": [{"name": "cytosol"}],
            "compounds": [{"name": n} for n in ("A", "B", "C")],
            "proteins": [{"name": "BioF", "species": "Homo sapiens", "mapped_ids": {"uniprot": "P48506"}},
                         {"name": "BioX", "species": "Homo sapiens"}],
            "protein_complexes": [], "nucleic_acids": [],
        },
        "biological_states": [{"name": "cytosol", "species": "Homo sapiens", "subcellular_location": "cytosol"}],
        "element_locations": {"compound_locations": [{"compound": n, "biological_state": "cytosol"} for n in ("A", "B", "C")],
                              "protein_locations": [{"protein": "BioF", "biological_state": "cytosol"},
                                                    {"protein": "BioX", "biological_state": "cytosol"}]},
        "processes": {
            "reactions": [
                {"name": "A to B", "inputs": ["A"], "outputs": ["B"], "enzymes": [{"entity": "BioX"}], "biological_state": "cytosol"},
                {"name": "B to C", "inputs": ["B"], "outputs": ["C"], "enzymes": [{"entity": "BioF"}], "biological_state": "cytosol"},
            ],
            "transports": [], "interactions": [],
        },
    }


def _names(p: dict, bucket: str) -> list:
    return [r["name"] for r in p["entities"].get(bucket, [])]


def test_unidentified_protein_and_its_step_survive_to_the_drawing_model_and_the_sbml() -> None:
    p = _payload()
    strict = quarantine_and_close(copy.deepcopy(p), strict_db=True, pathway_context={"key_compounds": ["A", "B", "C"]})
    assert "BioX" not in [r["name"] for r in strict.payload["entities"]["proteins"]]  # the PWML rule: BioX is not kept as itself (control)

    kept = G._kept(p, {"pathway_context": {"key_compounds": ["A", "B", "C"]}})
    assert [r["name"] for r in kept["processes"]["reactions"]] == ["A to B", "B to C"]
    bio_x = next(r for r in kept["entities"]["proteins"] if r["name"] == "BioX")
    assert bio_x["no_database_id"] is True
    assert "no_database_id" not in next(r for r in kept["entities"]["proteins"] if r["name"] == "BioF")

    dm, _ = G._dm(kept, {})
    assert any(e["name"] == "BioX" and e["no_database_id"] for e in dm["entities"]["proteins"])
    assert len(dm["processes"]["reactions"][0]["enzymes"]) == 1

    from t2pw.clean_model.builder import build_from_payload
    model = build_from_payload(kept, {})
    assert "no_database_id" in next(x for x in model.proteins if x.name.value == "BioX").flags
    sbml = G._sbml(kept, {})
    assert 'name="BioX"' in sbml and "named only as Unknown" not in sbml  # a protein with no id is a species, not the placeholder


def test_a_regulation_link_with_an_unidentified_regulator_survives_and_is_recovered_from_the_run_folder(tmp_path) -> None:
    final = _payload()
    final["processes"]["reactions"] = final["processes"]["reactions"][1:]  # what the PWML freeze left
    final["entities"]["proteins"] = [r for r in final["entities"]["proteins"] if r["name"] == "BioF"]
    final["element_locations"]["protein_locations"] = final["element_locations"]["protein_locations"][:1]
    row = {"entity_1": "BirA", "entity_2": "bioDABFWX operon", "name": "BirA represses biotin operon", "relationship": "inhibition",
           "evidence": "transcriptionally repressed by BirA", "provenance_lineage": LINEAGE + [{"stage": "quarantine", "origin": "excluded"}]}
    (tmp_path / "quarantine_report.json").write_text(json.dumps({"quarantined": [
        {"bucket": "interactions", "state": "quarantined_unmapped_entity", "reason": "protein_missing_external_identity", "original_process": row},
        {"bucket": "reactions", "state": "quarantined_out_of_scope", "reason": "out_of_scope", "original_process": {"name": "no", "inputs": ["A"], "outputs": ["B"]}},
    ]}), encoding="utf-8")
    (tmp_path / "merged_payload.json").write_text(json.dumps({"entities": {
        "proteins": [{"name": "BirA", "class": "protein"}], "nucleic_acids": [{"name": "bioDABFWX operon", "class": "gene"}]}}), encoding="utf-8")

    rec = recover_for_output(final, tmp_path)["output_recovered"]
    assert [r["name"] for r in rec["processes"]["interactions"]] == ["BirA represses biotin operon"]  # only the identity omission
    assert "quarantine" not in [e["stage"] for e in rec["processes"]["interactions"][0]["provenance_lineage"]]
    assert sorted(rec["entities"]) == ["nucleic_acids", "proteins"]

    big = build_big_payload(final, run_dir=tmp_path)
    assert final["processes"]["interactions"] == []  # the payload rows are never touched
    kept = G._kept(view(big, DEFAULT), {})
    assert [r["name"] for r in kept["processes"]["interactions"]] == ["BirA represses biotin operon"]
    assert "BirA" in _names(kept, "proteins") and "bioDABFWX operon" in _names(kept, "nucleic_acids")
    dm, rep = G._dm(kept, {})
    assert len(dm["processes"]["interactions"]) == 1 and not rep["interactions_skipped"]
    assert "BirA" in G._sbml(kept, {})


def test_an_orphan_protein_lands_in_mentioned_not_placed_with_its_role_and_quote(tmp_path) -> None:
    p = _payload()
    p["entities"]["proteins"].append({"name": "P-gp", "class": "transporter", "species": "Homo sapiens"})
    drop_process_orphan_proteins(p)  # records the row in quarantined_proteins; the output path reads that record
    assert "mentioned_not_placed" not in p  # the frozen payload (and its golden digests) is not changed by OQ-20
    e = next(x for x in recover_for_output(p, tmp_path)["mentioned_not_placed"] if x["name"] == "P-gp")
    assert (e["entity_type"], e["role"], e["source"]) == ("protein", "transporter", "drop_process_orphan_proteins")
    assert "P-gp" not in _names(p, "proteins")

    # the other removal path: a protein the strict quarantine dropped, found in removed_entity_report.json; the quote is the paper's
    (tmp_path / "removed_entity_report.json").write_text(json.dumps({"removed_entities": [
        {"bucket": "proteins", "name": "BCRP", "reason": "degree_zero_after_quarantine"}]}), encoding="utf-8")
    (tmp_path / "merged_payload.json").write_text(json.dumps({"entities": {"proteins": [{"name": "BCRP", "class": "protein"}]}}), encoding="utf-8")
    (tmp_path / "01_source_text.txt").write_text("Intro. Membrane transporters including BCRP have been implicated in disposition. End.", encoding="utf-8")
    final = _payload()
    got = recover_for_output(final, tmp_path)["mentioned_not_placed"]
    assert [(x["name"], x["entity_type"], x["role"], x["source"]) for x in got] == [("BCRP", "protein", "transporter", "pre_export_strict_quarantine")]
    assert got[0]["evidence"].startswith("Membrane transporters including BCRP")
    kept = G._kept(view(build_big_payload(final, run_dir=tmp_path), DEFAULT), {})
    assert [x["name"] for x in kept["mentioned_not_placed"]] == ["BCRP"]
    assert "BCRP" not in _names(kept, "proteins")  # never drawn, never put on a step


def test_a_generated_wrapper_is_its_protein_and_unknown_never_appears() -> None:
    p = _payload()
    p["entities"]["proteins"][1] = {"name": "Unknown", "pathbank_protein_id": 9659, "uniprot_id": "Unknown",
                                    "mapped_ids": {"uniprot": "Unknown", "pathbank_protein_id": 9659}, "identity_status": "placeholder"}
    p["entities"]["protein_complexes"] = [
        {"name": "BioF complex", "generated": True, "generation_reason": "single_protein_pathwhiz_wrapper", "species": "Homo sapiens",
         "components": [{"name": "BioF", "stoichiometry": 1}]},
        {"name": "BioX", "generated": True, "generation_reason": "single_protein_pathwhiz_wrapper", "species": "Homo sapiens",
         "identity_status": "placeholder", "mapping_meta": {"functional_enzyme_name": "BioX"},
         "components": [{"name": "Unknown", "stoichiometry": 1, "pathbank_protein_id": 9659}]}]
    p["processes"]["reactions"][0]["enzymes"] = [{"entity": "BioX", "entity_type": "protein_complex", "role": "catalyst"}]
    p["processes"]["reactions"][1]["enzymes"] = [{"entity": "BioF complex", "entity_type": "protein_complex", "role": "catalyst"}]
    p["element_locations"]["protein_locations"] = []
    before = copy.deepcopy(p)

    kept = copy.deepcopy(p)  # the wrapper rule on its own: the quarantine in front of it has its own tests
    G._single_proteins(kept)
    G._mark_no_database_id(kept)
    assert p == before  # the payload row (what PWML reads) is not changed
    assert _names(kept, "protein_complexes") == []
    assert sorted(_names(kept, "proteins")) == ["BioF", "BioX"]
    assert next(r for r in kept["entities"]["proteins"] if r["name"] == "BioX")["no_database_id"] is True
    assert [a["entity"] for r in kept["processes"]["reactions"] for a in r["enzymes"]] == ["BioX", "BioF"]
    assert {a["entity_type"] for r in kept["processes"]["reactions"] for a in r["enzymes"]} == {"protein"}
    dm, _ = G._dm(kept, {})
    assert dm["entities"]["protein_complexes"] == []
    assert "Unknown" not in json.dumps(kept["entities"]) + G._sbml(kept, {})


def test_pwml_export_of_the_same_payload_is_byte_identical(monkeypatch) -> None:
    seen = []
    monkeypatch.setattr(G, "_export_pwml", lambda v, opts, offline=True: (seen.append(v) or (b"<pwml/>", {}, None)))
    G._MEMO.clear()
    plain = build_big_payload(_payload())
    with_rows = copy.deepcopy(plain)
    with_rows["base"]["output_recovered"] = {"processes": {"interactions": [{"name": "x", "entity_1": "BirA", "entity_2": "O"}]}}
    with_rows["base"]["mentioned_not_placed"] = [{"name": "P-gp", "entity_type": "protein"}]
    a = G.generate(plain, DEFAULT, "pwml")
    b = G.generate(with_rows, DEFAULT, "pwml")
    assert a == b
    assert seen[0] == seen[1] == view(plain, DEFAULT)  # the exporter was handed the same payload both times


# ---------------------------------------------------------------- review 1 round

def test_the_role_word_is_read_from_the_first_sentence_that_gives_one() -> None:
    from t2pw.vision.payload import _quote
    sents = ["Abbreviations: OATP1B1: organic anion transporting polypeptide 1B1; MRP2: multidrug resistance protein 2.",
             "Membrane transporters, including P-gp, BCRP and OATP1B1, have been implicated in its disposition."]
    q, role = _quote("OATP1B1", sents)
    assert role == "transporter" and q.startswith("Membrane transporters")
    q, role = _quote("MRP2", sents)  # named once, in the list only: its first sentence, no role
    assert (q.startswith("Abbreviations"), role) == (True, "")


def _actor_drop_run(tmp_path, *, with_actor: bool, merged_name: str = "B to C", extra_actor: bool = False):
    final = _payload()
    final["processes"]["reactions"] = final["processes"]["reactions"][1:]  # "B to C", BioF only
    final["entities"]["proteins"] = final["entities"]["proteins"][:1]
    final["element_locations"]["protein_locations"] = final["element_locations"]["protein_locations"][:1]
    final["quarantined_proteins"] = [
        {"name": "BioX", "reason": "reaction_enzyme_protein_dropped_no_external_id", "pass": "map_payload.enzyme_complex_rewrite",
         "action": "dropped_from_reaction_actor_list", "process": "B to C", "json_pointer": "/processes/reactions/0/enzymes/1"},
        {"name": "BioX", "reason": "not_referenced_by_any_surviving_process", "pass": "drop_process_orphan_proteins",
         "action": "quarantined_from_entities_proteins", "original_row": {"name": "BioX", "class": "protein", "species": "Homo sapiens"}}]
    actors = [{"protein": "BioF"}] + ([{"protein": "BioX", "evidence": "BioX may act with BioF", "provenance": "inferred", "confidence": 0.7}] if with_actor else [])
    steps = [{"name": merged_name, "inputs": ["B"], "outputs": ["C"], "enzymes": actors}]
    if extra_actor:  # a second merged step of the same reaction that names BioX differently
        steps.append({"name": "B to C again", "inputs": ["B"], "outputs": ["C"], "enzymes": [{"protein": "BioX", "evidence": "another sentence"}]})
    (tmp_path / "merged_payload.json").write_text(json.dumps({"processes": {"reactions": steps},
                                                                 "entities": {"proteins": [{"name": "BioX", "class": "protein"}]}}), encoding="utf-8")
    return final


def test_an_actor_an_identity_rule_took_off_a_step_is_put_back_on_that_step(tmp_path) -> None:
    final = _actor_drop_run(tmp_path, with_actor=True)
    rec = recover_for_output(final, tmp_path)
    assert [(a["step"], a["field"], a["actor"]["entity"]) for a in rec["output_recovered"]["actors"]] == [("B to C", "enzymes", "BioX")]
    assert "mentioned_not_placed" not in rec  # it is on a step: not "no step"
    kept = G._kept(view(build_big_payload(final, run_dir=tmp_path), DEFAULT), {})
    assert len(final["processes"]["reactions"][0]["enzymes"]) == 1  # the payload row itself is not touched
    step = kept["processes"]["reactions"][0]
    bio_x = next(a for a in step["enzymes"] if a["entity"] == "BioX")
    assert bio_x["provenance"] == "inferred" and bio_x["evidence"] == "BioX may act with BioF"  # its own, not invented
    assert next(r for r in kept["entities"]["proteins"] if r["name"] == "BioX")["no_database_id"] is True
    dm, _ = G._dm(kept, {})
    assert sorted(e["name"] for e in dm["entities"]["proteins"]) == ["BioF", "BioX"] and len(dm["processes"]["reactions"][0]["enzymes"]) == 2
    assert 'name="BioX"' in G._sbml(kept, {})


def test_an_actor_drop_that_cannot_be_put_back_is_listed_with_its_step(tmp_path) -> None:
    got = recover_for_output(_actor_drop_run(tmp_path, with_actor=False), tmp_path)
    (e,) = got["mentioned_not_placed"]
    assert e["name"] == "BioX" and e["reason"].startswith("dropped from the enzymes of step 'B to C'") and "no step row" in e["reason"]
    assert "output_recovered" not in got


def test_removed_as_a_step_actor_and_unquoted_entries_say_so(tmp_path) -> None:
    (tmp_path / "removed_entity_report.json").write_text(json.dumps({"removed_entities": [
        {"bucket": "enzymes", "name": "Spx synthase", "reason": "ambiguous_entity_type:a+b",
         "detail": {"actor_removed_from": [{"process_name": "spx reaction"}]}},
        {"bucket": "proteins", "name": "spx synthase", "reason": "degree_zero_after_quarantine"},
        {"bucket": "proteins", "name": "PPARd", "reason": "degree_zero_after_quarantine"},
        {"bucket": "proteins", "name": "ZZZ", "reason": "degree_zero_after_quarantine"}]}), encoding="utf-8")
    (tmp_path / "merged_payload.json").write_text(json.dumps({"entities": {"proteins": [
        {"name": "PPARd", "raw_name": "PPAR\u03b3/\u03b4", "class": "protein"}]}}), encoding="utf-8")
    (tmp_path / "01_source_text.txt").write_text("Intro. PPAR\u03b3/\u03b4 regulates lipid use in muscle. End.", encoding="utf-8")
    got = {e["name"]: e for e in recover_for_output(_payload(), tmp_path)["mentioned_not_placed"]}
    assert got["spx synthase"]["reason"] == "removed from step 'spx reaction': ambiguous entity type:a+b"
    assert got["PPARd"]["evidence"].startswith("PPAR\u03b3/\u03b4 regulates")  # found through its raw_name
    assert "evidence" not in got["ZZZ"] and got["ZZZ"]["evidence_note"] == "no sentence of the paper names it under this name"


def test_a_nucleic_acid_with_no_identifier_is_marked_too() -> None:
    p = {"entities": {"nucleic_acids": [{"name": "op"}, {"name": "g", "mapped_ids": {"ncbi": "1"}}], "proteins": []}}
    G._mark_no_database_id(p)
    assert [r.get("no_database_id") for r in p["entities"]["nucleic_acids"]] == [True, None]


def test_paper_only_scope_filters_recovered_rows_by_lineage() -> None:
    mk = lambda n, lin: {"name": n, "entity_1": "BirA", "entity_2": "Op", "provenance_lineage": lin}  # noqa: E731
    v = {"output_recovered": {"processes": {"interactions": [mk("from paper", LINEAGE), mk("from nowhere", [])]},
                              "entities": {"proteins": [{"name": "BirA"}, {"name": "Other"}]}}}
    got = G._paper_recovered(v)["output_recovered"]
    assert [r["name"] for r in got["processes"]["interactions"]] == ["from paper"]
    assert [r["name"] for r in got["entities"]["proteins"]] == ["BirA"]


# ---------------------------------------------------------------- review 2 round

def test_a_list_tie_needs_list_items_between_the_keyword_and_the_name() -> None:
    from t2pw.vision.payload import _quote
    urea = "Ornithine can act on HSCs via receptors including p75NTR and, through ARG1-mediated pathways, further promote collagen synthesis."
    assert _quote("p75NTR", [urea])[1] == "receptor"
    assert _quote("collagen", [urea])[1] == ""  # a word after the list is not a receptor
    irino = ["Transporters such as P-glycoprotein (P-gp), breast cancer resistance protein (BCRP), and OATP family transporters (OATP) have been studied.",
             "Although membrane transporters\u2014including P-gp, BCRP, and OATP1B1, OATP1B3, OATP2B1\u2014have been implicated in the disposition of irinotecan."]
    for name in ("P-gp", "BCRP", "OATP1B1", "OATP1B3", "OATP2B1"):
        assert _quote(name, irino)[1] == "transporter", name


def test_the_step_is_matched_by_inputs_and_outputs_when_the_merged_name_differs(tmp_path) -> None:
    rec = recover_for_output(_actor_drop_run(tmp_path, with_actor=True, merged_name="BioX reaction"), tmp_path)
    assert [(a["step"], a["actor"]["entity"], a["actor"]["provenance"]) for a in rec["output_recovered"]["actors"]] == [("B to C", "BioX", "inferred")]


def test_two_different_actor_dicts_are_not_guessed_between(tmp_path) -> None:
    got = recover_for_output(_actor_drop_run(tmp_path, with_actor=True, merged_name="BioX reaction", extra_actor=True), tmp_path)
    assert "output_recovered" not in got
    (e,) = got["mentioned_not_placed"]
    assert e["name"] == "BioX" and "names it 2 times differently" in e["reason"]


def test_a_protein_taken_off_a_transport_by_the_role_claim_rule_goes_back_on_it(tmp_path) -> None:
    final = _payload()
    final["processes"]["transports"] = [{"name": "T1", "cargo": "A", "transporters": []}]
    final["quarantined_process_claims"] = [{"json_pointer": "/processes/transports/0/transporters/0", "actor": "BioY", "role": "catalyst",
                                            "action": "quarantined_from_process_actors", "reason": "declared_role_is_not_a_transporter_claim",
                                            "original_actor": {"evidence": "E1", "entity": "BioY", "protein": "BioY"}}]
    merged = {"processes": {"transports": [{"name": "T1", "transporters": [{"protein": "BioY", "evidence": "E1"}]}]},
              "entities": {"proteins": [{"name": "BioY", "class": "protein"}]}}
    (tmp_path / "merged_payload.json").write_text(json.dumps(merged), encoding="utf-8")
    got = recover_for_output(final, tmp_path)
    (a,) = got["output_recovered"]["actors"]
    assert (a["bucket"], a["step"], a["field"], a["actor"]["entity"], a["actor"]["evidence"], a["actor"]["role"]) == ("transports", "T1", "transporters", "BioY", "E1", "transporter")
    assert "mentioned_not_placed" not in got
    merged["processes"]["transports"][0]["transporters"][0]["evidence"] = "other"  # the merged row no longer matches the record: not guessed
    (tmp_path / "merged_payload.json").write_text(json.dumps(merged), encoding="utf-8")
    (e,) = recover_for_output(final, tmp_path)["mentioned_not_placed"]
    assert e["reason"].startswith("removed from transport 'T1': declared role is not a transporter claim")


def test_an_actor_whose_step_is_not_in_the_view_is_listed_not_lost() -> None:
    v = {"processes": {"reactions": []}, "output_recovered": {"actors": [
        {"bucket": "reactions", "step": "gone", "field": "enzymes", "actor": {"entity": "BioX", "evidence": "E"}}]}}
    w = G._merge_recovered(v)
    assert [(e["name"], e["evidence"]) for e in w["mentioned_not_placed"]] == [("BioX", "E")]


def test_the_sbml_does_not_list_a_put_back_row_as_omitted(tmp_path) -> None:
    from t2pw.clean_model.builder import build_from_payload
    final = _actor_drop_run(tmp_path, with_actor=True)
    kept = G._kept(view(build_big_payload(final, run_dir=tmp_path), DEFAULT), {})
    assert "BioX" in _names(kept, "proteins") and any(q.get("name") == "BioX" for q in kept["quarantined_proteins"])
    assert not [r for r in build_from_payload(kept, {}).removed if r.name == "BioX"]


# ---------------------------------------------------------------- review 3 round

def _omitted(payload: dict, run_dir=None) -> set:
    from t2pw.clean_model.builder import build_from_payload
    return {(r.kind, r.name) for r in build_from_payload(payload, {}, str(run_dir) if run_dir else None).removed}


def test_an_actor_dropped_from_a_step_that_is_gone_stays_omitted_even_if_the_protein_is_written_elsewhere() -> None:
    p = _payload()  # BioX is written, an enzyme of "A to B"
    p["quarantined_proteins"] = [
        {"name": "BioX", "action": "dropped_from_reaction_actor_list", "process": "a step that is gone", "reason": "reaction_enzyme_protein_dropped_no_external_id"},
        {"name": "BioX", "action": "dropped_from_reaction_actor_list", "process": "A to B", "reason": "reaction_enzyme_protein_dropped_no_external_id"}]
    p["quarantined_process_claims"] = [{"json_pointer": "/processes/reactions/1/enzymes/0", "actor": "BioX", "reason": "declared_role_is_not_a_transporter_claim"}]
    got = _omitted(p)
    assert ("protein", "BioX") in got  # the gone step's omission stays (one entry per record; the two others name steps BioX acts on, and are hidden)
    p["quarantined_proteins"] = p["quarantined_proteins"][1:]
    assert not [x for x in _omitted(p) if x[1] == "BioX" and x[0] == "protein"]  # put back on "A to B": not omitted
    assert ("process_claim", "BioX") in _omitted(p)  # reactions/1 is "B to C", where BioX is no actor


def test_a_removed_gene_is_not_hidden_by_a_protein_of_the_same_name(tmp_path) -> None:
    p = _payload()
    p["entities"]["proteins"].append({"name": "bioB", "class": "protein", "species": "Homo sapiens"})
    (tmp_path / "removed_entity_report.json").write_text(json.dumps({"removed_entities": [
        {"bucket": "nucleic_acids", "name": "bioB", "reason": "degree_zero_after_quarantine"},
        {"bucket": "proteins", "name": "BioX", "reason": "degree_zero_after_quarantine"}]}), encoding="utf-8")
    got = _omitted(p, tmp_path)
    assert ("entity", "bioB") in got and ("entity", "BioX") not in got  # the gene stays; the protein BioX is written


def _put_back(p: dict) -> dict:
    p["processes"]["reactions"][0]["enzymes"][0]["output_recovery"] = {"reason": "put back"}  # BioX is back on "A to B"
    return p


def _twin_record(gone: str = "BioW reaction") -> dict:  # the payload's own record: `gone` was a duplicate of the kept "A to B" chemistry
    return {"reaction_name": gone, "reason": "duplicate_locked_reaction", "action": "quarantined_from_active_reactions",
            "original_reaction": {"name": gone, "inputs": ["A"], "outputs": ["B"], "enzymes": [{"entity": "BioX"}]}}


def test_an_actor_put_back_on_a_merged_step_hides_its_drop_from_the_step_merged_away() -> None:
    p = _put_back(_payload())
    p["quarantined_locked_reactions"] = [_twin_record()]
    p["quarantined_proteins"] = [{"name": "BioX", "action": "dropped_from_reaction_actor_list", "process": "BioW reaction", "reason": "r"}]
    assert not [x for x in _omitted(p) if x[1] == "BioX" and x[0] == "protein"]
    p["quarantined_locked_reactions"] = [{**_twin_record(), "original_reaction": {"name": "BioW reaction", "inputs": ["X"], "outputs": ["Y"]}}]
    assert ("protein", "BioX") in _omitted(p)  # not the same chemistry: not a twin of "A to B"
    p["quarantined_locked_reactions"] = [{"reaction_name": "BioW reaction", "merged_into": {"reaction_name": "A to B"}}]
    assert ("protein", "BioX") not in _omitted(p)  # a twin named by the record


def test_an_actor_put_back_on_one_step_does_not_hide_its_drop_from_an_unrelated_gone_step() -> None:
    p = _put_back(_payload())
    p["quarantined_proteins"] = [{"name": "BioX", "action": "dropped_from_reaction_actor_list", "process": "X to Y", "reason": "r"}]
    assert ("protein", "BioX") in _omitted(p)  # no twin record at all
    p["quarantined_locked_reactions"] = [_twin_record("X to Y")]  # a record for X to Y, but its chemistry is that of "A to B": that IS a twin
    assert ("protein", "BioX") not in _omitted(p)
    p["quarantined_locked_reactions"] = [_twin_record("some other step")]  # a twin record for another step does not cover "X to Y"
    assert ("protein", "BioX") in _omitted(p)


def test_an_actor_put_back_on_one_step_does_not_hide_its_drop_from_a_step_that_is_drawn(tmp_path) -> None:
    p = _put_back(_payload())  # BioX acts on "A to B" only; "B to C" is drawn and BioX is not on it
    p["quarantined_proteins"] = [{"name": "BioX", "action": "dropped_from_reaction_actor_list", "process": "B to C", "reason": "r"}]
    assert ("protein", "BioX") in _omitted(p)
    (tmp_path / "removed_entity_report.json").write_text(json.dumps({"removed_entities": [
        {"bucket": "enzymes", "name": "BioX", "reason": "r", "detail": {"actor_removed_from": [{"process_name": "B to C"}]}}]}), encoding="utf-8")
    assert ("entity", "BioX") in _omitted(_put_back(_payload()), tmp_path)


def test_a_drop_the_put_back_refused_to_guess_is_still_reported_end_to_end(tmp_path) -> None:
    from t2pw.clean_model.builder import build_from_payload
    final = _payload()  # BioX (no id) is dropped by the freeze from "A to B" and from "B to C"
    final["processes"]["reactions"][0]["enzymes"] = [{"entity": "BioF"}]
    final["entities"]["proteins"] = final["entities"]["proteins"][:1]
    final["element_locations"]["protein_locations"] = final["element_locations"]["protein_locations"][:1]
    drop = {"name": "BioX", "reason": "reaction_enzyme_protein_dropped_no_external_id", "pass": "map_payload.enzyme_complex_rewrite",
            "action": "dropped_from_reaction_actor_list"}
    final["quarantined_proteins"] = [{**drop, "process": "A to B", "json_pointer": "/processes/reactions/0/enzymes/1"},
                                     {**drop, "process": "B to C", "json_pointer": "/processes/reactions/1/enzymes/1"}]
    merged = {"processes": {"reactions": [  # "B to C" is listed twice with different evidence: the put-back refuses to guess
        {"name": "A to B", "inputs": ["A"], "outputs": ["B"], "enzymes": [{"protein": "BioF"}, {"protein": "BioX", "evidence": "E1"}]},
        {"name": "B to C", "inputs": ["B"], "outputs": ["C"], "enzymes": [{"protein": "BioF"}, {"protein": "BioX", "evidence": "E2"}]},
        {"name": "BioX reaction", "inputs": ["B"], "outputs": ["C"], "enzymes": [{"protein": "BioX", "evidence": "E3"}]}]},
        "entities": {"proteins": [{"name": "BioX", "class": "protein"}]}}
    (tmp_path / "merged_payload.json").write_text(json.dumps(merged), encoding="utf-8")
    kept = G._kept(view(build_big_payload(final, run_dir=tmp_path), DEFAULT), {})
    on = {r["name"]: [a.get("entity") for a in r.get("enzymes") or []] for r in kept["processes"]["reactions"]}
    assert "BioX" in on["A to B"] and "BioX" not in on["B to C"]
    om = [(r.kind, r.name, (r.detail or {}).get("process")) for r in build_from_payload(kept, {}, str(tmp_path)).removed]
    assert ("protein", "BioX", "B to C") in om or any(e.get("name") == "BioX" for e in kept.get("mentioned_not_placed") or []), om


def test_a_withheld_actor_given_as_a_dict_is_read_by_its_name() -> None:
    p = _payload()  # BioX acts on "A to B": a record whose actor is a dict naming it is hidden; one naming it on "B to C" is not
    p["withheld_reaction_actors"] = [{"reaction": "A to B", "actor": {"entity": "BioX"}, "name": "BioX", "reason": "r"},
                                     {"reaction": "B to C", "actor": {"entity": "BioX"}, "name": "BioX", "reason": "r"}]
    from t2pw.clean_model.builder import build_from_payload
    got = [r for r in build_from_payload(p, {}).removed if r.kind == "reaction_actor"]
    assert [r.detail["reaction"] for r in got] == ["B to C"]
