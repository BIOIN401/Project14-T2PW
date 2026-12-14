"""F22: a missing UniProt/DrugBank id (or species) is a note on the drawing and the SBML, never a refusal.

PWML is not a deliverable of the web run, so the PWML-importer identity rules (quarantine's
``protein_missing_external_identity`` / ``protein_missing_species``, the final Stage-3 gate's three identity
errors) only apply under ``strict_db``; the run sets ``strict_db`` off. Checks that protect biology or SBML
correctness stay refusals, and a quarantine refusal names its reason in the gate message.
"""

from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from test_strict_quarantine import _glutathione_payload  # noqa: E402

from t2pw.pipeline.export_mode import coerce_mode  # noqa: E402
from t2pw.pipeline.gate_reports import (  # noqa: E402
    ARTIFACT_SET_VERSION,
    ARTIFACT_SET_VERSION_KEY,
    REASON_FINAL_REPORT_MISSING,
    gate_verdict,
)
from t2pw.pipeline.process_normalizer import GateValidationError, run_strict_post_normalization_gates  # noqa: E402
from t2pw.pipeline.strict_quarantine import quarantine_and_close  # noqa: E402
from t2pw.service.postpipeline import freeze_canonical_payload  # noqa: E402
from t2pw.vision.generate import _mark_no_database_id  # noqa: E402


def _receptor_payload() -> dict:
    """The check9 gibberellin shape: a receptor protein with a species and no id, bound by a compound."""
    p = _glutathione_payload()
    p["entities"]["proteins"].append({"name": "GID1", "species": "Homo sapiens"})
    p["entities"]["compounds"].append({"name": "gibberellin"})
    p["element_locations"]["compound_locations"].append({"compound": "gibberellin", "biological_state": "cytosol"})
    p["element_locations"]["protein_locations"].append({"protein": "GID1", "biological_state": "cytosol"})
    p["processes"]["interactions"].append(
        {"entity_1": "gibberellin", "entity_2": "GID1", "name": "gibberellin binds GID1", "relationship": "binding"}
    )
    return p


def _freeze(payload: dict, strict_db: bool, tmp_path: Path) -> dict:
    return freeze_canonical_payload(
        payload, strict_db=strict_db, outputs_dir=tmp_path, pathway_context=None,
        export_mode=coerce_mode("pathwhiz"), research_mode=False, tmp=tmp_path,
    )


def test_a_protein_without_an_id_and_its_interaction_survive_with_the_no_id_flag(tmp_path: Path) -> None:
    payload = _receptor_payload()
    frozen = _freeze(deepcopy(payload), False, tmp_path)

    assert frozen["quarantine_ok"] is True, frozen["quarantine_result"].get("refusal_reasons")
    assert frozen["final_stage3_gate_report"]["ok"] is True, frozen["final_stage3_gate_report"].get("errors")
    kept = frozen["payload"]
    assert "GID1" in [r["name"] for r in kept["entities"]["proteins"]]
    assert [i["name"] for i in kept["processes"]["interactions"]] == ["gibberellin binds GID1"]

    _mark_no_database_id(kept)  # what the drawing and the SBML read
    assert [r.get("no_database_id") for r in kept["entities"]["proteins"] if r["name"] == "GID1"] == [True]
    assert not any(r.get("no_database_id") for r in kept["entities"]["proteins"] if r["name"] != "GID1")


def test_a_protein_without_a_species_is_not_refused_either(tmp_path: Path) -> None:
    payload = _receptor_payload()
    payload["entities"]["proteins"][-1].pop("species")
    frozen = _freeze(payload, False, tmp_path)
    assert frozen["quarantine_ok"] is True
    assert frozen["final_stage3_gate_report"]["ok"] is True


def test_the_pwml_identity_rules_still_apply_when_strict_db_is_on(tmp_path: Path) -> None:
    """The explicit PWML path (the Streamlit checkbox, default on) is not weakened."""
    payload = _receptor_payload()
    strict = quarantine_and_close(deepcopy(payload), strict_db=True)
    assert not strict.ok or len(strict.payload["processes"]["interactions"]) == 0
    try:
        run_strict_post_normalization_gates(deepcopy(payload))
    except GateValidationError as exc:
        reasons = [e["reason"] for e in exc.details["errors"]]
        assert any("missing a UniProt or DrugBank identifier" in r for r in reasons)
    else:  # pragma: no cover
        raise AssertionError("the default gate must still demand an identity")


def test_a_real_refusal_is_still_a_refusal_with_strict_db_off(tmp_path: Path) -> None:
    """A name that is both a compound and a protein would make an untrue drawing and an invalid SBML."""
    payload = _glutathione_payload()
    payload["entities"]["compounds"].append({"name": "GCLC", "synonyms": ["glycine"], "chebi_id": "CHEBI:15428"})
    payload["entities"]["proteins"].append({"name": "GCLC", "species": "Homo sapiens", "mapped_ids": {"uniprot": "P48506"}})
    payload["entities"]["protein_complexes"].append(
        {"name": "glutamate-cysteine ligase complex", "class": "protein_complex", "species": "Homo sapiens",
         "components": [{"name": "GCLC", "stoichiometry": 1}]}
    )
    payload["processes"]["reactions"][0]["enzymes"] = [{"entity": "glutamate-cysteine ligase complex"}]

    frozen = _freeze(payload, False, tmp_path)
    assert frozen["quarantine_ok"] is False
    assert any(r.startswith("entity_type_overlap") for r in frozen["quarantine_result"]["refusal_reasons"])


def test_a_broken_reference_still_fails_the_final_gate_with_strict_db_off() -> None:
    payload = _glutathione_payload()
    payload["processes"]["reactions"][0]["enzymes"] = [{"entity": "no such protein"}]
    try:
        run_strict_post_normalization_gates(payload, require_db_identity=False)
    except GateValidationError:
        return
    raise AssertionError("an undeclared enzyme must still fail the gate")


def test_the_gate_message_carries_the_quarantine_refusal() -> None:
    base = {ARTIFACT_SET_VERSION_KEY: ARTIFACT_SET_VERSION}
    refused = gate_verdict({**base, "quarantine_refused": True, "quarantine_refusal_reasons": ["unexportable_entity:1"]})
    assert refused.failed and refused.reason == REASON_FINAL_REPORT_MISSING
    assert "unexportable_entity:1" in refused.detail

    plain = gate_verdict(base)
    assert plain.failed and plain.reason == REASON_FINAL_REPORT_MISSING and plain.detail == ""


def test_the_run_sets_strict_db_off_for_drawing_and_sbml(monkeypatch) -> None:
    from t2pw.service import driver_bridge as bridge
    from t2pw.service import extraction as ex
    from t2pw.service import pathway as pw

    def boom(*_a, **_k):
        raise RuntimeError("stop after the state is set up")

    monkeypatch.setattr(ex, "run_extraction", boom)
    request = pw.PathwayRequest(texts=("Some paper text.",))
    paper, problem = bridge._paper(request)
    assert problem is None
    _outcome, state = pw.run_paper(paper, request, None)
    assert state["pwml_strict_db"] is False
