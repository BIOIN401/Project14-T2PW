"""OQ-12: tissues, fluids and a state named "extracellular" are not defaulted to "cell"; a default is marked."""

import copy
import inspect

from t2pw.curation import audit_json_llm, gap_resolver
from t2pw.curation.apply_audit_patch import apply_patch_with_policy
from t2pw.pipeline.process_normalizer import ensure_autostates
from t2pw.pwml.ir import build_pwml_ir, validate_pwml_ir

MARKER = "subcellular_location_is_default"


def _payload(states, locations=(), tissues=()):
    return {
        "entities": {
            "subcellular_locations": [{"name": n} for n in locations],
            "tissues": [{"name": n} for n in tissues],
            "compounds": [],
            "proteins": [],
        },
        "processes": {"reactions": []},
        "element_locations": {},
        "biological_states": states,
    }


def _audit_and_apply(payload):
    _, ops = audit_json_llm._deterministic_audit(payload)
    out, _report = apply_patch_with_policy(payload, ops)
    return ops, out["biological_states"]


def test_tissue_only_state_gets_no_cell():
    payload = _payload([{"name": "liver state", "species": "Homo sapiens", "tissue": "liver"}], tissues=["liver"])
    ops, states = _audit_and_apply(payload)
    assert ops == []
    assert "subcellular_location" not in states[0] and MARKER not in states[0]


def test_fluid_named_state_is_placed_by_its_name_not_defaulted():
    payload = _payload([{"name": "blood state", "species": "Homo sapiens"}], tissues=["blood"])
    ops, states = _audit_and_apply(payload)
    assert [(o["path"], o["value"], o["source"]) for o in ops] == [
        ("/biological_states/0/tissue", "blood", "state_name"),
        ("/biological_states/0/place_from_state_name", "tissue", "state_name"),
    ]
    assert states[0]["tissue"] == "blood"
    assert states[0]["place_from_state_name"] == "tissue"
    assert len(states[0]["provenance_lineage"]) == 1  # one stamp for the pair of ops
    assert "subcellular_location" not in states[0] and MARKER not in states[0]


def test_state_named_extracellular_resolves_to_extracellular():
    payload = _payload([{"name": "extracellular", "species": "Staphylococcus aureus"}], locations=["cytoplasm", "extracellular"])
    ops, states = _audit_and_apply(payload)
    assert states[0]["subcellular_location"] == "extracellular"
    assert states[0]["place_from_state_name"] == "subcellular_location"
    assert MARKER not in states[0]
    assert all(o["value"] != "cell" for o in ops)
    assert ops[0]["source"] == "state_name"


def test_state_suffix_and_case_are_ignored_for_the_name_match():
    payload = _payload([{"name": "Extracellular State", "species": "x", "tissue": "plasma"}], locations=["extracellular"])
    _, states = _audit_and_apply(payload)
    assert states[0]["subcellular_location"] == "extracellular"


def test_state_saying_nothing_gets_default_and_marker():
    payload = _payload([{"name": "intracellular", "species": "Staphylococcus aureus"}], locations=["extracellular"])
    ops, states = _audit_and_apply(payload)
    assert [o["path"] for o in ops] == [
        "/biological_states/0/subcellular_location",
        f"/biological_states/0/{MARKER}",
    ]
    assert states[0]["subcellular_location"] == "cell"
    assert states[0][MARKER] is True
    assert "place_from_state_name" not in states[0]
    assert len(states[0]["provenance_lineage"]) == 1  # location and marker ops stamp the row once


def test_stated_location_is_untouched():
    payload = _payload([{"name": "extracellular", "species": "x", "subcellular_location": "cytoplasm"}], locations=["extracellular", "cytoplasm"])
    ops, states = _audit_and_apply(payload)
    assert ops == []
    assert states[0]["subcellular_location"] == "cytoplasm" and MARKER not in states[0]


def test_stage3_issues_ask_for_a_location_only_when_the_state_has_no_place_at_all():
    payload = _payload(
        [
            {"name": "tissue only", "species": "Homo sapiens", "tissue": "liver"},
            {"name": "cell type only", "species": "Homo sapiens", "cell_type": "hepatocyte"},
            {"name": "nothing", "species": "Homo sapiens"},
            {"name": "stated", "species": "Homo sapiens", "subcellular_location": "cytosol"},
        ]
    )
    issues = gap_resolver._collect_stage3_issues(payload, max_items=50)
    flagged = [i["name"] for i in issues if i["entity_type"] == "biological_state" and i.get("needs_subcellular_location")]
    assert flagged == ["nothing"]


def test_autostate_is_not_marked_in_the_payload_yet():
    # Marking __auto_state__ moves the canonical payload hash on 10 more golden-seam legs than
    # test_c011_freeze_seam_golden_equivalence allows; held for a product-owner ruling (RESULT doc).
    payload = _payload([], locations=[])
    ensure_autostates(payload)
    auto = next(s for s in payload["biological_states"] if s["name"] == "__auto_state__")
    assert auto == {"name": "__auto_state__", "subcellular_location": "cell"}


def test_audit_and_gap_resolver_use_the_same_field_name():
    assert audit_json_llm.DEFAULT_LOCATION_FIELD == MARKER
    assert f'["{MARKER}"] = True' in inspect.getsource(gap_resolver)


def test_pwml_export_path_gives_tissue_state_a_location_without_touching_payload():
    payload = _payload(
        [
            {"name": "liver state", "species": "Homo sapiens", "tissue": "liver"},
            {"name": "empty state", "species": "Homo sapiens"},
        ],
        locations=["cell"],
        tissues=["liver"],
    )
    payload["entities"]["species"] = [{"name": "Homo sapiens"}]
    before = copy.deepcopy(payload)
    ir, _report = build_pwml_ir(payload, strict_db=False, name_index=None)
    assert payload == before
    by_name = {s["name"]: s for s in ir["biological_states"]}
    cell_key = next(r["key"] for r in ir["subcellular_locations"] if r["name"] == "cell")
    assert by_name["liver state"]["subcellular_location_key"] == cell_key
    # a state that says nothing at all is still reported as missing a location (ORCH-788 behaviour)
    assert not by_name["empty state"]["subcellular_location_key"]
    codes = [e.get("code") for e in validate_pwml_ir(ir)["errors"]]
    assert codes.count("biological_state_missing_subcellular_location") == 1
