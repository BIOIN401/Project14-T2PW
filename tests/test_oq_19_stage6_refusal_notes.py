"""OQ-19: Stage 6 (``map_payload``) keeps the refusal record OQ-16 carries onto a folded row.

Two losses at 8d4bc9b7: the pop of ``mapping_meta.full_name`` for a row that has no full name this pass (the row named
by the paper's full name), and the name gate assigning ``rejected_mapped_ids = removed`` over what the row already held.
No database, no network, no LLM. ``test_vis19_full_name_match._map`` and its FakeDb are the emulated PathBank.

Nothing here asserts why ``_paper_full_name`` returned "" (shape guard, no pair, a refused long form): the fix does not
depend on it, so these tests pass with and without OQ-17."""
from __future__ import annotations

import copy
from typing import Any, Dict

import pytest

import test_oq_14_abbreviations as oq14
import test_vis19_full_name_match as vis19
from t2pw.mapping import map_ids
from t2pw.pipeline import process_normalizer as pn
from t2pw.pipeline.paper_lexicon import PaperLexicon

FULL = "dihydroartemisinic acid"
TEXT = "The enzyme makes dihydroartemisinic acid (DHAA) from artemisinic acid."
NO_PAIR_TEXT = "The enzyme makes dihydroartemisinic acid from artemisinic acid."
NOTE = {"name": FULL, "decision": "refused",
        "refused_candidate": {"pathbank_compound_id": 977, "names": ["Dehydroascorbic acid"]},
        "reason": "full_name_confirms_nothing"}
REJ = {"pathbank_compound_id": "977", "hmdb": "HMDB0001264", "kegg": "C00425", "chebi": "CHEBI:17242"}
ADM = {"schema_version": 1, "withheld": {"kegg": "C00425"}, "rules": ["kind_conflict"],
       "details": [{"namespace": "kegg", "value": "C00425"}]}
RECORD = {"full_name": NOTE, "rejected_mapped_ids": REJ, "identity_admission": ADM}


@pytest.fixture(autouse=True)
def _rows(monkeypatch):
    monkeypatch.setattr(vis19, "ROWS", vis19.ROWS + [oq14.DHAA])


def _row(name: str = FULL, **meta: Any) -> Dict[str, Any]:
    return {"name": name, "mapping_meta": copy.deepcopy({**RECORD, **meta})}


def _kept(row: Dict[str, Any]) -> Dict[str, Any]:
    m = row["mapping_meta"]
    return {k: m.get(k) for k in RECORD}


# --- the pop -----------------------------------------------------------------------------------------------------

def test_full_name_row_keeps_note_ids_and_admission_through_map_payload(tmp_path) -> None:
    assert map_ids._paper_full_name(FULL, PaperLexicon(TEXT)) == ""  # the row named by the full name has none
    out = vis19._map([FULL], TEXT, tmp_path, {FULL: _row()})[FULL]
    assert _kept(out) == RECORD
    assert "full_name" not in out["mapping_meta"]["query"]  # the query is this pass's own
    assert not out.get("mapped_ids") and vis19._pid(out) is None  # the refused id is not put back


@pytest.mark.parametrize("text", [None, "", NO_PAIR_TEXT])
def test_note_kept_without_paper_text_or_without_a_pair(tmp_path, text) -> None:
    out = vis19._map([FULL], text, tmp_path, {FULL: _row()})[FULL]
    assert _kept(out) == RECORD


@pytest.mark.parametrize("decision", ["added", "changed", "confirmed", "none"])
def test_other_decisions_are_popped_as_today(tmp_path, decision) -> None:  # pin
    note = {"name": FULL, "decision": decision}
    out = vis19._map([FULL], TEXT, tmp_path, {FULL: _row(full_name=note)})[FULL]
    assert "full_name" not in out["mapping_meta"]
    assert out["mapping_meta"]["rejected_mapped_ids"] == REJ and out["mapping_meta"]["identity_admission"] == ADM


@pytest.mark.parametrize("junk", ["refused", ["refused"], 7, None, {}, {"decision": ["refused"]}, {"decision": "REFUSED"}])
def test_non_dict_and_unknown_notes_are_popped_as_today(tmp_path, junk) -> None:  # pin
    out = vis19._map([FULL], TEXT, tmp_path, {FULL: _row(full_name=junk)})[FULL]
    assert "full_name" not in out["mapping_meta"]


def test_row_without_any_note_gets_none(tmp_path) -> None:  # pin
    row = {"name": FULL, "mapping_meta": {"rejected_mapped_ids": dict(REJ)}}
    out = vis19._map([FULL], TEXT, tmp_path, {FULL: row})[FULL]
    assert "full_name" not in out["mapping_meta"] and out["mapping_meta"]["rejected_mapped_ids"] == REJ


def test_abbreviation_row_gets_the_new_note_not_the_stale_one(tmp_path) -> None:  # pin
    stale = {"name": "old", "decision": "refused", "refused_candidate": {"pathbank_compound_id": 1}, "reason": "stale"}
    carried = {"DHAA": {"name": "DHAA", "mapping_meta": {"full_name": stale}}}
    out = vis19._map(["DHAA"], TEXT, tmp_path, carried)["DHAA"]
    note = out["mapping_meta"]["full_name"]
    assert note != stale and note["decision"] == "refused"
    assert note["refused_candidate"]["pathbank_compound_id"] == 977
    assert out["mapping_meta"]["query"]["full_name"] == FULL


# --- the end to end fold -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("abbr_first", [False, True])
def test_fold_then_stage6_keeps_the_record_in_both_row_orders(tmp_path, abbr_first) -> None:
    abbr = vis19._map(["DHAA"], TEXT, tmp_path)["DHAA"]  # the real OQ-14 refusal record on the abbreviation row
    refused = abbr["mapping_meta"]["rejected_mapped_ids"]
    assert abbr["mapping_meta"]["full_name"]["decision"] == "refused" and refused["pathbank_compound_id"] == "977"
    alias = {"name": FULL, "mapped_ids": {}, "mapping_meta": copy.deepcopy(abbr["mapping_meta"])}
    full = {"name": FULL, "mapped_ids": {}, "mapping_meta": {"resolution": {"status": "novel"}, "candidates": []}}
    rows = [alias, full] if abbr_first else [full, alias]
    pn._dedupe_named_rows(rows)
    assert len(rows) == 1
    folded = rows[0]
    assert folded["mapping_meta"]["full_name"]["decision"] == "refused"
    out = vis19._map([FULL], TEXT, tmp_path, {FULL: folded})[FULL]
    m = out["mapping_meta"]
    assert m["full_name"]["decision"] == "refused" and m["full_name"]["refused_candidate"]["pathbank_compound_id"] == 977
    assert m["rejected_mapped_ids"] == refused and m["rejected_mapped_ids"]["hmdb"] == "HMDB0001264"
    assert vis19._pid(out) is None and "977" not in str(out.get("mapped_ids"))  # the refused id is never put back
    if "identity_admission" in abbr["mapping_meta"]:
        assert m["identity_admission"] == abbr["mapping_meta"]["identity_admission"]


# --- the name gate -----------------------------------------------------------------------------------------------

ATP = {"pathbank_compound_id": 414, "name": "Adenosine triphosphate", "short_name": "ATP",
       "mapped_ids": {"hmdb": "HMDB0000538", "kegg": "C00002", "chebi": "CHEBI:15422", "pathbank_compound_id": "414"}}
ATP_REMOVED = dict(ATP["mapped_ids"])


def _gate_compound(meta: Any = "absent", shipped: bool = True):
    row: Dict[str, Any] = {"name": FULL, "mapped_ids": dict(ATP["mapped_ids"]) if shipped else {}}
    if meta != "absent":
        row["mapping_meta"] = meta
    res = {"status": "mapped", "candidates": [copy.deepcopy(ATP)], "mapped_ids": dict(ATP["mapped_ids"])}
    rep = map_ids._enforce_shipped_identity_names(row, res, kind="compound", entity_name=FULL)
    return row, rep


def test_compound_gate_keeps_prior_refusals_and_adds_the_stripped_ids() -> None:
    prior = {"kegg": "C99999", "chebi": "CHEBI:99999", "pubchem": "99999"}
    row, rep = _gate_compound({"rejected_mapped_ids": dict(prior)})
    assert rep["rejected"] is True
    got = row["mapping_meta"]["rejected_mapped_ids"]
    assert got == {**prior, **rep["removed_ids"]} and rep["removed_ids"]
    assert got["pubchem"] == "99999"  # a prior key the gate did not touch
    assert got["kegg"] == "C00002" and got["chebi"] == "CHEBI:15422"  # the gate's own entry wins a clash
    assert row["mapped_ids"] == {}


def test_compound_gate_without_a_prior_record_is_exactly_removed() -> None:  # pin
    row, rep = _gate_compound({"resolution": {"status": "mapped"}})
    assert rep["rejected"] is True and row["mapping_meta"]["rejected_mapped_ids"] == rep["removed_ids"] == ATP_REMOVED


@pytest.mark.parametrize("junk", [None, "x", ["kegg"], 5])
def test_compound_gate_with_a_non_dict_prior_record_is_exactly_removed(junk) -> None:  # pin
    row, rep = _gate_compound({"rejected_mapped_ids": junk})
    assert row["mapping_meta"]["rejected_mapped_ids"] == ATP_REMOVED


def test_compound_gate_with_no_mapping_meta_at_all_is_exactly_removed() -> None:  # pin
    row, rep = _gate_compound("absent")
    assert row["mapping_meta"]["rejected_mapped_ids"] == ATP_REMOVED


def test_empty_removed_keeps_the_prior_record(monkeypatch) -> None:
    """The gate rejects but strips nothing: the prior record stays, and with no prior record it ends ``{}`` as today."""
    monkeypatch.setattr(map_ids, "_strip_rejected_identifiers", lambda *a, **k: {})
    prior = {"kegg": "C99999"}
    row, rep = _gate_compound({"rejected_mapped_ids": dict(prior)})
    assert rep["rejected"] is True and rep["removed_ids"] == {}
    assert row["mapping_meta"]["rejected_mapped_ids"] == prior
    row, rep = _gate_compound({})
    assert row["mapping_meta"]["rejected_mapped_ids"] == {}  # pin


def test_compound_gate_that_does_not_reject_changes_nothing() -> None:  # pin
    row = {"name": "Adenosine triphosphate", "mapped_ids": dict(ATP["mapped_ids"]),
           "mapping_meta": {"rejected_mapped_ids": {"kegg": "C99999"}}}
    res = {"status": "mapped", "candidates": [copy.deepcopy(ATP)], "mapped_ids": dict(ATP["mapped_ids"])}
    rep = map_ids._enforce_shipped_identity_names(row, res, kind="compound", entity_name="Adenosine triphosphate")
    assert rep["rejected"] is False
    assert row["mapping_meta"]["rejected_mapped_ids"] == {"kegg": "C99999"} and row["mapped_ids"] == ATP["mapped_ids"]


def test_protein_gate_keeps_prior_refusals_the_enos_shape() -> None:
    """The protein branch (``verify_real_protein_identity``): eNOS ships P29474, which nothing can verify offline."""
    cand = {"uniprot": "P29474", "name": "Nitric oxide synthase, endothelial", "mapped_ids": {"uniprot": "P29474"}}
    prior = {"uniprot": "Q00000", "kegg": "hsa:4846"}
    row = {"name": "eNOS", "mapped_ids": {"uniprot": "P29474"}, "mapping_meta": {"rejected_mapped_ids": dict(prior)}}
    res = {"status": "mapped", "candidates": [cand], "mapped_ids": {"uniprot": "P29474"}}
    rep = map_ids._enforce_shipped_identity_names(row, res, kind="protein", entity_name="eNOS", organism="Homo sapiens")
    assert rep["rejected"] is True and rep["removed_ids"] == {"uniprot": "P29474"}
    assert row["mapping_meta"]["rejected_mapped_ids"] == {"uniprot": "P29474", "kegg": "hsa:4846"}  # gate wins the clash
    assert row["mapped_ids"] == {}


def test_protein_gate_without_a_prior_record_is_exactly_removed() -> None:  # pin
    cand = {"uniprot": "P29474", "name": "Nitric oxide synthase, endothelial", "mapped_ids": {"uniprot": "P29474"}}
    row = {"name": "eNOS", "mapped_ids": {"uniprot": "P29474"}}
    res = {"status": "mapped", "candidates": [cand], "mapped_ids": {"uniprot": "P29474"}}
    map_ids._enforce_shipped_identity_names(row, res, kind="protein", entity_name="eNOS", organism="Homo sapiens")
    assert row["mapping_meta"]["rejected_mapped_ids"] == {"uniprot": "P29474"}
