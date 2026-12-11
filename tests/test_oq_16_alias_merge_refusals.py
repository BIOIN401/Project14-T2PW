"""OQ-16: the Stage-3 alias merge keeps the refusal record of the row it folds in, whatever the row order.

No database, no network, no LLM, no pipeline run. The fixtures use the OQ-14 shapes (``map_ids`` writes them)."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from t2pw.pipeline import process_normalizer as pn  # noqa: E402
from t2pw.pipeline.strict_quarantine import _spell_references_canonically  # noqa: E402

REFUSED = {"pathbank_compound_id": "977", "kegg": "C00425"}
FULL_NAME = {"decision": "refused", "refused_candidate": {"pathbank_compound_id": 977}}
ADMISSION = {"withheld": ["x"], "details": [{"rule": "name_gate", "identifiers": {"kegg": "C00425"}}]}
RECORD = {"rejected_mapped_ids": REFUSED, "full_name": FULL_NAME, "identity_admission": ADMISSION}


def _abbr(**extra):
    row = {"name": "DHAA", "mapped_ids": {}, "mapping_meta": copy.deepcopy(RECORD)}
    row.update(extra)
    return row


def _full(**extra):
    row = {"name": "dihydroartemisinic acid", "mapped_ids": {},
           "mapping_meta": {"resolution": {"status": "novel"}, "candidates": []}}
    row.update(extra)
    return row


def _record(row):
    meta = row["mapping_meta"]
    return {k: meta.get(k) for k in RECORD}


def test_record_survives_in_both_orders():
    full_first = pn._merge_dicts_keep_existing(_full(), _abbr())
    abbr_first = pn._merge_dicts_keep_existing(_abbr(), _full())
    assert _record(full_first) == RECORD
    assert _record(abbr_first) == RECORD
    assert full_first["mapping_meta"]["full_name"]["refused_candidate"] == {"pathbank_compound_id": 977}


def test_nothing_else_of_the_extra_meta_crosses():
    extra = _abbr()
    extra["mapping_meta"].update(candidates=[{"pathbank_compound_id": 977}], resolution={"status": "matched"},
                                 chosen_rule="r", pathbank_compound_id="977")
    out = pn._merge_dicts_keep_existing(_full(), extra)
    assert out["mapping_meta"] == {"resolution": {"status": "novel"}, "candidates": [], **RECORD}


def test_through_dedupe_named_rows_both_orders():
    for rows in ([_full(), _abbr(name="dihydroartemisinic acid")], [_abbr(name="dihydroartemisinic acid"), _full()]):
        pn._dedupe_named_rows(rows)
        assert len(rows) == 1
        assert _record(rows[0]) == RECORD


def test_primary_own_record_wins_and_refusals_merge():
    primary = _full()
    primary["mapping_meta"].update(
        rejected_mapped_ids={"kegg": "C99999", "hmdb": "HMDB0000001"},
        full_name={"decision": "refused", "refused_candidate": {"pathbank_compound_id": 1}},
        identity_admission={"withheld": ["own"]})
    out = pn._merge_dicts_keep_existing(primary, _abbr())["mapping_meta"]
    assert out["rejected_mapped_ids"] == {"pathbank_compound_id": "977", "kegg": "C99999", "hmdb": "HMDB0000001"}
    assert out["full_name"]["refused_candidate"] == {"pathbank_compound_id": 1}
    assert out["identity_admission"] == {"withheld": ["own"]}


def test_refused_id_the_primary_ships_is_not_carried():
    for shipped in ({"chebi_id": "42280"}, {"mapped_ids": {"chebi": "CHEBI:42280"}},
                    {"mapping_meta": {"resolution": {}, "chebi": "42280"}}):
        primary = _full(**shipped)
        primary["mapping_meta"].update(shipped.get("mapping_meta", {}))
        extra = _abbr()
        extra["mapping_meta"]["rejected_mapped_ids"] = {"chebi": "CHEBI:42280", "kegg": "C00425"}
        out = pn._merge_dicts_keep_existing(primary, extra)["mapping_meta"]
        assert out["rejected_mapped_ids"] == {"kegg": "C00425"}, shipped
        assert out["full_name"] == FULL_NAME


def test_all_refusals_narrowed_adds_no_empty_key():
    primary = _full(kegg_id="C00425", pathbank_compound_id="977")
    out = pn._merge_dicts_keep_existing(primary, _abbr())["mapping_meta"]
    assert "rejected_mapped_ids" not in out
    assert out["full_name"] == FULL_NAME


def test_primary_without_usable_meta_copies_extra_as_before():
    for primary in ({"name": "a"}, {"name": "a", "mapping_meta": {}}):
        out = pn._merge_dicts_keep_existing(primary, _abbr())
        assert out["mapping_meta"] == RECORD


def test_no_refusal_on_extra_is_byte_identical_to_old_result():
    primary = _full()
    extra = {"name": "x", "mapped_ids": {"kegg": "C1"}, "synonyms": ["a"],
             "mapping_meta": {"candidates": [{"pathbank_compound_id": 5}], "resolution": {"status": "m"},
                              "chosen_rule": "r", "pathbank_compound_id": "5"}}
    out = pn._merge_dicts_keep_existing(primary, extra)
    assert out == {"name": "dihydroartemisinic acid", "mapped_ids": {"kegg": "C1"}, "synonyms": ["a"],
                   "mapping_meta": {"resolution": {"status": "novel"}, "candidates": []}}


def test_input_rows_are_not_mutated():
    primary, extra = _full(), _abbr()
    before = copy.deepcopy((primary, extra))
    out = pn._merge_dicts_keep_existing(primary, extra)
    assert (primary, extra) == before
    out["mapping_meta"]["rejected_mapped_ids"]["kegg"] = "changed"
    assert extra["mapping_meta"]["rejected_mapped_ids"]["kegg"] == "C00425"


def test_protein_uniprot_refusal_is_carried_the_same():
    primary = {"name": "eNOS", "mapping_meta": {"resolution": {"status": "novel"}}}
    extra = {"name": "eNOS", "mapping_meta": {"rejected_mapped_ids": {"uniprot": "P29474"}, "full_name": FULL_NAME}}
    out = pn._merge_dicts_keep_existing(primary, extra)["mapping_meta"]
    assert out["rejected_mapped_ids"] == {"uniprot": "P29474"}
    shipping = {"name": "eNOS", "uniprot": "P29474", "mapping_meta": {"resolution": {"status": "m"}}}
    assert "rejected_mapped_ids" not in pn._merge_dicts_keep_existing(shipping, extra)["mapping_meta"]


def test_strict_quarantine_name_form_merge_keeps_the_record():
    refused = {"name": "tRNA Glu", "mapping_meta": copy.deepcopy(RECORD)}
    first = {"name": "tRNA^Glu", "mapping_meta": {"resolution": {"status": "novel"}}}
    working = {"entities": {"compounds": [first, refused]}, "processes": {"reactions": []}}
    removed = _spell_references_canonically(working)
    assert len(removed) == 1 and removed[0]["reason"].startswith("same_entity_name_form")
    kept = working["entities"]["compounds"]
    assert len(kept) == 1 and kept[0]["name"] == "tRNA^Glu"
    assert _record(kept[0]) == RECORD
    assert kept[0]["mapping_meta"]["resolution"] == {"status": "novel"}
