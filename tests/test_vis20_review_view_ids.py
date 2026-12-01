"""VIS-20 (defect fix): the review view and the vision payload show no compound id the PWML writer refuses (VIS-18 review
finding F6: the web review page showed 21430 / Isobiflorin for noreugenin while the PWML omitted it). Both readers ask
``compound_id_guards``; a confirmed id (isochorismate, glucose) still shows. Fails on the base commit, passes at the tip."""
from __future__ import annotations

from test_vis18_accurate_fallback import NOREUGENIN, RIGHT, _amb
from t2pw.app.reaction_evidence import _mapping
from t2pw.vision.payload import grounded_ids


def _with_top_level_ids(row: dict) -> dict:
    """The stored payload row also carries the ids at the top level, which is what the review view reads."""
    row = dict(row)
    for field, kind in (("chebi_id", "chebi"), ("kegg_id", "kegg"), ("hmdb_id", "hmdb")):
        if row["mapped_ids"].get(kind):
            row[field] = row["mapped_ids"][kind]
    return row


def test_refused_id_is_absent_from_the_review_view() -> None:
    row = _with_top_level_ids(_amb(*NOREUGENIN))
    assert row["pathbank_compound_id"] == 21430  # the payload keeps it; only the readers drop it
    text = _mapping("noreugenin", row)
    assert "21430" not in text and "pathbank_compound_id" not in text
    assert "kegg_id=C20462" in text and "chebi_id=67375" in text  # noreugenin's own ids stay


def test_refused_id_is_absent_from_the_vision_payload_identity() -> None:
    row = _amb(*NOREUGENIN)
    row["mapped_ids"]["pathbank_compound_id"] = "21430"
    ids = grounded_ids(row)
    assert not any(v == "21430" for _, v in ids)
    assert ("kegg", "c20462") in ids and ("chebi", "67375") in ids
    assert row["pathbank_compound_id"] == 21430 and row["mapped_ids"]["pathbank_compound_id"] == "21430"  # input untouched


def test_confirmed_ids_still_show() -> None:
    row = _with_top_level_ids(_amb(*RIGHT[0]))  # isochorismate 40741, the candidate's own name
    assert "pathbank_compound_id=40741" in _mapping("isochorismate", row)
    assert any(v == "40741" for _, v in grounded_ids(row))


def test_a_stamped_id_still_shows() -> None:
    glucose = {"name": "glucose", "pathbank_compound_id": 3, "chebi_id": "17234", "mapped_ids": {"chebi": "17234"},
               "mapping_meta": {"resolution": {"status": "matched"}}}
    assert "pathbank_compound_id=3" in _mapping("glucose", glucose)
    assert ("pathbank_compound", "3") in grounded_ids(glucose)


def _bad_row() -> dict:
    row = _amb(*NOREUGENIN)
    row["mapping_meta"]["candidates"] = 5  # not a list: the guard cannot process this row
    return row


def test_a_row_the_guard_cannot_read_shows_no_ids_and_does_not_raise() -> None:
    row = _with_top_level_ids(_bad_row())
    assert grounded_ids(row) == set()
    text = _mapping("noreugenin", row)
    assert "pathbank_compound_id" not in text and "kegg_id" not in text and "21430" not in text
    assert "no identifier recorded" in text


def test_only_the_refused_pathbank_id_is_hidden_from_mapped_ids() -> None:
    row = _amb(*NOREUGENIN)
    row["mapped_ids"]["pathbank_compound_id"] = "99999"
    ids = grounded_ids(row)
    assert ("pathbank_compound", "99999") in ids and not any(v == "21430" for _, v in ids)
    assert ("kegg", "c20462") in ids
