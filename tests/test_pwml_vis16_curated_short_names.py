"""VIS-16: a PathBank row matched on its short name alone is refused when an eye review found that short name to name a
DIFFERENT compound (``wrong_short_name``), even when the row is drawn in PathBank's curated pathways (the VIS-13 curated
exemption let ``G6P``, ``F6P``, ``Glu`` and ``MAG`` through). Rows the review found right keep their id, in the single
shape (the record holds only that row) and in the tie shape (it also holds the other rows with that short name)."""
from __future__ import annotations

import json

import pytest

from test_pwml_vis13_mapping_ids import _rec, _written
from t2pw.mapping import refresh_short_names
from t2pw.pwml import writer

G6P_ROWS = {969: "Glucosamine 6-phosphate", 43029: "D-Galactosamine 6-phosphate", 43030: "gluconate 6-phosphate"}
F6P_ROWS = {41456: "Fructoselysine-6-phosphate", 42670: "Fructoselysine 6-phosphate"}


def _tie(rows: dict, pid: int) -> tuple:
    return tuple((i, n) for i, n in rows.items() if i != pid)


# (our name, PathBank id, the row's name, its short name, the other rows sharing that short name)
REFUSED = [
    ("G6P", 969, G6P_ROWS[969], "G6P", _tie(G6P_ROWS, 969)),  # curated; glucose 6-phosphate is meant
    ("G6P", 43030, G6P_ROWS[43030], "G6P", _tie(G6P_ROWS, 43030)),  # curated
    ("G6P", 43029, G6P_ROWS[43029], "G6P", _tie(G6P_ROWS, 43029)),  # not curated; kept before in the single shape
    ("F6P", 41456, F6P_ROWS[41456], "F6P", _tie(F6P_ROWS, 41456)),  # curated; fructose 6-phosphate is meant
    ("F6P", 42670, F6P_ROWS[42670], "F6P", _tie(F6P_ROWS, 42670)),
    ("Glu", 395, "beta-D-Glucose", "Glu", ((95, "L-Glutamic acid"),)),  # curated; glutamate is meant
    ("MAG", 40622, "Mycophenolic acid glucuronide", "MAG", ()),  # curated; the only PathBank row named MAG
    ("glucose 6-phosphate (G6P)", 969, G6P_ROWS[969], "G6P", _tie(G6P_ROWS, 969)),  # "long name (ABBR)" form
]

# Right by the review (VIS-16 audit), curated, and kept in both shapes; the first ones are owned / shared rows that
# "owned or a held tie overrides curated" (candidate a) would have refused.
KEPT = [
    ("S1P", 188, "Sphingosine 1-phosphate", "S1P", ((40443, "Sphingosine 1-phosphate (d16:1-P)"), (40444, "Sphingosine 1-phosphate (d19:1-P)"))),
    ("4-HBA", 382, "4-Hydroxybenzoic acid", "4-HBA", ((561, "4-Hydroxybutyric acid"),)),
    ("Ara", 505, "L-Arabinose", "Ara", ()),
    ("PAA", 135, "Phenylacetic acid", "PAA", ((10498, "Pigment A aglycone"), (10499, "Pinotin A aglycone"))),
    ("D-Glu", 1849, "D-Glutamic acid", "D-Glu", ((40827, "D-glutamine"), (41465, "L-Ala-gamma-D-Glu"), (41589, "L-Alanyl-D-glutamate"))),
    ("DR5P", 813, "Deoxyribose 5-phosphate", "DR5P", ((104702, "D-Ribitol 5-phosphate"),)),
    ("THFA", 1221, "Tetrahydrofolic acid", "THFA", ((12370, "Tetrahydro-2-furanmethanol"),)),
    ("Gln", 500, "L-Glutamine", "Gln", ()),
    ("Pyr", 164, "Pyruvic acid", "Pyr", ()),
    ("AKG", 134, "Oxoglutaric acid", "AKG", ()),
    ("Man", 111, "D-Mannose", "Man", ()),
    ("GlcA", 82, "D-Glucuronic acid", "GlcA", ()),
    # review round 1: alpha-ribazole 5'-phosphate's own label (the only row carrying it); was wrongly listed
    ("αR5P", 1987, "N1-(5-Phospho-a-D-ribosyl)-5,6-dimethylbenzimidazole", "αR5P", ()),
]


@pytest.mark.parametrize("shape", ["single", "tie"])
@pytest.mark.parametrize("name, pid, full, short, tie", REFUSED)
def test_a_short_name_that_names_another_compound_is_refused(name, pid, full, short, tie, shape) -> None:
    (out,) = _written([_rec(name, pid, full, short, {}, tie=tie if shape == "tie" else ())])
    assert out["id"] != pid and out["id"] >= 20000
    assert out["pwc"] is None and out["short"] is None


@pytest.mark.parametrize("shape", ["single", "tie"])
@pytest.mark.parametrize("name, pid, full, short, tie", KEPT)
def test_a_reviewed_right_curated_row_keeps_its_id(name, pid, full, short, tie, shape) -> None:
    (out,) = _written([_rec(name, pid, full, short, {}, tie=tie if shape == "tie" else ())])
    assert out["id"] == pid


def test_glucose_6_phosphate_by_its_full_name_is_not_touched() -> None:
    # A name that agrees with the row's full name is no short-name-only match: the list never applies.
    (out,) = _written([_rec("Glucosamine 6-phosphate", 969, G6P_ROWS[969], "G6P", {})])
    assert out["id"] == 969


def test_the_data_file_carries_the_reviewed_list() -> None:
    data = json.loads(writer._SHORT_NAMES_PATH.read_text(encoding="utf-8"))
    assert data["wrong_short_name"] == sorted(refresh_short_names.WRONG_SHORT_NAME)
    assert not set(data["wrong_short_name"]) & {188, 382, 505, 135, 1849, 813, 1221, 500, 164, 134, 111, 82, 1987}


def test_a_list_without_the_reviewed_key_fails_closed(monkeypatch, tmp_path) -> None:
    data = json.loads(writer._SHORT_NAMES_PATH.read_text(encoding="utf-8"))
    data.pop("wrong_short_name")
    path = tmp_path / "pathbank_short_names.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(writer, "_SHORT_NAMES_PATH", path)
    writer._short_name_lists.cache_clear()
    try:
        assert writer._short_name_lists() is None
        assert _written([_rec("Gln", 500, "L-Glutamine", "Gln", {})])[0]["id"] != 500  # every unconfirmed match refused
    finally:
        writer._short_name_lists.cache_clear()


def test_refresh_writes_the_reviewed_list(tmp_path) -> None:
    from test_pwml_vis13_mapping_ids import _FakeDb

    rows = [{"id": 1, "name": "L-Glutamine", "short_name": "Gln", "synonyms": "Glutamine", "hmdb_id": "HMDB1"},
            {"id": 2, "name": "Uridine monophosphate", "short_name": "UMP", "synonyms": "UMP", "hmdb_id": "HMDB2"},
            {"id": 3, "name": "UDP-MurNAc-pentapeptide", "short_name": "UMP", "synonyms": "", "hmdb_id": "HMDB3"}]
    out = tmp_path / "s.json"
    data = refresh_short_names.refresh(out, db=_FakeDb([rows, [{"id": 1}]]))
    assert data["wrong_short_name"] == sorted(refresh_short_names.WRONG_SHORT_NAME)
    assert json.loads(out.read_text(encoding="utf-8"))["wrong_short_name"] == data["wrong_short_name"]
