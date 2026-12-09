"""OQ-14: an abbreviation never keeps the identifiers of a different molecule that shares it. When the paper spells the
abbreviation out ("dihydroartemisinic acid (DHAA)"), a mapped PathBank (or API) record stays only if the full name
confirms it (``compound_confirm``), or the abbreviation names it strongly AND the full name is related to it
(``full_name_related``: "inorganic phosphate" holds "phosphate"). Otherwise the mapping is dropped and the note carries
the refused candidate. No full name: exactly today's result. Stub rows, no database, no network."""
from __future__ import annotations

from typing import Any, Dict

import pytest

import test_vis19_full_name_match as vis19
from t2pw.mapping import map_ids

DHAA = vis19._row(977, "Dehydroascorbic acid", "DHAA", "HMDB0001264", "C00425", "17242", "Dehydroascorbate;DHAA")
DHAA_CAND = {"pathbank_compound_id": 977, "name": "Dehydroascorbic acid", "short_name": "DHAA",
             "mapped_ids": {"hmdb": "HMDB0001264", "kegg": "C00425", "chebi": "CHEBI:17242", "pathbank_compound_id": "977"}}
# a made-up weak short-name hit (non-curated row, the short name is not one of its names): the old "none" branch kept it
XKT = vis19._row(990101, "Foobarase unit", "XKT", "HMDB0099101", "C99101", "99101")


@pytest.fixture(autouse=True)
def _rows(monkeypatch):
    monkeypatch.setattr(vis19, "ROWS", vis19.ROWS + [DHAA, XKT])


def _decision(row: Dict[str, Any]) -> Dict[str, Any]:
    return (row.get("mapping_meta") or {}).get("full_name", {})


def test_dhaa_with_a_full_name_the_database_does_not_know_ends_unmapped(tmp_path) -> None:
    text = "The enzyme makes dihydroartemisinic acid (DHAA) from artemisinic acid."
    base = vis19._map(["DHAA"], None, tmp_path)["DHAA"]
    assert vis19._pid(base) == 977  # today's wrong result: dehydroascorbic acid
    row = vis19._map(["DHAA"], text, tmp_path)["DHAA"]
    assert vis19._pid(row) is None and _decision(row)["decision"] == "refused"
    assert row["mapping_meta"]["candidates"] == [] and row["mapping_meta"]["resolution"]["issue"] == "full_name_refused"
    assert "977" not in str(row.get("mapped_ids")) and "HMDB0001264" not in str(row.get("mapped_ids"))
    refused = _decision(row)["refused_candidate"]
    assert refused["pathbank_compound_id"] == 977 and refused["name"] == "Dehydroascorbic acid" and "does not confirm" in refused["reason"]
    assert row["mapping_meta"]["query"]["full_name"] == "dihydroartemisinic acid"


def test_a_full_name_that_confirms_the_record_keeps_it(tmp_path) -> None:
    row = vis19._map(["DHAA"], "Vitamin C is oxidised to dehydroascorbic acid (DHAA) in the cell.", tmp_path)["DHAA"]
    assert vis19._pid(row) == 977 and _decision(row)["decision"] == "confirmed"


@pytest.mark.parametrize("text", [None, "", "DHAA was measured in the extract (Table 1)."])
def test_an_abbreviation_with_no_full_name_is_unchanged(tmp_path, text) -> None:
    base = vis19._map(["DHAA"], None, tmp_path)["DHAA"]
    row = vis19._map(["DHAA"], text, tmp_path)["DHAA"]
    assert row == base and vis19._pid(row) == 977 and "full_name" not in row["mapping_meta"]


def test_a_weak_short_name_hit_nothing_confirms_is_dropped(tmp_path) -> None:
    """The old ``none`` branch: the full name names no row at all, so the weak short-name hit stayed. Now it goes."""
    text = "The kinase makes xylokinetic thioester (XKT) from quux."
    base = vis19._map(["XKT"], None, tmp_path)["XKT"]
    assert vis19._pid(base) == 990101
    row = vis19._map(["XKT"], text, tmp_path)["XKT"]
    assert vis19._pid(row) is None and _decision(row)["decision"] == "refused"
    assert _decision(row)["refused_candidate"]["pathbank_compound_id"] == 990101
    assert "HMDB0099101" not in str(row.get("mapped_ids"))


def test_a_carried_wrong_id_comes_off_too(tmp_path) -> None:
    """Stage 6 trusts an id an earlier pass wrote; the row still named DHAA is judged by the full name again."""
    carried = {"DHAA": {"name": "DHAA", "pathbank_compound_id": 977, "short_name": "DHAA", "hmdb_id": "HMDB0001264",
                        "mapped_ids": {"pathbank_compound_id": "977", "hmdb": "HMDB0001264"}}}
    row = vis19._map(["DHAA"], "It makes dihydroartemisinic acid (DHAA) here.", tmp_path, carried)["DHAA"]
    assert vis19._pid(row) is None and row["mapped_ids"] == {} and "hmdb_id" not in row and "short_name" not in row


class _NoRows:
    def _map_compound_exact_name(self, n): return {"candidates": []}
    def _map_compound_synonym(self, n): return {"candidates": []}
    def map_compound(self, n): return {"candidates": []}


def _api(names: Dict[str, str]) -> Dict[str, Any]:
    ids = {"chebi": "CHEBI:1", "kegg": "C00001"}
    return {"status": "mapped", "provider": "ChEBI/KEGG/HMDB", "source": "api", "mapped_ids": ids,
            "candidates": [{"database": "chebi", "id": "CHEBI:1", "name": names["chebi"], "score": 1.0},
                           {"database": "kegg", "id": "C00001", "name": names["kegg"], "score": 0.9}]}


def test_an_api_result_is_judged_by_the_full_name_too() -> None:
    """Was ``not_checked``: any API hit for the abbreviation stayed."""
    row = {"name": "DHAA", "mapped_ids": {"chebi": "CHEBI:1", "kegg": "C00001"}, "kegg_id": "C00001"}
    new, note = map_ids._apply_full_name(row, _api({"chebi": "dehydroascorbic acid", "kegg": "x"}), "dihydroartemisinic acid", _NoRows())
    assert new["status"] == "unmapped" and note["decision"] == "refused" and "kegg_id" not in row and row["mapped_ids"] == {}
    assert note["refused_candidate"]["names"] == ["dehydroascorbic acid", "x"]
    same, note = map_ids._apply_full_name({"name": "DHAA"}, _api({"chebi": "Dihydroartemisinic acid", "kegg": ""}), "dihydroartemisinic acid", _NoRows())
    assert same["status"] == "mapped" and note["decision"] == "confirmed"


def test_which_full_names_are_related() -> None:
    from t2pw.mapping.compound_confirm import full_name_related
    assert full_name_related("inorganic phosphate", {"name": "Phosphate"})
    assert full_name_related("L-aspartate", {"name": "Aspartate"})
    assert not full_name_related("dihydroartemisinic acid", DHAA_CAND)
    assert not full_name_related("dihydroartemisinic acid", {"name": "Dehydroascorbic acid", "synonyms": ["Oxidized ascorbate"]})
    assert not full_name_related("artemisinin", {"name": "Dihydroartemisinin (DHA)"})  # H2 apart: a different molecule
    assert not full_name_related("glucose 6-phosphate", {"name": "Fructose 6-phosphate"})
    assert not full_name_related("", {"name": "Phosphate"})
