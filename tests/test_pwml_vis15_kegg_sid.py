"""VIS-15: KEGG's DBLINKS "PubChem" value is a PubChem SUBSTANCE id (SID), never a compound id (CID). Enrichment stores
it as ``pubchem_sid`` (and renames it on cached KEGG records), so it is never promoted to ``pubchem_cid``; the writer
never writes a compound's KEGG SID as its ``pubchem-cid`` (payloads enriched before VIS-15, PathBank rows carrying the
SID). Heme 3334 is fenbendazole's CID, lactate 4615 oxatomide's. Correct CIDs stay."""
from __future__ import annotations

from test_pwml_writer import _build_pwml_for_ir, _minimal_pwml_ir_with_compounds
from t2pw.mapping import enrich_entities
from t2pw.pwml import ir as pwml_ir

HEME_KEGG = ("ENTRY       C00032                      Compound\nNAME        Heme\nDBLINKS     CAS: 14875-96-8\n"
             "            PubChem: 3334\n            ChEBI: 30413\n///\n")


def test_kegg_pubchem_link_is_parsed_as_a_substance_id() -> None:
    parsed = enrich_entities._parse_kegg_entry_text(HEME_KEGG)
    assert parsed["cross_references"] == {"pubchem_sid": "3334", "chebi_id": "30413"}


def _enrich(mapped_ids: dict, kegg_record: dict) -> dict:
    target = enrich_entities._init_compound_enrichment(mapped_ids)
    enrich_entities._merge_compound_source(target, kegg_record)
    compound = {"name": kegg_record["primary_name"], "mapped_ids": mapped_ids, "enrichment": {"compound": target}}
    enrich_entities._promote_compound_fields(compound, {})
    return compound


def test_cached_kegg_record_with_pubchem_id_is_not_promoted_as_a_cid() -> None:
    cached = {"status": "ok", "source": "KEGG", "id": "C01432", "primary_name": "Lactate", "synonyms": ["Lactate"],
              "cross_references": {"kegg_id": "C01432", "pubchem_id": "4615", "chebi_id": "24996"}}
    compound = _enrich({"kegg": "C01432"}, cached)
    target = compound["enrichment"]["compound"]
    assert target["cross_references"].get("pubchem_sid") == "4615" and "pubchem_id" not in target["cross_references"]
    assert "pubchem_id" not in target["kegg"]["cross_references"]
    assert "pubchem_cid" not in compound and compound.get("chebi_id") == "CHEBI:24996"  # other ids still promote


def test_freshly_fetched_heme_is_not_promoted_as_a_cid() -> None:
    record = {"status": "ok", "source": "KEGG", "id": "C00032", **enrich_entities._parse_kegg_entry_text(HEME_KEGG)}
    record["cross_references"] = {"kegg_id": "C00032", **record["cross_references"]}
    compound = _enrich({"kegg": "C00032"}, record)
    assert "pubchem_cid" not in compound


def test_a_correct_cid_from_mapping_is_kept_next_to_a_kegg_sid() -> None:
    cached = {"status": "ok", "source": "KEGG", "id": "C00251", "primary_name": "Chorismate", "synonyms": [],
              "cross_references": {"kegg_id": "C00251", "pubchem_id": "3496"}}
    compound = _enrich({"kegg": "C00251", "pubchem": "12039"}, cached)
    assert compound["pubchem_cid"] == "12039"


def test_a_non_kegg_pubchem_link_is_not_renamed() -> None:
    hmdb = {"status": "ok", "source": "HMDB", "id": "HMDB0000190", "primary_name": "L-Lactic acid", "synonyms": [],
            "cross_references": {"hmdb_id": "HMDB0000190", "pubchem_id": "107689"}}
    compound = _enrich({"hmdb": "HMDB0000190"}, hmdb)
    assert compound["pubchem_cid"] == "107689"


def _kegg_enrichment(sid_key: str, sid: str) -> dict:
    return {"compound": {"kegg": {"status": "ok", "cross_references": {"kegg_id": "C00032", sid_key: sid}}}}


def test_ir_carries_the_kegg_sid_old_and_new_key() -> None:
    for key in ("pubchem_sid", "pubchem_id"):
        record: dict = {}
        pwml_ir._copy_common_entity_fields(record, {"name": "heme", "pubchem_cid": "3334",
                                                    "enrichment": _kegg_enrichment(key, "3334")})
        assert record["kegg_pubchem_sids"] == ["3334"] and record["pubchem_cid"] == "3334"
    record = {}
    pwml_ir._copy_common_entity_fields(record, {"name": "serotonin", "pubchem_cid": "5202"})
    assert "kegg_pubchem_sids" not in record


def _written(records: list[dict]) -> dict:
    _, root = _build_pwml_for_ir(_minimal_pwml_ir_with_compounds(records))
    return {c.findtext("name"): c.findtext("pubchem-cid") or None for c in root.findall(".//compounds/compound")}


def _cmp(key: str, name: str, cid=None, sids=(), mapped=None, db_row=None) -> dict:
    record = {"key": key, "name": name, "mapped_ids": dict(mapped or {})}
    if cid is not None:
        record["pubchem_cid"] = cid
    if sids:
        record["kegg_pubchem_sids"] = list(sids)
    if db_row is not None:
        record["db_row"] = db_row
    return record


def test_writer_never_writes_a_kegg_sid_as_the_cid() -> None:
    written = _written([
        _cmp("cmp_1", "heme", "3334", ["3334"], {"pubchem": "3334"}),  # fenbendazole's CID
        _cmp("cmp_2", "lactate", "4615", ["4615"], {"pubchem": "4615"}),  # oxatomide's CID
        _cmp("cmp_3", "isochorismate", None, ["4141"], {}, {"name": "Isochorismate", "pubchem_cid": "4141"}),  # PathBank row
        _cmp("cmp_4", "menaquinone", 4086, ["4086"]),  # an int compares too
    ])
    assert written == {"heme": None, "lactate": None, "Isochorismate": None, "menaquinone": None}


def test_writer_keeps_correct_cids() -> None:
    written = _written([
        _cmp("cmp_1", "serotonin", "5202"),  # no KEGG SID at all
        _cmp("cmp_2", "chorismate", "12039", ["3496"], {"pubchem": "12039"}),  # a SID that is a different number
        _cmp("cmp_3", "L-serine", None, ["3522"], {"pubchem": "5951"}),
        _cmp("cmp_4", "ATP", None, ["3304"], {}, {"name": "Adenosine triphosphate", "pubchem_cid": "5957"}),
        _cmp("cmp_5", "lactate", "107689", ["4615"], {}, {"name": "L-Lactic acid", "pubchem_cid": "4615"}),  # next source
    ])
    assert written == {"serotonin": "5202", "chorismate": "12039", "L-serine": "5951", "Adenosine triphosphate": "5957",
                       "L-Lactic acid": "107689"}
