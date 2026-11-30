"""VIS-13: a PathBank compound id matched on PathBank's short name alone, where that short name is a label PathBank
generated rather than one of the compound's names, is not written (no <id>, pwc-id, short-name or the ids that came
with it). Real abbreviations PathBank lists as synonyms stay. KEGG's PubChem link is a Substance id, not a CID."""
from __future__ import annotations

import pytest

from test_pwml_writer import _build_pwml_for_ir, _minimal_pwml_ir_with_compounds
from t2pw.mapping import enrich_entities
from t2pw.pwml import writer


def _rec(name: str, pid: int, full: str, short: str, ids: dict | None = None, key: str = "cmp_1", **extra) -> dict:
    """A compound as the stored payloads carry it: legacy (unverified) PathBank id plus the mapping candidate."""
    ids = dict(ids or {})
    record = {
        "key": key, "name": name, "pathwhiz_id": pid, "pathbank_compound_id": pid, "db_status": "legacy_id_unverified",
        "mapped_ids": {**ids, "pathbank_compound_id": str(pid)},
        "mapping_meta": {"pathbank_compound_id": pid, "resolved_name": full, "resolution": {"status": "matched"},
                         "candidates": [{"pathbank_compound_id": pid, "name": full, "short_name": short, "mapped_ids": ids}]},
    }
    record.update(extra)
    return record


def _written(records: list[dict]) -> list[dict]:
    builder, root = _build_pwml_for_ir(_minimal_pwml_ir_with_compounds(records))
    return [{"id": int(c.findtext("id")), "pwc": c.findtext("pwc-id"), "hmdb": c.findtext("hmdb-id") or None,
             "chebi": c.findtext("chebi-id") or None, "pubchem": c.findtext("pubchem-cid") or None,
             "short": c.findtext("short-name")} for c in root.findall(".//compounds/compound")]


# Every refused case is a wrong id in the VIS-13 audit (corpus + showcases).
REFUSED = [
    ("MK", 15980, "Melleolide K", "MK", {"hmdb": "HMDB0035001", "pubchem": "9867602"}),
    ("Mg2", 58034, "MG2(16:0/0:0/0:0)", "MG2", {}),
    ("UMP", 41234, "UDP-N-Acetylmuramoyl-L-alanyl-D-glutamyl-L-lysyl-D-alanyl-D-alanine", "UMP",
     {"chebi": "CHEBI:17277", "pubchem": "440448"}),
    ("SAM", 14804, "(S)-2-Methylbutanoic acid", "SAM", {"hmdb": "HMDB0033742", "chebi": "CHEBI:38655", "pubchem": "448893"}),
    ("Pi", 629, "Pentacarboxylporphyrin I", "PI", {"hmdb": "HMDB0000789"}),
    ("α-KG", 6344, "Ketoprofen glucuronide", "KG", {"hmdb": "HMDB0010334", "pubchem": "131281"}),
    ("CDG", 15706, "Cinncassiol D1 glucoside", "CDG", {"hmdb": "HMDB0034677"}),
]

# Correct ids that must stay (audit: right).
KEPT = [
    ("GTP", 986, "Guanosine triphosphate", "GTP", {"hmdb": "HMDB0001273"}),  # PathBank lists "GTP" as a synonym
    ("PRPP", 190, "Phosphoribosyl pyrophosphate", "PRPP", {"hmdb": "HMDB0000280"}),
    ("Neu5Ac", 155, "N-Acetylneuraminic acid", "Neu5Ac", {"hmdb": "HMDB0000230"}),
    ("O2", 1065, "Oxygen", "O2", {"hmdb": "HMDB0001377"}),
    ("UDP-Glc", 193, "Uridine diphosphate glucose", "UDPG", {"hmdb": "HMDB0000286"}),  # not a short-name match
    ("Kdo", 57926, "3-deoxy-D-manno-2-octulosonate", "3dDmanO", {}),
    ("lactate", 122, "L-Lactic acid", "Lactate", {"hmdb": "HMDB0000190"}),  # full name agrees (VIS-9 rule)
]


@pytest.mark.parametrize("name, pid, full, short, ids", REFUSED)
def test_short_name_only_match_writes_no_id(name, pid, full, short, ids) -> None:
    (out,) = _written([_rec(name, pid, full, short, ids)])
    assert out["id"] != pid and out["id"] >= 20000  # a local id, not the PathBank one
    assert out["pwc"] is None and out["short"] is None
    assert out["hmdb"] is None and out["pubchem"] is None and out["chebi"] is None  # the wrong row's ids go too


@pytest.mark.parametrize("name, pid, full, short, ids", KEPT)
def test_real_abbreviations_and_full_names_keep_their_id(name, pid, full, short, ids) -> None:
    (out,) = _written([_rec(name, pid, full, short, ids)])
    assert out["id"] == pid and out["hmdb"] == ids.get("hmdb")


def test_a_synonym_that_agrees_with_the_full_name_confirms() -> None:
    (out,) = _written([_rec("SAM", 14804, "(S)-2-Methylbutanoic acid", "SAM", synonyms=["(S)-2-methylbutanoic acid"])])
    assert out["id"] == 14804


def test_an_independent_id_of_a_refused_record_stays() -> None:
    record = _rec("MK", 15980, "Melleolide K", "MK", {"hmdb": "HMDB0035001"}, kegg_id="C00828")
    builder, root = _build_pwml_for_ir(_minimal_pwml_ir_with_compounds([record]))
    compound = root.find(".//compounds/compound")
    assert compound.findtext("kegg-id") == "C00828" and not compound.findtext("hmdb-id")


def test_other_compounds_keep_their_local_ids() -> None:
    novel = {"key": "cmp_0", "name": "novel compound X"}
    out = _written([novel, _rec("MK", 15980, "Melleolide K", "MK", key="cmp_1"), {"key": "cmp_2", "name": "novel Y"}])
    assert [o["id"] for o in out] == [20000, 20002, 20001]  # the refused record takes the next local id last


@pytest.mark.parametrize("content", [None, '{"not_synonym": []}', "not json"])
def test_missing_or_empty_short_name_list_refuses_every_short_name_only_match(monkeypatch, tmp_path, caplog, content) -> None:
    path = tmp_path / "pathbank_short_names.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    monkeypatch.setattr(writer, "_SHORT_NAMES_PATH", path)
    writer._generated_short_names.cache_clear()
    try:
        with caplog.at_level("WARNING", logger=writer.__name__):
            assert _written([_rec("GTP", 986, "Guanosine triphosphate", "GTP")])[0]["id"] != 986
            assert _written([_rec("lactate", 122, "L-Lactic acid", "Lactate")])[0]["id"] == 122  # full name still confirms
        assert sum("no short-name-only PathBank id" in r.getMessage() for r in caplog.records) == 1
    finally:
        writer._generated_short_names.cache_clear()


def test_kegg_pubchem_link_is_a_substance_id() -> None:
    parsed = enrich_entities._parse_kegg_entry_text(
        "ENTRY       C00032                      Compound\nNAME        Heme\nDBLINKS     CAS: 14875-96-8\n"
        "            PubChem: 3334\n            ChEBI: 30413\n///\n")
    assert parsed["cross_references"] == {"pubchem_sid": "3334", "chebi_id": "30413"}


def test_cached_kegg_record_with_pubchem_id_is_not_promoted_as_a_cid() -> None:
    cached = {"status": "ok", "source": "KEGG", "id": "C01432", "primary_name": "Lactate", "synonyms": ["Lactate"],
              "cross_references": {"kegg_id": "C01432", "pubchem_id": "4615", "chebi_id": "24996"}}
    target = enrich_entities._init_compound_enrichment({"kegg": "C01432"})
    enrich_entities._merge_compound_source(target, cached)
    assert target["cross_references"].get("pubchem_sid") == "4615" and "pubchem_id" not in target["cross_references"]
    assert "pubchem_id" not in target["kegg"]["cross_references"]
    compound = {"name": "lactate", "enrichment": {"compound": target}}
    enrich_entities._promote_compound_fields(compound, {})
    assert "pubchem_cid" not in compound and compound.get("chebi_id") == "CHEBI:24996"  # other ids still promote
