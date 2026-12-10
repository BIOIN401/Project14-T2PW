"""OQ-14: an abbreviation never keeps the identifiers of a different molecule that shares it. When the paper spells the
abbreviation out ("dihydroartemisinic acid (DHAA)"), a mapped PathBank (or API) record stays only if the full name
confirms it (``compound_confirm.confirm_candidate``: names, PathBank synonyms, short names, ids, reviewed rows), or the
abbreviation is the row's own name (strength 2, a known gap below). Otherwise the mapping is dropped, the refused ids are
filed under ``mapping_meta.rejected_mapped_ids`` (pre-freeze resolution's veto reads them) and the note carries the refused
candidate. No full name: exactly today's result. Stub rows, no database, no network."""
from __future__ import annotations

from typing import Any, Dict

import pytest

import test_vis19_full_name_match as vis19
from t2pw.mapping import map_ids
from t2pw.pwml import compound_resolution

DHAA = vis19._row(977, "Dehydroascorbic acid", "DHAA", "HMDB0001264", "C00425", "17242", "Dehydroascorbate;DHAA")
DHAA_CAND = {"pathbank_compound_id": 977, "name": "Dehydroascorbic acid", "short_name": "DHAA",
             "mapped_ids": {"hmdb": "HMDB0001264", "kegg": "C00425", "chebi": "CHEBI:17242", "pathbank_compound_id": "977"}}
# made-up weak short-name hits (non-curated rows, the short name is not one of their names): the old "none" branch kept them
XKT = vis19._row(990101, "Foobarase unit", "XKT", "HMDB0099101", "C99101", "99101")
XKTAB = vis19._row(990102, "Foobarase unit B", "XKTAB", "HMDB0099102", "C99102", "99102")


@pytest.fixture(autouse=True)
def _rows(monkeypatch):
    monkeypatch.setattr(vis19, "ROWS", vis19.ROWS + [DHAA, XKT, XKTAB])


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
    assert row["mapping_meta"]["rejected_mapped_ids"]["pathbank_compound_id"] == "977"
    assert row["mapping_meta"]["rejected_mapped_ids"]["hmdb"] == "HMDB0001264"


def test_a_full_name_that_confirms_the_record_keeps_it(tmp_path) -> None:
    row = vis19._map(["DHAA"], "Vitamin C is oxidised to dehydroascorbic acid (DHAA) in the cell.", tmp_path)["DHAA"]
    assert vis19._pid(row) == 977 and _decision(row)["decision"] == "confirmed"
    assert "rejected_mapped_ids" not in row["mapping_meta"]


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


@pytest.mark.parametrize("abbr,row_id,text", [
    ("XKTAB", 990102, "The kinase makes xylokinetic thioester acid base (XKTAB) from quux."),  # 5 characters
    ("XKT", 990101, "The kinase makes xylokinetic thioester (XKT) from quux."),  # 4 characters
])
def test_pre_freeze_resolution_cannot_restore_a_refused_record(tmp_path, abbr, row_id, text) -> None:
    """Pre-freeze resolution looks the bare abbreviation up again and finds the same row by its short name. Above 4
    characters the D-028 guard admits that match, so only the C-078 veto (``rejected_mapped_ids``) stops it."""
    row = vis19._map([abbr], text, tmp_path)[abbr]
    assert vis19._pid(row) is None and _decision(row)["decision"] == "refused"
    assert str(row_id) == row["mapping_meta"]["rejected_mapped_ids"]["pathbank_compound_id"]
    match = {"status": "matched", "chosen_rule": "exact_short_name_or_synonym", "confidence": 0.7, "raw_name": abbr,
             "chosen": next(dict(r) for r in vis19.ROWS if r["id"] == row_id)}
    admission = compound_resolution._admit_db_identity(row, match)
    assert admission["admitted"] is False
    if len(abbr) > 4:
        assert admission["reason"] == compound_resolution.REFUSED_IDENTITY_WOULD_BE_RESTORED
        assert compound_resolution._admit_db_identity({"name": abbr}, match)["admitted"] is True  # without the entry it would be restored


def test_the_refusal_record_survives_a_later_pass_over_the_renamed_row(tmp_path) -> None:
    """Artemisinin: the row is named by its full name before Stage 6, so ``_paper_full_name`` is empty there and the
    ``full_name`` note is dropped (report, outside OQ-14's boundary: ``map_payload``). The ids filed under
    ``rejected_mapped_ids`` stay, which is what the pre-freeze veto reads."""
    rows = {"Zork acid": {"name": "Zork acid", "mapping_meta": {"rejected_mapped_ids": {"pathbank_compound_id": "977"},
                                                                 "full_name": {"decision": "refused"}}}}
    out = vis19._map(["Zork acid"], "Nothing is defined here.", tmp_path, rows)
    assert out["Zork acid"]["mapping_meta"]["rejected_mapped_ids"] == {"pathbank_compound_id": "977"}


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
    assert row["mapping_meta"]["rejected_mapped_ids"] == {"chebi": "CHEBI:1", "kegg": "C00001"}
    same, note = map_ids._apply_full_name({"name": "DHAA"}, _api({"chebi": "Dihydroartemisinic acid", "kegg": ""}), "dihydroartemisinic acid", _NoRows())
    assert same["status"] == "mapped" and note["decision"] == "confirmed"


# The full name the paper gives, and a record the abbreviation hit that is a DIFFERENT molecule (review 1 probe, 52 pairs;
# "glucose -> L-Glucose" is left out: ``compound_confirm`` matches a stereo descriptor only one side states, a documented
# limit older than OQ-14). Every one must be refused: no word-overlap rule keeps a parent of a derivative.
WRONG_MOLECULE = [
    ("glucose 6-phosphate", "Glucose"), ("glucose 6-phosphate", "D-Glucose"), ("fructose 1,6-bisphosphate", "Fructose"),
    ("carbamoyl phosphate", "Phosphate"), ("acetyl phosphate", "Phosphate"), ("inorganic pyrophosphate", "Phosphate"),
    ("acetyl-CoA", "Coenzyme A"), ("acetyl-CoA", "CoA"), ("acetyl coenzyme A", "Coenzyme A"),
    ("succinyl coenzyme A", "Coenzyme A"), ("pimeloyl-CoA", "Pimelic acid"), ("pimeloyl coenzyme A", "Pimelic acid"),
    ("SN-38 glucuronide", "SN-38"), ("SN-38 glucuronide", "Glucuronide"), ("estradiol glucuronide", "Estradiol"),
    ("estradiol 17-glucuronide", "Estradiol"), ("uridine diphosphate glucuronic acid", "Glucuronic acid"),
    ("N-acetylglutamate", "Glutamate"), ("N-acetyl-L-glutamate", "L-Glutamate"), ("N-acetyl glutamate", "Glutamate"),
    ("argininosuccinate", "Succinate"), ("argininosuccinic acid", "Succinic acid"), ("arginino succinate", "Succinate"),
    ("dihydroartemisinic acid", "Artemisinic acid"), ("dihydro-artemisinic acid", "Artemisinic acid"),
    ("dihydroartemisinic acid", "Dehydroascorbic acid"), ("methyl jasmonate", "Jasmonic acid"),
    ("methyl jasmonate", "Jasmonate"), ("methyl salicylate", "Salicylate"), ("trimethylamine N-oxide", "Trimethylamine"),
    ("hydrogen peroxide", "Hydrogen"), ("carbon dioxide", "Carbon monoxide"), ("carbon monoxide", "Carbon"),
    ("oxidized glutathione", "Glutathione"), ("reduced flavin adenine dinucleotide", "Flavin adenine dinucleotide"),
    ("5-methyl-tetrahydrofolate", "Tetrahydrofolate"), ("5-methyltetrahydrofolate", "Tetrahydrofolate"),
    ("D-glucose", "L-Glucose"), ("alpha-D-glucose", "beta-D-glucose"),
    ("phosphatidylcholine", "1-Palmitoyl-2-oleoyl-phosphatidylcholine"), ("menaquinone", "Menaquinone 7"),
    ("ubiquinone", "Ubiquinone-10"), ("ferric iron", "Iron"), ("fatty acid", "Acid"), ("amino acid", "Amino acids"),
    ("adenosine 5'-monophosphate", "Adenosine"), ("cyclic AMP", "Adenosine monophosphate"),
    ("S-adenosyl-L-homocysteine", "L-Homocysteine"), ("homocysteine thiolactone", "Homocysteine"),
    ("7-ethyl-10-hydroxycamptothecin", "Camptothecin"), ("10-hydroxy camptothecin", "Camptothecin"),
]


@pytest.mark.parametrize("full,hit", WRONG_MOLECULE)
def test_a_different_molecule_an_abbreviation_hit_is_refused(full, hit) -> None:
    row = {"name": "XZ"}
    cand = {"pathbank_compound_id": 990900, "name": hit, "short_name": "XZ", "mapped_ids": {"kegg": "C99999"}}
    result = {"status": "mapped", "provider": "PathBankDB", "source": "db", "pathbank_compound_id": 990900,
              "mapped_ids": dict(cand["mapped_ids"]), "candidates": [cand]}
    new, note = map_ids._apply_full_name(row, result, full, _NoRows())
    assert new["status"] == "unmapped" and note["decision"] == "refused", (full, hit, note["decision"])


def test_known_gap_a_row_named_by_the_abbreviation_is_kept_before_the_full_name_is_consulted() -> None:
    """KNOWN GAP (OQ-14 review 1, open question): abbreviation strength 2 (the abbreviation IS the mapped row's own name, as
    PathBank's row 109260 is named "Pi", or a reviewed ``same`` row) is kept whatever the full name says. NADPH depends on it
    (Schwartz-Hearst gives NADPH the long form of NADP). This pins today's behaviour; closing the gap needs that solved first."""
    cand = {"pathbank_compound_id": 990800, "name": "QZK", "short_name": "QZK", "mapped_ids": {"kegg": "C99800"}}
    result = {"status": "mapped", "provider": "PathBankDB", "source": "db", "pathbank_compound_id": 990800,
              "mapped_ids": dict(cand["mapped_ids"]), "candidates": [cand]}
    new, note = map_ids._apply_full_name({"name": "QZK"}, result, "quinazolinyl kinase", _NoRows())
    assert new["status"] == "mapped" and note["decision"] == "kept"


def _mapped(pid: int, name: str, short: str, ids: Dict[str, str]) -> Dict[str, Any]:
    cand = {"pathbank_compound_id": pid, "name": name, "short_name": short, "mapped_ids": dict(ids)}
    return {"status": "mapped", "provider": "PathBankDB", "source": "db", "pathbank_compound_id": pid,
            "mapped_ids": dict(ids), "candidates": [cand]}


def test_a_refused_id_leaves_mapping_meta_too_so_pre_freeze_cannot_ship_it() -> None:
    """Review 2: an earlier mapped pass wrote the id under ``mapping_meta`` as well; pre-freeze ``_first_nonempty`` reads it there
    and its legacy-id branch (which ignores ``rejected_mapped_ids``) would ship it as ``legacy_id_unverified``."""
    keys = ["pathbank_compound_id", "pw_compound_id", "pathwhiz_id"]
    row = {"name": "XZ", "mapping_meta": {"pathbank_compound_id": 990900}}
    assert compound_resolution._db_id(row, keys) == 990900
    new, note = map_ids._apply_full_name(row, _mapped(990900, "Foobarase unit", "XZ", {"kegg": "C99999"}), "xylokinetic thioester", _NoRows())
    assert note["decision"] == "refused" and compound_resolution._db_id(row, keys) is None
    assert row["mapping_meta"]["rejected_mapped_ids"]["pathbank_compound_id"] == "990900"
    other = {"name": "XZ", "mapping_meta": {"pathbank_compound_id": 12345}}  # a different id is not this pass's to remove
    map_ids._apply_full_name(other, _mapped(990900, "Foobarase unit", "XZ", {"kegg": "C99999"}), "xylokinetic thioester", _NoRows())
    assert other["mapping_meta"]["pathbank_compound_id"] == 12345


def test_a_changed_id_leaves_mapping_meta_too() -> None:
    glc = {"pathbank_compound_id": 77, "name": "D-Glucose", "short_name": "Glc", "mapped_ids": {"kegg": "C00031"}}

    class Db(_NoRows):
        def _map_compound_exact_name(self, n): return {"candidates": [glc]}

    row = {"name": "Glu", "mapping_meta": {"pathbank_compound_id": 95}}
    new, note = map_ids._apply_full_name(row, _mapped(95, "L-Glutamic acid", "Glu", {"kegg": "C00025"}), "glucose", Db())
    assert note["decision"] == "changed" and new["pathbank_compound_id"] == 77
    assert "pathbank_compound_id" not in row["mapping_meta"]


def test_known_cost_a_long_form_that_is_not_a_name_takes_a_correct_id_away() -> None:
    """KNOWN COST (OQ-14, review 2, Open question 2). Schwartz-Hearst cannot read "inorganic phosphate (Pi)" (no "i" in "phosphate"),
    and the clause filter lets "phosphatase releases inorganic phosphate" through as a long form. It confirms nothing, so the
    abbreviation's correct hit Pi -> 1104 is now refused (base kept it). Pins today's behaviour; the options are in the RESULT doc."""
    from t2pw.pipeline.paper_lexicon import PaperLexicon
    text = "The phosphatase releases inorganic phosphate (Pi) from the substrate."
    full = map_ids._paper_full_name("Pi", PaperLexicon(text))
    assert full == "phosphatase releases inorganic phosphate"
    new, note = map_ids._apply_full_name({"name": "Pi"}, _mapped(1104, "Phosphate", "Pi", {"kegg": "C00009"}), full, _NoRows())
    assert new["status"] == "unmapped" and note["decision"] == "refused" and note["refused_candidate"]["pathbank_compound_id"] == 1104
