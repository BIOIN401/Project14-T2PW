"""VIS-18 (new capability): the ambiguous-mapping fallback writes a PathBank compound id only when the candidate is
CONFIRMED to be the compound we name (``t2pw.mapping.compound_confirm``): name / PathBank synonym, the "(ABBR)" part,
agreeing KEGG / ChEBI / HMDB ids, InChIKey, or a reviewed row of ``data/compound_confirmations.json``. Every case below
is a corpus / showcase record of the VIS-13 audit, in the shape the stored payload has it. The SBML exporters refuse
the same compound (VIS-17 guard), and the PathBank resolver keeps candidate synonyms and confirms a relaxed fuzzy
match before mapping it."""
from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from test_map_ids import _make_resolver
from test_pwml_writer import _build_pwml_for_ir, _minimal_pwml_ir_with_compounds
from t2pw.clean_model import build_from_payload
from t2pw.clean_model.export.sbml import sbml_text
from t2pw.mapping import compound_confirm
from t2pw.pwml import ir
from t2pw.pwml.compound_id_guards import compound_id_guard
from t2pw.sbml.json_to_sbml import build_sbml


def _amb(name: str, pid: int, cand_name: str, cand_ids: dict | None = None, rec_ids: dict | None = None,
         short: str = "Clove 3", cand_syn: list | None = None, key: str = "cmp_1", row_id: bool = True) -> dict:
    """A compound whose mapping ended ambiguous: the mapping stamped nothing, and the legacy (unverified) id is the top
    candidate's (as the pre-freeze projection stored it). ``row_id=False``: the id is not yet on the row."""
    cand = {"pathbank_compound_id": pid, "name": cand_name, "short_name": short, "score": 0.35,
            "mapped_ids": dict(cand_ids or {})}
    if cand_syn is not None:
        cand["synonyms"] = cand_syn
    rec = {"key": key, "name": name, "synonyms": [], "mapped_ids": dict(rec_ids or {}),
           "mapping_meta": {"query": {"name": name}, "chosen_rule": "", "confidence": 0.35,
                            "resolution": {"status": "ambiguous", "issue": "ambiguous", "order_step": "high_confidence_fuzzy"},
                            "candidates": [cand]}}
    if row_id:
        rec.update(pathwhiz_id=pid, pathbank_compound_id=pid, db_id=pid, db_status="legacy_id_unverified",
                   chosen_rule="legacy_pathwhiz_id_unverified", short_name=short)
    return rec


NOREUGENIN = ("noreugenin", 21430, "Isobiflorin", {"hmdb": "HMDB0040632", "pubchem": "85114699", "cas": "152041-16-2"},
              {"chebi": "67375", "kegg": "C20462"})

# VIS-13 option (b) lost these five right ids (alpha-ketopantoate twice: corpus/128 and the coenzyme-a showcase).
OPTION_B = [
    ("α-ketopantoate", 40972, "2-dehydropantoate", {"chebi": "CHEBI:11561"}, {}),  # reviewed: PathBank synonym 2-ketopantoate
    ("H2NTP", 42912, "7,8-dihydroneopterin 3'-triphosphate", {"pubchem": "25201779"}, {"chebi": "193162"}),  # reviewed
    ("strictosidine", 96935, "3-α(S)-Strictosidine", {"kegg": "C03470", "chebi": "CHEBI:17559"},
     {"kegg": "C03470", "chebi": "17559"}),  # ids agree (ChEBI by our name, KEGG its cross-reference)
    ("phosphoribosylamine", 882, "5-Phosphoribosylamine", {"kegg": "C03090", "chebi": "CHEBI:37737", "hmdb": "HMDB0001128"}, {}),
]

# Audit-wrong fallback ids (refused) and audit-right ones (kept), corpus shapes.
WRONG = [
    NOREUGENIN,
    ("OSB", 1111, "Phosphoribosyl formamidocarboxamide", {"kegg": "C04734", "chebi": "CHEBI:18381", "hmdb": "HMDB0001439"}, {}),
    ("compound 2", 12406, "Endrin", {"chebi": "CHEBI:165416", "hmdb": "HMDB0031211"}, {"kegg": "C03122", "chebi": "5611"}),
    ("tubercidin", 41481, "S-Tubercidinylhomocysteine", {}, {"chebi": "48267"}),
    ("calycosin", 19661, "Calycosin 7-galactoside", {"hmdb": "HMDB0038821"}, {"kegg": "C01562", "chebi": "17793"}),
    ("alanine", 40, "β-Alanine", {"kegg": "C00099", "hmdb": "HMDB0000056"}, {}),  # corpus 13 (SBML only): a synonym tie
    ("hexadecenal", 16618, "Phytal", {"hmdb": "HMDB0035654"}, {"kegg": "C06123", "chebi": "17585"}),  # corpus 115
    ("MK", 15980, "Melleolide K", {"hmdb": "HMDB0035001"}, {}, "MK"),  # a generated short name never confirms
]
RIGHT = [
    ("isochorismate", 40741, "isochorismate", {"kegg": "C00885", "chebi": "CHEBI:29780"}, {"kegg": "C00885", "chebi": "29780"}),
    ("hydroxymethylglutaryl-CoA", 1063, "3-Hydroxy-3-methylglutaryl-CoA", {"kegg": "C00356", "chebi": "CHEBI:15467"},
     {"kegg": "C00356", "chebi": "15467"}),  # ids agree
    ("2,3-dihydro-2,3-dihydroxybenzoate (DHB)", 40770, "(2S,3S)-2,3-dihydroxy-2,3-dihydrobenzoate",
     {"kegg": "C04171", "chebi": "CHEBI:15941"}, {}),  # reviewed (the long part)
    ("UDP", 201, "Uridine 5'-diphosphate", {"kegg": "C00015", "hmdb": "HMDB0000295"}, {}, "UDP"),  # short name = a synonym
    ("CoA", 1099, "Coenzyme A", {"kegg": "C00010", "hmdb": "HMDB0001423"}, {}, "CoA"),  # same (corpus 75, SBML only)
    ("H+", 40034, "Hydrogen Ion", {"kegg": "C00080", "hmdb": "HMDB0059597"}, {}, "H+"),  # same (ORCH-768 sour-taste leg)
    ("p-coumaroyl-CoA", 41476, "4-Coumaroyl-CoA", {"chebi": "CHEBI:15499"}, {}),  # para = 4- (corpus 112, SBML only)
    ("3,4-dihydroxy-2-butanone-4-phosphate (DHBP)", 41129, "3,4-Dihydroxy-2-butanone-4-P", {"chebi": "CHEBI:50606"}, {}),  # -P
]


def _written(records: list[dict]) -> list[dict]:
    _, root = _build_pwml_for_ir(_minimal_pwml_ir_with_compounds(records))
    return [{"id": int(c.findtext("id")), "pwc": c.findtext("pwc-id"), "short": c.findtext("short-name"),
             "hmdb": c.findtext("hmdb-id") or None, "kegg": c.findtext("kegg-id") or None,
             "chebi": c.findtext("chebi-id") or None, "pubchem": c.findtext("pubchem-cid") or None,
             "cas": c.findtext("cas") or None} for c in root.findall(".//compounds/compound")]


def test_noreugenin_is_not_written_as_isobiflorin() -> None:
    (out,) = _written([_amb(*NOREUGENIN)])
    assert out["id"] != 21430 and out["id"] >= 20000 and out["pwc"] is None and out["short"] is None
    assert out["hmdb"] is None and out["pubchem"] is None and out["cas"] is None  # Isobiflorin's ids go with it
    assert (out["kegg"], out["chebi"]) == ("C20462", "67375")  # noreugenin's own ids stay


@pytest.mark.parametrize("case", WRONG, ids=[c[0] for c in WRONG])
def test_unconfirmed_fallback_ids_are_refused(case) -> None:
    (out,) = _written([_amb(*case)])
    assert out["id"] != case[1] and out["id"] >= 20000


@pytest.mark.parametrize("case", OPTION_B + RIGHT, ids=[c[0] for c in OPTION_B + RIGHT])
def test_confirmed_fallback_ids_are_kept(case) -> None:
    (out,) = _written([_amb(*case)])
    assert out["id"] == case[1]


def test_other_compounds_keep_their_ids_when_one_is_refused() -> None:
    recs = [_amb(*NOREUGENIN, key="cmp_1"), _amb(*RIGHT[0], key="cmp_2"), {"key": "cmp_3", "name": "novel thing"}]
    out = _written(recs)
    assert out[1]["id"] == 40741 and out[0]["id"] > out[2]["id"] >= 20000  # the refused record's local id comes last


def test_a_stamped_id_is_not_a_fallback_id() -> None:
    rec = _amb(*NOREUGENIN)
    rec["mapping_meta"].update(pathbank_compound_id=21430, resolution={"status": "matched"})
    assert compound_confirm.fallback_candidate(rec, 21430) is None
    assert _written([rec])[0]["id"] == 21430  # the mapping decided it; VIS-18 does not touch it


def test_ir_fallback_takes_only_a_confirmed_candidate() -> None:
    keys = ["pathbank_compound_id", "pw_compound_id", "pathwhiz_id"]
    assert ir._db_id(_amb(*NOREUGENIN, row_id=False), keys) is None
    assert ir._db_id(_amb(*OPTION_B[2], row_id=False), keys) == 96935
    assert ir._db_id(_amb(*RIGHT[0], row_id=False), keys) == 40741


@pytest.fixture
def no_reviewed_rows(monkeypatch, tmp_path):
    monkeypatch.setattr(compound_confirm, "CONFIRMATIONS_PATH", tmp_path / "missing.json")
    compound_confirm.known_confirmations.cache_clear()
    yield
    compound_confirm.known_confirmations.cache_clear()


def test_pathbank_synonyms_confirm_when_held(no_reviewed_rows) -> None:
    """Without the reviewed rows, the rules alone: PathBank's synonyms (the resolver holds them while it decides a
    relaxed fuzzy match) confirm alpha-ketopantoate ("2-ketopantoate": alpha = C2), H2NTP ("h2ntp"), UDP ("Udp")."""
    assert compound_confirm.confirm_candidate({"name": "α-ketopantoate"}, {"name": "2-dehydropantoate", "synonyms": ["Ketopantoate, 2-ketopantoate"]}) == "name"
    assert compound_confirm.confirm_candidate({"name": "H2NTP"}, {"name": "7,8-dihydroneopterin 3'-triphosphate", "synonyms": ["h2ntp"]}) == "name"
    assert compound_confirm.confirm_candidate({"name": "UDP"}, {"name": "Uridine 5'-diphosphate", "synonyms": ["5'-udp", "Udp"]}) == "name"
    assert compound_confirm.confirm_candidate({"name": "α-ketopantoate"}, {"name": "2-dehydropantoate"}) is None  # stored shape
    assert compound_confirm.confirm_candidate({"name": "beta-alanine"}, {"name": "alanine"}) is None
    assert compound_confirm.confirm_candidate({"name": "alpha-alanine"}, {"name": "2-alanine"}) is None  # not an acid name
    assert compound_confirm.confirm_candidate({"name": "O-acetylserine"}, {"name": "2-acetylserine"}) is None  # O- is not ortho
    assert compound_confirm.confirm_candidate({"name": "m-DAP"}, {"name": "3-DAP"}) is None  # m- can be meso


def test_a_reviewed_different_row_refuses_even_a_synonym_match() -> None:
    rec = _amb("menaquinone (MK)", 1260, "Menadione", {"kegg": "C05377", "hmdb": "HMDB0001892"},
               cand_syn=["Menaquinone", "Vitamin K3"])
    assert compound_confirm.confirm_candidate(rec, rec["mapping_meta"]["candidates"][0]) is None
    assert _written([rec])[0]["id"] != 1260


def test_missing_reviewed_rows_fail_closed(no_reviewed_rows) -> None:
    (out,) = _written([_amb(*OPTION_B[3])])  # phosphoribosylamine: only the reviewed row confirms it
    assert out["id"] != 882


def _payload() -> dict:
    nor, iso = _amb(*NOREUGENIN), _amb(*RIGHT[0], key="cmp_2")
    return {"biological_states": [{"name": "cyto", "species": "Escherichia coli", "subcellular_location": "cytoplasm"}],
            "entities": {"species": [{"name": "Escherichia coli", "taxonomy_id": "562"}], "subcellular_locations": [{"name": "cytoplasm"}],
                         "compounds": [nor, iso], "proteins": [], "protein_complexes": []},
            "element_locations": {"compound_locations": []},
            "processes": {"reactions": [{"name": "r", "inputs": ["noreugenin"], "outputs": ["isochorismate"],
                                         "biological_state": "cyto"}], "transports": []}}


def test_sbml_refuses_the_compound_the_pwml_refuses(tmp_path) -> None:
    payload = _payload()
    assert compound_id_guard(payload["entities"]["compounds"][0]).refused
    assert not compound_id_guard(payload["entities"]["compounds"][1]).refused
    pw = {o["kegg"]: o for o in _written([dict(r) for r in payload["entities"]["compounds"]])}
    assert pw["C20462"]["id"] != 21430 and pw["C00885"]["id"] == 40741
    src, out = tmp_path / "in.json", tmp_path / "m.sbml"
    src.write_text(json.dumps(payload), encoding="utf-8")
    build_sbml(src, out, tmp_path / "r.json", tmp_path / "r.txt", default_compartment_name="cell")
    jtext = out.read_text(encoding="utf-8")
    assert 'species_id="21430"' not in jtext and 'species_id="40741"' in jtext  # json_to_sbml's PathBank species id
    for text in (jtext, sbml_text(build_from_payload(_payload(), {"pmcid": "PMC1"}))):
        assert "HMDB0040632" not in text and "85114699" not in text and "21430" not in text
        assert "noreugenin" in text  # the species itself stays


def _fuzzy_row(cid: int, name: str, synonyms: str = "", kegg: str = "C00001") -> dict:
    return {"id": cid, "name": name, "short_name": "", "hmdb_id": "", "kegg_id": kegg, "chebi_id": "", "pubchem_cid": "",
            "cas": "", "biocyc_id": "", "chemspider_id": "", "drugbank_id": "", "synonyms": synonyms}


def test_resolver_confirms_a_relaxed_fuzzy_match() -> None:
    resolver = _make_resolver()
    # "coenzyme A" vs "coenzyme A disulfide": relaxed fuzzy 0.80 (the base mapped it), nothing confirms it -> not mapped
    with patch.object(resolver, "_query", return_value=[_fuzzy_row(7, "coenzyme A disulfide", "CoA disulfide;CoASSCoA")]):
        res = resolver.map_compound("coenzyme A")
    assert 0.74 <= res["candidates"][0]["score"] < 0.9
    assert res["status"] != "mapped" and "synonyms" not in res["candidates"][0]  # candidates (and payloads) unchanged
    # relaxed fuzzy confirmed by name (a stereo descriptor only one side states) -> still mapped
    with patch.object(resolver, "_query", return_value=[_fuzzy_row(9, "glucose 6-phosphate")]):
        assert resolver.map_compound("D-glucose 6-phosphate")["status"] == "mapped"
    # relaxed fuzzy confirmed by a PathBank synonym of the row (made-up row) -> mapped
    with patch.object(resolver, "_query", return_value=[_fuzzy_row(8, "coenzyme A disulfide", "coenzyme A;CoA")]):
        assert resolver.map_compound("coenzyme A")["status"] == "mapped"
