"""VIS-18 (new capability): the ambiguous-mapping fallback writes a PathBank compound id only when the candidate is
CONFIRMED to be the compound we name (``t2pw.mapping.compound_confirm``): name / PathBank synonym, the "(ABBR)" part,
agreeing KEGG / ChEBI / HMDB ids, InChIKey, or a reviewed row of ``data/compound_confirmations.json``. Every case below
is a corpus / showcase record of the VIS-13 audit, in the shape the stored payload has it. The SBML exporters refuse
the same compound (VIS-17 guard). PathBank's synonyms come from ``data/pathbank_compound_names.json.gz`` (review round 1:
the candidates themselves are unchanged)."""
from __future__ import annotations

import json

import pytest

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
    assert compound_confirm.confirm_candidate({"name": "α-ketopantoate"}, {"name": "2-dehydropantoate"}) is None  # no id, no list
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


def test_the_rules_alone_keep_the_option_b_cases(no_reviewed_rows) -> None:
    """Review round 1 (F1): with the reviewed rows disabled, PathBank's own synonyms (the name list) keep the right ids;
    only phosphoribosylamine (PathBank lists it only with its locant) needs its reviewed row."""
    why = {c[0]: compound_confirm.confirm_candidate(r := _amb(*c), r["mapping_meta"]["candidates"][0]) for c in OPTION_B}
    assert why["α-ketopantoate"] == "pathbank-synonym" and why["H2NTP"] == "pathbank-synonym"  # 2-ketopantoate, h2ntp
    assert why["strictosidine"] == "id:kegg" and why["phosphoribosylamine"] is None
    (nor,) = _written([_amb(*NOREUGENIN)])
    assert nor["id"] != 21430


def test_a_missing_name_list_fails_closed(no_reviewed_rows, monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(compound_confirm, "NAMES_PATH", tmp_path / "missing.json.gz")
    compound_confirm.pathbank_names.cache_clear()
    try:
        (out,) = _written([_amb(*OPTION_B[0])])  # alpha-ketopantoate: only PathBank's synonym confirms it
        assert out["id"] != 40972
    finally:
        compound_confirm.pathbank_names.cache_clear()


@pytest.mark.parametrize("name, pid, full, short, kept", [
    ("aKG", 134, "Oxoglutaric acid", "aKG", True),  # curated row: VIS-13 keeps it (review round 1, F1)
    ("S1P", 188, "Sphingosine 1-phosphate", "S1P", True),  # curated
    ("G6P", 969, "Glucosamine 6-phosphate", "G6P", False),  # VIS-16 wrong_short_name, curated or not
    ("MK", 15980, "Melleolide K", "MK", False),  # a generated short name
])
def test_short_names_follow_the_vis13_keep_rule(no_reviewed_rows, monkeypatch, tmp_path, name, pid, full, short, kept) -> None:
    monkeypatch.setattr(compound_confirm, "NAMES_PATH", tmp_path / "missing.json.gz")  # the short-name rule alone
    compound_confirm.pathbank_names.cache_clear()
    try:
        why = compound_confirm.confirm_candidate({"name": name}, {"pathbank_compound_id": pid, "name": full, "short_name": short})
        assert (why == "short-name") is kept
    finally:
        compound_confirm.pathbank_names.cache_clear()


def test_alpha_is_c2_only_for_carboxylates() -> None:
    """Review round 1 (F3): alpha-glycerophosphate (glycerol 3-phosphate) is not 2-glycerophosphate."""
    cc = compound_confirm.confirm_candidate
    assert cc({"name": "alpha-ketoglutarate"}, {"name": "2-oxoglutarate"}) == "name"
    assert cc({"name": "alpha-glycerophosphate"}, {"name": "2-glycerophosphate"}) is None
    assert cc({"name": "2-glycerophosphate"}, {"name": "alpha-glycerophosphate"}) is None


def test_comma_split_synonyms_keep_only_whole_names() -> None:
    """Review round 1 (F4): a ", " list is split only when every part is a whole name."""
    split = compound_confirm.split_synonyms
    assert split("Ketopantoate, 2-ketopantoate") == ["Ketopantoate", "2-ketopantoate"]
    for whole in ("Butyric acid, 2-methyl-, (s)-", "L-threitol, 1, 4-bis(methanesulfonate)", "Benzoate, benzyl ester"):
        assert split(whole) == [whole]
    assert split("Benzoate, benzyl ester;Benzyl benzoate") == ["Benzoate, benzyl ester", "Benzyl benzoate"]
    cc = compound_confirm.confirm_candidate
    assert cc({"name": "butyrate"}, {"name": "(S)-2-methylbutanoate", "synonyms": "Butyric acid, 2-methyl-, (s)-"}) is None
    assert cc({"name": "benzoate"}, {"name": "Benzyl benzoate", "synonyms": "Benzoate, benzyl ester"}) is None
    assert cc({"name": "L-threitol"}, {"name": "Treosulfan", "synonyms": "L-threitol, 1, 4-bis(methanesulfonate)"}) is None


class _FakeDb:
    def __init__(self, rows, error=""):
        self.rows, self.last_error = rows, error

    def _query(self, sql, params):
        return self.rows


def test_refresh_pathbank_names_builds_and_fails_closed(tmp_path) -> None:
    from t2pw.mapping import refresh_pathbank_names as R
    rows = [{"id": 40972, "name": "2-dehydropantoate", "synonyms": "Ketopantoate, 2-ketopantoate"},
            {"id": 7, "name": "x" * 200, "synonyms": None}]
    names = R.build(rows)
    assert "|2ketopantoate" in names["40972"] and "|ketopantoate" in names["40972"] and "7" not in names  # too long
    out = tmp_path / "names.json.gz"
    assert len(R.refresh(out, db=_FakeDb(rows))) == 1
    for db in (_FakeDb([], ""), _FakeDb(rows, "OperationalError: (2003, host)")):
        with pytest.raises(RuntimeError):
            R.refresh(tmp_path / "other.json.gz", db=db)
    big = [{"id": i, "name": f"compound {i}", "synonyms": ""} for i in range(1, 21)]
    R.refresh(out, db=_FakeDb(big))
    with pytest.raises(RuntimeError, match="shrank"):
        R.refresh(out, db=_FakeDb(big[:5]))
    assert len(R.refresh(out, db=_FakeDb(big[:5]), allow_shrink=True)) == 5

