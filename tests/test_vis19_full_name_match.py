"""VIS-19 (new capability): a compound named by an abbreviation the paper defines is matched on the full name the paper
gives it (PO ruling 3, 2026-11-30: identity is decided by database ids; the label may stay short). ``map_payload(...,
paper_text=...)`` reads the paper's own "long (ABBR)" pair (Schwartz-Hearst, one meaning only); the full name may confirm,
add, change or refuse the abbreviation's PathBank id, judged by VIS-18's confirmation (``compound_confirm``). No paper
text, or no definition, maps exactly as before. The PathBank database is a small SQL emulator over hand-copied rows
(names, short names, ids and synonyms as PathBank has them)."""
from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import pytest

from test_pwml_writer import _build_pwml_for_ir, _minimal_pwml_ir_with_compounds
from t2pw.mapping import map_ids
from t2pw.mapping.compound_confirm import confirm_candidate, full_name_choice
from t2pw.pipeline.paper_lexicon import PaperLexicon
from t2pw.pwml.compound_id_guards import compound_id_guard


def _row(pid, name, short="", hmdb="", kegg="", chebi="", synonyms=""):
    return {"id": pid, "name": name, "short_name": short, "hmdb_id": hmdb, "kegg_id": kegg, "chebi_id": chebi,
            "pubchem_cid": "", "cas": "", "biocyc_id": "", "chemspider_id": "", "drugbank_id": "", "pwc_id": "",
            "synonyms": synonyms}


ROWS = [
    _row(95, "L-Glutamic acid", "Glu", "HMDB0000148", "C00025", "16015", "Glu;L-glutamate;Glutamic acid"),
    _row(395, "β-D-Glucose", "Glu", "HMDB0000516", "C00221", "15903", "glucose;beta-D-glucopyranose"),
    _row(77, "D-Glucose", "D-Glc", "HMDB0000122", "C00031", "4167", "(+)-glucose;Dextrose;Corn sugar"),
    _row(104706, "Glucose", "Glucose"),  # id-less duplicate rows of glucose
    _row(113315, "glucose"),
    _row(113409, "Glucose "),
    _row(104621, "Acyl-carrier protein", "ACP"),
    _row(7738, "Adenosyl cobinamide phosphate", "ACP", "HMDB0012186", "C06509", "2479"),
    _row(282340, "5-Methyl-THMPT", "MPT", "HMDB0099999"),
    _row(1491, "Molybdopterin", "mlyBdpn", "HMDB0002206", "C05924", "21437", "Molybdenum cofactor;Nitrate reductase cofactor"),
    _row(44506, "molybdenum cofactor", "MolbdCF", "", "", "2137"),
    # a fictitious non-curated row whose short name "DHB" is not one of its names (a weak short-name hit); PathBank's
    # real Treosulfan (22765) lists "DHB" as a synonym, so for it the abbreviation is strong (see the strength test)
    _row(990001, "Treosulfan", "DHB", "HMDB0015606", "", ""),
    _row(21688, "Ampelopsin D", "L-OPS"),
    _row(21689, "Lophophorine S", "L-OPS"),
    _row(883, "N-Acetylmannosamine", "Mannac", "HMDB0001129", "C00645", "17122", "ManNAc;N-acetyl-D-mannosamine"),
    _row(990002, "2,3-dihydro-2,3-dihydroxybenzoate"),  # two fictitious id-less, non-curated rows of one name: a tie
    _row(990003, "2,3-Dihydro-2,3-dihydroxybenzoate"),
    # review round 1 (F1 / F2): cofactors, PathBank's real ids, names, short names and (a few) synonyms
    _row(146, "NADPH", "NADPH", "HMDB0000221", "C00005", "16474"),
    _row(143, "NADP", "NADP", "HMDB0000217", "C00006", "18009", "Nicotinamide adenine dinucleotide phosphate;NADP+;TPN"),
    _row(1144, "NADH", "NADH", "HMDB0001487", "C00004", "16908"),
    _row(721, "NAD", "NAD", "HMDB0000902", "C00003", "15846", "Nicotinamide adenine dinucleotide;NAD+;DPN"),
    _row(1104, "Phosphate", "Pi", "HMDB0001429", "C00009", "18367", "Orthophosphate;Phosphate"),
    _row(109260, "Pi"),
    _row(170, "Pyrophosphate", "Ppi", "HMDB0000250", "C00013", "18361", "Diphosphate;Ppi"),
    _row(414, "Adenosine triphosphate", "ATP", "HMDB0000538", "C00002", "15422", "Adenosine 5'-triphosphate;Atp"),
    _row(1099, "Coenzyme A", "CoA", "HMDB0001423", "C00010", "1146900", "Coa;Coenzyme a"),
    _row(14804, "(S)-2-Methylbutanoic acid", "SAM", "HMDB0033742", "", "38655"),
    _row(921, "S-Adenosylmethionine", "SAMe", "HMDB0001185", "C00019", "15414", "S-adenosyl-L-methionine;SAM"),
    _row(109175, "S-Adenosyl-L-methionine", "", "", "", "CHEBI:15414 67040"),  # a non-curated duplicate of 921: live PathBank holds TWO ChEBI ids in one cell (VIS-22)
    # VIS-22: made-up ids (never a real PathBank row). N1: ZQA's short-name row is weak; the full name "zetaquinol amide"
    # names an id-less duplicate (990022, exact) and a row with ids whose name differs only by a trailing space (990023, fuzzy only).
    # (N2, a keep-the-base-row rule for shared ids, was dropped in review round 1: different compounds share ids.)
    _row(990021, "Quux acid", "ZQA", "", "C99001", "99001"),
    _row(990022, "Zetaquinol amide"),
    _row(990023, "Zetaquinol amide ", "", "HMDB0099023", "C99023", "99023"),
    _row(990041, "Quux acid", "ZQB", "", "C99041", "99041"),
    _row(990042, "Zetaquinol bromide"),
    _row(80, "Glutathione", "GSH", "HMDB0000125", "C00051", "16856", "Gsh;Glutathione;Reduced glutathione"),
]

_COND = re.compile(r"(?:LOWER\((\w+)\)|(\w+))\s*(=|LIKE)\s*(?:LOWER\(%s\)|%s)")


class FakeDb(map_ids.PathBankDbResolver):
    """The PathBank ``compounds`` table over ``ROWS`` for the SQL the compound resolver issues (``col=%s``,
    ``LOWER(col)=LOWER(%s)``, ``LOWER(col) LIKE LOWER(%s)`` joined by OR); any other query answers nothing."""

    def __init__(self) -> None:
        super().__init__(host="fake", port=0, user="fake", password="", schema="pathbank")
        self.queries: List[tuple] = []

    def available(self) -> bool:
        return True

    def _query(self, sql: str, params: tuple) -> List[Dict[str, Any]]:
        self.queries.append((sql, params))
        if " FROM compounds WHERE " not in sql:
            return []
        conds = _COND.findall(sql.split(" WHERE ", 1)[1].split(" LIMIT ")[0])
        if len(conds) != len(params):
            return []
        out = []
        for row in ROWS:
            for (lowered, plain, op), value in zip(conds, params):
                cell, wanted = str(row.get(lowered or plain) or "").casefold(), str(value).casefold()
                if (op == "=" and cell == wanted) or (op == "LIKE" and cell and wanted.strip("%") in cell):
                    out.append(dict(row))
                    break
        return out


def _map(names: List[str], paper_text: Any, tmp_path: Path, rows: Dict[str, Dict[str, Any]] | None = None) -> Dict[str, Dict[str, Any]]:
    payload = {
        "metadata": {"organism": "Escherichia coli"},
        "entities": {"species": [{"name": "Escherichia coli", "taxonomy_id": "562"}],
                     "compounds": [copy.deepcopy((rows or {}).get(n) or {"name": n}) for n in names],
                     "proteins": [], "protein_complexes": []},
        "processes": {"reactions": [], "transports": [], "interactions": []},
    }
    with patch.object(map_ids.PathBankDbResolver, "from_env", return_value=FakeDb()), patch(
        "t2pw.mapping.map_ids.hydrate_species_references", return_value={"hydrated": 0, "matched": 0, "novel": 0}
    ):
        out = map_ids.map_payload(payload, cache_path=tmp_path / "cache.json", id_source="db", use_cache=False,
                                  allow_complex_wrapper_creation=False, paper_text=paper_text)
    return {c["name"]: c for c in out["payload"]["entities"]["compounds"]}


def _pid(row: Dict[str, Any]) -> Any:
    return row.get("pathbank_compound_id")


def _decision(row: Dict[str, Any]) -> str:
    return (row.get("mapping_meta") or {}).get("full_name", {}).get("decision", "")


def test_glu_in_a_glucose_text_is_d_glucose(tmp_path) -> None:
    row = _map(["Glu"], "Cells took up glucose (Glu) from the medium.", tmp_path)["Glu"]
    assert _pid(row) == 77 and _decision(row) == "added"
    assert row["name"] == "Glu"  # the label stays short
    assert row["mapping_meta"]["query"] == {"name": "Glu", "full_name": "glucose"}
    assert row["mapped_ids"]["kegg"] == "C00031" and row["mapping_meta"]["candidates"][0]["pathbank_compound_id"] == 77
    assert not any(c.get("pathbank_compound_id") in (95, 395, 104706) for c in row["mapping_meta"]["candidates"])


def test_glu_in_a_glutamate_text_is_l_glutamate(tmp_path) -> None:
    row = _map(["Glu"], "The enzyme deaminates glutamate (Glu) to 2-oxoglutarate.", tmp_path)["Glu"]
    assert _pid(row) == 95 and _decision(row) == "added"


@pytest.mark.parametrize("text", [None, "", "Glu was measured in the supernatant (Table 1)."])
def test_glu_without_a_full_name_maps_as_before(tmp_path, text) -> None:
    """No paper text, or a paper that never defines Glu: exactly today's result (an ambiguous 95 / 395 tie)."""
    base = _map(["Glu"], None, tmp_path)["Glu"]
    row = _map(["Glu"], text, tmp_path)["Glu"]
    assert row == base
    assert _pid(row) is None and [c["pathbank_compound_id"] for c in row["mapping_meta"]["candidates"]] == [95, 395]
    assert "full_name" not in row["mapping_meta"] and "full_name" not in row["mapping_meta"]["query"]


def test_acp_by_its_full_name(tmp_path) -> None:
    """ACP is the short name of two rows (a tie); the full name picks acyl-carrier protein, and the PWML writer and the
    SBML guard keep it (the tie shape VIS-13 refuses is gone: the record holds only the chosen row)."""
    row = _map(["ACP"], "Malonyl groups are loaded onto acyl carrier protein (ACP) by FabD.", tmp_path)["ACP"]
    assert _pid(row) == 104621 and _decision(row) == "added"
    assert not compound_id_guard(row).refused
    _, root = _build_pwml_for_ir(_minimal_pwml_ir_with_compounds([dict(row, key="cmp_1")]))
    assert [int(c.findtext("id")) for c in root.findall(".//compounds/compound")] == [104621]
    other = _map(["ACP"], "Cobinamide is converted to adenosylcobinamide phosphate (ACP) by CobP.", tmp_path)["ACP"]
    assert _pid(other) == 7738


def test_mpt_changes_to_molybdopterin(tmp_path) -> None:
    """MPT's exact short-name match (5-Methyl-THMPT, corpus 11 / 118: audit-wrong) is replaced by the row the full name
    names; the wrong row's ids come off."""
    row = _map(["MPT"], "Sulfur is inserted into molybdopterin (MPT) by MoaD.", tmp_path)["MPT"]
    assert _pid(row) == 1491 and _decision(row) == "changed"
    assert row["mapped_ids"]["pathbank_compound_id"] == "1491" and row["mapped_ids"]["kegg"] == "C05924"


def test_a_changed_rows_ids_come_off_the_top_level_fields(tmp_path) -> None:
    """An earlier pass / the enrichment wrote the wrong row's ids on the row (corpus 17: alpha-KG carried 6344 ketoprofen
    glucuronide's HMDB, BioCyc and short name); the writer reads those fields first, so they come off, and so does an
    enrichment id that disagrees with the chosen row (a KEGG looked up for the abbreviation)."""
    carried = {"MPT": {"name": "MPT", "pathbank_compound_id": 282340, "short_name": "MPT", "hmdb_id": "HMDB0099999",
                       "kegg_id": "C99999", "mapped_ids": {"pathbank_compound_id": "282340", "hmdb": "HMDB0099999"}}}
    row = _map(["MPT"], "Sulfur is inserted into molybdopterin (MPT) by MoaD.", tmp_path, carried)["MPT"]
    assert _pid(row) == 1491 and _decision(row) == "changed"
    assert not any(k in row for k in ("hmdb_id", "kegg_id", "short_name"))
    assert row["mapped_ids"]["hmdb"] == "HMDB0002206" and row["mapped_ids"]["kegg"] == "C05924"


def test_moco_gets_no_id_because_reviewed_rows_refuse_both_rows(tmp_path) -> None:
    """The row named "molybdenum cofactor" (44506) carries molybdopterin's data, and Molybdopterin (1491) lists
    "Molybdenum cofactor" as a PathBank synonym; two reviewed ``different`` rows (VIS-19 eye audit) refuse both, so Moco
    gets no id, as the stored corpus has it (corpus 11 / 118): no gain that cannot be confirmed."""
    row = _map(["Moco"], "Molybdenum cofactor (Moco) is then inserted.", tmp_path)["Moco"]
    assert _pid(row) is None and _decision(row) == "none"
    rows = [{"pathbank_compound_id": 44506, "name": "molybdenum cofactor", "mapped_ids": {"chebi": "2137"}},
            {"pathbank_compound_id": 1491, "name": "Molybdopterin", "mapped_ids": {"kegg": "C05924"}}]
    assert full_name_choice("molybdenum cofactor", rows) is None


def test_dhb_is_refused_when_the_full_name_names_other_rows(tmp_path) -> None:
    """DHB -> Treosulfan (a weak short-name hit, corpus 60's shape); the full name names two other rows and cannot choose
    between them (a tie): Treosulfan is refused."""
    row = _map(["DHB"], "EntA oxidises 2,3-dihydro-2,3-dihydroxybenzoate (DHB).", tmp_path)["DHB"]
    assert _pid(row) is None and _decision(row) == "refused"
    assert row["mapping_meta"]["candidates"] == []
    assert row["mapping_meta"]["resolution"]["issue"] == "full_name_refused"
    assert "990001" not in str(row.get("mapped_ids"))


def test_a_full_name_that_names_no_row_takes_nothing_away(tmp_path) -> None:
    """Review round 1, F2: L-OPS (an ambiguous short-name tie; PDF spacing "L- O -") with a full name no PathBank row
    has keeps exactly the base result (VIS-18 judges the fallback at export)."""
    text = "PSP dephosphorylates L- O -phosphoserine (L-OPS) to serine."
    row = _map(["L-OPS"], text, tmp_path)["L-OPS"]
    base = _map(["L-OPS"], None, tmp_path)["L-OPS"]
    assert _decision(row) == "none" and row["mapping_meta"]["query"]["full_name"] == "L-O-phosphoserine"
    assert row["mapping_meta"]["candidates"] == base["mapping_meta"]["candidates"] and _pid(row) == _pid(base)


COFACTORS = [
    # (abbreviation, a plausible paper sentence, the PathBank id head must give, decision; "" = Schwartz-Hearst finds no
    # pair, so no full name is read)
    ("NADPH", "The reductase uses reduced nicotinamide adenine dinucleotide phosphate (NADPH) as donor.", 146, "kept"),
    ("NADPH", "The reductase uses nicotinamide adenine dinucleotide phosphate (NADPH) as donor.", 146, "kept"),
    ("NADH", "The enzyme oxidizes reduced nicotinamide adenine dinucleotide (NADH) here.", 1144, ""),  # no pair: no "h" in the long form
    ("NADP+", "The dehydrogenase reduces nicotinamide adenine dinucleotide phosphate (NADP+) to NADPH.", 143, "confirmed"),
    ("PPi", "The synthetase releases inorganic pyrophosphate (PPi) from ATP.", 170, ""),  # no pair
    ("ATP", "The kinase consumes adenosine 5'-triphosphate (ATP) in this step.", 414, "confirmed"),
    ("CoA", "The thioester is formed with coenzyme A (CoA) by the ligase.", 1099, "confirmed"),
    ("GSH", "The transferase conjugates reduced glutathione (GSH) to the electrophile.", 80, ""),  # no pair
]


@pytest.mark.parametrize("abbr,text,pid,decision", COFACTORS)
def test_cofactors_keep_their_ids(tmp_path, abbr, text, pid, decision) -> None:
    """Review round 1, F1: an id the abbreviation names strongly (the row's own name / PathBank synonym, or a kept
    curated short name) is never changed or refused; Schwartz-Hearst's shortest long form makes NADPH read as NADP."""
    row = _map([abbr], text, tmp_path)[abbr]
    base = _map([abbr], None, tmp_path)[abbr]
    assert _pid(base) == pid and _pid(row) == pid and _decision(row) == decision


@pytest.mark.parametrize("text", ["The phosphatase releases inorganic phosphate (Pi) from the substrate.",
                                  "Hydrolysis releases inorganic phosphate (Pi)."])
def test_pi_with_an_inorganic_phosphate_full_name_is_refused(tmp_path, text) -> None:
    """OQ-14 (was review round 1, F2: Pi kept exactly the base result): "inorganic phosphate" names no PathBank row, and
    the abbreviation alone does not confirm 1104 (real PathBank maps Pi to 1104; this fixture lists 109260 "Pi" as well, so
    the judged result is built directly), so the mapping is refused and the refused row is recorded."""
    class NoRows:
        def _map_compound_exact_name(self, n): return {"candidates": []}
        def _map_compound_synonym(self, n): return {"candidates": []}
        def map_compound(self, n): return {"candidates": []}
    cand = {"pathbank_compound_id": 1104, "name": "Phosphate", "short_name": "Pi", "mapped_ids": {"kegg": "C00009"}}
    result = {"status": "mapped", "provider": "PathBankDB", "source": "db", "pathbank_compound_id": 1104,
              "mapped_ids": dict(cand["mapped_ids"]), "candidates": [cand]}
    row = {"name": "Pi"}
    new, note = map_ids._apply_full_name(row, result, map_ids._paper_full_name("Pi", PaperLexicon(text)), NoRows())
    assert new["status"] == "unmapped" and note["decision"] == "refused" and new["candidates"] == []
    assert note["refused_candidate"]["pathbank_compound_id"] == 1104
    assert row["mapping_meta"]["rejected_mapped_ids"]["pathbank_compound_id"] == "1104"


def test_sam_changes_from_the_owned_short_name_row_to_the_curated_row(tmp_path) -> None:
    """SAM's short-name hit (14804, (S)-2-methylbutanoic acid: weak) is changed; of the two rows the full name names,
    the non-curated duplicate 109175 (same ChEBI as 921) drops out (review round 1, F4)."""
    row = _map(["SAM"], "The methyltransferase uses S-adenosyl-L-methionine (SAM) as the methyl donor.", tmp_path)["SAM"]
    assert _pid(row) == 921 and _decision(row) == "changed"


def test_which_abbreviation_hits_are_strong() -> None:
    """Review round 1, F1: 2 = own name / reviewed row (never changed); 1 = PathBank synonym or short name on a curated
    row (kept unless the full name picks ONE other row); 0 = short name on a non-curated row (weak). Real ids and names."""
    from t2pw.mapping.compound_confirm import abbreviation_strength as strength
    assert strength("NADPH", {"pathbank_compound_id": 146, "name": "NADPH", "short_name": "NADPH"}) == 2
    assert strength("Pi", {"pathbank_compound_id": 1104, "name": "Phosphate", "short_name": "Pi"}) >= 1
    assert strength("DHB", {"pathbank_compound_id": 22765, "name": "Treosulfan", "short_name": "Dhb"}) == 1
    assert strength("SAM", {"pathbank_compound_id": 14804, "name": "(S)-2-Methylbutanoic acid", "short_name": "SAM"}) == 0
    assert strength("MPT", {"pathbank_compound_id": 282340, "name": "5-Methyl-THMPT", "short_name": "MPT"}) == 0


def test_a_deoxy_prefix_pair_is_not_a_full_name() -> None:
    """Review round 1, F10: "adenosine (dA)" pairs dA with adenosine by the deoxy-prefix pattern; dA is deoxyadenosine."""
    lex = PaperLexicon("The nucleosidase cleaves adenosine (dA) at the glycosidic bond.")
    assert map_ids._paper_full_name("dA", lex) == ""


def test_a_carried_id_the_full_name_refuses_comes_off_the_row(tmp_path) -> None:
    """An id an earlier pass wrote onto the row is checked too (Stage 6 trusts a carried id first)."""
    carried = {"DHB": {"name": "DHB", "pathbank_compound_id": 990001,
                       "mapped_ids": {"pathbank_compound_id": "990001", "hmdb": "HMDB0015606"}}}
    row = _map(["DHB"], "EntA oxidises 2,3-dihydro-2,3-dihydroxybenzoate (DHB).", tmp_path, carried)["DHB"]
    assert _pid(row) is None and _decision(row) == "refused"
    assert row["mapped_ids"] == {}


def test_mannac_keeps_its_id_when_the_long_form_is_a_clause_fragment(tmp_path) -> None:
    """Schwartz-Hearst runs across a clause here; the fragment is not a name, so ManNAc keeps 883 (without the guard
    the fragment would refuse a right id: VIS-19 design, corpus 132)."""
    text = "UDP-GlcNAc is epimerised to produce N-acetylmannosamine (ManNAc), which NeuB condenses."
    pair = PaperLexicon(text).pairs.get("ManNAc")
    assert pair is None or map_ids._paper_full_name("ManNAc", PaperLexicon(text)) in ("", "N-acetylmannosamine")
    fragment = PaperLexicon("so ManNAc UDP-GlcNAc is epimerised to produce N-acetylmannosamine (ManNAc).")
    assert map_ids._paper_full_name("ManNAc", fragment) == ""
    for t in (text, "so ManNAc UDP-GlcNAc is epimerised to produce N-acetylmannosamine (ManNAc)."):
        row = _map(["ManNAc"], t, tmp_path)["ManNAc"]
        assert _pid(row) == 883


def test_only_an_abbreviation_shaped_name_is_expanded() -> None:
    """Remap replay, coenzyme A paper: "pantethine" (a word, and a different compound) was read as short for
    "pantetheine". Only an abbreviation-shaped name is expanded."""
    lex = PaperLexicon("CoaA phosphorylates pantetheine (pantethine) and glucose (Glu) is taken up; molybdenum cofactor (Moco).")
    assert map_ids._paper_full_name("pantethine", lex) == ""
    assert map_ids._paper_full_name("Glu", lex) == "glucose" and map_ids._paper_full_name("Moco", lex) == "molybdenum cofactor"


def test_full_name_choice_ranks_ids_then_own_name() -> None:
    glucose = [{"pathbank_compound_id": 104706, "name": "Glucose", "mapped_ids": {}},
               {"pathbank_compound_id": 395, "name": "β-D-Glucose", "mapped_ids": {"kegg": "C00221"}, "synonyms": ["glucose"]},
               {"pathbank_compound_id": 77, "name": "D-Glucose", "mapped_ids": {"kegg": "C00031"}}]
    assert full_name_choice("glucose", glucose)["pathbank_compound_id"] == 77
    tie = [{"pathbank_compound_id": 1, "name": "Glucose", "mapped_ids": {}},
           {"pathbank_compound_id": 2, "name": "glucose", "mapped_ids": {}}]
    assert full_name_choice("glucose", tie) is None
    assert full_name_choice("glucose", [{"pathbank_compound_id": 95, "name": "L-Glutamic acid"}]) is None


def test_the_full_name_is_one_of_our_names_at_export() -> None:
    """A fallback candidate the full name confirms is confirmed for the record (VIS-18's step reads the full name)."""
    rec = {"name": "Glu", "mapping_meta": {"query": {"name": "Glu", "full_name": "glucose"}}}
    assert confirm_candidate(rec, {"pathbank_compound_id": 77, "name": "D-Glucose"})
    assert not confirm_candidate({"name": "Glu"}, {"pathbank_compound_id": 77, "name": "D-Glucose"})


# ---- VIS-22: N1 (an id-less duplicate row is not taken when a row with ids has the name) and N2 (a duplicate of the
# ---- mapped row does not overrule it). The ids are made up.

def test_vis22_an_idless_row_gives_way_to_a_row_with_ids(tmp_path) -> None:
    row = _map(["ZQA"], "The enzyme makes zetaquinol amide (ZQA) from quux.", tmp_path)["ZQA"]
    assert _pid(row) == 990023 and _decision(row) == "changed", (_pid(row), _decision(row))


def test_vis22_an_idless_row_stays_when_nothing_has_ids(tmp_path) -> None:
    row = _map(["ZQB"], "The enzyme makes zetaquinol bromide (ZQB) from quux.", tmp_path)["ZQB"]
    assert _pid(row) == 990042 and _decision(row) == "changed", (_pid(row), _decision(row))


def test_vis22_a_cell_with_two_ids_counts_both() -> None:
    """VIS-22: row 109175 holds "CHEBI:15414 67040" in one cell: both are ids (so it is 921's duplicate through F4);
    a bare word without a digit ("CHEBI 15414" has the token "CHEBI") is no id."""
    from t2pw.mapping.compound_confirm import _row_ids
    assert _row_ids({"mapped_ids": {"chebi": "CHEBI:15414 67040"}}) == {("chebi", "15414"), ("chebi", "67040")}
    assert _row_ids({"mapped_ids": {"chebi": "CHEBI 15414"}}) == {("chebi", "15414")}
