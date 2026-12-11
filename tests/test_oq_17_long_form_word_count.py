"""OQ-17: ``map_ids._paper_full_name`` refuses a long form with more words than the abbreviation has letters.

A real full name has about one word per letter ("flavin adenine dinucleotide (FAD)": 3 = 3); more words is a sentence
fragment ("phosphatase releases inorganic phosphate (Pi)") and judging ids by it refused a correct hit (OQ-14 open question 2,
option b). word = whitespace token of the cleaned long form (a hyphenated compound is one); letter = ``str.isalnum()``
character of the abbreviation (digits and Greek count; "+", "-", "." do not). Strictly greater refuses: == and < accept.
No database, no network, no LLM."""
from __future__ import annotations

from typing import Any, Dict

import pytest

import test_vis19_full_name_match as vis19
from t2pw.mapping import map_ids
from t2pw.pipeline.paper_lexicon import PaperLexicon, spelling_key
from test_oq_14_abbreviations import DHAA_CAND, _NoRows, _mapped


def _full(abbr: str, text: str) -> str:
    return map_ids._paper_full_name(abbr, PaperLexicon(text))


class _Pairs:
    """A lexicon holding exactly one pair, for the cases Schwartz-Hearst will not produce on demand."""

    def __init__(self, abbr: str, long_form: str) -> None:
        self.pairs: Dict[str, Any] = {spelling_key(abbr): (abbr, long_form, "plain")}


def _stub(abbr: str, long_form: str) -> str:
    return map_ids._paper_full_name(abbr, _Pairs(abbr, long_form))


# ---- refused: words > letters -------------------------------------------------------------------------------------

def test_the_pi_clause_fragment_is_refused() -> None:
    assert _full("Pi", "The phosphatase releases inorganic phosphate (Pi) from the substrate.") == ""  # 4 words, 2 letters


def test_empty_vector_control_is_refused() -> None:
    assert _full("EV", "We used the empty vector control (EV) in every well.") == ""  # 3 words, 2 letters


def test_a_digit_counts_as_a_letter_in_both_directions() -> None:
    assert _stub("G6P", "glucose six phosphate form") == ""  # 4 words > 3 alphanumerics
    assert _stub("G6P", "glucose 6 phosphate") == "glucose 6 phosphate"  # 3 = 3: the digit is a letter and "6" a word


def test_plus_and_dots_are_not_letters() -> None:
    assert _stub("NADP+", "nicotinamide adenine dinucleotide phosphate form") == ""  # 5 words > 4 ("+" not counted)
    assert _stub("i.e.", "in their tails") == ""  # 3 words > 2


# ---- accepted at words == letters ---------------------------------------------------------------------------------

@pytest.mark.parametrize("abbr,text,expected", [
    ("NADP+", "The dehydrogenase reduces nicotinamide adenine dinucleotide phosphate (NADP+) to NADPH.",
     "nicotinamide adenine dinucleotide phosphate"),  # 4 words, 4 letters: the boundary
    ("FAD", "The oxidase binds flavin adenine dinucleotide (FAD) tightly.", "flavin adenine dinucleotide"),  # 3 = 3
    ("ACP", "The acyl carrier protein (ACP) carries the growing chain.", "acyl carrier protein"),  # 3 = 3
])
def test_words_equal_to_letters_is_accepted(abbr: str, text: str, expected: str) -> None:
    assert _full(abbr, text) == expected


# ---- accepted at words < letters ----------------------------------------------------------------------------------

@pytest.mark.parametrize("abbr,text,expected", [
    ("ATP", "The kinase consumes adenosine 5'-triphosphate (ATP) in this step.", "adenosine 5'-triphosphate"),  # 2 < 3
    ("CoA", "The thioester is formed with coenzyme A (CoA) by the ligase.", "coenzyme A"),  # 2 < 3
    ("NADPH", "The reductase uses nicotinamide adenine dinucleotide phosphate (NADPH) as donor.",
     "nicotinamide adenine dinucleotide phosphate"),  # 4 < 5
    ("DHAA", "It makes dihydroartemisinic acid (DHAA) here.", "dihydroartemisinic acid"),  # 2 < 4
])
def test_fewer_words_than_letters_is_accepted(abbr: str, text: str, expected: str) -> None:
    assert _full(abbr, text) == expected


# ---- hyphen, Greek ------------------------------------------------------------------------------------------------

def test_a_hyphenated_compound_is_one_word_and_spaced_apart_it_is_three() -> None:
    assert _stub("KG", "alpha-ketoglutarate") == "alpha-ketoglutarate"  # 1 word, 2 letters
    assert _stub("KG", "alpha - ketoglutarate") == "alpha-ketoglutarate"  # PDF hyphen spacing is closed first: 1 word
    assert _stub("KG", "alpha ketoglutaric acid") == ""  # 3 words > 2


def test_greek_letters_count_as_letters() -> None:
    assert "α".isalnum()
    assert _stub("αKG", "alpha ketoglutaric acid") == "alpha ketoglutaric acid"  # 3 = 3
    assert _stub("αKG", "alpha ketoglutaric acid form") == ""  # 4 > 3


# ---- the 6-word cap stays -----------------------------------------------------------------------------------------

def test_the_six_word_cap_still_refuses_seven_words_for_a_nine_letter_abbreviation() -> None:
    assert _stub("ABCDEFGHI", "alpha beta gamma delta epsilon sigma omega") == ""  # 7 words <= 9 letters: the cap refuses
    assert _stub("ABCDEFGHI", "alpha beta gamma delta epsilon sigma") == "alpha beta gamma delta epsilon sigma"  # 6 words


# ---- end to end with OQ-14 ----------------------------------------------------------------------------------------

def test_pi_keeps_its_id_through_map_payload(tmp_path) -> None:
    text = "The phosphatase releases inorganic phosphate (Pi) from the substrate."
    base = vis19._map(["Pi"], None, tmp_path)["Pi"]
    row = vis19._map(["Pi"], text, tmp_path)["Pi"]
    # the long form is refused, so Pi gets exactly the base result (the emulated DB's own, whatever it is) and no note
    assert vis19._pid(row) == vis19._pid(base) and row["mapping_meta"]["candidates"] == base["mapping_meta"]["candidates"]
    assert "full_name" not in row["mapping_meta"] and "full_name" not in row["mapping_meta"]["query"]


def test_pi_to_1104_is_kept_when_the_full_name_is_empty() -> None:
    """map_payload calls _apply_full_name only for a non-empty full name; mirror that call for the mapped 1104 Phosphate
    (the emulated DB used above leaves Pi tied between two rows, so it cannot show the kept id itself)."""
    full = _full("Pi", "The phosphatase releases inorganic phosphate (Pi) from the substrate.")
    result = _mapped(1104, "Phosphate", "Pi", {"kegg": "C00009"})
    new, note = map_ids._apply_full_name({"name": "Pi"}, result, full, _NoRows()) if full else (result, {})
    assert new is result and new["status"] == "mapped" and new["pathbank_compound_id"] == 1104 and note == {}


def test_a_refused_long_form_is_the_same_as_no_pair() -> None:
    assert _full("Pi", "The phosphatase releases inorganic phosphate (Pi) from the substrate.") == _full("Pi", "Pi is here.") == ""


def test_a_real_full_name_that_confirms_nothing_still_refuses_dhaa() -> None:
    full = _full("DHAA", "The enzyme makes dihydroartemisinic acid (DHAA) from artemisinic acid.")
    assert full == "dihydroartemisinic acid"
    new, note = map_ids._apply_full_name({"name": "DHAA"}, _mapped(977, "Dehydroascorbic acid", "DHAA", DHAA_CAND["mapped_ids"]),
                                         full, _NoRows())
    assert new["status"] == "unmapped" and note["decision"] == "refused"
