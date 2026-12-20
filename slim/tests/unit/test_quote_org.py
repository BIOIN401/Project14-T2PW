"""Job 35: which organism a quote is about. Pure functions on real sentences of the saved runs (PMID 38170905, shikimate review; PMID 25686901);
the database side (quote_confirm) is checked by the replay on saved runs and a live run, not here."""
from t2pw_slim.lookup.quote_judge import ABBREV, EPITHETS, passage, species, target_terms

REVIEW = ("## Introduction\nIn plants and microorganisms, the aromatic amino acids are made by the shikimate pathway.\n"
          "In Streptomyces collinus, the enoyl coenzyme A reductase (ChcA) from S. collinus catalyzed the final step in CHC-CoA biosynthesis.\n"
          "In Arabidopsis thaliana, chorismate mutase is plastidial.\n")


def test_target_terms_are_the_species_genus_abbreviation_and_common_names():
    ath, hs = target_terms("Arabidopsis thaliana"), target_terms("Homo sapiens")
    assert ath.search("the A. thaliana genome") and ath.search("Arabidopsis") and ath.search("thale cress")
    assert hs.search("in humans") and hs.search("patients with") and hs.search("Homo sapiens")
    assert not ath.search("Arabidopsisx") and not hs.search("inhuman") and not hs.search("the shikimate pathway")
    assert target_terms("") is None


def test_passage_is_the_quotes_paragraph_not_the_next_one():
    w = passage(REVIEW, "enoyl coenzyme A reductase (ChcA) from S. collinus catalyzed the final step")
    assert "Streptomyces collinus" in w and "Arabidopsis" not in w
    assert passage(REVIEW, "not in the text") == "not in the text"  # no such quote: the quote alone
    assert "Arabidopsis thaliana" in passage(REVIEW, "chorismate mutase ... is plastidial")  # an elided quote is found by its longest part


def test_abbreviations_count_only_with_a_known_epithet():
    got = species(None, "from S. collinus and E. coli, by Smith K. described", {}, EPITHETS | {"collinus"}, target_terms("Arabidopsis thaliana"))
    assert got == ["S. collinus", "E. coli"]  # "J. described" is an author's initial; no NCBI call is made for a text with no "Genus species"
    assert ABBREV.findall("E. coli") == [("E", "coli")]


def test_homo_in_homodimers_is_not_the_human():
    hs = target_terms("Homo sapiens")
    assert not hs.search("forms homo-dimers and heterodimers") and not hs.search("Homo-oligomers")
    assert hs.search("in Homo sapiens") and hs.search("H. sapiens") and hs.search("human cells")
