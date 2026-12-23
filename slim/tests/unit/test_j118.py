"""Job 118: which organism a typed name is read as, and that papers may use either name."""
from t2pw_slim.inputs.search import epmc_query, organism_score
from t2pw_slim.lookup.organism import the_one
from t2pw_slim.lookup.quote_judge import target_terms


def test_only_a_species_or_something_below_one_is_taken():
    mouse = {"10090": {"rank": "species"}, "10088": {"rank": "genus"}}
    assert the_one(mouse) == "10090"
    assert the_one({"103775": {"rank": "species"}, "7227": {"rank": "species"}, "7215": {"rank": "genus"}}) is None
    assert the_one({"83333": {"rank": "strain", "up": [("562", "Escherichia coli")]}}) == "83333"
    assert the_one({"33090": {"rank": "kingdom", "up": []}}) is None and the_one({"3701": {"rank": "genus"}}) is None


def test_the_typed_name_matches_a_paper_only_as_whole_words():
    assert organism_score("Rattus norvegicus|rat", "rats") == 1.0 and organism_score("Homo sapiens|human", "human liver") == 1.0
    assert organism_score("Rattus norvegicus|rat", "Candida glabrata") == 0.0
    assert organism_score("Saccharomyces cerevisiae|baker's yeast", "fission yeast") == 0.0


def test_the_quote_check_takes_a_genus_from_the_resolved_name_only():
    assert not target_terms("Ipomoea batatas|Sweet potato").search("a sweet taste")
    assert target_terms("Lathyrus oleraceus|Pisum sativum").search("starch in P. sativum seeds")


def test_a_common_name_is_searched_beside_the_scientific_one():
    both = "Lathyrus oleraceus|Pisum sativum"
    assert epmc_query("starch", both) == 'TITLE_ABS:"starch" AND ("Lathyrus oleraceus" OR "Pisum sativum")'
    assert epmc_query("starch", "Zea mays") == 'TITLE_ABS:"starch" AND "Zea mays"'
    assert organism_score(both, "Pisum sativum") == 1.0 and organism_score(both, "Zea mays") == 0.0
    assert target_terms(both).search("starch in P. sativum seeds")
    assert not target_terms("Ipomoea batatas|sweet potato").search("a sweet taste")
