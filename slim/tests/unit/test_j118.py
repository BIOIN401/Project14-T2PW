"""Job 118: which organism a typed name is read as, and that papers may use either name."""
from t2pw_slim.inputs.search import epmc_query, organism_score
from t2pw_slim.lookup.organism import first_listed, the_one
from t2pw_slim.lookup.quote_judge import target_terms


def test_a_species_beats_the_genus_of_the_same_name_and_two_species_are_not_guessed():
    mouse = {"10090": {"rank": "species"}, "10088": {"rank": "genus"}}
    assert the_one(mouse) == "10090"
    assert the_one({"103775": {"rank": "species"}, "7227": {"rank": "species"}, "7215": {"rank": "genus"}}) is None
    assert the_one({"4932": {}}) == "4932" and the_one({}) is None


def test_a_strain_stops_at_the_first_ancestor_kegg_lists():
    chain = [("99287", "S. enterica serovar Typhimurium str. LT2"), ("90371", "S. enterica serovar Typhimurium"), ("28901", "S. enterica")]
    assert first_listed(chain, {"S. enterica serovar Typhimurium": "stm", "S. enterica": "sty"}.get) == chain[1]
    assert first_listed(chain, {}.get) == chain[0]


def test_a_common_name_is_searched_beside_the_scientific_one():
    both = "Lathyrus oleraceus|Pisum sativum"
    assert epmc_query("starch", both) == 'TITLE_ABS:"starch" AND ("Lathyrus oleraceus" OR "Pisum sativum")'
    assert epmc_query("starch", "Zea mays") == 'TITLE_ABS:"starch" AND "Zea mays"'
    assert organism_score(both, "Pisum sativum") == 1.0 and organism_score(both, "Zea mays") == 0.0
    assert target_terms(both).search("starch in P. sativum seeds")
    assert not target_terms("Ipomoea batatas|sweet potato").search("a sweet taste")
