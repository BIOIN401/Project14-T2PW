"""Job 118: of the taxa one typed name points to, the only one or the only species; never a choice between two species."""
from t2pw_slim.lookup.organism import the_one


def test_a_species_beats_the_genus_of_the_same_name_and_two_species_are_not_guessed():
    mouse = {"10090": {"rank": "species"}, "10088": {"rank": "genus"}}
    assert the_one(mouse) == "10090"
    assert the_one({"103775": {"rank": "species"}, "7227": {"rank": "species"}, "7215": {"rank": "genus"}}) is None
    assert the_one({"4932": {}}) == "4932" and the_one({}) is None
