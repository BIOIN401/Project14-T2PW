"""Two spellings of one long name with the same length: the one met first is taken, on every run."""
from t2pw_slim.lookup.abbrev import expansions


def test_a_tie_takes_the_spelling_met_first():
    a, b = "We measured S-D-lactoylglutathione (SLG) here.", "We measured S-D lactoylglutathione (SLG) here."
    assert expansions([a, b]) == {"SLG": "S-D-lactoylglutathione"}
    assert expansions([b, a]) == {"SLG": "S-D lactoylglutathione"}
