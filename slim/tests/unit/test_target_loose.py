"""Job 50: a PathBank name with its locants cut off (pure functions, literal inputs)."""
from t2pw_slim.inputs.target import _skeleton, bare_key


def test_bare_key_strips_leading_locants_and_stereo_marks_only():
    assert bare_key("(2E)-Hexenal") == "hexenal"
    assert bare_key("2-Methylbutanal") == "methylbutanal"
    assert bare_key("2,3-Butanedione") == "butanedione"
    assert bare_key("(2E,4Z)-hexadienal") == "hexadienal"
    assert bare_key("5-oxo-2-pyrrolidinecarboxylic acid") == "oxo-2-pyrrolidinecarboxylic acid"  # inner locants stay
    assert bare_key("L-alanine") == "alanine"
    assert bare_key("trans-2-hexenal") == "hexenal"


def test_bare_key_keeps_a_bracket_that_belongs_to_the_name():
    assert bare_key("(4-hydroxyphenyl)ethanol") == "(4-hydroxyphenyl)ethanol"
    assert bare_key("2-(4-hydroxyphenyl)ethanol") == "(4-hydroxyphenyl)ethanol"
    assert bare_key("2-") == "2-"  # nothing left to strip to: kept as is


def test_skeleton_is_the_connectivity_layer():
    assert _skeleton({"inchikey": "AAAAAAAAAAAAAA-BBBBBBBBBB-N"}, "x") == "AAAAAAAAAAAAAA"
    assert _skeleton({}, "chebi:1") == "chebi:1"
