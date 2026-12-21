"""Job 51: _q turns every character KEGG's find refuses into a space (pure function, literal inputs)."""
from t2pw_slim.lookup.kegg_parse import _q


def test_comma_and_friends_become_spaces():
    assert _q("1,2-diacylglycerol") == "1+2-diacylglycerol"
    assert _q("D-glucose, 6-phosphate") == "D-glucose+6-phosphate"
    assert _q("ADP:ribose/x") == "ADP+ribose+x"


def test_dash_words_parens_and_non_ascii():
    assert _q("tetrahydro- \u03b2-carotene") == "tetrahydro-+carotene"  # a "-" or lone-symbol word is a 400 too
    assert _q("lysine(1+)") == "lysine%281%29"
    assert _q("2'-deoxy [x]") == "2%27-deoxy+%5Bx%5D"


def test_plain_names_unchanged():
    assert _q("Arabidopsis thaliana") == "Arabidopsis+thaliana"
    assert _q("d-galactose") == "d-galactose"


def test_http_interval_setting_is_read(tmp_path):
    from t2pw_slim import config
    assert config.load(tmp_path / "none.env", {}).http_interval == 0.34
    assert config.load(tmp_path / "none.env", {"SLIM_HTTP_INTERVAL": "1.0"}).http_interval == 1.0


def test_http_interval_rejects_bad_values(tmp_path):
    import pytest
    from t2pw_slim import config
    for bad in ("-1", "inf", "nan", "abc"):
        with pytest.raises(ValueError, match="SLIM_HTTP_INTERVAL"):
            config.load(tmp_path / "none.env", {"SLIM_HTTP_INTERVAL": bad})
