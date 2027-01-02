"""Job 441: an EC string is not a protein name, and only a full EC is searched."""
from t2pw_slim.lookup import proteins
from t2pw_slim.model import Protein


def test_ec_string_is_not_a_long_name():
    for n in ("EC 1.14.13.122", "ec1.1.1.145", "2.5.1.6", "EC 1.1.1.-"):
        assert proteins.long_name(Protein(id="p", name=n), {}) is None
    assert proteins.long_name(Protein(id="p", name="chlorophyllide a oxygenase"), {}) == "chlorophyllide a oxygenase"


def test_only_a_full_ec_is_searched():
    assert proteins.FULL_EC.match("1.14.14.19")
    assert not proteins.FULL_EC.match("1.14.14.-")
    assert not proteins.FULL_EC.match("1.14.14")
