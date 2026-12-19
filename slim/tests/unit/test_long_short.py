"""A compound named "long name (SHORT)" is split; stereo and locant brackets and longer brackets are not."""
from t2pw_slim.lookup.compounds import long_short


def test_long_short():
    assert long_short("1-methylxanthine (1X)") == ("1-methylxanthine", "1X")
    assert long_short("5-acetylamino-6-formylamino-3-methyluracil (AFMU)")[1] == "AFMU"
    assert long_short("1,7-dimethyluric acid (17U)") == ("1,7-dimethyluric acid", "17U")
    assert long_short("acetyl-coenzyme A (CoA)") == ("acetyl-coenzyme A", "CoA")


def test_not_split():
    for n in ("isocitrate (2R,3S)", "phytoene (15Z)", "retinoic acid (13-cis)", "glyceric acid (2R)", "oleic acid (9Z)",
              "lactate (DL)", "mevalonate (R,S)", "ATP (4-)", "urea",
              "Mildronate (3-(2,2,2-trimethylhydrazinium) propionate, THP)"):
        assert long_short(n) is None, n
