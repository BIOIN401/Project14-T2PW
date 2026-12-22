"""Job 71: a model's other names for a pathway KEGG has nothing for."""
from t2pw_slim.inputs.other_names import usable
from t2pw_slim.lookup.kegg_solid import same_way


def test_model_names_are_plain_and_new():
    got = usable(["Foo catabolism", "Foo catabolism", "M00001", "eco00010", "$\\beta$-foo", "Foo Degradation", 7], "foo degradation")
    assert got == ["Foo catabolism"]
    assert usable(None, "x") == []


def test_a_module_must_say_the_same_way_as_the_name():
    assert same_way("Foo Degradation", "Bar catabolism, a => b")
    assert same_way("Foo Synthesis", "Bar biosynthesis")
    assert not same_way("Foo Synthesis", "Bar degradation")
    assert not same_way("Foo Salvage", "Bar biosynthesis")
    assert not same_way("Foo Degradation", "Bar oxidation")
    assert not same_way("Foo", "Bar")
