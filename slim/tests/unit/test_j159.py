"""Job 159: the bare molecule name is searched when the name search asked a longer phrase."""
from t2pw_slim.inputs.target import adds_search, search_names, target_of


def test_bare_target_is_searched_unless_it_is_the_whole_name():
    for name in ("xanthine biosynthesis", "Sucrose 6-Phosphate Biosynthesis"):
        target = target_of(name)
        assert adds_search(name, search_names(target, [target], 6))
    for name in ("glycolysis", " Glycolysis "):
        assert not adds_search(name, ["glycolysis"])
    assert adds_search("glycolysis", ["glycolysis", "Embden-Meyerhof pathway"])
    assert not adds_search("biosynthesis", [])


def test_j165_the_bare_target_alone_is_searched_only_when_nothing_else_is_there():
    name = "xanthine biosynthesis"
    assert adds_search(name, ["xanthine"])
    assert not adds_search(name, ["xanthine"], found=True)
    assert not adds_search(name, ["xanthine"], framed=True)
    assert adds_search(name, ["xanthine", "2,6-dioxopurine"], found=True, framed=True)
