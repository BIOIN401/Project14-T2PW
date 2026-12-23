from t2pw_slim.build.merge import merge, name_key
from t2pw_slim.llm.schema import parse_extraction
from t2pw_slim.model import Pathway


def step(ins, outs, enz=None, place="cytosol", quote="q"):
    return {"kind": "reaction", "inputs": [{"name": n} for n in ins], "outputs": [{"name": n} for n in outs],
            "enzymes": [{"name": e} for e in (enz or [])], "place": place, "quote": quote}


def test_same_step_twice_joins_and_keeps_enzymes():
    data = {"steps": [step(["shikimate", "ATP"], ["shikimate 3-phosphate", "ADP"], ["shikimate kinase"]),
                      step(["Shikimate"], ["shikimate-3-phosphate"], ["SK1"])]}
    pw = merge(Pathway(name="t", organism="Arabidopsis thaliana"), parse_extraction(data))
    assert len(pw.reactions) == 1
    assert len(pw.reactions[0].enzymes) == 2
    assert pw.check() == []


def test_different_main_compounds_stay_apart_and_nothing_dropped():
    data = {"steps": [step(["A"], ["B"]), step(["A"], ["C"]), step(["B"], ["C"], place=None)]}
    pw = merge(Pathway(name="t", organism="x"), parse_extraction(data))
    assert len(pw.reactions) == 3


def test_brackets_round_the_whole_name_are_dropped_and_no_others():
    assert name_key("[Protein N6-(lipoyl)lysine]") == name_key("protein N6-(lipoyl)lysine")
    assert name_key("[[2Fe-2S] cluster]") == name_key("[2Fe-2S] cluster")
    for name in ("[acyl-carrier protein] S-acetyltransferase", "[2Fe-2S] cluster", "[a]-[b]", "S-acyl-[protein]"):
        assert "[" in name_key(name)


def test_synonyms_join_and_greek_letters():
    assert name_key("α-ketoglutarate") == name_key("alpha-Ketoglutarate")
    data = {"steps": [step(["2-oxoglutarate"], ["glutamate"]), step(["alpha-ketoglutarate"], ["glutamate"])],
            "synonyms": [["2-oxoglutarate", "alpha-ketoglutarate"]]}
    pw = merge(Pathway(name="t", organism="x"), parse_extraction(data))
    assert len(pw.reactions) == 1
    assert len([c for c in pw.compounds if c.name in {"2-oxoglutarate", "alpha-ketoglutarate"}]) == 1


def test_bad_step_is_reported_not_silent():
    ex = parse_extraction({"steps": [{"kind": "reaction", "inputs": [], "outputs": [{"name": "B"}], "quote": "x"}]})
    assert ex.steps == [] and ex.dropped
