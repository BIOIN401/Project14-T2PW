"""Job 115 (ERRORS.md A97): one compound under two names. Pure functions on literal compounds."""
from t2pw_slim.build.merge import name_key
from t2pw_slim.build.rejoin import rejoin
from t2pw_slim.model import Compound, Participant, Pathway, Reaction


def test_a_locant_p_is_phosphate():
    assert name_key("D-ribulose-5-P") == name_key("D-Ribulose 5-phosphate")
    assert name_key("sedoheptulose 7 P") == name_key("sedoheptulose-7-phosphate")
    assert name_key("NADP") == "nadp" and name_key("cytochrome P450") == "cytochromep450"


def _pw(names, steps, synonyms={}):
    pw = Pathway(name="t", organism="x")
    pw.compounds = [Compound(id=f"c{i}", name=n, synonyms=synonyms.get(n, [])) for i, n in enumerate(names)]
    ref = {c.name: c.id for c in pw.compounds}
    pw.reactions = [Reaction(id=f"r{i}", inputs=[Participant(ref=ref[a])], outputs=[Participant(ref=ref[b])], status="filled")
                    for i, (a, b) in enumerate(steps)]
    return pw


def _names(pw):
    rejoin(pw)
    return {c.name for c in pw.compounds}


def test_an_unmarked_name_joins_the_one_marked_form_and_the_two_steps_become_one():
    pw = _pw(["glucose-6-phosphate", "D-Glucose 6-phosphate", "gluconolactone"],
             [("glucose-6-phosphate", "gluconolactone"), ("D-Glucose 6-phosphate", "gluconolactone")])
    assert _names(pw) == {"D-Glucose 6-phosphate", "gluconolactone"} and len(pw.reactions) == 1
    assert "glucose-6-phosphate" in pw.compounds[0].synonyms
    pw = _pw(["1,3-bisphosphoglycerate", "3-Phospho-D-glyceroyl phosphate", "x"],
             [("1,3-bisphosphoglycerate", "x")], {"3-Phospho-D-glyceroyl phosphate": ["1,3-Bisphospho-D-glycerate"]})
    pw.reactions.append(Reaction(id="r9", inputs=[Participant(ref="c1")], outputs=[Participant(ref="c2")], status="filled"))
    assert _names(pw) == {"3-Phospho-D-glyceroyl phosphate", "x"}


def test_what_never_joins():
    two = ["glucose", "alpha-D-glucose", "beta-D-glucose", "x"]
    assert len(_names(_pw(two, [(n, "x") for n in two[:3]]))) == 4  # two candidates
    for a, b, syn in (("cysteine", "D-Cysteine", {"cysteine": ["L-Cysteine"]}), ("beta-alanine", "L-alanine", {}),
                      ("Nicotine", "(R)-Nicotine", {"(R)-Nicotine": ["D-Nicotine"]})):
        assert len(_names(_pw([a, b, "x"], [(a, "x"), (b, "x")], syn))) == 3, (a, b)
    assert len(_names(_pw(["glucose", "alpha-D-glucose"], [("glucose", "alpha-D-glucose")]))) == 2  # a step converts them
