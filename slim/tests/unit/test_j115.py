"""Job 115 (ERRORS.md A97): one compound under two names. Pure functions on literal compounds."""
from t2pw_slim.build.merge import name_key
from t2pw_slim.build.rejoin import rejoin
from t2pw_slim.model import Compound, Participant, Pathway, Reaction


def test_a_locant_p_is_phosphate_late_and_never_turns_a_database_step_into_the_hedged_one():
    assert name_key("D-ribulose-5-P") != name_key("D-Ribulose 5-phosphate")  # the merger keeps them apart
    names = ["D-ribulose-5-P", "D-Ribulose 5-phosphate", "x"]
    pw = _pw(names, [(names[0], "x"), (names[1], "x")])
    pw.reactions[0].status = "possible"
    assert _names(pw) == {"D-Ribulose 5-phosphate", "x"} and [r.status for r in pw.reactions] == ["possible", "filled"]
    pw = _pw(["sedoheptulose-7P", "Sedoheptulose 7-phosphate", "x"], [("sedoheptulose-7P", "x"), ("Sedoheptulose 7-phosphate", "x")])
    assert _names(pw) == {"Sedoheptulose 7-phosphate", "x"} and len(pw.reactions) == 1
    for a, b in (("L-ribulose-5-P", "D-Ribulose 5-phosphate"), ("ribulose-5-P", "ribose 5-phosphate")):
        assert len(_names(_pw([a, b, "x"], [(a, "x"), (b, "x")]))) == 3, (a, b)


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
    # the review's seven: one side's mark sits in a tagged or database synonym, or in the anomer
    for a, mine, b, theirs in (
            ("\u03b1-D-glucose-1-P", [], "beta-D-Glucose 1-phosphate", []),
            ("glucose-1-phosphate", ["alpha-D-Glucose 1-phosphate"], "beta-D-Glucose 1-phosphate", []),
            ("galactose", ["alpha-D-Galactose"], "beta-D-Galactose", []),
            ("glutamate", ["<small>L</small>-glutamate"], "D-Glutamate", []),
            ("cysteine", ["<small>L</small>-cysteine"], "D-Cysteine", []),
            ("2-hydroxyglutarate", ["(S)-2-Hydroxyglutarate"], "D-2-hydroxyglutarate", ["(R)-2-Hydroxyglutarate"]),
            ("3-hydroxybutyrate", ["(S)-3-Hydroxybutyrate"], "D-3-hydroxybutyrate", ["(R)-3-Hydroxybutyrate"])):
        assert len(_names(_pw([a, b, "x"], [(a, "x"), (b, "x")], {a: mine, b: theirs}))) == 3, (a, b)
    a, b = "glucose-6-phosphate", "D-Glucose 6-phosphate"
    assert len(_names(_pw([a, b, "x"], [(a, "x"), (b, "x")], {a: ["<small>D</small>-glucose 6-phosphate"]}))) == 2


def test_an_nad_step_and_an_nadp_step_stay_two():
    pw = _pw(["malate", "oxaloacetate", "NAD+", "NADH", "NADP+", "NADPH"], [("malate", "oxaloacetate"), ("malate", "oxaloacetate")])
    for r, (ox, red) in zip(pw.reactions, (("c2", "c3"), ("c4", "c5"))):
        r.inputs.append(Participant(ref=ox))
        r.outputs.append(Participant(ref=red))
    for c in pw.compounds[2:]:
        c.side = True
    pw.reactions.append(Reaction(id="r9", inputs=[Participant(ref="c2")], outputs=[Participant(ref="c3")], status="stated"))
    pw.reactions[1].inputs.append(Participant(ref="c2"))  # one step with both pairs: still two reactions
    pw.reactions[1].outputs.append(Participant(ref="c3"))
    rejoin(pw)  # and a cofactor-only step still sees two fuller candidates, so it does not move onto either
    assert len(pw.reactions) == 3
