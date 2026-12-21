from t2pw_slim.build.rejoin import rejoin
from t2pw_slim.llm.agent_ground import no_main_side
from t2pw_slim.model import Compound, Participant as P, Pathway, Reaction


def test_no_main_side():
    assert no_main_side(["water"], ["Acyl-carrier protein", "Dodecanoic acid"]) == "input"
    assert no_main_side([], ["x"]) == "input"
    assert no_main_side(["AMP"], ["IMP"]) == ""
    assert no_main_side(["ATP", "CO2", "H2O", "NH3"], ["Carbamoyl phosphate", "ADP"]) == ""
    assert no_main_side(["ATP", "NADH"], ["ADP", "NAD+"]) == "input"


def _pw(second_side):
    pw = Pathway(name="t", organism="x")
    pw.compounds += [Compound(id="c1", name="A"), Compound(id="c2", name="B"), Compound(id="c3", name="NAD+", side=True),
                     Compound(id="c4", name="NADP+", side=True), Compound(id="c5", name="NADH", side=True)]
    pw.reactions += [Reaction(id="r1", inputs=[P("c1"), P("c3")], outputs=[P("c2"), P("c5")], status="stated", place="cytosol"),
                     Reaction(id="r2", inputs=[P("c1"), P(second_side)], outputs=[P("c2")], status="possible", place=None)]
    return pw


def test_possible_copy_folds_into_its_solid_twin_but_not_the_other_cofactor_form():
    pw = _pw("c3")
    rejoin(pw)
    assert [(r.id, r.status) for r in pw.reactions] == [("r1", "stated")]
    pw = _pw("c4")
    rejoin(pw)
    assert [r.id for r in pw.reactions] == ["r1", "r2"]
