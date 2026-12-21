from t2pw_slim.build.merge import Merger
from t2pw_slim.llm.agent_ground import no_main_side
from t2pw_slim.llm.schema import Part, Step
from t2pw_slim.model import Pathway


def test_no_main_side():
    assert no_main_side(["water"], ["Acyl-carrier protein", "Dodecanoic acid"]) == "input"
    assert no_main_side([], ["x"]) == "input"
    assert no_main_side(["AMP"], ["IMP"]) == ""
    assert no_main_side(["Dephospho-CoA", "ATP", "GTP"], ["ADP", "CoA", "GDP"]) == ""
    assert no_main_side(["ATP", "NADH"], ["ADP", "NAD+"]) == "input"


def _step(ins, outs, place=None):
    return Step(kind="reaction", inputs=[Part(n) for n in ins], outputs=[Part(n) for n in outs], enzymes=[], place=place,
                from_place=None, to_place=None, cargo=[], reversible=None, certainty="stated", quote="")


def test_copies_join_on_missing_place_but_not_nad_forms():
    pw = Pathway(name="t", organism="x")
    m = Merger(pw, [])
    m.add_step(_step(["A", "NAD+"], ["B", "NADH"], "cytosol"))
    m.add_step(_step(["A"], ["B"]))  # no place: the same step
    m.add_step(_step(["A", "NADP+"], ["B", "NADPH"], "cytosol"))  # the other cofactor: its own step
    m.add_step(_step(["A"], ["B"], "plastid"))  # a different stated place: its own step
    assert len(pw.reactions) == 3
