"""Fix 7: a step that sums up a chain of stated steps is kept in pathway.json and left out of SBML, drawing and PWML."""
from t2pw_slim.build.merge import merge
from t2pw_slim.build.summary import mark
from t2pw_slim.llm.schema import parse_extraction
from t2pw_slim.model import Pathway
from t2pw_slim.out.drawing import to_drawing_model
from t2pw_slim.out.report import summary


def step(ins, outs, enz=None, cert=None):
    s = {"kind": "reaction", "inputs": [{"name": n} for n in ins], "outputs": [{"name": n} for n in outs],
         "enzymes": [{"name": e} for e in ([enz] if isinstance(enz, str) else enz or [])], "place": "cytosol", "quote": "q"}
    if cert:
        s["certainty"] = cert
    return s


def build(steps, name="Proline biosynthesis"):
    return merge(Pathway(name=name, organism="Arabidopsis thaliana"), parse_extraction({"steps": steps}))


# proline (PMID 31872123): r1 is the "three enzymatic activities" sentence; r3 to r6 are the chain
PROLINE = [
    step(["glutamate"], ["proline"], ["P5CS", "P5CR"]),                        # r1 summary
    step(["ornithine"], ["glutamate-5-semialdehyde"], "OAT"),                  # r2 the ornithine branch
    step(["glutamate", "ATP"], ["gamma-glutamyl phosphate", "ADP"], "P5CS"),    # r3
    step(["gamma-glutamyl phosphate", "NADPH"], ["glutamate-5-semialdehyde", "NADP+"], "P5CS"),  # r4
    step(["glutamate-5-semialdehyde"], ["pyrroline-5-carboxylate", "H2O"]),    # r5 spontaneous
    step(["pyrroline-5-carboxylate", "NADPH"], ["proline", "NADP+"], "P5CR"),  # r6
]


def test_proline_r1_is_a_summary_r3_to_r6_stay():
    pw = build(PROLINE)
    assert mark(pw) == ["r1"]
    r1 = pw.by_id()["r1"]
    assert r1.summary_of == ["r3", "r4", "r5", "r6"]
    assert all(not pw.by_id()[f"r{i}"].summary_of for i in range(2, 7))
    assert any(n.about == "r1" and "sums up r3, r4, r5, r6" in n.text for n in pw.notes)
    assert pw.check() == []
    shown = [x["key"] for x in to_drawing_model(pw)["processes"]["reactions"]]
    assert shown == [f"rxn_r{i}" for i in range(2, 7)]
    counts = summary(pw, "ok", "done", "", {})["counts"]
    assert counts["summary_steps"] == 1 and counts["reactions"] == 5
    again = Pathway.from_dict(pw.to_dict())  # kept in pathway.json
    assert again.by_id()["r1"].summary_of == ["r3", "r4", "r5", "r6"]


def test_side_molecules_never_link_a_chain():
    # glutamate -> X uses ATP, ATP -> proline is not a route: only main compounds count
    pw = build([step(["glutamate"], ["proline"], "E1"), step(["glutamate", "ATP"], ["X", "ADP"], "E1"),
                step(["ATP"], ["proline"], "E1")])
    assert mark(pw) == []


def test_a_bypass_with_its_own_enzyme_stays():
    pw = build([step(["A"], ["C"], "Direct"), step(["A"], ["B"], "E1"), step(["B"], ["C"], "E2")])
    assert mark(pw) == []
    pw = build([step(["A"], ["C"]), step(["A"], ["B"], "E1"), step(["B"], ["C"], "E2")])
    assert mark(pw) == ["r1"]  # no enzyme of its own: the sentence sums up the two steps


def test_one_step_or_possible_steps_are_no_chain():
    assert mark(build([step(["A"], ["C"], "E"), step(["A"], ["C"], "F")])) == []
    pw = build([step(["A"], ["C"]), step(["A"], ["B"], "E1", "possible"), step(["B"], ["C"], "E2")])
    assert mark(pw) == []  # a dashed guess never hides a stated step


def test_summary_of_a_summary_points_at_the_fleshed_out_chain():
    pw = build([step(["A"], ["D"]), step(["A"], ["C"]), step(["A"], ["B"], "E1"), step(["B"], ["C"], "E2"),
                step(["C"], ["D"], "E3")])
    assert mark(pw) == ["r1", "r2"]
    assert pw.by_id()["r1"].summary_of == ["r3", "r4", "r5"] and pw.by_id()["r2"].summary_of == ["r3", "r4"]


def test_summary_left_out_of_pwml():
    from t2pw_slim.pwml import rules_shape
    from t2pw_slim.pwml.ctx import Ctx
    pw = build(PROLINE)
    mark(pw)
    ctx = Ctx(pw)
    rules_shape.possible_steps(ctx)
    assert ctx.removed == {"r1"}
    assert "a summary of r3, r4, r5, r6" in str(ctx.changes)


def test_every_main_input_and_output_must_be_in_the_chain():
    # isocitrate lyase stated with no enzyme: the TCA chain reaches succinate, but never makes glyoxylate
    pw = build([step(["isocitrate"], ["succinate", "glyoxylate"]), step(["isocitrate"], ["2-oxoglutarate"], "IDH"),
                step(["2-oxoglutarate"], ["succinyl-CoA"], "OGDH"), step(["succinyl-CoA"], ["succinate"], "SCS")],
               "Glyoxylate cycle")
    assert mark(pw) == []
    pw = build([step(["A", "B"], ["C"]), step(["A"], ["X"], "E1"), step(["X"], ["C"], "E2")])
    assert mark(pw) == []  # B is used by no chain step
    pw = build([step(["A", "B"], ["C"]), step(["A"], ["X"], "E1"), step(["X", "B"], ["C"], "E2")])
    assert mark(pw) == ["r1"]


def test_a_side_molecule_of_the_step_must_be_in_the_chain_too():
    # a carrier alone leads from r1's input to its output; no chain step uses UDP
    r1 = step(["thioredoxin", "UDP"], ["dUDP", "H2O"])
    chain = [step(["thioredoxin", "CDP"], ["dCDP"], "E1"), step(["dCDP"], ["dUDP"], "E2")]
    assert mark(build([r1, *chain])) == []
    assert mark(build([r1, *chain, step(["UDP"], ["X"], "E3")])) == []  # used, but not by the chain
    assert mark(build([r1, step(["thioredoxin", "UDP"], ["dCDP"], "E1"), chain[1]])) == ["r1"]  # water is not asked


def test_a_chain_in_another_place_hides_nothing():
    steps = [step(["glutamate"], ["proline"]), step(["glutamate"], ["P5C"], "P5CS"), step(["P5C"], ["proline"], "P5CR")]
    steps[0]["place"] = "plastid"
    assert mark(build(steps)) == []
    steps[0].pop("place")  # no place stated: matches any place
    assert mark(build(steps)) == ["r1"]


def test_a_chain_written_the_other_way_round_hides_nothing():
    assert mark(build([step(["A"], ["C"]), step(["B"], ["A"], "E1"), step(["C"], ["B"], "E2")])) == []


def test_regulation_on_a_summary_step_gets_a_note():
    from t2pw_slim.model import Regulation
    pw = build(PROLINE)
    pw.regulations.append(Regulation(id="g9", regulator="c1", target="r1", effect="inhibits"))
    mark(pw)
    assert any(n.about == "g9" and "summary step r1" in n.text for n in pw.notes)
    assert to_drawing_model(pw)["processes"]["interactions"] == []  # never drawn pointing at a hidden step
