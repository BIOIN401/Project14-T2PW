"""Job 195: the description is written from the Pathway alone."""
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction
from t2pw_slim.out.describe import describe, loose_ends, to_html


def _pw(steps, side=()):
    pw = Pathway(name="Dee biosynthesis", organism="Testus")
    names = sorted({n for s in steps for n in s[0] + s[1]})
    pw.compounds = [Compound(id=n, name=n, side=n in side) for n in names]
    pw.reactions = [Reaction(id=f"r{i}", inputs=[Participant(a) for a in s[0]], outputs=[Participant(b) for b in s[1]],
                             status=s[2] if len(s) > 2 else "stated", evidence=[Evidence(kind="common_sense")])
                    for i, s in enumerate(steps, 1)]
    return pw


def test_route_branch_and_loose_ends():
    pw = _pw([(["Aye"], ["Bee"]), (["Bee", "water"], ["Cee"]), (["Cee"], ["Dee"]), (["Bee"], ["Eff"]),
              (["Eff"], ["Gee"], "possible")], side={"water"})
    text = describe(pw)
    assert "starts from Aye and reaches Dee in 3 steps" in text
    assert "4 solid steps, beside 1 dashed or neighbour step" in text and "one piece" in text
    assert text.index("R1 turns") < text.index("R2 turns") < text.index("R3 turns")
    assert text.count("R4 turns Bee into Eff") == 1 and "water" not in text
    assert "Also in the file, dashed (not confirmed): R5." in text
    assert {(e["name"], e["kind"]) for e in loose_ends(pw)} == {("Aye", "start"), ("Dee", "end"), ("Eff", "continues")}


def test_a_cycle_and_a_dead_end():
    text = describe(_pw([(["Aye", "Xx"], ["Bee"]), (["Bee"], ["Cee"]), (["Cee"], ["Aye", "Yy"])]))
    assert "goes round a cycle of 3 steps" in text and "this is a cycle" in text
    assert "- Xx: where it starts (R1)." in text
    assert "We do not know what happens to Yy after R3." in text
    assert "No solid step makes" not in text  # no molecule is named "Dee" here


def test_a_repeating_chain_is_told_once():
    chain = ["hexanoyl", "3-oxooctanoyl", "octanoyl", "3-oxodecanoyl", "decanoyl", "3-oxododecanoyl", "dodecanoyl"]
    text = describe(_pw([([a], [b]) for a, b in zip(chain, chain[1:])]))
    assert "more times on chains of other lengths" in text
    assert "R3 and R4 give decanoyl." in text and "R5 and R6 give dodecanoyl." in text and "R5 turns" not in text


def test_no_step_and_html():
    assert "We built no step" in describe(_pw([]))
    assert to_html("## A\n\n- b <c>\n  - d\n\ne") == "<h2>A</h2>\n<ul>\n<li>b &lt;c&gt;</li>\n<ul>\n<li>d</li>\n</ul>\n</ul>\n<p>e</p>"
