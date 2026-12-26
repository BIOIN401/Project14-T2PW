"""Job 195: the description is written from the Pathway alone."""
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Protein, Reaction
from t2pw_slim.out.describe import describe, loose_ends, to_html


def _pw(steps, side=()):
    pw = Pathway(name="Dee biosynthesis", organism="Testus")
    names = sorted({n for s in steps for n in s[0] + s[1]})
    pw.compounds = [Compound(id=n, name=n, side=n in side) for n in names]
    pw.reactions = [Reaction(id=f"r{i}", inputs=[Participant(a) for a in s[0]], outputs=[Participant(b) for b in s[1]],
                             status=s[2] if len(s) > 2 else "stated", evidence=[Evidence(kind="common_sense")])
                    for i, s in enumerate(steps, 1)]
    return pw


def test_the_route_is_prose_and_the_lists_go_last():
    pw = _pw([(["Aye"], ["Bee"]), (["Bee", "water"], ["Cee"]), (["Cee", "Zed"], ["Dee"]), (["Bee"], ["Eff"]),
              (["Eff"], ["Gee"], "possible")], side={"water"})
    pw.proteins = [Protein(id="p1", name="aye long systematic isomerase", gene="AYG"), Protein(id="p2", name="EC 1.2.3.4")]
    pw.reactions[0].enzymes, pw.reactions[1].enzymes = ["p1", "p2"], ["p2"]
    text = describe(pw)
    assert "Dee biosynthesis in Testus starts from Aye, passes through Bee and Cee and ends in Dee." in text
    assert "Aye becomes Bee (AYG, R1), which becomes Cee (EC 1.2.3.4, R2), which joins Zed to make Dee (R3)." in text
    assert "- Bee also becomes Eff (R4)." in text and "water" not in text
    assert text.rstrip().endswith("## Details\n\n- Dashed, not confirmed: R5.\n- Place not known: R1 to R5.")
    assert {(e["name"], e["kind"]) for e in loose_ends(pw)} == {
        ("Aye", "start"), ("Zed", "unknown"), ("Dee", "end"), ("Eff", "continues")}


def test_a_loop_and_two_names_for_one_molecule():
    pw = _pw([(["Aye"], ["Bee"]), (["Bee"], ["Cee"]), (["Cee"], ["Aye", "Why"])])
    pw.compounds[-1].synonyms = ["Aye"]  # Why
    text = describe(pw)
    assert "goes round a loop that starts from Aye" in text and "That closes a loop" in text
    assert "one molecule under two names, Aye and Why." in text


def test_a_repeating_chain_is_told_once():
    chain = ["hexanoyl", "3-oxooctanoyl", "octanoyl", "3-oxodecanoyl", "decanoyl", "3-oxododecanoyl", "dodecanoyl"]
    text = describe(_pw([([a], [b]) for a, b in zip(chain, chain[1:])]))
    assert "repeats 2 more times on chains of other lengths (R3 to R6), reaching dodecanoyl." in text
    assert "R5)" not in text


def test_a_long_route_keeps_to_the_budget():
    chain = [f"the very long name of molecule number {i} in the line" for i in range(30)]
    text = describe(_pw([([a], [b]) for a, b in zip(chain, chain[1:])]))
    head = text.split("## Where it stops")[0]
    assert "more steps (" in head
    assert len(head.split("\n\n")[1].split()) + len(head.split("## Follow it")[1].split()) < 200


def test_no_step_and_html():
    assert "We built no step" in describe(_pw([]))
    assert to_html("## A\n\n- b <c>\n- d\n\ne") == "<h2>A</h2>\n<ul>\n<li>b &lt;c&gt;</li>\n<li>d</li>\n</ul>\n<p>e</p>"
