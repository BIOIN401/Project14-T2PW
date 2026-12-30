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
    assert "Aye becomes Bee (aye long systematic isomerase, AYG, R1), which becomes Cee (EC 1.2.3.4, R2), which joins Zed to make Dee (R3)." in text
    assert "- Bee also becomes Eff (R4)." in text and "water" not in text
    assert text.rstrip().endswith("## Details\n\n- No paper and no database record: R1 to R4.\n- Dashed, no paper and no database record: R5.\n- Place not known: R1 to R5.")
    assert {(e["name"], e["kind"]) for e in loose_ends(pw)} == {
        ("Aye", "open"), ("Zed", "open"), ("Dee", "open"), ("Eff", "continues")}


def test_a_loop_and_two_names_for_one_molecule():
    pw = _pw([(["Aye"], ["Bee"]), (["Bee"], ["Cee"]), (["Cee"], ["Aye", "Why"])])
    pw.compounds[-1].synonyms = ["Aye"]  # Why
    text = describe(pw)
    assert "goes round a loop that starts from Aye" in text and "That closes a loop" in text
    assert "one molecule under two names, Aye and Why." in text


def test_a_carrier_joins_no_two_steps_unless_the_pathway_is_about_it():
    steps = [(["Aye", "Acceptor"], ["Bee", "Reduced acceptor"]), (["Reduced acceptor", "Cee"], ["Eff", "Acceptor"])]
    text = describe(_pw(steps))
    assert "It is in 2 separate pieces" in text and "starts from Aye and ends in Bee." in text
    assert "Feeding in" not in text and "Another way" not in text and "acceptor," not in text.split("## Where it stops")[1].lower()
    about = _pw(steps)
    about.name = "Acceptor biosynthesis"
    assert "passes through Acceptor and" in describe(about)
    fmn = _pw([(["riboflavin"], ["FMN"]), (["FMN"], ["Dee"])])
    next(c for c in fmn.compounds if c.name == "FMN").kegg = "C00061"  # a carrier, but here the source of the product
    assert "passes through FMN and ends in Dee." in describe(fmn)


def test_what_stops_is_said_as_the_file_has_it():
    pw = _pw([(["Aye"], ["Bee"]), (["Bee"], ["Cee"], "possible"), (["Zed"], ["Bee"])])
    pw.name = "Dee metabolism"  # a synthesis title with no Dee says that first (job 284)
    text = describe(pw)
    assert "Waiting on unconfirmed steps: Bee (R2)." in text and "an unconfirmed step would carry the route on at Bee (R2)." in text
    assert "Nothing in this file makes: Aye, Zed." in text and "do not know" not in text and "gap" not in text


def test_a_long_route_keeps_to_the_budget():
    chain = [f"the very long name of molecule number {i} in the line" for i in range(30)]
    text = describe(_pw([([a], [b]) for a, b in zip(chain, chain[1:])]))
    head = text.split("## Where it stops")[0]
    assert "more steps (" in head
    assert len(head.split("\n\n")[1].split()) + len(head.split("## Follow it")[1].split()) < 200


def test_no_step_and_html():
    assert "We built no step" in describe(_pw([]))
    assert to_html("## A\n\n- b <c>\n- d\n\ne") == "<h2>A</h2>\n<ul>\n<li>b &lt;c&gt;</li>\n<li>d</li>\n</ul>\n<p>e</p>"


def test_each_drawn_step_says_what_backs_it_once():
    pw = _pw([(["Aye"], ["Bee"]), (["Bee"], ["Cee"]), (["Cee"], ["Dee"]), (["Dee"], ["Eff"], "possible"),
              (["Eff"], ["Gee"], "possible"), (["Gee"], ["Haa"], "possible")])
    paper, kegg = Evidence(kind="paper"), Evidence(kind="db", db="KEGG")
    pw.reactions[0].evidence = [paper, kegg, Evidence(kind="db", db="Reactome")]
    pw.reactions[1].evidence = [kegg]
    pw.reactions[1].evidence.append(Evidence(kind="db", db="Rhea", note="UniProt pathway line of X"))  # not a Rhea match
    pw.reactions[2].rhea = "RHEA:1"
    pw.reactions[2].evidence = [paper]
    pw.reactions[3].evidence = [paper]
    pw.reactions[5].evidence = [Evidence(kind="db", db="KEGG", note="Testus has no gene for EC 1.2.3.4")]
    assert [line for line in describe(pw).split("## Details\n\n")[1].splitlines() if "Place" not in line] == [
        "- A paper and a database record: R1 (KEGG and Reactome).",
        "- A database record, no paper: R2 (KEGG and UniProt).",
        "- A Rhea match alone, and Rhea names no organism: R3 (with a paper).",
        "- Dashed, a paper only, no database record: R4.",
        "- Dashed, no paper and no database record: R5.",
        "- Dashed, a database record that says the organism has no gene for it: R6 (KEGG)."]
