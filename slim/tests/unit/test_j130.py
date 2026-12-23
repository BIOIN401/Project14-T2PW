"""Job 130: one side molecule under two names in a step, a Greek-letter short form, and the enzymes of a record not followed."""
from t2pw_slim.build.rejoin import join_side_names, merge_steps
from t2pw_slim.lookup import abbrev
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Protein, Reaction


def _step(*compounds, outs=()):
    pw = Pathway(name="x", organism="y")
    pw.compounds = list(compounds) + list(outs)
    part = lambda cs: [Participant(ref=c.id) for c in cs]  # noqa: E731
    pw.reactions = [Reaction(id="r1", inputs=part(compounds), outputs=part(outs))]
    join_side_names(pw)
    return [pw.compound(p.ref).name for p in pw.reactions[0].inputs], pw


def test_two_spellings_of_one_side_molecule_join():
    ins, pw = _step(Compound(id="c1", name="ferrous iron", kegg="C00023"), Compound(id="c2", name="Fe2+", kegg="C14818"))
    assert ins == ["Fe2+"] and pw.compounds[0].synonyms == ["ferrous iron"]
    assert _step(Compound(id="c1", name="ammonia", kegg="C00014"), Compound(id="c2", name="free ammonia"))[0] == ["ammonia"]


def test_two_molecules_stay_two():
    assert len(_step(Compound(id="c1", name="NAD(P)+"), Compound(id="c2", name="NAD(P)H"))[0]) == 2
    assert len(_step(Compound(id="c1", name="acyl phosphate"), Compound(id="c2", name="phosphate"))[0]) == 2
    assert len(_step(Compound(id="c1", name="free calcium"), outs=[Compound(id="c2", name="Ca2+")])[1].compounds) == 2


def test_short_form_of_a_greek_letter_name():
    assert abbrev.pairs("the ketone body β-hydroxybutyrate (BHB) rises")[0] == ("BHB", "beta-hydroxybutyrate")
    assert abbrev.pairs("we add α-ketoglutarate (KG) here") == [("KG", "α-ketoglutarate")]


def test_the_enzyme_follows_the_record_the_molecules_follow():
    pw = Pathway(name="x", organism="y")
    pw.compounds = [Compound(id=f"c{i}", name=n, side=n in ("ATP", "ADP", "AMP")) for i, n in enumerate(("glucose", "ATP", "ADP", "glucose 6-phosphate", "AMP"), 1)]
    db, paper = Evidence(kind="db", db="KEGG"), Evidence(kind="paper", paper="PMID:1")
    pw.proteins = [Protein(id="p1", name="A", evidence=[db]), Protein(id="p2", name="B", evidence=[db]),
                   Protein(id="p3", name="C", evidence=[paper])]
    rx = lambda i, ins, outs, enz, ec: Reaction(id=i, inputs=[Participant(ref=c) for c in ins],  # noqa: E731
                                                outputs=[Participant(ref=c) for c in outs], enzymes=enz, ec=ec, evidence=[db])
    pw.reactions = [rx("r1", ("c1", "c2"), ("c4", "c3"), ["p1"], ["2.7.1.1"]), rx("r2", ("c1", "c3"), ("c4", "c5"), ["p2", "p3"], ["2.7.1.147"])]
    merge_steps(pw)
    assert [r.enzymes for r in pw.reactions] == [["p1", "p3"]] and pw.reactions[0].ec == ["2.7.1.1"]
    assert any("B" in n.text and n.about == "r1" for n in pw.notes)


def test_a_second_name_is_not_a_second_molecule():
    two = (Compound(id="c1", name="ammonia", kegg="C00014"), Compound(id="c2", name="free ammonia"))
    for coefs, want in (((1.0, None), 1.0), ((None, 1.0), 1.0), ((2.0, 1.0), 2.0), ((None, None), None)):
        for order in (two, two[::-1]):
            pw = Pathway(name="x", organism="y", compounds=list(order))
            pw.reactions = [Reaction(id="r1", inputs=[Participant(c.id, n) for c, n in zip(order, coefs)], outputs=[])]
            join_side_names(pw)
            assert [(p.ref, p.coef) for p in pw.reactions[0].inputs] == [("c1", want)]


def test_one_electron_source_written_two_ways_keeps_both_enzymes():
    pw = Pathway(name="x", organism="y")
    names = ("sterol", "NADPH", "demethylated sterol", "NADP+", "reduced reductase", "oxidised reductase")
    pw.compounds = [Compound(id=f"c{i}", name=n, side="NADP" in n) for i, n in enumerate(names, 1)]
    db = Evidence(kind="db", db="KEGG")
    pw.proteins = [Protein(id="p1", name="A", evidence=[db]), Protein(id="p2", name="B", evidence=[db])]
    pw.reactions = [Reaction(id=i, inputs=[Participant("c1"), Participant(a)], outputs=[Participant("c3"), Participant(b)],
                             enzymes=[e], evidence=[db]) for i, a, b, e in (("r1", "c5", "c6", "p1"), ("r2", "c2", "c4", "p2"))]
    pw.compounds[4].side = pw.compounds[5].side = True
    merge_steps(pw)
    assert [(r.enzymes, [p.ref for p in r.inputs]) for r in pw.reactions] == [(["p1", "p2"], ["c1", "c5"])]
