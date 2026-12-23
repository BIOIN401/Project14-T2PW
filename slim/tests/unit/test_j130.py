"""Job 130: one side molecule under two names in a step, a Greek-letter short form, and the enzymes of a record not followed."""
from t2pw_slim.build.rejoin import join_side_names
from t2pw_slim.lookup import abbrev
from t2pw_slim.model import Compound, Participant, Pathway, Reaction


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
