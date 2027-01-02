"""Job 442: a step whose only molecule on a side is a side compound by name still fits a record; the ChEBI pair query."""
from t2pw_slim.lookup import rhea
from t2pw_slim.model import Compound, Participant, Pathway, Reaction


def pw_sam() -> Pathway:
    cs = [Compound(id="c1", name="L-methionine", chebi="CHEBI:57844"), Compound(id="c2", name="ATP", chebi="CHEBI:30616", side=True),
          Compound(id="c3", name="S-adenosyl-L-methionine", chebi="CHEBI:59789", side=True)]
    r = Reaction(id="r1", inputs=[Participant("c1"), Participant("c2")], outputs=[Participant("c3")], status="filled")
    return Pathway(name="x", organism="o", compounds=cs, reactions=[r])


def part(name, num):
    return {"name": name, "molid": f"CHEBI:{num}"}


MET, ATP, SAM = part("L-methionine", 57844), part("ATP", 30616), part("S-adenosyl-L-methionine", 59789)
PPI = part("triphosphate", 18036)


def test_side_only_product_fits_when_it_matches():
    pw = pw_sam()
    assert rhea._fit(pw, pw.reactions[0], [MET, ATP], [SAM, PPI], {})["score"] >= 2


def test_side_only_product_missing_from_record_is_refused():
    pw = pw_sam()
    assert rhea._fit(pw, pw.reactions[0], [MET, ATP], [part("S-methyl-5'-thioadenosine", 17509), PPI], {}) is None


def test_a_main_compound_missing_still_refuses():
    pw = pw_sam()
    assert rhea._fit(pw, pw.reactions[0], [part("L-cysteine", 35235), ATP], [SAM, PPI], {}) is None


def test_a_side_of_side_compounds_needs_every_stated_molecule_matched():
    pw = pw_sam()
    pw.compounds[0].side = True
    assert rhea._fit(pw, pw.reactions[0], [part("L-cysteine", 35235), ATP], [SAM, PPI], {}) is None


def test_pair_query_needs_main_ids_on_both_sides():
    pw = pw_sam()
    assert rhea.pair_query(pw, pw.reactions[0]) == []
    pw.compounds[2].side = False
    assert rhea.pair_query(pw, pw.reactions[0]) == ["chebi:57844 chebi:59789"]


def test_a_step_of_side_compounds_only_does_not_fit():
    cs = [Compound(id="c1", name="ATP", chebi="CHEBI:30616", side=True), Compound(id="c2", name="ADP", chebi="CHEBI:456216", side=True)]
    pw = Pathway(name="x", organism="o", compounds=cs, reactions=[
        Reaction(id="r1", inputs=[Participant("c1")], outputs=[Participant("c2")], status="filled")])
    rec = [part("3'-dephospho-CoA", 57328), ATP], [part("ADP", 456216), part("CoA", 57287)]
    assert rhea._fit(pw, pw.reactions[0], *rec, {}) is None


def test_polymer_label_drops_brackets_only():
    from t2pw_slim.lookup.rhea_comp import _label
    assert _label("reduced [adrenodoxin]") == "reduced adrenodoxin"
    assert _label("a  [2Fe-2S]-[ferredoxin]") == "a 2Fe-2S-ferredoxin"


def test_record_sharing_no_molecule_is_not_looked_up():
    from t2pw_slim.lookup.rhea_comp import link
    pw = pw_sam()
    hit = {"left": [{"name": "reduced [x]", "molid": "rhea-comp:1"}, part("water", 15377)], "right": [part("oxygen", 15379)]}
    assert link(None, pw, pw.reactions[0], hit, {}, {}) is None  # f=None: a lookup would fail, so none was tried


def test_two_pair_records_with_other_co_substrates_give_no_pick():
    from t2pw_slim.lookup.rhea_comp import pair_tie
    a, b = {"query": "chebi:1 chebi:2"}, {"query": "chebi:1 chebi:2"}
    assert pair_tie(["ec:1.1.1.1"], [a, b])  # the enzyme asks found nothing, the pair found two reactions
    assert not pair_tie(["ec:1.1.1.1"], [a])  # one record still goes to the confirm step
    assert not pair_tie(["chebi:1 chebi:2"], [a, b])  # a step whose only query was the pair keeps its old path
    assert not pair_tie(["ec:1.1.1.1"], [a, {"query": "ec:1.1.1.1"}])
