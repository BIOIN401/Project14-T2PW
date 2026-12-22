"""Job 77: the KEGG id a compound lacks, from its ChEBI conjugate acid, base or tautomer."""
from t2pw_slim.lookup.chebi_pick import family_kegg
from t2pw_slim.lookup.kegg_cpd import from_compounds
from t2pw_slim.model import Compound, Participant, Pathway, Reaction


def rec(kegg, *links, how="is conjugate base of"):
    return {"xrefs": {"kegg_compound": kegg}, "relations": [{"type": how, "id": x} for x in links]}


CHEBI = {"1": rec([], "2"), "2": rec(["C00001"], "1"), "3": rec([], "4"), "4": rec(["C00002"], "3", "5"),
         "5": rec(["C00003"], "4"), "6": rec([], "2", how="is a"), "7": rec([], "8"), "8": rec(["C00004"], "7"),
         "9": rec([], "8"), "10": rec(["C00005"], "11"), "11": rec(["C00006"], "10")}


def kegg(*compounds):
    pw = Pathway(name="x", organism="y")
    pw.compounds = [Compound(id=f"c{i}", name=f"m{i}", chebi=c, kegg=k) for i, (c, k) in enumerate(compounds)]
    family_kegg(pw, CHEBI.get)
    return [c.kegg for c in pw.compounds]


def test_family_kegg():
    assert kegg(("CHEBI:1", None)) == ["C00001"]
    assert kegg(("CHEBI:3", None)) == [None]  # two KEGG ids in the family, one of them two links out
    assert kegg(("CHEBI:6", None)) == [None]  # "is a" is no family link
    assert kegg(("CHEBI:1", "C09999")) == ["C09999"]  # never overwritten
    assert kegg(("CHEBI:1", None), (None, "C00001")) == [None, "C00001"]  # another compound has it
    assert kegg(("CHEBI:7", None), ("CHEBI:9", None)) == [None, None]  # two would take it
    assert kegg(("CHEBI:10", None)) == [None]  # its own entry's id counts against a relative's


def test_charged_currency_picks_no_module():
    pw = Pathway(name="x", organism="y")
    pw.compounds = [Compound(id="c1", name="ATP(4-)", kegg="C00002"), Compound(id="c2", name="ADP(3-)", kegg="C00008")]
    pw.reactions = [Reaction(id="r1", inputs=[Participant(ref="c1")], outputs=[Participant(ref="c2")])]
    assert list(from_compounds(pw, None)) == []  # currency by KEGG id: KEGG is not even asked
