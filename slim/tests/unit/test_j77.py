"""Job 77: the KEGG id a compound lacks, from its ChEBI conjugate acid, base or tautomer."""
from t2pw_slim.lookup.chebi_pick import family_kegg
from t2pw_slim.model import Compound, Pathway


def rec(kegg, *links, how="is conjugate base of"):
    return {"xrefs": {"kegg_compound": kegg}, "relations": [{"type": how, "id": x} for x in links]}


CHEBI = {"1": rec([], "2"), "2": rec(["C00001"], "1"), "3": rec([], "4"), "4": rec(["C00002"], "3", "5"),
         "5": rec(["C00003"], "4"), "6": rec([], "2", how="is a"), "7": rec([], "8"), "8": rec(["C00004"], "7"),
         "9": rec([], "8")}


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
