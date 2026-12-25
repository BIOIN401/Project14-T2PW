"""Job 174, A169: a KEGG module found from the pathway's compounds is no record of the pathway."""
from t2pw_slim.build import scope
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction


def _pw():
    pw = Pathway(name="omega biosynthesis", organism="Homo sapiens")
    pw.compounds = [Compound(f"c{i}", n, kegg=f"C9000{i}") for i, n in enumerate(("a", "omega", "x", "y"), 1)]
    note = "KEGG module M00001 (X biosynthesis, x => y), reaction R00001"
    pw.reactions = [Reaction("r1", [Participant("c1")], [Participant("c2")], status="filled", evidence=[Evidence("db", db="Rhea", accession="RHEA:1")]),
                    Reaction("r2", [Participant("c3")], [Participant("c4")], status="filled",
                             evidence=[Evidence("db", db="KEGG", accession="R00001", note=note)])]
    return pw


def test_a_module_found_by_name_is_this_pathways_record():
    pw = _pw()
    assert scope.mark(pw) == [] and pw.reactions[1].why.startswith("the KEGG record of this pathway")


def test_a_module_found_from_the_compounds_is_not():
    pw = _pw()
    pw.note("pathway", "info", 'KEGG check: no usable KEGG module is named for "omega"; module M00001 (X biosynthesis, x => y) was found '
            "from the pathway's compounds, not from its name: it holds x, y.")
    assert scope.mark(pw) == ["r2"] and pw.reactions[1].why.startswith("no link")
    pw.reactions[1].inputs = [Participant("c1")]  # a -> y: joined to a step that belongs, so it stays
    assert scope.mark(pw) == [] and pw.reactions[1].why == "it shares a with step r1"
