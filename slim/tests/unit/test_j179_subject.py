"""Job 179: with an abstract-only paper, the skipped-step check takes only a module that holds the pathway's subject."""
from t2pw_slim.lookup.kegg_cpd import holds, with_subject
from t2pw_slim.model import Paper, Pathway

ENTRY = """ENTRY       M00000            Pathway   Module
REACTION    R00001  C00001 -> C00002
            R00002,R00003  C00002 + C00009 -> C00003
///
"""


def test_a_module_holds_a_compound_of_its_chain_only():
    assert holds({"C00003"}, ENTRY) and holds({"C00001"}, ENTRY)
    assert not holds({"C00004"}, ENTRY) and not holds(set(), ENTRY)


def _pw(source: str) -> Pathway:
    return Pathway(name="x biosynthesis", organism="Arabidopsis thaliana",
                   papers=[Paper(id="PMID:1", title="t", text_source=source, chars=1, found_by="user")])


def test_the_limit_is_on_abstract_only_between_checks():
    cands = [("M00000", "m", [])]
    pw = _pw("abstract_only")
    assert list(with_subject(pw, None, cands, True)) == []  # no subject known: nothing, and a note says so
    assert ["no module was tried" in n.text for n in pw.notes] == [True]
    assert list(with_subject(_pw("abstract_only"), None, cands, False)) == cands  # the name's own frame
    assert list(with_subject(_pw("full_text"), None, cands, True)) == cands
