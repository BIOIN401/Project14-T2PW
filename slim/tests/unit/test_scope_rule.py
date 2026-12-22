"""Job 88: why a step belongs, and which step is dashed. The record is given as literals; no network."""
from t2pw_slim.build import scope
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction

REC = [("KEGG module M0 has it as R00001", {"C00100"}, {"C00101"})]


def _pw(*steps, name="omega biosynthesis"):
    """steps: (input, output) compound names. KEGG ids: a=C00100, b=C00101, then in order of the letters; "n" has none."""
    pw = Pathway(name=name, organism="Homo sapiens")
    ids = {}
    for i, (a, b) in enumerate(steps, 1):
        for x in (a, b):
            if x not in ids:
                ids[x] = f"c{len(ids) + 1}"
                pw.compounds.append(Compound(ids[x], x, kegg=None if x == "n" else f"C{100 + ord(x[0]) - ord('a'):05d}"))
        pw.reactions.append(Reaction(f"r{i}", [Participant(ids[a])], [Participant(ids[b])], status="filled",
                                     evidence=[Evidence("db", db="Rhea", accession="RHEA:1")]))
    return pw


def test_a_chain_apart_from_the_record_is_dashed_and_every_step_has_a_reason():
    pw = _pw(("a", "b"), ("b", "c"), ("x", "y"), ("y", "z"))
    assert scope.mark(pw, REC) == ["r3", "r4"]
    assert [r.status for r in pw.reactions] == ["filled", "filled", "possible", "possible"]
    assert pw.reactions[0].why == "KEGG module M0 has it as R00001"
    assert pw.reactions[1].why == "it shares b with the pathway's KEGG record"
    assert pw.reactions[2].why.startswith("no link") and pw.notes[0].about == "r3"


def test_a_later_step_brings_it_back_and_another_possible_step_stays_possible():
    pw = _pw(("a", "b"), ("x", "y"), ("c", "d"))
    pw.reactions[2].status = "possible"
    assert scope.mark(pw, REC) == ["r2"]
    pw.compounds.append(Compound("c9", "e", kegg="C00104"))
    pw.reactions.append(Reaction("r4", [Participant("c2")], [Participant("c3")], status="stated"))  # b -> x
    assert scope.mark(pw, REC) == []
    assert [r.status for r in pw.reactions] == ["filled", "filled", "possible", "stated"] and pw.notes == []


def test_restore_gives_the_status_back():
    pw = _pw(("a", "b"), ("x", "y"))
    scope.mark(pw, REC)
    scope.restore(pw)
    assert [(r.status, r.why, r.scoped) for r in pw.reactions] == [("filled", "", "")] * 2 and pw.notes == []


def test_what_cannot_be_compared_is_not_dashed():
    assert scope.mark(_pw(("a", "b"), ("x", "n")), REC) == []          # a compound with no KEGG id
    assert scope.mark(_pw(("x", "y")), REC) == []                      # nothing of the pathway is in the record
    pw = _pw(("a", "b"), ("x", "y"))
    assert scope.mark(pw, []) == [] and pw.reactions[1].why.startswith("not judged")
    assert scope.judge(pw, None) == []                                 # no fetcher, no record


def test_the_subject_a_core_paper_step_and_a_cited_record_belong():
    pw = _pw(("a", "b"), ("x", "omega"), ("p", "q"), ("s", "t"), name="omega biosynthesis")
    pw.reactions[2].evidence = [Evidence("paper", paper="PMID:1", quote="p gives q")]
    pw.reactions[3].evidence = [Evidence("db", db="KEGG", accession="R00002", note="KEGG module M00001 (x), reaction R00002")]
    assert scope.mark(pw, REC) == []
    assert [r.why.split(" (")[0] for r in pw.reactions[1:]] == [
        "it has omega, the pathway's subject", "a paper states it as a step of this pathway", "the KEGG record of this pathway lists it"]
    pw.reactions[2].scope = "neighbour"
    assert scope.mark(pw, REC) == ["r3"]
