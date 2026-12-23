"""Job 88: why a step belongs, and which step is dashed. Literal pathways; no network."""
from t2pw_slim.build import scope
from t2pw_slim.lookup.kegg_split import _add
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction, Transport


def _pw(*steps, name="omega biosynthesis"):
    """steps: (input, output) compound names. KEGG ids follow the first letter; "n" has none."""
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


def test_a_chain_apart_from_the_subject_is_dashed_and_every_step_has_a_reason():
    pw = _pw(("a", "omega"), ("b", "a"), ("x", "y"), ("y", "z"))
    assert scope.mark(pw) == ["r3", "r4"]
    assert [r.status for r in pw.reactions] == ["filled", "filled", "possible", "possible"]
    assert pw.reactions[0].why == "it has omega, the pathway's subject"
    assert pw.reactions[1].why == "it shares a with step r1"
    assert pw.reactions[2].why.startswith("no link") and pw.notes[0].about == "r3"


def test_a_later_step_brings_it_back_and_another_possible_step_stays_possible():
    pw = _pw(("a", "omega"), ("x", "y"), ("c", "d"))
    pw.reactions[2].status = "possible"
    assert scope.mark(pw) == ["r2"]
    pw.reactions.append(Reaction("r4", [Participant("c1")], [Participant("c3")], status="stated"))  # a -> x
    assert scope.mark(pw) == []
    assert [r.status for r in pw.reactions] == ["filled", "filled", "possible", "stated"] and pw.notes == []


def test_restore_gives_the_status_back():
    pw = _pw(("a", "omega"), ("x", "y"))
    scope.mark(pw)
    scope.restore(pw)
    assert [(r.status, r.why, r.scoped) for r in pw.reactions] == [("filled", "", "")] * 2 and pw.notes == []


def test_what_cannot_be_judged_is_not_dashed():
    pw = _pw(("a", "omega"), ("x", "n"))
    assert scope.mark(pw) == [] and pw.reactions[1].why == "not judged: a main compound has no KEGG id"
    pw = _pw(("a", "omega"), ("x", "y"))
    for c in pw.compounds[2:]:
        c.side = True
    assert scope.mark(pw) == [] and pw.reactions[1].why.startswith("not judged: it has only side")
    pw = _pw(("x", "y"))
    assert scope.mark(pw) == [] and pw.reactions[0].why == "not judged: no compound of the pathway is its subject"


def test_a_paper_step_a_cited_record_and_a_transport():
    pw = _pw(("a", "omega"), ("p", "q"), ("s", "t"))
    pw.reactions[1].evidence = [Evidence("paper", paper="PMID:1", quote="p gives q")]
    pw.reactions[2].evidence = [Evidence("db", db="KEGG", accession="R00002", note="KEGG module M00001 (x), reaction R00002")]
    pw.transports = [Transport("t1", ["c4"], None, None)]  # q
    assert scope.mark(pw) == []
    assert [r.why.split(" (")[0] for r in pw.reactions[1:]] == [
        "a paper states it; not marked as another pathway", "the KEGG record of this pathway lists it"]
    assert pw.transports[0].why == "it carries q, which ties to step r2"
    pw.reactions[1].scope = "neighbour"
    assert scope.mark(pw) == ["r2"] and pw.transports[0].why == "no link found; a transport is not dashed"


def test_a_neighbour_step_is_tied_only_when_it_supplies_a_step_of_the_pathway():
    pw = _pw(("a", "omega"), ("x", "a"), ("a", "y"), ("z", "x"))
    for r in pw.reactions[1:]:
        r.scope = "neighbour"
    assert scope.mark(pw) == ["r3", "r4"] and pw.reactions[1].why == "it shares a with step r1"
    assert pw.reactions[2].why == "no link: marked as another pathway's, and it supplies no step of this one"
    pw.reactions[2].evidence.append(Evidence("db", db="KEGG", accession="R00002", note="reaction R00002"))
    assert scope.mark(pw) == ["r4"]  # a record that has pathways is for the database gates


def test_a_neighbour_step_that_supplies_a_hub_compound_stays():
    pw = _pw(("x", "omega"), ("x", "a"), ("a", "b"), ("a", "c"), ("a", "d"), ("a", "e"))  # five steps use a: a hub
    pw.reactions[1].scope = "neighbour"
    pw.reactions[2].evidence = [Evidence("paper", paper="PMID:1", quote="a gives b")]  # the core step that uses a
    assert "r2" not in scope.mark(pw) and pw.reactions[1].why == "it shares x with step r1"


def test_the_parts_of_a_neighbour_step_are_judged_as_it_is():  # job 120
    pw = _pw(("a", "omega"), ("a", "p"))
    broad = pw.reactions[1]
    broad.scope, broad.summary_of = "neighbour", ["r3", "r4"]
    part = lambda x, y: (x, y, [(x, 1.0)], [(y, 1.0)])  # noqa: E731
    steps = [{"rid": f"R0000{i}", "from": x, "to": y, "lf": lf, "rt": rt, "ecs": ["1.1.1.1"], "genes": {"1.1.1.1": ["G"]}, "ko": []}
             for i, (x, y, lf, rt) in enumerate((part("C00100", "C00200"), part("C00200", "C00115")), 1)]
    steps[0]["lf"].append(("C00300", 1.0))  # a co-substrate, then left with no KEGG id below
    names = {"C00100": ["a"], "C00200": ["m"], "C00115": ["p"], "C00300": ["n"]}
    _add(pw, [{"broad": "r2", "a": "C00100", "c": "C00115", "nodes": ["C00100", "C00200", "C00115"], "steps": steps,
               "names": names, "share": True, "via": []}], "hsa", [])
    assert [r.scope for r in pw.reactions[2:]] == ["neighbour", "neighbour"]
    next(c for c in pw.compounds if c.name == "n").kegg, next(c for c in pw.compounds if c.name == "n").side = None, False
    assert scope.mark(pw) == ["r3", "r4"]
    scope.restore(pw)
    pw.reactions.append(Reaction("r5", [Participant(pw.reactions[1].outputs[0].ref)], [Participant("c2")], status="stated",
                                 evidence=[Evidence("paper", paper="PMID:1", quote="p gives omega")]))
    assert scope.mark(pw) == []  # the whole step supplies the pathway, so neither part is dashed
    broad.scope = "core"
    assert scope.mark(pw) == []
    scope.restore(pw)
    broad.scope, pw.reactions[2].scope = "neighbour", "core"  # a summed step the model called core is not this rule's
    pw.reactions.pop()
    assert scope.mark(pw) == ["r4"]
    scope.restore(pw)
    pw.reactions[2].scope = "neighbour"
    mid = pw.reactions[2].outputs[0].ref  # a core step uses the middle compound: the part that makes it stays
    pw.reactions.append(Reaction("r5", [Participant(mid)], [Participant("c2")], status="stated",
                                 evidence=[Evidence("paper", paper="PMID:1", quote="m gives omega")]))
    assert scope.mark(pw) == ["r4"]
