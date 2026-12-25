"""Job 174, A169: one more step on a compound makes it a hub; the chain that feeds the subject's or a paper's step stays."""
from t2pw_slim.build import scope
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction


def _pw(*steps, paper=()):
    """steps: (input, output) compound names; ``paper``: the step numbers a paper states."""
    pw = Pathway(name="omega biosynthesis", organism="Homo sapiens")
    ids = {}
    for i, (a, b) in enumerate(steps, 1):
        for x in (a, b):
            if x not in ids:
                ids[x] = f"c{len(ids) + 1}"
                pw.compounds.append(Compound(ids[x], x, kegg=f"C{90000 + len(ids):05d}"))
        ev = Evidence("paper", paper="PMID:1", quote="q") if i in paper else Evidence("db", db="Rhea", accession="RHEA:1")
        pw.reactions.append(Reaction(f"r{i}", [Participant(ids[a])], [Participant(ids[b])], status="filled", evidence=[ev],
                                     scope="core"))
    return pw


def test_the_chain_that_feeds_the_subject_stays_when_a_step_makes_a_hub():
    chain = (("h", "omega"), ("a", "h"), ("s", "a"))  # s -> a -> h -> omega
    side = (("h", "w"), ("h", "x"), ("h", "y"))  # with r1 and r2, h stands in five solid steps
    assert scope.mark(_pw(*chain, *side[:2])) == []
    pw = _pw(*chain, *side)
    assert scope.mark(pw) == ["r4", "r5", "r6"]  # the branches that use h are still cut; its supplier and the supplier's are not
    assert pw.reactions[1].why == "it shares h with step r1"


def test_a_hub_feeds_a_papers_step_and_not_a_step_that_is_only_linked():
    steps = (("m", "omega"), ("h", "m"), ("a", "h"), ("h", "w"), ("h", "x"), ("h", "y"))
    assert scope.mark(_pw(*steps))[0] == "r3"  # r2 is tied through m only: nothing says it belongs by itself
    pw = _pw(*steps, paper=(2,))
    assert "r3" not in scope.mark(pw) and pw.reactions[2].why == "it shares h with step r2"
