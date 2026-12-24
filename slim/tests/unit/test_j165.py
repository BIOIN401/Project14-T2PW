"""Job 165: a paper adds to the pathway and never replaces it."""
from t2pw_slim.llm.agent import _system
from t2pw_slim.llm.agent_free import blank, joined, wanted
from t2pw_slim.llm.agent_ground import Verdict
from t2pw_slim.model import Compound, Evidence, Paper, Participant, Pathway, Reaction

PAPER = [("PMID:1", "title", "text")]


def _pw(*kinds):
    ev = [Evidence(kind=k, db="KEGG" if k == "db" else None) for k in kinds]
    return Pathway(name="xanthine biosynthesis", organism="Arabidopsis thaliana", taxon=3702,
                   papers=[Paper(id="PMID:1", title="a paper")], compounds=[Compound(id="c1", name="a"), Compound(id="c2", name="b")],
                   reactions=[Reaction(id="r1", inputs=[Participant(ref="c1")], outputs=[Participant(ref="c2")], status="stated", evidence=ev)])


def test_the_loop_runs_again_only_with_a_paper_and_no_database_step():
    assert wanted(_pw("paper"), PAPER)
    assert not wanted(_pw("paper"), [])
    assert not wanted(_pw("paper", "db"), PAPER)


def test_the_second_loop_is_asked_what_a_run_with_no_paper_is_asked():
    bare = Pathway(name="xanthine biosynthesis", organism="Arabidopsis thaliana", taxon=3702)
    template = "{{pathway}}|{{organism}}|{{steps}}|{{unmade}}|{{unused}}|{{papers}}|{{left}}"
    assert _system(blank(_pw("paper")), template, 40) == _system(bare, template, 40)


def test_the_sourced_copy_of_a_step_is_merged_first():
    item = lambda name, status: (name, Verdict(status), name)  # noqa: E731
    got = joined([item("a", "possible"), item("b", "stated")], [item("a2", "filled"), item("c", "possible")])
    assert [x[0] for x in got] == ["b", "a2", "a", "c"]
