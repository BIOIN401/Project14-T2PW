"""Job 165: a paper adds to the pathway and never replaces it."""
from pathlib import Path

from t2pw_slim.build import scope
from t2pw_slim.llm.agent import _apply, _system
from t2pw_slim.llm.agent_free import blank, hand_over, joined, search_alone, wanted
from t2pw_slim.llm.agent_ground import LOOP, Verdict
from t2pw_slim.llm.agent_tools import Tools
from t2pw_slim.llm.schema import Part, Step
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


def _go_step(solid):
    """A step the second loop's go list backs, sharing nothing with the pathway, merged and judged."""
    pw, to = _pw("paper"), [{"to": "new", "via": "p", "why": "w", "first": True}]
    tools, mine = Tools(pw, None, None), Tools(blank(pw), None, None)
    mine.proven = {"RHEA:1"}
    step = Step(kind="reaction", inputs=[Part("p")], outputs=[Part("q")], enzymes=[], place=None, from_place=None, to_place=None,
                cargo=[], reversible=None, certainty="stated", quote="", joins=to)
    ev = Evidence(kind="db", db="Rhea", accession="RHEA:1", note=f"Rhea reaction RHEA:1, found by {LOOP}: p = q")
    items = hand_over([(step, Verdict("filled", [ev]), "p -> q")], mine, tools, solid)
    _apply(pw, items, tools, [], Path("."), {"joined": 0, "skipped": 0})
    scope.mark(pw)
    return pw.reactions[-1], to[0]["first"]


def test_a_second_loop_step_is_judged_by_the_link_rule():
    r, first = _go_step(solid=True)
    assert r.status == "possible" and r.why.startswith("no link") and not first


def test_a_second_loop_first_step_stays_one_only_when_the_run_has_no_solid_step():
    r, first = _go_step(solid=False)
    assert r.status == "filled" and first


def test_an_empty_second_loop_keeps_the_order():
    items = [("a", Verdict("possible"), "a"), ("b", Verdict("stated"), "b")]
    assert joined(items, []) is items


def test_a_second_loop_that_cannot_write_is_a_note():
    base = _pw("paper")
    got = search_alone(blank(base), {"calls": 0, "turns": 0}, {}, base, Tools(base, None, None), None, None, None, Path(__file__), False)
    assert got == [] and "stopped (" in base.notes[0].text
