"""Job 87: the search loop merges its steps after each reply, from the pathway it found plus every step proposed so far."""
import copy

from t2pw_slim import config
from t2pw_slim.llm import agent
from t2pw_slim.llm.agent_ground import Verdict
from t2pw_slim.llm.agent_tools import Out, Tools
from t2pw_slim.llm.schema import step_from
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction


def _pw(n, possible=()):
    pw = Pathway(name="x", organism="Homo sapiens")
    pw.compounds = [Compound(id="c1", name="alpha"), Compound(id="c2", name="beta")]
    pw.reactions = [Reaction(id=f"r{i}", inputs=[Participant("c1")], outputs=[Participant("c2")],
                             status="possible" if i in possible else "stated", evidence=[Evidence(kind="common_sense")])
                    for i in range(1, n + 1)]
    return pw


def test_solid_and_newest_steps_are_shown():
    shown = agent._steps(_pw(agent.MAX_LISTED + 3, possible={1, 2, agent.MAX_LISTED + 3}))
    assert "- r1:" not in shown and "- r2:" not in shown          # old and possible
    assert "- r3:" in shown and f"- r{agent.MAX_LISTED + 3}:" in shown  # old and solid, newest and possible
    assert shown.endswith("(2 older possible step(s) not shown)")
    assert agent._steps(_pw(0)) == "(no step yet)"


def test_which_searches_count_toward_the_stop():
    listed: set[str] = set()
    assert not agent._counts(Out("PMID 1", ["1"], True), "", listed)   # a finder that listed something new
    assert agent._counts(Out("PMID 1", ["1"], True), "", listed)       # the same list again
    assert agent._counts(Out("(no paper)"), "", listed)                # a finder that came back empty
    assert not agent._counts(Out(""), "ToolError: x", listed)          # a tool error
    assert agent._counts(Out("R00001 | a", ["R00001"]), "", listed)    # a result a step can come from


def test_merge_again_with_a_better_source_raises_the_step_and_writes_the_file(tmp_path):
    s = config.load(tmp_path / "none", environ={})
    base = _pw(1)
    pw = copy.deepcopy(base)
    step, _ = step_from({"kind": "reaction", "inputs": [{"name": "beta"}], "outputs": [{"name": "gamma"}], "certainty": "stated"})
    items = [(step, Verdict("possible", [Evidence(kind="common_sense")]), "beta -> gamma")]
    st = {}
    args = (pw, base, items, Tools(pw, None, s), [], tmp_path, st, s)
    agent._merge(*args)
    assert [r.status for r in pw.reactions] == ["stated", "possible"]
    items[0] = (step, Verdict("filled", [Evidence(kind="db", db="KEGG", accession="R00001")]), "beta -> gamma")
    agent._merge(*args)
    agent._merge(*args)  # the same items again add nothing
    assert [r.status for r in pw.reactions] == ["stated", "filled"] and len(pw.compounds) == 3
    assert Pathway.load(tmp_path / "pathway.json").to_dict() == pw.to_dict()
    assert len(base.reactions) == 1 and step.certainty == "stated"  # neither the start state nor the stored step is changed
    assert agent._tally(pw) == (2, 3)


def test_the_ec_note_is_written_only_where_the_reaction_takes_the_numbers(tmp_path):
    s = config.load(tmp_path / "none", environ={})
    base = _pw(1)
    pw = copy.deepcopy(base)
    said = Verdict("filled", [Evidence(kind="db", db="KEGG", accession="R00001")], ec=["1.1.1.1"], note="takes 1.1.1.1")
    items = [(step_from({"inputs": [a], "outputs": [b]})[0], copy.deepcopy(said), f"{a} -> {b}") for a, b in (("alpha", "beta"), ("beta", "gamma"))]
    agent._merge(pw, base, items, Tools(pw, None, s), [], tmp_path, {}, s)
    assert [r.ec for r in pw.reactions] == [[], ["1.1.1.1"]]
    assert [n.about for n in pw.notes if n.text == said.note] == ["r2"]
