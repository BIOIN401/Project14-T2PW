"""Job 92: a step only the go list backs must share a compound with a step that belongs; the model's join is tried first."""
import pytest

from t2pw_slim import config
from t2pw_slim.build import scope
from t2pw_slim.llm import agent
from t2pw_slim.llm.agent_ground import Seen
from t2pw_slim.llm.agent_tools import Tools
from t2pw_slim.llm.schema import step_from
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction


def _pw(names, *steps, name="omega biosynthesis"):
    """steps: (input, output, from the loop's go list)."""
    pw = Pathway(name=name, organism="Homo sapiens")
    pw.compounds = [Compound(f"c{i}", n) for i, n in enumerate(names, 1)]
    ids = {c.name: c.id for c in pw.compounds}
    for i, (a, b, loop) in enumerate(steps, 1):
        note = "Rhea reaction RHEA:1, found by the search loop (go list): x" if loop else "a frame step"
        pw.reactions.append(Reaction(f"r{i}", [Participant(ids[a])], [Participant(ids[b])], status="filled",
                                     evidence=[Evidence("db", db="Rhea", accession="RHEA:1", note=note)]))
    return pw


def _join(to, why="", first=False):
    return {"to": to, "via": "", "why": why, "first": first}


def test_the_named_step_is_tried_first_and_code_finds_the_link_otherwise():
    pw = _pw("a omega b".split(), ("a", "omega", False), ("b", "a", False), ("b", "a", True))
    pw.run["links"] = {"r3": [_join("r2", "it makes the precursor")]}
    assert scope.mark(pw) == []
    assert pw.reactions[2].why == 'it joins step r2 through a; the model\'s own words: "it makes the precursor"'
    for said in ([], [_join("")], [_join("r9")], [_join("new")], [_join("subject")]):
        pw.run["links"] = {"r3": said}
        assert scope.mark(pw) == [], said
        assert pw.reactions[2].why == "it joins step r1 through a (found by code, not named by the model)"


def test_a_step_that_shares_nothing_is_dashed_and_one_with_only_common_compounds_is_left_to_job_88():
    pw = _pw("a omega x y".split(), ("a", "omega", False), ("x", "y", True))
    pw.run["links"] = {"r2": [_join("r1")]}
    assert scope.mark(pw) == ["r2"] and pw.reactions[1].why.startswith("no link")
    for c in pw.compounds[2:]:
        c.side = True
    assert scope.mark(pw) == [] and pw.reactions[1].why.startswith("not judged: it has only side")


def test_a_circle_is_no_link():
    pw = _pw("a omega x y".split(), ("a", "omega", False), ("x", "y", True), ("y", "x", True))
    pw.run["links"] = {"r2": [_join("r3")], "r3": [_join("r2")]}
    assert scope.mark(pw) == ["r2", "r3"]


@pytest.mark.parametrize("proof", [
    Evidence("paper", paper="PMID:1", quote="x gives y"),
    Evidence("db", db="KEGG", accession="R00001", note="KEGG reaction R00001, found by the search loop: x")])
def test_a_step_with_another_proof_is_judged_as_job_88_and_only_shows_the_reason(proof):
    pw = _pw("a omega x y".split(), ("a", "omega", False), ("x", "y", True))
    pw.run["links"] = {"r2": [_join("r1", "w")]}
    pw.reactions[1].evidence.append(proof)
    scope.mark(pw)
    assert "no step that belongs" not in pw.reactions[1].why and pw.reactions[1].why.endswith('the model\'s own words: "w"')
    pw.reactions[1].evidence = [Evidence("db", db="Rhea", accession="RHEA:1", note="Rhea reaction RHEA:1, found by the search loop: x")]
    assert scope.mark(pw) == [] and pw.reactions[1].why.startswith("not judged: a main compound has no KEGG id")  # not go-listed
    pw.reactions[1].evidence = _pw("x y".split(), ("x", "y", True)).reactions[0].evidence + [Evidence("db", db="Rhea", accession="RHEA:1")]
    assert scope.mark(pw) == ["r2"]  # a bare Rhea record is no other proof


def test_nothing_to_join_is_judged_as_job_88_and_a_first_step_grounds_the_rest():
    pw = _pw("p q x y".split(), ("p", "q", True), ("x", "y", True), name="Omega metabolism and sigma transport")
    pw.run["links"] = {"r1": [_join("glycolysis")], "r2": []}
    assert scope.mark(pw) == [] and pw.reactions[0].why.startswith("not judged")
    pw.run["links"] = {"r1": [_join("subject", first=True)], "r2": []}
    assert scope.mark(pw) == ["r2"] and pw.reactions[0].why == "it is a first step and joins the subject"
    pw.reactions[0].status = "possible"  # a first step that is not solid grounds nothing
    assert scope.mark(pw) == []


def _step(a, b, joins, ident="RHEA:1"):
    return {"inputs": [{"name": a}], "outputs": [{"name": b}], "source": {"id": ident}, **joins}


def _loop(tmp_path, base, *replies, go=True):
    """The replies through the loop's own take and merge, as agent._loop runs them."""
    s = config.load(tmp_path / "none", environ={})
    pw = Pathway.from_dict(base.to_dict())
    tools = Tools(pw, None, s)
    tools.seen = Seen(lines={"RHEA:1": "x"}, parts={"RHEA:1": ["a", "b", "d", "e", "x", "y"]})
    tools.proven = {"RHEA:1"} if go else set()
    items, keys, st = [], {}, dict.fromkeys("turns steps_proposed stated filled possible demoted_k4".split(), 0)
    for reply in replies:
        empty = all(r.status == "possible" for r in pw.reactions)
        for raw in reply:
            agent._take(base, raw, tools, items, keys, st, tmp_path / "log", s)
        for j in (j for x, _, _ in items for j in x.joins):
            j.setdefault("first", empty and j["to"] == "subject")
        agent._merge(pw, base, items, tools, [], tmp_path, st, s)
    return pw


@pytest.mark.parametrize("joins", [
    "step r1", "r1:", 1, ["r1"], "r1", None, {}, {"step": "R1"}, {"step": "r1", "compound": {"name": "a"}},
    {"step": "r1", "compound": "L-Alpha acid"}, {"step": "subject"}, [{"step": None}, "x"]])
def test_however_the_model_writes_the_join_a_true_step_holds(tmp_path, joins):
    base = _pw("a omega".split(), ("a", "omega", False))
    pw = _loop(tmp_path, base, [_step("b", "a", {"joins": joins}), _step("d", "b", {})])
    assert [r.status for r in pw.reactions] == ["filled"] * 3
    assert set(pw.run["links"]) == {"r2", "r3"}


def test_an_empty_file_never_ends_empty(tmp_path):
    base = _pw("a omega".split(), name="Omega metabolism and sigma transport")
    for joins in ({"joins": None}, {"joins": {"step": "Omega metabolism"}}):
        pw = _loop(tmp_path, base, [_step("b", "a", joins), _step("x", "y", joins)])
        assert [r.status for r in pw.reactions] == ["filled", "filled"]
    pw = _loop(tmp_path, base, [_step("b", "a", {"joins": {"step": "subject"}})], [_step("x", "y", {"joins": {"step": "subject"}})])
    assert [r.status for r in pw.reactions] == ["filled", "possible"]  # "subject" no longer holds once the file has a solid step
    assert Pathway.load(tmp_path / "pathway.json").run["links"] == pw.run["links"]


def test_only_an_id_the_go_tool_listed_is_held_to_the_link(tmp_path):
    base = _pw("a omega".split(), ("a", "omega", False))
    reply = [_step("x", "y", {"joins": {"step": "r1"}})]
    assert [r.status for r in _loop(tmp_path, base, reply).reactions] == ["filled", "possible"]
    assert [r.status for r in _loop(tmp_path, base, reply, go=False).reactions] == ["filled", "filled"]


def test_long_fields_are_cut_and_a_reply_of_the_old_form_has_none():
    st, _ = step_from(_step("b", "a", {"joins": {"step": "r" * 900, "compound": "c" * 900, "why": "w" * 900}}))
    assert [len(st.joins[0][k]) for k in ("to", "via", "why")] == [80, 80, 200]
    assert step_from(_step("b", "a", {}))[0].joins == []
