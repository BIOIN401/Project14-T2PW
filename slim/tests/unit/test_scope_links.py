"""Job 92: the model's link for a database step of the search loop, on literal pathways and replies; no network."""
from t2pw_slim import config
from t2pw_slim.build import scope
from t2pw_slim.llm import agent
from t2pw_slim.llm.agent_ground import Seen
from t2pw_slim.llm.agent_tools import Tools
from t2pw_slim.llm.schema import step_from
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction


def _pw(names, *steps, name="omega biosynthesis"):
    """steps: (input, output, from the loop)."""
    pw = Pathway(name=name, organism="Homo sapiens")
    pw.compounds = [Compound(f"c{i}", n) for i, n in enumerate(names, 1)]
    ids = {c.name: c.id for c in pw.compounds}
    for i, (a, b, loop) in enumerate(steps, 1):
        note = "Rhea reaction RHEA:1, found by the search loop: x" if loop else "a frame step"
        pw.reactions.append(Reaction(f"r{i}", [Participant(ids[a])], [Participant(ids[b])], status="filled",
                                     evidence=[Evidence("db", db="Rhea", accession="RHEA:1", note=note)]))
    return pw


def _link(to, via, why="", first=False):
    return {"to": to, "via": via, "why": why, "first": first}


def test_a_true_link_keeps_the_step_and_shows_the_models_words():
    pw = _pw("a omega b".split(), ("a", "omega", False), ("b", "a", True))
    pw.run["links"] = {"r2": [_link("r1", "A", "it makes the precursor")]}
    assert scope.mark(pw) == []
    assert pw.reactions[1].why == 'it joins step r1 through a; the model\'s own words: "it makes the precursor"'


def test_no_link_a_false_compound_or_a_step_that_is_not_there_stays_possible():
    for link in ([], [_link("r1", "b")], [_link("r9", "a")], [_link("subject", "a")], [_link("r2", "b")]):
        pw = _pw("a omega b".split(), ("a", "omega", False), ("b", "a", True))
        pw.run["links"] = {"r2": link}
        assert scope.mark(pw) == ["r2"], link
        assert pw.reactions[1].why.startswith("no link") and pw.reactions[0].status == "filled"


def test_two_new_steps_count_from_the_grounded_one_and_a_circle_counts_for_nothing():
    pw = _pw("a omega b d".split(), ("d", "b", True), ("b", "a", True), ("a", "omega", False))
    pw.run["links"] = {"r1": [_link("r2", "b")], "r2": [_link("r3", "a")]}
    assert scope.mark(pw) == [] and pw.reactions[0].why == "it joins step r2 through b"
    pw.run["links"] = {"r1": [_link("r2", "b")], "r2": [_link("r1", "b")]}
    assert scope.mark(pw) == ["r1", "r2"]


def test_a_hub_is_no_link_a_frame_step_needs_none_and_a_paper_quote_lifts_the_rule():
    pw = _pw("a omega h x y z w".split(), ("a", "omega", False), *[("h", n, False) for n in "a x y z w".split()], ("h", "x", True))
    pw.run["links"] = {"r7": [_link("r2", "h")]}
    assert scope.mark(pw) == ["r7"]
    pw.reactions[6].evidence.append(Evidence("paper", paper="PMID:1", quote="h gives x"))
    assert scope.mark(pw) == []


def test_the_subject_and_a_first_step_of_an_empty_file():
    pw = _pw("a omega b".split(), ("a", "omega", True), ("b", "a", True))
    pw.run["links"] = {"r1": [], "r2": [_link("r1", "a")]}
    assert scope.mark(pw) == [] and pw.reactions[0].why.endswith("the pathway's subject")
    pw = _pw("p q".split(), ("p", "q", True), name="Omega metabolism and sigma transport")  # no subject compound in the file
    pw.run["links"] = {"r1": [_link("subject", "p", first=True)]}
    assert scope.mark(pw) == [] and pw.reactions[0].why == "it is a first step and joins the subject"


def test_a_step_joined_after_the_lookups_keeps_its_link():
    pw = _pw("a omega b".split(), ("a", "omega", False), ("b", "a", True))
    pw.run["links"] = {"r2": [_link("r4", "a")]}
    pw.run["rejoined"] = [{"kept": "r1", "joined": "r4"}]
    assert scope.mark(pw) == []


def _step(a, b, to, via, ident="RHEA:1"):
    return {"inputs": [{"name": a}], "outputs": [{"name": b}], "source": {"id": ident}, "joins": {"step": to, "compound": via, "why": "w"}}


def test_parse_and_a_reply_of_the_old_form():
    st, _ = step_from(_step("b", "a", "R3", "a"))
    assert st.joins == [{"to": "r3", "via": "a", "why": "w"}]
    st, _ = step_from({"inputs": ["b"], "outputs": ["a"], "joins": None})
    assert st.joins == [{"to": "", "via": "", "why": ""}]
    assert step_from({"inputs": ["b"], "outputs": ["a"]})[0].joins == []


def test_links_through_the_loops_own_merge(tmp_path):
    """Reply 1 names the second step of the same reply and a base step; reply 2 names a step the loop itself added."""
    s = config.load(tmp_path / "none", environ={})
    base = _pw("a omega".split(), ("a", "omega", False))
    pw = Pathway.from_dict(base.to_dict())
    tools = Tools(pw, None, s)
    tools.seen = Seen(lines={"RHEA:1": "x"}, parts={"RHEA:1": ["a", "b", "d", "e", "x", "y"]})
    items, keys, st = [], {}, dict.fromkeys("turns steps_proposed stated filled possible demoted_k4".split(), 0)
    say = lambda raw: agent._anchor(base, items, [agent._take(base, x, tools, items, keys, st, tmp_path / "log", s) for x in raw],  # noqa: E731
                                    all(r.status == "possible" for r in pw.reactions))
    merge = lambda: agent._merge(pw, base, items, tools, [], tmp_path, st, s)  # noqa: E731
    say([_step("d", "b", "new 2", "b"), _step("b", "a", "r1", "a"), _step("x", "y", "r1", "a")])
    merge()
    assert [(r.status, r.why.split(";")[0]) for r in pw.reactions[1:3]] == [
        ("filled", "it joins step r3 through b"), ("filled", "it joins step r1 through a")]
    assert pw.reactions[3].status == "possible"
    say([_step("e", "d", "r2", "d")])
    merge()
    assert pw.reactions[4].status == "filled" and pw.reactions[4].why.startswith("it joins step r2 through d")
    say([_step("x", "y", "r5", "y")])  # still no shared compound: the repeat adds a link that does not hold
    merge()
    assert pw.reactions[3].status == "possible" and len(pw.run["links"]["r4"]) == 2
    assert Pathway.load(tmp_path / "pathway.json").run["links"] == pw.run["links"]
