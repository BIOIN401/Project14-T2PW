"""Job 215: the check on the model's main route, and the description told along it. Literal inputs only."""
import importlib

from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction
from t2pw_slim.out.drawing import to_drawing_model
from t2pw_slim.out.describe import describe
from t2pw_slim.out.describe_terms import _Text
from t2pw_slim.out.route import check

render = importlib.import_module("t2pw_slim.vendor.diagram.render")


def _pw(steps, both=()):
    pw = Pathway(name="Dee biosynthesis", organism="Testus")
    pw.compounds = [Compound(id=n, name=n) for n in sorted({n for s in steps for n in s[0] + s[1]})]
    pw.reactions = [Reaction(id=f"r{i}", inputs=[Participant(a) for a in a_], outputs=[Participant(b) for b in b_],
                             status="stated", reversible=f"r{i}" in both, evidence=[Evidence(kind="common_sense")])
                    for i, (a_, b_) in enumerate(steps, 1)]
    return pw


CHAIN = [(["Aye"], ["Bee"]), (["Bee"], ["Cee"]), (["Cee"], ["Dee"]), (["Bee"], ["Eff"]), (["Eff"], ["Gee"]), (["Gee"], ["Haich"])]


def _check(pw, answer):
    return check(_Text(pw), {r.id: r for r in pw.reactions}, answer)


def test_check_keeps_what_joins():
    pw = _pw(CHAIN)
    assert _check(pw, {"shape": "line", "routes": [["r1", "r2", "r3"]]}) == {"routes": [["r1", "r2", "r3"]], "shape": "line"}
    assert _check(pw, {"shape": "line", "routes": [["r1", "r9", "r2", "r3"]]})["routes"] == [["r2", "r3"]]  # unknown id
    assert _check(pw, {"shape": "line", "routes": [["r1", "r3", "r4", "r5", "r6"]]})["routes"] == [["r4", "r5", "r6"]]
    assert all(_check(pw, a) is None for a in (None, {}, {"routes": []}, {"routes": [[]]}, {"routes": "r1"}))


def test_check_closes_a_ring_or_opens_it_at_the_break():
    pw = _pw([(["Aye"], ["Bee"]), (["Bee"], ["Cee"]), (["Cee"], ["Aye"]), (["Zed"], ["Why"])])
    assert _check(pw, {"shape": "cycle", "routes": [["r1", "r2", "r3"]]}) == {"routes": [["r1", "r2", "r3"]], "shape": "cycle"}
    assert _check(pw, {"shape": "cycle", "routes": [["r2", "r3", "r4"]]}) == {"routes": [["r2", "r3"]], "shape": "line"}


def test_a_repeated_route_is_one_and_a_ring_is_said_only_of_rings():
    pw = _pw(CHAIN)
    assert _check(pw, {"shape": "line", "routes": [["r1", "r2"], ["r1", "r2"]]}) == {"routes": [["r1", "r2"]], "shape": "line"}
    pw = _pw(CHAIN[:3] + [(["Kay"], ["Ell"]), (["Ell"], ["Emm"]), (["Emm"], ["Kay"])])
    assert _check(pw, {"shape": "cycle", "routes": [["r1", "r2", "r3"], ["r4", "r5", "r6"]]})["shape"] == "line"


def test_the_description_follows_the_stored_route_and_tells_each_step_once():
    pw = _pw(CHAIN)
    before = describe(pw)
    assert "passes through Bee and Cee and ends in Dee." in before and "chosen by a model" not in before
    pw.run["main_route"] = {"routes": [["r4", "r5", "r6"]], "shape": "line", "from": "model"}
    text = describe(pw)
    assert "starts from Bee, passes through Eff and Gee and ends in Haich." in text and "chosen by a model" in text
    assert all(text.split("## Where it stops")[0].count(f"R{i})") == 1 for i in range(1, 7))
    pw.run["main_route"]["routes"] = [["r99"]]  # a step the file no longer has: read as without the field
    assert describe(pw) == before


def test_two_routes_a_ring_and_a_step_run_backwards():
    pw = _pw(CHAIN)
    pw.run["main_route"] = {"routes": [["r1", "r2", "r3"], ["r1", "r4", "r5"]], "shape": "line", "from": "model"}
    text = describe(pw)
    assert "has two main routes. The first starts from Aye" in text and "ends in Dee. The second starts from Aye" in text
    assert "The second route: " in text and "It shares R1 with the first route." in text
    ring = _pw([(["Aye"], ["Bee"]), (["Bee"], ["Cee"]), (["Cee"], ["Aye"])])
    ring.run["main_route"] = {"routes": [["r2", "r3", "r1"]], "shape": "cycle", "from": "model"}
    assert "goes round a loop that starts from Bee" in describe(ring)
    back = _pw([(["Bee"], ["Aye"]), (["Bee"], ["Cee"])], both={"r1"})
    back.run["main_route"] = {"routes": [["r1", "r2"]], "shape": "line", "from": "model"}
    assert "starts from Aye, passes through Bee and ends in Cee." in describe(back)


def test_the_marked_row_is_the_whole_route_or_is_not_called_the_main_chain():
    pw = _pw(CHAIN)

    def main_row(route):
        pw.run["main_route"] = {"routes": [route], "shape": "line", "from": "model"}
        m = render.build(to_drawing_model(pw))
        render.assign_layers(m)
        row, name = render.main_row(m)
        return [j.merged[0]["key"] for j in row], name

    assert main_row(["r1", "r4"]) == (["rxn_r1", "rxn_r4"], "main chain")
    longest = main_row([])
    assert len(longest[0]) == 4 and longest[1] == "main chain"  # no route: as before
    assert main_row(["r2", "r4"]) == (longest[0], "longest chain")  # two steps of one column cannot share the row
