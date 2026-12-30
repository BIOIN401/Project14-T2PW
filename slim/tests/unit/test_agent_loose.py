"""Job 152: the loose ends of the file, searched once by code when the loop first stops. Literal inputs, no network, no model."""
from t2pw_slim import config
from t2pw_slim.llm import agent
from t2pw_slim.llm.agent_ground import Seen
from t2pw_slim.llm.agent_loose import LABEL, MAX_CHARS, loose_ends, offer
from t2pw_slim.llm.agent_pick import pick_up
from t2pw_slim.llm.agent_tools import Tools
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction


def _pw():
    pw = Pathway(name="Taurine", organism="Homo sapiens")
    pw.compounds = [Compound("c1", "Cysteine"), Compound("c2", "Hypotaurine"), Compound("c3", "Taurine"), Compound("c4", "Sulfinate"),
                    Compound("c5", "[carrier]"), Compound("c6", "Alanine")]
    ev = [Evidence(kind="common_sense")]
    pw.reactions = [Reaction("r1", [Participant("c1")], [Participant("c2")], status="stated", evidence=ev),
                    Reaction("r2", [Participant("c4"), Participant("c5")], [Participant("c3")], status="stated", evidence=ev),
                    Reaction("r3", [Participant("c6")], [Participant("c4")], status="possible", evidence=ev)]
    return pw


def test_loose_ends_are_unmade_then_unused_main_compounds():
    assert [c.name for c in loose_ends(_pw())] == ["Sulfinate", "Hypotaurine"]  # the start (Cysteine), the target and a bracketed carrier are not


def test_a_failed_lookup_costs_the_loose_end_and_the_search_runs_once():
    pw, history = _pw(), []
    st = {"cap": 5, "calls": 1, "turns": 3}
    tools = Tools(pw, None, config.load(None, environ={}))  # no fetcher: every KEGG call fails
    assert not offer(pw, tools, st, set(), history, lambda rec: None) and history == []
    assert st["calls"] == 3 and st["loose"] == 3  # one call per loose end, whatever came back
    assert not offer(pw, tools, st, set(), history, lambda rec: None) and st["calls"] == 3  # never twice


def test_no_calls_left_no_search():
    st = {"cap": 2, "calls": 2, "turns": 4}
    assert not offer(_pw(), Tools(_pw(), None, config.load(None, environ={})), st, set(), [], lambda rec: None) and "loose" not in st


def test_an_offered_reaction_is_not_picked_up_for_the_model():
    line = "R12959 | x | Hypotaurine + Oxygen <=> Taurine + H2O | EC 1.14.13.8"
    seen = Seen(lines={"R12959": line}, sides={"R12959": (["Hypotaurine", "Oxygen"], ["Taurine", "H2O"])})
    pw = _pw()
    pw.reactions[0].status = "stated"
    assert len(pick_up(pw, seen, [])) == 1 and pick_up(pw, seen, [], {"R12959"}) == []


def test_the_added_result_is_shown_whole_to_the_next_turn():
    text = "Before you finish: " + "x" * MAX_CHARS
    shown = agent._user([("a", "y" * 900), ("b", "z"), (LABEL, text)])
    assert text in shown and "y" * 900 not in shown


def test_the_paperless_loop_call_binds_to_loop():  # agent_free calls _loop with 11 arguments
    import inspect
    inspect.signature(agent._loop).bind(*range(11))
