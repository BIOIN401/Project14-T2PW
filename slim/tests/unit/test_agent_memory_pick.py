"""Job 40: the loop's memory of its calls, and the K4 grounding change.
Pure functions on literal inputs: no network, no model, no fakes."""
from t2pw_slim.llm.agent_ground import Seen, ground
from t2pw_slim.llm.agent_memory import Memory, is_empty, key_of
from t2pw_slim.llm.schema import step_from


def test_same_call_retyped_is_the_same_key():
    assert key_of("kegg", {"q": " Hsa00190 "}) == key_of("kegg", {"query": "hsa00190", "why": "again"})
    assert key_of("kegg", {"q": "a"}) != key_of("rhea", {"q": "a"})
    assert key_of("read_paper", {"pmid": "1", "focus": "x"}) != key_of("read_paper", {"pmid": "1", "focus": "y"})


def test_repeat_answer_names_the_earlier_call_and_text():
    m = Memory()
    k = key_of("kegg", {"q": "urea"})
    assert not m.seen_before(k)
    m.remember(k, 3, "(no result)")
    m.remember(k, 9, "later")  # the first answer is kept
    assert m.seen_before(k) and "call 3" in m.again(k) and "(no result)" in m.again(k) and m.again(k).startswith("REPEAT")


def test_empty_answers():
    assert is_empty("(no result)", "") and is_empty("(no paper)", "") and is_empty("", "") and is_empty("x", "boom")
    assert not is_empty("R00001 | x", "")


def _step(ins, outs, certainty="stated"):
    s, why = step_from({"inputs": [{"name": n} for n in ins], "outputs": [{"name": n} for n in outs], "certainty": certainty})
    assert s is not None, why
    return s


LINE = "R12959 | hypotaurine oxidase | Hypotaurine + NADPH + H+ + Oxygen <=> Taurine + NADP+ + H2O | EC 1.14.13.8"
SEEN = Seen(lines={"R12959": LINE}, parts={"R12959": ["Hypotaurine", "Taurine"]})


def test_tool_returned_id_beats_the_models_possible():  # K4
    v = ground(_step(["Hypotaurine"], ["Taurine"], "possible"), {"id": "R12959"}, SEEN)
    assert v.status == "filled" and v.evidence[0].accession == "R12959"


def test_id_held_by_the_organism_keeps_the_kegg_evidence_not_common_sense():  # K4
    held = Seen(lines=SEEN.lines, parts=SEEN.parts, organism=lambda i: "hsa has no gene for EC 1.14.13.8")
    v = ground(_step(["Hypotaurine"], ["Taurine"]), {"id": "R12959"}, held)
    e = v.evidence[0]
    assert v.status == "possible" and v.tags == {"organism"} and e.kind == "db" and e.db == "KEGG" and e.accession == "R12959"
    assert e.note.startswith("KEGG reaction") and "only possible" not in e.note


def test_id_that_names_no_compound_of_the_step_is_still_common_sense():
    v = ground(_step(["Glucose"], ["Pyruvate"]), {"id": "R12959"}, SEEN)
    assert v.status == "possible" and v.evidence[0].kind == "common_sense"
