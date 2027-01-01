"""Job 430: the scoring pass and the pair report of tests/set/backed_pass.py, on literal inputs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "set"))
import backed as B  # noqa: E402
import backed_pass as P  # noqa: E402
from t2pw_slim.lookup.cache import Cache, CachedFetcher, request_key  # noqa: E402


def step(text, a="pass", b="pass", c="pass", ev=()):
    return {"id": "r", "text": text, "a": a, "b": b, "c": c, "evidence": list(ev)}


def test_a_share_is_never_printed_without_its_unjudgeable_count():
    t = B.tally([step("x -> y"), step("y -> z", a="cannot"), step("z -> w", b="fail"), step("w -> v", c="cannot")])
    s = B.line(t)
    assert s.startswith("BACKED 1/2 (50%), unjudgeable 2, solid 4;")
    assert "unjudgeable 0" in B.line(B.tally([]))  # even an empty row shows both figures


def test_a_frozen_cache_answers_from_disk_counts_a_miss_and_stores_nothing(tmp_path):
    http = str(tmp_path / "http")
    Cache(http).put(request_key("text", "https://x/a", None), "https://x/a", None, "answer", "2026-01-01")
    fz, off = P.Frozen(http), P.Offline()
    f = CachedFetcher(off, fz, P.FROZEN_DAY)
    assert f.get_text("https://x/a") == "answer"
    assert f.get_text("https://x/b") is None and f.get_text("https://x/b", {"q": "1"}) is None
    assert off.take() == {"https://x/b", "https://x/b?q=1"}
    reads = fz.take()
    assert list(reads) == [request_key("text", "https://x/a", None)] and fz.take() == {}
    assert f.get_text("https://x/b") is None and off.take() == {"https://x/b"}  # a miss is not remembered as an answer
    assert not (tmp_path / "http" / request_key("text", "https://x/b", None)[:2]).exists()
    assert P.digest(reads) == P.digest(dict(reads)) != P.digest({**reads, "k": "v"})


def test_an_old_not_found_stays_an_answer_in_a_frozen_pass(tmp_path):
    http = str(tmp_path / "http")
    Cache(http).put(request_key("text", "https://x/n", None), "https://x/n", None, None, "2020-01-01")
    off = P.Offline()
    assert CachedFetcher(off, P.Frozen(http), P.FROZEN_DAY).get_text("https://x/n") is None
    assert off.take() == set()


def test_steps_match_by_records_and_compounds_not_by_name_alone():
    base = [step("ATP + D-glucose -> ADP + glucose 6-phosphate", ev=["KEGG R00299"]), step("a -> b", ev=["KEGG R1"])]
    fix = [step("glucose 6-phosphate + ADP -> D-glucose + ATP", ev=["KEGG R00299"]), step("a -> c", ev=["KEGG R1"]),
           step("m -> n", ev=["paper 1 quote"])]
    pairs, gone, new = P.match_steps(base, fix)
    assert len(pairs) == 2 and gone == [] and [s["text"] for s in new] == ["m -> n"]  # reversed and a shared record are the same step
    lost, added, gained = P.change([step("p -> q", ev=["KEGG R9"]), step("s -> t")], [step("s -> t", b="fail"), step("u -> v")])
    assert [b["text"] for b, f in lost] == ["p -> q", "s -> t"] and lost[0][1] is None and lost[1][1]["b"] == "fail"
    assert [s["text"] for s in added] == ["u -> v"] and gained == []


def test_a_pair_whose_base_made_live_model_calls_is_not_a_cache_replay_pair():
    one = {"rows": {"501": [step("a -> b")]}, "live": 0, "total": B.tally([step("a -> b")])}
    two = {"rows": {"501": []}, "live": 3, "total": B.tally([])}
    text = "\n".join(P.pair_report(B, "p", one, two))
    assert "NOT A CACHE-REPLAY PAIR" not in text and "501 LOST backed: a -> b" in text and "backed 1 -> 0 (-1)" in text
    assert "NOT A CACHE-REPLAY PAIR" in "\n".join(P.pair_report(B, "p", two, one))


def test_a_lost_solid_step_that_was_never_backed_is_listed_too():
    one = {"rows": {"9": [step("a -> b", b="fail")]}, "live": 0, "total": B.tally([step("a -> b", b="fail")])}
    two = {"rows": {"9": []}, "live": 0, "total": B.tally([])}
    assert "9 LOST unbacked solid: a -> b" in "\n".join(P.pair_report(B, "p", one, two))


def test_a_hold_pair_prints_totals_only_never_a_row_or_step():
    one = {"rows": {"9": [step("a -> b")]}, "live": 0, "total": B.tally([step("a -> b")])}
    two = {"rows": {"9": [step("c -> d")]}, "live": 0, "total": B.tally([step("c -> d")])}
    text = "\n".join(P.pair_report(B, "p", one, two, steps=False))
    assert "backed 1 -> 1" in text and "a -> b" not in text and "c -> d" not in text and "ADDED" not in text
    assert "ADDED solid: c -> d" in "\n".join(P.pair_report(B, "p", one, two))
