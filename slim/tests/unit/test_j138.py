"""Job 138: one KEGG limit for the machine, a refusal is waited out, and one id of a cached batch is never asked twice.
Nothing is sent: every opener and call here is made up, and every state folder is the test's own."""
import json
import sys
from pathlib import Path

import pytest

from t2pw_slim.config import SHARED_DIR
from t2pw_slim.lookup.cache import Cache, CachedFetcher
from t2pw_slim.lookup.http import FetchError, Throttle, UrllibFetcher
from t2pw_slim.lookup.kegg_parse import batch, by_id
from t2pw_slim.lookup.limit import BUDGET, Gate
from t2pw_slim.lookup.quote_org import UNREACHED

HOST = "made-up.invalid"


class Time:
    def __init__(self):
        self.now = 100.0

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def gate(folder, t):
    return Gate(folder, {HOST: 0.5}, clock=t.clock, sleep=t.sleep)


def answers(t, *statuses):
    """A call that answers these statuses in turn (the last one for ever) and notes when it was made."""
    left, at = list(statuses), []

    def call():
        at.append(round(t.now, 2))
        return (left.pop(0) if len(left) > 1 else left[0]), {}, b"x"
    return call, at


def test_every_live_fetcher_is_behind_the_machine_limit_and_a_made_up_one_is_not():
    assert UrllibFetcher().throttle.gate.folder == str(SHARED_DIR / "limit")
    assert UrllibFetcher(Throttle(0)).throttle.gate is not None
    assert UrllibFetcher(opener=lambda u, h, t: (200, {}, b"")).throttle.gate is None


def test_the_pace_holds_over_two_gates(tmp_path):
    t = Time()
    call, at = answers(t, 200)
    for g in (gate(tmp_path, t), gate(tmp_path, t), gate(tmp_path, t)):
        g.send(HOST, call)
    assert at == [100.0, 100.5, 101.0]


def test_a_refusal_is_waited_out_with_doubling(tmp_path):
    t = Time()
    call, at = answers(t, 403, 403, 200)
    assert gate(tmp_path, t).send(HOST, call)[0] == 200
    assert at == [100.0, 130.0, 190.0]  # 30 s, then 60 s
    call, at = answers(t, 200)
    gate(tmp_path, t).send(HOST, call)
    assert at == [190.5]  # open again


def test_a_request_waiting_for_its_turn_is_not_sent_into_a_refusal(tmp_path):
    t = Time()
    refused, _ = answers(t, 403)
    other = gate(tmp_path, t)
    other.left = 0.0

    def sleep(seconds):  # another process is refused while this one waits for its turn
        if not other_said:
            other_said.append(other.send(HOST, refused))
        t.sleep(seconds)

    other_said: list = []
    call, at = answers(t, 200)
    gate(tmp_path, t).send(HOST, call)
    Gate(tmp_path, {HOST: 0.5}, clock=t.clock, sleep=sleep).send(HOST, call)
    assert at[0] == 100.0 and at[1] >= 130.0 and len(at) == 2


def test_another_process_holds_until_the_closed_time(tmp_path):
    t = Time()
    one = gate(tmp_path, t)
    one.left = 0.0  # it gives up at once and leaves the host closed
    call, at = answers(t, 403)
    assert one.send(HOST, call)[0] == 403 and at == [100.0]
    call, at = answers(t, 200)
    assert gate(tmp_path, t).send(HOST, call)[0] == 200 and at == [130.0]


def test_a_closed_time_from_before_a_restart_closes_again_on_the_next_refusal(tmp_path):
    (tmp_path / ("host_" + HOST)).write_bytes(b"900000 900200 240")  # the clock started again at 0
    t = Time()
    call, at = answers(t, 403)
    g = gate(tmp_path, t)
    assert g.send(HOST, call)[0] == 403 and at == [100.0, 130.0, 190.0, 310.0, 550.0] and BUDGET - g.left == 450.0


@pytest.mark.parametrize("saved", [b"0 900000 240", b"0 0 0", b"0 1 1e-9", b"not a state"])
def test_no_round_after_a_refusal_is_free_whatever_the_state_file_holds(tmp_path, saved):
    t = Time()
    g, sent = gate(tmp_path, t), []

    def call():
        assert len(sent) < 40, "asked again and again"
        sent.append(t.now)
        (tmp_path / ("host_" + HOST)).write_bytes(saved.ljust(96))  # the state is lost after every send
        return 403, {}, b""

    assert g.send(HOST, call)[0] == 403
    assert len(sent) <= BUDGET / 30 + 1 and all(b - a >= 30 for a, b in zip(sent, sent[1:]))


def test_a_slot_from_before_a_restart_costs_no_wait(tmp_path):
    (tmp_path / ("host_" + HOST)).write_bytes(b"690 0 0")
    t = Time()
    call, at = answers(t, 200)
    gate(tmp_path, t).send(HOST, call)
    assert at == [100.0]


def test_a_run_waits_at_most_its_budget_then_gets_the_403(tmp_path):
    t = Time()
    g = gate(tmp_path, t)
    call, at = answers(t, 403)
    assert g.send(HOST, call)[0] == 403
    assert at == [100.0, 130.0, 190.0, 310.0, 550.0] and BUDGET - g.left == 450.0
    assert g.send(HOST, call)[0] == 403 and len(at) == 5  # still closed: nothing is sent


def test_while_one_process_probes_the_others_send_nothing(tmp_path):
    t = Time()
    call, at = answers(t, 403)
    first = gate(tmp_path, t)
    first.left = 0.0
    first.send(HOST, call)
    t.now = 140.0  # the probe is due
    with first._locked("probe_" + HOST, 1) as mine:  # held as a probing process holds it
        assert mine is not None
        other = gate(tmp_path, t)
        other.left = 5.0
        assert other.send(HOST, call)[0] == 403 and at == [100.0]


def test_an_unusable_folder_sends_and_returns_the_403_at_once(tmp_path):
    (tmp_path / "file").write_text("x")
    t = Time()
    call, at = answers(t, 403)
    assert gate(tmp_path / "file", t).send(HOST, call)[0] == 403 and len(at) == 1


def test_the_opener_gates_only_its_hosts(tmp_path):
    t = Time()
    seen = []
    send = gate(tmp_path, t).opener(lambda url, headers, timeout: seen.append(t.now) or (200, {}, b""))
    for url in (f"https://{HOST}/a", f"https://{HOST}/b", "https://other.invalid/c"):
        send(url, {}, 1.0)
    assert seen == [100.0, 100.5, 100.5]


def test_the_fetcher_raises_a_true_text_and_records_kegg(tmp_path):
    t = Time()
    throttle = Throttle(0, clock=t.clock, sleep=t.sleep, folder=str(tmp_path))
    sent = []
    f = UrllibFetcher(throttle, opener=lambda u, h, w: sent.append(t.now) or (403, {}, b""))
    with pytest.raises(FetchError, match="was not reached") as e:
        f.get_text("https://rest.kegg.jp/get/rn:R00001")
    assert e.value.status == 403 and len(sent) == 5 and f.missed == {"KEGG"}


def test_europe_pmc_search_403_is_named_and_one_papers_full_text_is_not():
    f = UrllibFetcher(Throttle(0), opener=lambda u, h, t: (403, {}, b""))
    for path in ("PMC1/fullTextXML", "search?query=x"):
        with pytest.raises(FetchError):
            f.get_text("https://www.ebi.ac.uk/europepmc/webservices/rest/" + path)
        assert f.missed == ({"Europe PMC search"} if path.startswith("search") else set())


K = "https://rest.kegg.jp/"


def entry(rid):
    return f"ENTRY       {rid}                      Reaction\nNAME        {rid} name\n///\n"


class Kegg:
    """Answers get/ and link/ with one made-up entry or line per id, but none for ids ending in 9."""

    def __init__(self):
        self.asked = []

    def get_text(self, url, params=None):
        self.asked.append(url)
        op, ids = batch(url)
        ids = [x for x in ids if not x.endswith("9")]
        if op == "get":
            return "\n".join(entry(x.split(":")[1]) for x in ids) or None  # KEGG's blank line between entries
        return "".join(f"{x}\tto:{x}\n" for x in ids) or "\n"


@pytest.mark.parametrize("folder", [False, True])
@pytest.mark.parametrize("op", ["get", "link/ko"])
def test_only_the_missing_ids_are_asked(tmp_path, folder, op):
    inner = Kegg()
    f = CachedFetcher(inner, Cache(str(tmp_path) if folder else None), "2026-12-23")

    def url(*ids):
        return K + op + "/" + "+".join("rn:R0000" + i for i in ids)

    f.get_text(url("1", "2", "9"))
    if folder:  # another run on the same cache: the index is built from the files
        f = CachedFetcher(inner, Cache(str(tmp_path)), "2026-12-24")
    got = f.get_text(url("2", "3", "9", "1"))
    assert inner.asked == [url("1", "2", "9"), url("3")]
    direct = CachedFetcher(Kegg(), Cache(None), "d").get_text(url("2", "3", "9", "1"))
    assert got.split() == direct.split()  # the same lines in the same order; only the blank lines move
    assert f.get_text(url("3", "1")) and len(inner.asked) == 2 and f.dates[-1] == "2026-12-23"
    if folder:  # a later batch is added to the index that now exists
        f.get_text(url("4"))
        CachedFetcher(inner, Cache(str(tmp_path)), "d").get_text(url("4", "2"))
        assert len(inner.asked) == 3 and not list(tmp_path.rglob("*.tmp"))


@pytest.mark.parametrize("url,want", [
    ("get/M00001", ("get", ["md:M00001"])), ("get/ec:1.1.1.1+ec:2.-.-.-", ("get", ["ec:1.1.1.1", "ec:2.-.-.-"])),
    ("get/rn00340/kgml", None), ("link/module/map00340", None), ("find/compound/x", None), ("list/pathway", None),
    ("link/hsa/ec:1.1.1.1", ("link/hsa", ["ec:1.1.1.1"]))])
def test_which_urls_are_cut_up_by_id(url, want):
    assert batch(K + url) == want


def test_an_answer_that_is_not_about_the_ids_is_not_cut_up():
    assert by_id("get", ["rn:R00001"], "<html>busy</html>") is None
    assert by_id("link/ko", ["rn:R00001"], "rn:R00002\tko:K00001\n") is None
    assert by_id("get", ["ec:1.1.1.1"], "ENTRY       EC 1.1.1.1                 Enzyme\n///\n")["ec:1.1.1.1"]


def test_the_second_look_takes_what_another_process_fetched(tmp_path):
    sent = []
    url = "https://host.invalid/a"

    class Late(Throttle):  # another process stores the answer while this one waits for its turn
        def wait(self, host):
            other = UrllibFetcher(Throttle(0), opener=lambda u, h, t: (200, {}, b"theirs"))
            CachedFetcher(other, Cache(str(tmp_path)), "d").get_text(url)
            return super().wait(host)

    inner = UrllibFetcher(Late(0), opener=lambda u, h, t: sent.append(u) or (200, {}, b"mine"))
    f = CachedFetcher(inner, Cache(str(tmp_path)), "2026-12-23")
    assert f.get_text(url) == "theirs" and not sent and (f.requests, f.hits) == (0, 1)


def test_a_run_whose_kegg_stayed_shut_is_not_scored(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "set"))
    import backed

    def why(message, status="ok"):
        (tmp_path / "summary.json").write_text(json.dumps({"status": status, "message": message}), encoding="utf-8")
        return backed.unscored(tmp_path)

    assert why(f"finished. {UNREACHED} (KEGG, Rhea), so a step") == backed.SHUT == "NOT SCORED: KEGG was not reached"
    assert why(f"finished. {UNREACHED} (Rhea), so a step that KEGG has") == ""
    assert why("x", "incomplete") == "incomplete run"

    def noted(text):  # an older tree writes no end line, only the note
        (tmp_path / "pathway.json").write_text(json.dumps({"notes": [{"text": text}]}), encoding="utf-8")
        return why("finished")

    for text in ("KEGG frame: KEGG could not be reached (HTTP 403), so no step was taken from it.",
                 "KEGG check: KEGG modules could not be searched from the pathway's compounds (x).",
                 "Quote organism check: a lookup failed (HTTP 403 for https://rest.kegg.jp/find/genome/x), so this quoted step was not checked."):
        assert noted(text) == backed.SHUT, text
    for text in ("UniProt could not be reached (not asked in a replay), so those KEGG steps are only possible.",
                 "Europe PMC could not be reached (x)", "KEGG frame: the search for open papers failed (x), so the steps cite KEGG only."):
        assert noted(text) == "", text
