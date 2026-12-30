"""Job 281: each way of spoiling a small pathway fails its own mark (tests/set/marks.py). Literal inputs, no mocks."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "set"))
import marks as M  # noqa: E402

CHAIN = ["ornithol", "citrulol", "arginol", "creatol"]  # made-up molecules, one straight line to the title's
GOLD = {"organism": "Homo sapiens", "steps": [{"inputs": [a], "outputs": [b], "enzymes": [f"{b} synthase"]}
                                              for a, b in zip(CHAIN, CHAIN[1:])]}


def step(k, a, b, enzymes):
    return {"id": f"r{k}", "status": "stated", "inputs": [{"ref": a}], "outputs": [{"ref": b}], "enzymes": enzymes,
            "evidence": [{"kind": "paper", "quote": f"{a} is converted to {b}."}]}


def clean():
    return {"name": "Creatol biosynthesis", "organism": "Homo sapiens",
            "compounds": [{"id": n, "name": n} for n in CHAIN],
            "proteins": [{"id": f"p{k}", "name": f"{b} synthase, mitochondrial"} for k, b in enumerate(CHAIN[1:])],
            "reactions": [step(k, a, b, [f"p{k}"]) for k, (a, b) in enumerate(zip(CHAIN, CHAIN[1:]))]}


def verdicts(pw, gold=GOLD):
    return [v for v, _ in M.card(pw, gold).values()]


def failed(pw):
    return [k + 1 for k, v in enumerate(verdicts(pw)) if v == "fail"]


def test_clean_passes_every_mark():
    assert verdicts(clean()) == ["pass"] * 9


def test_swapped_enzymes():
    assert failed({**clean(), "proteins": [{"id": f"p{k}", "name": "albumin"} for k in range(3)]}) == [3]


def test_an_ec_number_for_a_name_is_an_unknown_enzyme():
    pw = {**clean(), "proteins": [{"id": f"p{k}", "name": "EC 1.1.1.1"} for k in range(3)]}
    assert verdicts(pw)[2] == "not judged"


def test_wrong_organism():
    assert failed({**clean(), "organism": "Escherichia coli"}) == [4]


def test_every_step_twice_but_nad_and_nadp_are_two_steps():
    pw = clean()
    assert failed({**pw, "reactions": pw["reactions"] + [{**r, "id": r["id"] + "b"} for r in pw["reactions"]]}) == [5]
    pw["compounds"] += [{"id": n, "name": n} for n in ("NAD", "NADP")]
    first = pw["reactions"][0]
    with_ = lambda rid, n: {**first, "id": rid, "inputs": first["inputs"] + [{"ref": n}]}  # noqa: E731
    pw["reactions"] = [with_("r0", "NAD"), with_("r9", "NADP"), *pw["reactions"][1:]]
    assert 5 not in failed(pw)


def test_junk_steps():
    pw = clean()
    pw["compounds"] += [{"id": f"j{k}", "name": f"junk{k}"} for k in range(18)]
    pw["reactions"] += [step(10 + k, f"j{2 * k}", f"j{2 * k + 1}", []) for k in range(9)]
    assert failed(pw) == [7, 8, 9]  # the junk has no source either


def test_title_step_left_out():
    pw = clean()
    assert failed({**pw, "reactions": pw["reactions"][:-1]}) == [1, 2]
    assert failed({**pw, "reactions": pw["reactions"][:-1], "compounds": pw["compounds"][:-1]}) == [1, 2]  # molecule gone too


def test_every_step_reversed():
    pw = clean()
    pw["reactions"] = [{**r, "inputs": r["outputs"], "outputs": r["inputs"]} for r in pw["reactions"]]
    assert 6 in failed(pw)
    assert 6 not in failed({**pw, "reactions": [{**r, "reversible": True} for r in pw["reactions"]]})


def test_a_step_without_a_source_and_a_record_not_read():
    pw = clean()
    pw["reactions"][0]["evidence"] = []
    assert failed(pw) == [8]
    pw["reactions"][0]["evidence"] = [{"kind": "db", "db": "KEGG", "accession": "R00000"}]
    assert verdicts(pw)[7] == "not judged"


def test_no_run_is_called_a_pass_overall():
    one = {**clean(), "reactions": clean()["reactions"][-1:]}
    middle = clean()
    middle["compounds"][1] = {"id": CHAIN[1], "name": "wrongol"}
    for r in middle["reactions"]:
        r["evidence"] = []
    out = M.report([("one", one, GOLD, ""), ("middle", middle, GOLD, "")])
    assert [x for x in out if x.startswith(("one:", "middle:"))] == [x for x in out if x.endswith("half the gold steps found: no")]
    assert not [x for x in out if "every mark" in x or "all nine" in x or "overall" in x]
    assert "  3 right enzyme: pass (1 right, 0 wrong, 0 not known; 1 of 3 gold steps found) [warning: compares names only]" in out
    assert "  4 organism: pass 2, fail 0, not judged 0" in out


def test_the_title_reads_the_synonyms_of_the_file():
    pw = {**clean(), "name": "CRE biosynthesis"}
    assert verdicts(pw)[0] == "not judged"
    pw["compounds"][-1] = {"id": "creatol", "name": "creatol", "synonyms": ["CRE"]}
    assert verdicts(pw)[:2] == ["pass", "pass"]


def test_what_cannot_be_judged_is_no_pass():
    gold = {"steps": [{"inputs": g["inputs"], "outputs": g["outputs"], "enzymes": []} for g in GOLD["steps"]]}
    got = verdicts({**clean(), "name": "Urea cycle"}, gold)
    assert got[:4] == ["not judged"] * 4
    empty = verdicts({**clean(), "reactions": []})
    assert "pass" not in [empty[k] for k in (0, 1, 2, 4, 5, 7, 8)]
