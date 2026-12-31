"""Job 412: the paragraph split, the step touch and the plain score of the paper checker, on literal input."""
from t2pw_slim.inputs.check import paragraphs, plain_score, steps_of, touched

PW = {"compounds": [{"id": "c1", "name": "Homogentisate", "synonyms": ["homogentisic acid"]},
                    {"id": "c2", "name": "2-methyl-6-phytyl-1,4-benzoquinol", "synonyms": []},
                    {"id": "c3", "name": "ATP", "synonyms": [], "side": True},
                    {"id": "c4", "name": "Phytyl diphosphate", "synonyms": []}],
      "proteins": [{"id": "p1", "name": "homogentisate phytyltransferase"}],
      "reactions": [{"id": "R1", "inputs": [{"ref": "c1"}, {"ref": "c4"}], "outputs": [{"ref": "c2"}, {"ref": "c3"}], "enzymes": ["p1"],
                     "evidence": [{"kind": "db"}]},
                    {"id": "R2", "inputs": [{"ref": "c1"}], "outputs": [{"ref": "c4"}], "enzymes": [], "evidence": [{"kind": "paper"}]},
                    {"id": "R3", "inputs": [{"ref": "c1"}], "outputs": [{"ref": "c4"}], "enzymes": [], "scope": "neighbour",
                     "evidence": [{"kind": "db"}]}]}
TEXT = ("## Results\n"
        "Homogentisic acid is prenylated with phytyl diphosphate to give 2-methyl-6-phytyl-1,4-benzoquinol in the plastid.\n"
        "short line\n"
        "Homogentisate was measured in leaves and phytyl diphosphate in seeds, in two separate experiments here.\n"
        "Nothing about the compounds is said in this long paragraph of unrelated text about growth conditions.")


def test_steps_keep_only_database_steps_and_all_names():
    steps = steps_of(PW)
    assert [s["rid"] for s in steps] == ["R1"]  # R2 has no database evidence, R3 is a neighbour step
    assert "homogentisic acid" in steps[0]["left"] and "ATP" not in steps[0]["right"]  # a side compound is no main molecule
    assert steps[0]["enz"] == ["homogentisate phytyltransferase"]


def test_paragraphs_drop_headings_and_short_lines():
    assert len(paragraphs(TEXT)) == 3


def test_touch_needs_left_and_right_whole_words_in_one_paragraph():
    steps = steps_of(PW)
    assert touched("Homogentisic acid gives 2-methyl-6-phytyl-1,4-benzoquinol, a long enough line here.", steps) == [0]
    assert touched("Only homogentisate is named in this paragraph, which is long enough to count.", steps) == []
    assert touched("Homogentisates and 2-methyl-6-phytyl-1,4-benzoquinols, not whole words, in a long line.", steps) == []


def test_score_counts_different_steps_not_hits():
    steps = steps_of(PW)
    n, hits = plain_score(TEXT + "\n" + TEXT.split("\n")[1], steps)
    assert n == 1 and len(hits) == 2  # the same step in two paragraphs scores once
    assert plain_score("", steps) == (0, [])


def test_choose_rejected_paper_keeps_today_place_and_unjudged_needs_a_step():
    from t2pw_slim.inputs.check import choose
    from t2pw_slim.inputs.search import Candidate
    mk = lambda p, plain, checked, st=True: Candidate(pmid=p, organism_score=1.0, plain=plain, checked=checked, states_steps=st)  # noqa: E731
    pool = [mk("a", 0, 0), mk("b", 9, 0), mk("c", 3, 2), mk("d", 5, 2), mk("e", 4, 1, None), mk("f", 8, 0, None)]
    # b has a big plain score but the model rejected it: it keeps its place after the checked ones; f is unjudged and unaccepted: out
    assert [c.pmid for c in choose(pool, 5)] == ["d", "c", "e", "a", "b"]
    assert choose([mk("f", 8, 0, None)], 3) == []
