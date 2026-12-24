"""The pure parts of tests/set/dbcheck.py and tests/set/models.py, on literal inputs."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "set"))
import dbcheck as D  # noqa: E402
import models as M  # noqa: E402

GLN, GLU, ALA = ({"name": n} for n in ("L-glutamine", "L-glutamate", "L-alanine"))


def index(*ways):
    sides = [[D.keys_of(["L-glutamine"]), D.keys_of(["H2O"])], [D.keys_of(["L-glutamate"]), D.keys_of(["NH4(+)"])]]
    return D.by_compound([{"id": "RHEA:15889", "genes": ["GLS"], "sides": sides, "ways": set(ways)}])


def k(c):
    return [D.compound_keys(c)]


def test_uniprot_finds_the_step_either_way_and_knows_when_it_runs_against_the_enzyme():
    hit, against = D.at_uniprot(index(False), k(GLN), k(GLU))
    assert [r["id"] for r in hit] == ["RHEA:15889"] and not against
    assert D.at_uniprot(index(False), k(GLU), k(GLN))[1]  # the enzyme runs left to right only
    assert D.at_uniprot(index(True), k(GLN), k(GLU))[1]  # right to left only
    for ways in ((None,), (False, True), (False, None)):  # nothing said, or not one voice
        assert not D.at_uniprot(index(*ways), k(GLU), k(GLN))[1]
    assert D.at_uniprot(index(False), k(ALA), k(GLU)) == ([], False)


def test_a_failed_run_counts_as_nothing_found_and_undecided_steps_count_nowhere():
    n = Counter({"supported": 3, "neighbour": 1, "unrelated": 1, "undecided": 9})
    assert M.right(n) == (4, 5)
    run = lambda m, key, found, n=Counter(), why="": {"model": m, "round": "1", "key": key, "of": 10, "found": found, "n": n, "why": why}  # noqa: E731
    runs = [run("a", "x", 6, n), run("a", "y", 4, n), run("b", "x", 2, n), run("b", "y", 0, why="incomplete run")]
    assert M.difference(runs[:2], runs[2:])["known steps found"][0] == 40
    text = M.report(runs)
    assert "| b | all | 2 | 1 | 2/20 (10%) | 4/5 (80%) |" in text and "| y | 10 | 4 | 0x |" in text
