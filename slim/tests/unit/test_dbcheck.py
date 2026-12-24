"""The pure parts of tests/set/dbcheck.py and tests/set/models.py, on literal inputs."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "set"))
import backed as B  # noqa: E402
import dbcheck as D  # noqa: E402
import models as M  # noqa: E402


def entry(gene, name, *ways):
    return {"genes": [{"geneName": {"value": gene}}], "comments": [
        {"reaction": {"name": name, "reactionCrossReferences": [{"database": "Rhea", "id": "RHEA:1"}]},
         "physiologicalReactions": [{"directionType": w} for w in ws]} for ws in ways]}


def ask(entries, a, b):
    hit, against = D.at_uniprot(D.by_compound(D.merge(entries)), [D.handed([a])], [D.handed([b])])
    return len(hit), against


def test_a_step_is_backwards_only_when_uniprot_never_gives_its_way():
    glutaminase, on, back = "L-glutamine + H2O = L-glutamate + NH4(+)", ["left-to-right"], ["right-to-left"]
    assert ask([entry("GLS", glutaminase, on)], "L-glutamine", "L-glutamate") == (1, False)
    assert ask([entry("GLS", glutaminase, on)], "L-glutamate", "L-glutamine") == (1, True)
    assert ask([entry("GLS", glutaminase, back)], "L-glutamine", "L-glutamate") == (1, True)
    assert ask([entry("GLS", glutaminase, [])], "L-glutamate", "L-glutamine") == (1, False)
    assert ask([entry("GLS", glutaminase, on), entry("X", glutaminase, [])], "L-glutamate", "L-glutamine") == (1, False)
    # UniProt can list one reaction twice in one entry, once for each way
    assert ask([entry("FH", "(S)-malate = fumarate + H2O", on, back)], "fumarate", "(S)-malate") == (1, False)


def test_a_reaction_with_rheas_one_letter_acceptor_is_found():
    dada = "a D-alpha-amino acid + A + H2O = a 2-oxocarboxylate + AH2 + NH4(+)"
    ins, outs = ([D.handed([n]) for n in side] for side in (["a D-alpha-amino acid", "A"], ["a 2-oxocarboxylate", "AH2"]))
    assert len(D.at_uniprot(D.by_compound(D.merge([entry("dadA", dada, [])])), ins, outs)[0]) == 1
    assert not D.handed(["A"]) & D.handed(["AH2"]) and not D.handed([" "])


def test_the_uniprot_pathway_line_says_what_belongs_and_an_unknown_compound_proves_nothing():
    line = lambda x: {"commentType": "PATHWAY", "texts": [{"value": x}]}  # noqa: E731
    glpk, other = entry("glpK", "glycerol + ATP = sn-glycerol 3-phosphate + ADP", []), entry("x", "citrate = isocitrate", [])
    glpk["comments"].append(line("Polyol metabolism; glycerol degradation via glycerol kinase pathway; sn-glycerol 3-phosphate from glycerol: step 1/1"))
    other["comments"].append(line("Carbohydrate metabolism; tricarboxylic acid cycle"))
    other["comments"][0]["reaction"]["reactionCrossReferences"][0]["id"] = "RHEA:2"
    index = D.by_compound(D.merge([glpk, other]))
    ref = D.uniprot_reference("Glycerol Metabolism II", index)
    assert "glycerol" in ref and "citrate" not in ref and not ref & D.folded(["ATP", "ADP"])
    assert not D.uniprot_reference("Metabolism", index)
    assert D.words("Nucleotide Sugars Metabolism") == D.words("Nucleotide-sugar biosynthesis")
    assert D.words("1,6-Anhydro-N-acetylmuramic Acid Recycling") >= D.words("1,6-anhydro-N-acetylmuramate degradation")


def test_a_comma_inside_a_name_does_not_end_a_title():
    assert not B.about("1,6-Anhydro-N-acetylmuramic Acid Recycling", "1,2-Diphenyl substitution family")
    assert B.about("Shikimate Pathway", "Shikimate pathway, phosphoenolpyruvate + erythrose-4P => chorismate")


def test_the_hand_of_a_molecule_counts_and_its_ring_form_does_not():
    same = lambda a, b: bool(D.handed(a) & D.handed(b))  # noqa: E731
    assert not same(["D-lactate"], ["L-lactate"]) and not same(["(R)-lactate"], ["(S)-lactate"])
    assert same(["(S)-Lactate", "L-Lactate"], ["(S)-lactate"]) and same(["lactate"], ["D-lactate"])
    assert same(["alpha-D-Glucose"], ["D-glucose"]) and same(["L-Malic acid"], ["L-malate"])


def run(model, key, found, n=None, rnd="1", **kw):
    return {"model": model, "round": rnd, "key": key, "of": 10, "found": found, "n": n or Counter(), "failed": False, "why": "", **kw}


def test_a_failed_run_found_nothing_and_a_cut_off_run_is_in_no_number():
    n = Counter({"supported": 3, "neighbour": 1, "unrelated": 1, "undecided": 9, "backwards": 2})
    runs = [run("a", "x", 6, n), run("a", "y", 4, n), run("b", "x", 2, n), run("b", "y", 0, failed=True), run("b", "z", 0, why="incomplete run")]
    assert M.difference(runs[:2], runs[2:4])[1]["known steps found"][0] == 40
    text = M.report(runs)
    assert "| b | all | 2 | 1 | 2/20 (10%) | 4/5 (80%) |" in text and "| y | 10 | 4 | 0x |" in text
    assert "b/1/z (incomplete run)" in text and "too few pathways" in text


def test_the_same_model_with_a_round_missing_shows_no_gap():
    a = [run("a", k, f, rnd=r) for r in "123" for k, f in (("x", 9), ("y", 1))]
    b = [run("b", "x", 9, rnd="1")] + [run("b", "y", 1, rnd=r) for r in "123"]
    assert M.difference(a, b)[1]["known steps found"][0] == 0
