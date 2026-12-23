"""Job 101: a MetaCyc pathway of this name is one more reason a step belongs. It only adds."""
from t2pw_slim.build import scope
from t2pw_slim.lookup.kegg_solid import own_map
from t2pw_slim.lookup.metacyc_member import HEAD, parse
from t2pw_slim.lookup.plantcyc import pathway_key
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction

PATHWAYS = "\n".join([HEAD, "rxn1\tPWY-1 (L-<i>omega</i> biosynthesis II)\tMetaCyc", "rxn2\tPWY-2 (alpha degradation)\tMetaCyc",
                      "rxn3\trn1 (omega biosynthesis)\tKEGG"])
ALIASES = "\n".join([HEAD, "rxn1\t100\tRhea", "rxn1\t101\tRhea", "rxn1\tR00001\tKEGG", "rxn1\tX-RXN\tMetaCyc",
                     "rxn2\t200\tRhea", "rxn3\t300\tRhea"])


def _wanted(name):
    pw = Pathway(name="Omega biosynthesis", organism="Homo sapiens")
    return own_map(pw, name) or own_map(pw, pathway_key(name))


def test_only_metacyc_rows_of_a_pathway_of_this_name_are_read():
    hit = ("PWY-1", "L-omega biosynthesis II")
    assert parse(PATHWAYS, ALIASES, _wanted) == {"RHEA:100": hit, "RHEA:101": hit, "R00001": hit}


def _pw(*steps):
    """steps: (input, output, Rhea id, from the loop's go list)."""
    pw = Pathway(name="omega biosynthesis", organism="Homo sapiens")
    names = dict.fromkeys(n for a, b, _, _ in steps for n in (a, b))
    pw.compounds = [Compound(n, n) for n in names]
    for i, (a, b, rhea, loop) in enumerate(steps, 1):
        note = "found by the search loop (go list)" if loop else "a frame step"
        pw.reactions.append(Reaction(f"r{i}", [Participant(a)], [Participant(b)], status="filled",
                                     evidence=[Evidence("db", db="Rhea", accession=rhea, note=note)]))
    pw.run["links"] = {r.id: [] for r, s in zip(pw.reactions, steps) if s[3]}
    return pw


def _listed(*ids):
    return {i: ("PWY-1", "omega biosynthesis") for i in ids}


def test_a_dashed_step_comes_back_and_no_match_changes_nothing():
    pw = _pw(("a", "omega", "RHEA:1", False), ("x", "y", "RHEA:2", True))
    assert scope.mark(pw) == ["r2"]
    before = pw.to_dict()
    assert scope.mark(pw, _listed("RHEA:9")) == ["r2"] and pw.to_dict() == before
    assert scope.mark(pw, _listed("RHEA:2")) == [] and pw.reactions[1].status == "filled"
    assert pw.reactions[1].why == "the MetaCyc pathway omega biosynthesis (PWY-1) lists it (RHEA:2)"


def test_a_metacyc_reason_does_not_switch_the_link_rule_on_and_dash_another_step():
    pw = _pw(("x", "y", "RHEA:2", True), ("a", "b", "RHEA:3", True))  # nothing to join: the link rule is off
    assert scope.mark(pw) == []
    assert scope.mark(pw, _listed("RHEA:2")) == [] and [r.status for r in pw.reactions] == ["filled", "filled"]
