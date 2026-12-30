"""Job 290: steps of one Rhea id join when a general and an exact form of a molecule are all that part them."""
from t2pw_slim.build.rejoin import join_repeats
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Protein, Reaction

K = "AAAAAAAAAAAAAA-"


def step(sid, inputs, outputs, kegg=None, rhea="RHEA:1", **kw):
    ev = [Evidence(kind="db", db="KEGG", accession=kegg)] if kegg else []
    return Reaction(sid, [Participant(c) for c in inputs], [Participant(c) for c in outputs], status="filled", rhea=rhea, evidence=ev, **kw)


def run(*steps, proteins=(), record=("g", "b"), back=False):
    pw = Pathway(name="x", organism="y", proteins=list(proteins), reactions=list(steps))
    pw.compounds = [Compound("g", "general", inchikey=K + "UHFFFAOYSA-N"), Compound("e", "exact", inchikey=K + "AAAAAAAASA-M"),
                    Compound("d", "other stereo", inchikey=K + "BBBBBBBBSA-N"), Compound("a", "acid", chebi="CHEBI:1"),
                    Compound("a1", "ion", chebi="CHEBI:2"), Compound("b", "beta", chebi="CHEBI:3"), Compound("acc", "an acceptor", chebi="CHEBI:4"),
                    Compound("thf", "cofactor", chebi="CHEBI:5", inchikey="CCCCCCCCCCCCCC-DDDDDDDDSA-N"), Compound("c", "gamma", chebi="CHEBI:6"),
                    Compound("nh", "ammonia", side=True)]
    pw.run["chebi_families"] = {"1": ["2"]}
    part = lambda ids: [{"name": i, "molid": "chebi:" + {"g": "9", "b": "3", "acc": "4", "a1": "2", "thf": "5"}[i]} for i in ids]  # noqa: E731
    sides = (part(record[:-1]), part(record[-1:]))
    pw.run["rhea_matches"] = {"r1": {"rhea_id": "RHEA:1", "in_side": sides[back], "out_side": sides[not back]}}
    join_repeats(pw)
    return pw


def ids(pw):
    return [r.id for r in pw.reactions]


def mains(pw):
    return [[p.ref for p in s] for s in (pw.reactions[0].inputs, pw.reactions[0].outputs)]


def test_two_charge_forms_under_one_rhea_record_are_one_step_with_one_equation():
    pw = run(step("r1", ["a"], ["b"]), step("r2", ["a1"], ["b"]))  # a ChEBI family
    assert ids(pw) == ["r1"] and len(mains(pw)[0]) == 1 and len(pw.compounds) == 10  # no compound is joined
    assert ids(run(step("r1", ["g"], ["b"]), step("r2", ["e"], ["b"]))) == ["r1", "r2"]  # job 291: one skeleton with no ChEBI link
    assert ids(run(step("r1", ["g"], ["b"], rhea="RHEA:1"), step("r2", ["e"], ["b"], rhea="RHEA:5"))) == ["r1", "r2"]
    assert ids(run(step("r1", ["e"], ["b"]), step("r2", ["d"], ["b"]))) == ["r1", "r2"]  # two stereo forms
    assert ids(run(step("r1", ["g"], ["b"]), step("r2", ["b"], ["e"]))) == ["r1", "r2"]  # the other way round
    assert ids(run(step("r1", ["g"], ["b"], place="cytosol"), step("r2", ["e"], ["b"], place="plastid"))) == ["r1", "r2"]


def test_the_equation_the_record_fits_stays():
    pw = run(step("r1", ["a", "c"], ["b"]), step("r2", ["a1"], ["b"]), record=("a1", "b"))
    assert ids(pw) == ["r1", "r2"]  # c has no partner and the record lacks it: no step is short


def test_a_short_side_joins_when_the_record_shows_it_and_takes_the_full_equation():
    pw = run(step("r1", ["a"], ["b"]), step("r2", ["a1", "acc"], ["b"]), record=("a1", "acc", "b"))
    assert ids(pw) == ["r2"] and mains(pw) == [["a1", "acc"], ["b"]]


def test_a_left_over_molecule_of_another_step_keeps_the_two_apart():
    pw = run(step("r1", ["g"], ["b"]), step("r2", ["e", "acc"], ["b"]), step("r3", ["g"], ["c"], rhea="RHEA:7"), record=("g", "acc", "b"))
    assert ids(pw) == ["r1", "r2", "r3"]  # r2's equation is the record's, and dropping "g" would cut r3 off


def test_a_hydrolysis_with_a_transferase_rhea_id_stays_apart():
    enzymes = [Protein("p1", "hydrolase"), Protein("p2", "transferase", ec=["2.1.2.5"])]
    pw = run(step("r1", ["g"], ["b"], kegg="R00001", enzymes=["p1", "p2"], ec=["3.5.3.8", "2.1.2.5"]),
             step("r2", ["thf", "g"], ["c", "b"], kegg="R00002", enzymes=["p2"], ec=["2.1.2.5"]), proteins=enzymes, record=("g", "thf", "b"))
    assert ids(pw) == ["r1", "r2"]


def test_two_kegg_records_of_the_same_main_molecules_join():
    assert ids(run(step("r1", ["g"], ["b"], kegg="R00001"), step("r2", ["g"], ["b"], kegg="R00002"))) == ["r1"]


def test_two_stereo_forms_under_one_rhea_id_never_meet_through_the_general_one():
    for order in ("egd", "ged", "edg"):
        assert ids(run(*(step(f"r{n}", [x], ["b"]) for n, x in enumerate(order, 1)))) == ["r1", "r2", "r3"]


def test_a_record_read_the_other_way_round_still_picks_the_equation():
    pw = run(step("r1", ["g", "nh", "acc"], ["b"], kegg="R00001"), step("r2", ["g", "acc"], ["b"], kegg="R00002"), record=("g", "acc", "b"), back=True)
    assert ids(pw) == ["r1"] and mains(pw) == [["g", "acc"], ["b"]]


def test_a_participant_with_no_compound_leaves_its_pair_apart_and_the_others_join():
    pw = run(step("r1", ["g"], ["b"]), step("r2", ["e", "zzz"], ["b"]), step("r3", ["a"], ["c"], rhea="RHEA:5"), step("r4", ["a1"], ["c"], rhea="RHEA:5"),
             record=("g", "b"))
    assert ids(pw) == ["r1", "r2", "r3"]
