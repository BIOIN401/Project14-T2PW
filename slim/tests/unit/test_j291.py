"""Job 291: a general entry folds into its one exact form. Literal input."""
from t2pw_slim.build.rejoin import join_repeats
from t2pw_slim.lookup.compounds import remerge_same_ids
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction

BLOCK = "HSCJRCZFDFQWRP-"
ISA = {"2": {"1"}, "3": {"1"}}  # 2 and 3 "is a" 1


def cpd(n, stereo="RDKQLNKOSA", **kw):
    return Compound(id=f"c{n}", name=f"m{n}", chebi=f"CHEBI:{n}", inchikey=BLOCK + stereo + "-N",
                    evidence=[Evidence(kind="db", db="ChEBI", accession=n)], **kw)


def step(i, a, b):
    return Reaction(id=i, inputs=[Participant(ref=a)], outputs=[Participant(ref=b)])


def pathway(*cs, reactions=()):
    return Pathway(name="p", organism="o", compounds=list(cs), reactions=list(reactions))


def test_a_general_form_with_part_stereo_folds_and_leaves_names_ids_and_evidence():
    other = Compound(id="c9", name="x")
    pw = pathway(cpd("1", kegg="C1"), cpd("2", "JZMIEXBBSA"), other, reactions=[step("r1", "c1", "c9")])
    fam: dict = {}
    assert remerge_same_ids(pw, fam, ISA) == 1
    x = pw.compounds[0]
    assert x.id == "c2" and "m1" in x.synonyms and x.kegg == "C1" and x.suggestions == ["CHEBI:1"]
    assert [e.accession for e in x.evidence] == ["2", "1"] and pw.reactions[0].inputs[0].ref == "c2" and fam["2"] == {"1"}


def test_a_duplicate_of_the_general_entry_moves_to_the_exact_one():
    dup = cpd("1")
    dup.id = "c1b"
    pw = pathway(cpd("1"), dup, cpd("2", "JZMIEXBBSA"), cpd("9", "AAAAAAAASA"), reactions=[step("r1", "c1b", "c9")])
    assert remerge_same_ids(pw, {}, {"2": {"1"}, "9": {"1"}}) == 1  # c9 is a second exact form: only the duplicate joins
    pw = pathway(cpd("1"), dup, cpd("2", "JZMIEXBBSA"), Compound(id="c9", name="x"), reactions=[step("r1", "c1b", "c9")])
    assert remerge_same_ids(pw, {}, ISA) == 2 and pw.reactions[0].inputs[0].ref == "c2" and not [p for p in pw.check() if "missing" in p]


def test_no_fold_while_some_compounds_are_hidden():
    pw = pathway(cpd("1"), cpd("2", "JZMIEXBBSA"), reactions=[step("r1", "c7", "c1")])  # c7 is not in the list
    assert remerge_same_ids(pw, {}, ISA) == 0


def test_alpha_and_beta_present_stay_apart():
    pw = pathway(cpd("1"), cpd("2", "JZMIEXBBSA"), cpd("3", "DVKNGEFBSA"))
    assert remerge_same_ids(pw, {}, ISA) == 0
    # the second form stays apart too when no record read places it under the general one
    assert remerge_same_ids(pw, {}, {"2": {"1"}}) == 0


def test_an_epimer_that_is_a_sibling_of_the_general_does_not_block():
    pw = pathway(cpd("1"), cpd("2", "JZMIEXBBSA"), cpd("3", "LNYDKVEPSA"))
    assert remerge_same_ids(pw, {}, {"1": {"7"}, "3": {"7"}, "2": {"1"}}) == 1


def test_a_step_between_the_two_forms_keeps_them_apart():
    pw = pathway(cpd("1"), cpd("2", "JZMIEXBBSA"), reactions=[step("r1", "c1", "c2")])
    assert remerge_same_ids(pw, {}, ISA) == 0


def test_d_and_l_stay_apart():
    d, ell = cpd("2", "UWTATZPHSA"), cpd("3", "REOHCLBHSA")
    assert remerge_same_ids(pathway(d, ell), {}, {"2": {"1"}, "3": {"1"}}) == 0  # no "is a" from D to L
    assert remerge_same_ids(pathway(cpd("1", "UHFFFAOYSA"), d, ell), {}, ISA) == 0  # neither takes the general one


def test_a_class_entry_is_not_folded():
    assert remerge_same_ids(pathway(cpd("1", is_class=True), cpd("2", "JZMIEXBBSA")), {}, ISA) == 0


def test_two_kegg_ids_are_two_molecules():
    assert remerge_same_ids(pathway(cpd("1", kegg="C00777"), cpd("2", "JZMIEXBBSA", kegg="C15493")), {}, ISA) == 0


def test_two_forms_under_one_direct_parent_are_never_general_and_exact():
    ell, d = cpd("2", "REOHCLBHSA"), cpd("3", "UWTATZPHSA")  # the L-form's family holds the general id, as chebi_pick writes it
    assert remerge_same_ids(pathway(ell, d), {"2": {"1"}}, ISA) == 0


def test_a_third_form_of_the_general_entry_blocks_in_any_order():
    isa = {"1": {"7"}, "2": {"1"}, "3": {"1", "7"}}  # 3 names the general entry's own parent too
    forms = [cpd("1"), cpd("2", "JZMIEXBBSA"), cpd("3", "DVKNGEFBSA")]
    for order in (forms, forms[::-1]):
        assert remerge_same_ids(pathway(*order), {}, isa) == 0


def test_two_stereo_forms_under_one_rhea_id_keep_their_general_step():
    steps = [step(f"r{n}", x, "c9") for n, x in enumerate(("c2", "c1", "c3"), 1)]
    for r in steps:
        r.rhea, r.status = "RHEA:1", "filled"
    pw = pathway(cpd("1", "UHFFFAOYSA"), cpd("2", "JZMIEXBBSA"), cpd("3", "DVKNGEFBSA"), Compound(id="c9", name="x", chebi="CHEBI:9"), reactions=steps)
    pw.run["chebi_families"] = {"2": ["1"]}
    join_repeats(pw)
    assert [r.id for r in pw.reactions] == ["r1", "r2", "r3"]


def test_the_name_a_paper_gave_stays_the_shown_one():
    g = cpd("1")
    g.evidence = [Evidence(kind="paper", paper="p", quote="q")]
    pw = pathway(g, cpd("2", "JZMIEXBBSA"))
    assert remerge_same_ids(pw, {}, ISA) == 1 and (pw.compounds[0].id, pw.compounds[0].name, pw.compounds[0].synonyms) == ("c2", "m1", ["m2"])


def test_l_and_d_stay_apart_when_their_parents_are_two_charge_forms_of_one_general_record():
    ell, d = cpd("2", "REOHCLBHSA"), cpd("3", "UWTATZPHSA")  # "1" is the neutral general record, "4" the charged one
    fam, isa = {"2": {"1", "4"}}, {"2": {"1"}, "3": {"4"}}  # the L-form's family holds both, as chebi_pick writes it
    for order in ((ell, d), (d, ell)):
        assert remerge_same_ids(pathway(*order), {k: set(v) for k, v in fam.items()}, isa) == 0
