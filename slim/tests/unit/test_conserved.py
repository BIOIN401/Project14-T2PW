"""Job 89: the species conservation check. Pure functions on literal inputs; the database side (family_route)
is proved by the live reading of saved runs, not here (RULES.md: unit tests never call KEGG or UniProt)."""
from t2pw_slim.lookup.conserved import SUBFAMILY, _full, conserved_steps, family_match
from t2pw_slim.model import Pathway


def test_a_partial_ec_is_never_used():
    assert _full(["1.3.1.-", "2.7.1.", "1.2.1.12", "-.-.-.-"]) == ["1.2.1.12"]
    assert _full([]) == [] and _full([None, ""]) == []
    assert _full(["1.1.1.1", "1.1.1.1"]) == ["1.1.1.1"]  # no repeats, order kept


def test_only_a_subfamily_counts_as_more_than_a_family():
    assert SUBFAMILY.fullmatch("PTHR43880:SF26")
    assert not SUBFAMILY.fullmatch("PTHR43880")  # the family alone is too wide to prove anything
    assert not SUBFAMILY.fullmatch("PF00107") and not SUBFAMILY.fullmatch("IPR013149")  # a domain is never a subfamily


def _pw(steps):
    pw = Pathway(name="x", organism="Arabidopsis thaliana", taxon=3702)
    pw.run["quote_organism"] = {"steps": steps}
    return pw


def test_the_drawn_words_name_conservation_the_source_species_and_our_gene():
    got = conserved_steps(_pw([{"step": "R1", "by_conservation": True, "species": ["Spinacia oleracea"], "mine": "gene AT1G13440"}]))
    assert got == {"R1": "passed by conservation, not recorded in Arabidopsis thaliana: "
                         "source species Spinacia oleracea; Arabidopsis thaliana gene AT1G13440"}


def test_a_step_that_passed_directly_or_was_demoted_carries_no_such_words():
    pw = _pw([{"step": "R1", "by_conservation": False, "species": ["Spinacia oleracea"], "mine": ""},
              {"step": "R2", "result": "demoted", "species": [], "mine": ""}])
    assert conserved_steps(pw) == {}
    assert conserved_steps(Pathway(name="x", organism="A", taxon=1)) == {}  # no check ran


def test_an_unnamed_source_species_is_still_not_called_ours():
    got = conserved_steps(_pw([{"step": "R3", "by_conservation": True, "species": [], "mine": "UniProt Q96533"}]))
    assert got["R3"].startswith("passed by conservation, not recorded in Arabidopsis thaliana: source species another species")
    assert "Arabidopsis thaliana UniProt Q96533" in got["R3"]


def test_a_shared_family_or_subfamily_alone_never_passes():
    sub = {"PTHR11358:SF26"}
    assert family_match(sub, set(), {"3.5.3.11"}, ["3.5.3.11"]) == ("", "")  # candidate in no subfamily
    assert family_match(set(), sub, {"3.5.3.11"}, ["3.5.3.11"]) == ("", "")  # source in no subfamily
    assert family_match(sub, sub, {"3.5.3.11"}, []) == ("", "")              # candidate carries no EC at all


def test_the_ec_that_matches_is_the_steps_own_not_one_the_two_enzymes_share():
    """Arabidopsis arginase P46637 and mouse A2AS89 share PTHR11358:SF26 and EC 3.5.3.1; P46637 does not carry
    EC 3.5.3.7, so a step about 3.5.3.7 must not pass on the strength of 3.5.3.1."""
    sub = {"PTHR11358:SF26"}
    assert family_match(sub, sub, {"3.5.3.7"}, ["3.5.3.1", "3.5.3.11"]) == ("", "")
    assert family_match(sub, sub, {"3.5.3.11"}, ["3.5.3.1", "3.5.3.11"]) == ("PTHR11358:SF26", "3.5.3.11")


def test_a_partial_ec_on_either_side_never_matches():
    sub = {"PTHR43860:SF2"}
    assert family_match(sub, sub, {"1.2.1.19"}, ["1.2.1.-"]) == ("", "")
    assert family_match(sub, sub, {"1.2.1.-"}, ["1.2.1.-", "1.2.1.19"]) == ("", "")
    assert family_match(sub, sub, {"1.2.1.19"}, ["1.2.1.-", "1.2.1.19"]) == ("PTHR43860:SF2", "1.2.1.19")
