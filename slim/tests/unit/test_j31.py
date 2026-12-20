"""Job 31: the scorer's name key and the KEGG split's chain search. Pure functions, no fake replies; the equations are KEGG's own."""
from t2pw_slim.lookup.kegg_split import _coefs, _graph, _lumped, _net_ecs, _paths


def test_norm_equates_only_the_same_compound():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "set"))
    from score import norm
    assert norm("9,15,9'-tricis-zeta-Carotene") == norm("9,9',15-Tri-cis-zeta-carotene")  # KEGG C19764: the same cis set
    assert norm("(S)-Abscisic acid") == norm("Abscisate") and norm("ent-16-Kaurene") == norm("ent-Kaur-16-ene")
    assert norm("<em>ent</em>-kaurene") == norm("ent-kaurene")
    assert norm("alpha-carotene") != norm("beta-carotene") and norm("9,9'-dicis-zeta-carotene") != norm("9,15-dicis-zeta-carotene")
    assert norm("15,9'-dicis-phytofluene") != norm("9,15-dicis-phytofluene") and norm("1-butene") != norm("but-1-ene")  # primes kept; the stem rule is for diterpene stems
    assert norm("ent-15-kaurene") != norm("ent-kaur-16-ene") and norm("7,9,9'-tricis-Neurosporene") != norm("Neurosporene")


def test_chain_goes_with_the_written_direction_and_one_main_substrate():
    rn = {  # vitamin B6: R01909 PN + ATP -> PNP + ADP, R00278 PNP + O2 -> H2O2 + PLP; R01658 DMAPP + IPP -> GPP + PPi is no conversion of IPP
        "R01909": {"EQUATION": ["C00314 + C00002 <=> C00008 + C00627"], "RCLASS": ["RC00002  C00002_C00008", "RC00017  C00314_C00627"]},
        "R00278": {"EQUATION": ["C00627 + C00007 <=> C00027 + C00018"], "RCLASS": ["RC00176  C00627_C00018"]},
        "R01658": {"EQUATION": ["C00235 + C00129 <=> C00013 + C00341"], "RCLASS": ["RC00279  C00235_C00341", "RC00279  C00129_C00341"]},
    }
    adj, _ = _graph(rn)
    assert _paths(adj, "C00314", "C00018") == [[("C00627", "R01909"), ("C00018", "R00278")]]
    assert _paths(adj, "C00018", "C00314") == [] and "C00235" not in adj and "C00129" not in adj


def test_a_net_reaction_has_a_carrier_coefficient_of_3_and_a_single_one_does_not():
    assert _coefs({"EQUATION": ["C00353 + 3 C00080 + 3 C00005 <=> C05427 + 3 C00006"]}) == [3]  # R02063 GGPP -> phytyl-PP, three reductions
    assert _coefs({"EQUATION": ["C00448 + C00005 + C00080 <=> C00751 + C00006 + C00013"]}) == []  # one reduction
    assert _coefs({"EQUATION": ["C00001 + 3 C00080 + C00010 <=> C00002"]}) == []  # protons and water never make a reaction a sum


def test_a_plain_one_step_reaction_beats_a_net_one_and_a_net_one_gives_its_ec():
    net = {"EQUATION": ["C00353 + 3 C00080 + 3 C00005 <=> C05427 + 3 C00006"], "ENZYME": ["1.3.1.83"]}  # R02063
    plain = {"EQUATION": ["C00353 + C00005 <=> C17439 + C00006"], "ENZYME": ["1.3.1.-"]}
    assert _lumped([net]) == 3 and _lumped([]) == 0
    assert _lumped([net, plain]) == -1  # KEGG also has a one-step reaction: no split
    assert _lumped([plain]) == -1
    assert _net_ecs([net, plain]) == ["1.3.1.83"] and _net_ecs([plain]) == []
