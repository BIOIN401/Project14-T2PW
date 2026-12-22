"""Job 72: the step a module's route line of several reactions makes."""
from t2pw_slim.lookup.kegg_look import acceptor_dropped, already_made, one_equation
from t2pw_slim.model import Participant, Reaction

CUR = {"nad", "nadh", "nadp", "nadph", "h", "nh3", "water"}.__contains__
side = lambda *x: [(c, None) for c in x]  # noqa: E731
NADH = (side("enoyl", "nadh", "h"), side("acyl", "nad"))
NADPH = (side("enoyl", "nadph", "h"), side("acyl", "nadp"))


def test_alternatives_that_differ_only_in_currency_keep_one_whole_equation():
    assert one_equation(["R1", "R2"], [NADH, NADPH], CUR, {"R2"}) == ("R2", *NADPH)  # the organism's gene decides
    assert one_equation(["R1", "R2"], [NADH, NADPH], CUR, set()) == ("R1", *NADH)


def test_alternatives_that_differ_in_a_molecule_keep_what_they_share():
    ammonia = (side("chorismate", "nh3"), side("anthranilate", "pyruvate", "water"))
    amide = (side("chorismate", "glutamine"), side("anthranilate", "pyruvate", "glutamate"))
    assert one_equation(["R1", "R2"], [ammonia, amide], CUR, {"R2"}) == (None, side("chorismate"), side("anthranilate", "pyruvate"))


def test_a_further_module_keeps_its_last_step_unless_the_paper_states_one_that_makes_the_product():
    step = lambda status: Reaction(id="r1", inputs=[Participant("c1")], outputs=[Participant("c2")], status=status)  # noqa: E731
    assert already_made([step("filled")], {"c2"}, set(), False)
    assert not already_made([step("filled")], {"c2"}, set(), True)
    assert not already_made([step("possible")], {"c2"}, set(), True)
    assert already_made([step("stated")], {"c2"}, set(), True)
    assert not already_made([step("stated")], {"c2"}, {"r1"}, True)


def test_a_transfer_whose_alternatives_share_no_acceptor_is_not_a_whole_step():
    glycine = (side("sam", "glycine"), side("sah", "sarcosine"))
    dna = (side("sam", "cytosine"), side("sah", "methylcytosine"))
    cur = {"sam", "sah", "nh3", "water"}.__contains__
    assert acceptor_dropped([glycine, dna], side("sam"), side("sah"), cur)
    ammonia = (side("chorismate", "nh3"), side("anthranilate", "pyruvate", "water"))
    amide = (side("chorismate", "glutamine"), side("anthranilate", "pyruvate", "glutamate"))
    assert not acceptor_dropped([ammonia, amide], side("chorismate"), side("anthranilate", "pyruvate"), cur)
    assert not acceptor_dropped([NADH, NADPH], *NADPH, CUR)
    donors = [(side("homocysteine", d), side("methionine", d + " product")) for d in ("methylfolate", "triglutamate")]
    assert not acceptor_dropped(donors, side("homocysteine"), side("methionine"), cur)


def test_an_enzymes_own_reactions_are_those_before_other():
    from t2pw_slim.lookup.kegg_look import own_reactions
    from t2pw_slim.lookup.kegg_parse import parse_flat
    text = "ENTRY       EC 1.3.1.21\nALL_REAC    R01456 > R07215;\n            (other) R01451 R05703\n///\n"
    assert own_reactions(parse_flat(text)) == {"R01456", "R07215"} and own_reactions([{}]) == set()
