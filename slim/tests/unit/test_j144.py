"""Job 144: a module shortcut A -> C counts only when C does not come from another input of the step (pure, literal inputs)."""
from t2pw_slim.lookup.kegg_look import from_another

A, B, C, D = "C1", "C2", "C3", "C4"


def test_the_product_of_another_input_is_no_shortcut():
    assert from_another({(C, A), (B, D)}, {A, B}, {A}, {D})  # A + B -> C + D: D is B's, so A -> D is nothing


def test_the_product_of_the_start_input_or_of_both_stands():
    assert not from_another({(A, D), (B, C)}, {A, B}, {A}, {D})
    assert not from_another({(D, A), (B, D)}, {A, B}, {A}, {D})  # a pair reads either way round


def test_no_pair_for_the_product_is_no_evidence():
    assert not from_another(set(), {A, B}, {A}, {D})
    assert not from_another({(B, D)}, {A, B}, {None}, {D})  # a start with no KEGG id
    assert not from_another({(A, C)}, {A, B}, {A}, {D, None})
