"""Job 277: three steps a row, the picture as wide as a full row, and it shrinks on a narrower page."""
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction
from t2pw_slim.out.overview import svg


def test_a_fourth_step_wraps_and_the_picture_shrinks_to_the_page():
    pw = Pathway("x", "y", compounds=[Compound(n, n) for n in "abcde"],
                 reactions=[Reaction(f"r{i}", [Participant(a)], [Participant(b)], evidence=[Evidence(kind="common_sense")])
                            for i, (a, b) in enumerate(zip("abcd", "bcde"), 1)])
    out = svg(pw, [["r1", "r2", "r3", "r4"]], "caption")
    assert 'width="1481"' in out and 'style="max-width:100%;height:auto">' in out
    assert out.count("continues below") == out.count("carried on from above") == 1
    assert out.index("rxn_r3") < out.index("carried on from above") < out.index("rxn_r4")
