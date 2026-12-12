"""OQ-71b (review-1 should-fix 1): the SBML reads the same sign the drawing draws (`render.icls`) for every relationship word.

`clean_model.vocab.classify` asks `icls` first, so "inhibitor", "activator", "activator of" and every other spelling the drawing signs
are signed in the SBML too. The words below are every distinct relationship string of the saved payloads (oq-wA2, d1203 showcase,
ent-item6) plus every word the vocabulary tables list."""
import pytest

from t2pw.clean_model.vocab import _TABLE, classify, is_mapped
from t2pw.pwml.interaction_types import PWML_INTERACTION_TYPES
from t2pw.vision.diagram.render import icls

SIGN = {"act": "positive", "inh": "negative", "assoc": "unsigned", "enz": "unsigned"}

REAL = ["inhibitor", "activator", "activator of", "inhibitor of", "activates", "inhibits", "allosteric activation",
        "allosteric inhibition", "catalyzes", "binds", "binds to", "interacts with", "regulates", "modulates", "requires",
        "cofactor of", "substrate of", "Inhibitor", "INHIBITS", "feedback inhibition", "repressor of", "inducer of"]

# signed by the vocabulary / PWML table but drawn as an unsigned association: a drawing-side gap, left alone (the drawing is not
# touched here); the SBML keeps the sign the word states. If icls learns these, delete the entry and this test shows it.
DRAWN_UNSIGNED_BUT_WORD_SIGNED = {"promotes", "enhances", "blocks", "prevents", "antagonizes", "up-regulates", "down-regulates"}

ALL = sorted(set(REAL) | set(_TABLE) | set(PWML_INTERACTION_TYPES))


@pytest.mark.parametrize("word", [w for w in ALL if w not in DRAWN_UNSIGNED_BUT_WORD_SIGNED])
def test_sbml_sign_equals_drawn_sign(word):
    assert classify(word)[1] == SIGN[icls(word)], word


@pytest.mark.parametrize("word", sorted(DRAWN_UNSIGNED_BUT_WORD_SIGNED))
def test_known_gap_words_are_still_signed_in_the_sbml_and_unsigned_in_the_drawing(word):
    assert icls(word) == "assoc" and classify(word)[1] != "unsigned"


@pytest.mark.parametrize("word,kind,sign", [("inhibitor", "inhibition", "negative"), ("activator", "activation", "positive"),
                                            ("activator of", "activation", "positive"), ("inactivates", "inhibition", "negative")])
def test_plain_role_words_are_signed(word, kind, sign):
    assert classify(word) == (kind, sign) and is_mapped(word)


@pytest.mark.parametrize("word", ["regulates", "modulates", "affects", "binds", "competes with", "catalyzes", "requires"])
def test_no_sign_is_read_into_unsigned_words(word):
    assert classify(word)[1] == "unsigned"
