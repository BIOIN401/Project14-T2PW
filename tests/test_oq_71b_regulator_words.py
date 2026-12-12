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


# ---- review-2: passive and negated wordings stay unsigned in the SBML (the drawing still signs them: a finding for its owner) ----
PASSIVE_OR_NEGATED = ["inhibited_by", "inhibited by", "activated by", "activated_by", "induced by", "repressed by", "stimulated by",
                      "regulated by", "does not inhibit", "does not activate", "relieves inhibition of", "prevents activation of",
                      "blocks activation of", "not an inhibitor of"]


@pytest.mark.parametrize("word", PASSIVE_OR_NEGATED)
def test_passive_and_negated_words_are_unsigned_in_the_sbml(word):
    assert classify(word) == ("other_unsigned", "unsigned"), word


def test_the_drawing_still_signs_the_passive_words_so_the_two_differ_on_purpose():
    assert icls("inhibited_by") == "inh" and icls("activated by") == "act"  # delete this when the drawing reads passives with ends swapped


FAIL_CLOSED = PASSIVE_OR_NEGATED + ["derepresses", "de-represses", "disinhibits", "relieves inhibition", "loss of inhibition", "fails to inhibit",
                                    "inactivates the inhibitor", "reverses inhibition", "lacks inhibition", "reduces inhibition of", "alleviates inhibition of",
                                    "releases inhibition of", "removes repression of", "suppresses inhibition of", "inhibits inactivation of",
                                    "insensitive to inhibition", "doesn\u2019t inhibit", "decreases activation of", "attenuates inhibition of",
                                    "deactivates", "inhibits by competition", "some unlisted wording"]


@pytest.mark.parametrize("word", FAIL_CLOSED)
def test_nothing_off_the_whitelist_is_signed(word):
    assert classify(word) == ("other_unsigned", "unsigned"), word


@pytest.mark.parametrize("word", ["inhibitor", "inhibits", "activator", "activates", "represses", "inhibitor of", "activator of", "allosteric inhibitor of",
                                  "feedback inhibition", "competitive inhibitor of", "partially inhibits", "up-regulates", "down-regulates", "stimulates"])
def test_whitelisted_wordings_keep_their_sign(word):
    assert classify(word)[1] == ("negative" if icls(word) == "inh" or "down" in word else "positive")


def test_inactivates_is_an_inhibition_not_an_activation():
    assert classify("inactivates") == ("inhibition", "negative") and classify("inactivation") == ("inhibition", "negative")


@pytest.mark.parametrize("word", PASSIVE_OR_NEGATED + FAIL_CLOSED)
@pytest.mark.parametrize("a,b", [("Enz1", "Inh1"), ("Inh1", "Enz1")])
def test_a_passive_link_writes_no_regulator_modifier(a, b, word):
    from t2pw.clean_model import build_from_payload
    from t2pw.clean_model.export import sbml as X
    import xml.etree.ElementTree as ET
    sb, tw = "{%s}" % X.SBML_NS, "{%s}" % X.T2PW_NS
    enz = lambda n: {"entity": n, "entity_type": "protein", "role": "catalyst", "provenance": "extracted", "evidence": "e"}  # noqa: E731
    p = {"biological_states": [{"name": "cyto", "species": "Escherichia coli", "subcellular_location": "cytoplasm"}],
         "entities": {"species": [{"name": "Escherichia coli", "taxonomy_id": "562"}], "subcellular_locations": [{"name": "cytoplasm"}],
                      "compounds": [{"name": n} for n in ("A", "B")], "proteins": [{"name": n, "provenance": "extracted"} for n in ("Enz1", "Inh1")],
                      "protein_complexes": [], "nucleic_acids": []},
         "processes": {"reactions": [{"name": "r1", "inputs": ["A"], "outputs": ["B"], "biological_state": "cyto", "evidence": "q",
                                      "enzymes": [enz("Enz1"), enz("Inh1")]}], "transports": [],
                       "interactions": [{"entity_1": a, "entity_2": b, "relationship": word, "evidence": "x %s y" % word, "provenance": "extracted"}]}}
    root = ET.fromstring(X.sbml_text(build_from_payload(p, {})).encode("utf-8"))
    assert not [m for m in root.iter(sb + "modifierSpeciesReference") if m.get("sboTerm") in ("SBO:0000020", "SBO:0000459")]
    ix = next(root.iter(tw + "interaction"))
    assert (ix.get("kind"), ix.get("sign")) == ("other_unsigned", "unsigned")
