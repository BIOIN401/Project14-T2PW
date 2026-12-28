"""Job 278: the words for where a step's place comes from."""
from t2pw_slim.model import Pathway, Reaction
from t2pw_slim.out.placewords import badges, words
from t2pw_slim.vendor import diagram


def test_words_by_source():
    assert words("UniProt P12345 (GO component)") == words("Plant Reactome R-ATH-1") == "from a database"
    assert words("the steps next to it (r1, r2)") == words("the one step next to it (a guess)") == "from next steps"
    assert words(None) == words("") == "from the pathway"


def test_new_words_fit_the_old_badge():
    tw = diagram._R.tw
    for said in ("from a database", "from next steps"):
        assert tw(f"place: {said}", True) <= tw("place: from the pathway", True)


def test_badge_says_its_source_and_mixed_sources_keep_the_old_words():
    pw = Pathway(name="x", reactions=[Reaction(id="r1", inputs=[], outputs=[], place_from="UniProt P1"),
                                      Reaction(id="r2", inputs=[], outputs=[], place_from="the steps next to it (r1)"),
                                      Reaction(id="r3", inputs=[], outputs=[], place_from="Reactome R-HSA-1")])
    badge = '<g class="badge pbnote"><rect x="1"/><text x="6">place: from the pathway</text></g>'
    jn = lambda keys, inner=badge: f'<g class="jn reaction" data-p="R1" data-k="{keys}"><title>place: from the pathway</title>{inner}</g>'
    said = lambda keys: badges(jn(keys), pw)
    for keys, new in (("rxn_r1", "from a database"), ("rxn_r2", "from next steps"), ("rxn_r1 rxn_r3", "from a database"),
                      ("rxn_r1 rxn_r2", "from the pathway"), ("tr_t1", "from the pathway")):
        assert said(keys) == jn(keys, badge.replace("from the pathway", new))
    bare = jn("rxn_r2", "")  # a step with no badge does not take the next one's
    assert badges(bare + jn("rxn_r1"), pw) == bare + jn("rxn_r1", badge.replace("from the pathway", "from a database"))
