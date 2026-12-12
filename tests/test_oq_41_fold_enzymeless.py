"""OQ-41 round 8 (product owner ruling): a step with NO enzyme folds into the same step that HAS one (irino-h1: M4 and NPC were each written twice).

The enzyme and both quotes stay; the merged step is the enzyme step (its provenance). Never folded: a different direction or place, or an enzyme-less step
with two or more enzyme steps of different enzyme sets to choose from (kept and flagged). Offline, hand-made payloads, no network, no LLM.
"""
from __future__ import annotations

import copy

import pytest

from t2pw.clean_model.fill.cache import Cache
from t2pw.service import final_payload_reactions as R

STATES = [{"name": "cytosol state", "species": "Homo sapiens", "subcellular_location": "cytosol"},
          {"name": "nucleus state", "species": "Homo sapiens", "subcellular_location": "nucleus"}]


@pytest.fixture(autouse=True)
def _switches(monkeypatch):
    monkeypatch.setenv(R.CONSOLIDATION_SWITCH, "1")
    monkeypatch.delenv(R.SWITCH, raising=False)


def ctx():
    return {"fetcher": None, "cache": Cache(folder=None), "today": "2026-12-13", "chat_fn": None, "offline": True, "state": None, "organism": ""}


def enz(name, ev, prov="extracted"):
    return {"entity": name, "entity_type": "protein", "role": "catalyst", "evidence": ev, "confidence": 1.0, "provenance": prov}


def rx(name, outs, ev, enzymes=(), state=None, **kw):
    r = {"name": name, "inputs": ["irinotecan"], "outputs": list(outs), "enzymes": [copy.deepcopy(e) for e in enzymes], "scope": "core", "evidence": ev, **kw}
    if state:
        r["biological_state"] = state
    return r


def payload(rows):
    return {"biological_states": copy.deepcopy(STATES),
            "entities": {"compounds": [{"name": n, "class": "compound"} for n in ("irinotecan", "M4", "NPC")],
                         "proteins": [{"name": n, "class": "protein"} for n in ("CYP3A4", "CYP3A5", "CES1", "FMO3")], "protein_complexes": []},
            "processes": {"reactions": rows, "transports": [], "interactions": []}, "reaction_order": [r["name"] for r in rows]}


SENT = "This oxidative route yields additional minor metabolites, including M4 and NPC"  # irino-h1: both rows of each pair quote this sentence
EV_M4, EV_M4_B = SENT, SENT
EV_NPC, EV_NPC_B = SENT, SENT


def irino(extra=()):
    e = [enz("CYP3A4", EV_M4), enz("CYP3A5", EV_M4)]
    e2 = [enz("CYP3A4", EV_NPC), enz("CYP3A5", EV_NPC)]
    return payload([rx("CYP3A4/5-mediated conversion of irinotecan to M4", ["M4"], EV_M4, e),
                    rx("formation of M4 from irinotecan", ["M4"], EV_M4_B),
                    rx("CYP3A4/5-mediated conversion of irinotecan to NPC", ["NPC"], EV_NPC, e2),
                    rx("formation of NPC from irinotecan", ["NPC"], EV_NPC_B), *extra])


def names(p):
    return [r["name"] for r in p["processes"]["reactions"]]


def quotes_of(r):
    return " | ".join([str(r.get("evidence") or "")] + [q.get("quote", "") if isinstance(q, dict) else str(q) for q in r.get("evidence_quotes") or []])


def test_the_enzymeless_steps_fold_into_the_enzyme_steps_and_both_quotes_stay():
    p = irino()
    R.consolidate_reactions(p, ctx())
    rs = p["processes"]["reactions"]
    assert len(rs) == 2, names(p)
    for r, out, ev, evb in ((rs[0], "M4", EV_M4, EV_M4_B), (rs[1], "NPC", EV_NPC, EV_NPC_B)):
        assert r["outputs"] == [out] and r["name"].startswith("CYP3A4/5-mediated")
        assert sorted(a["entity"] for a in r["enzymes"]) == ["CYP3A4", "CYP3A5"] and all(a["provenance"] == "extracted" for a in r["enzymes"])
        assert ev in quotes_of(r)
    assert {m["reaction"] for m in p[R.CONSOLIDATION_FIELD]["merged"]} == {"formation of M4 from irinotecan", "formation of NPC from irinotecan"}


def test_the_fold_is_idempotent():
    p = irino()
    R.consolidate_reactions(p, ctx())
    once = copy.deepcopy(p["processes"]["reactions"])
    R.consolidate_reactions(p, ctx())
    assert p["processes"]["reactions"] == once


def test_an_enzymeless_step_with_two_enzyme_steps_of_different_enzymes_is_kept_and_flagged_not_folded():
    p = payload([rx("CYP3A4 makes M4", ["M4"], "CYP3A4 converts irinotecan to M4", [enz("CYP3A4", "CYP3A4 converts irinotecan to M4")], reversible=False),
                 rx("CES1 makes M4", ["M4"], "CES1 converts irinotecan to M4", [enz("CES1", "CES1 converts irinotecan to M4")], reversible=True),  # two routes that stay apart
                 rx("formation of M4 from irinotecan", ["M4"], EV_M4_B)])
    R.consolidate_reactions(p, ctx())
    assert len(names(p)) == 3
    bare = next(r for r in p["processes"]["reactions"] if r["name"].startswith("formation"))
    assert any(f.get("flag") == "no_enzyme_could_fold_into_several" for f in bare["flags"])


@pytest.mark.parametrize("what", ["place", "direction", "state"])
def test_it_is_not_folded_when_the_place_or_direction_differs(what):
    e = [enz("CYP3A4", EV_M4)]
    a = rx("CYP3A4-mediated conversion of irinotecan to M4", ["M4"], EV_M4, e, state="cytosol state")
    b = rx("formation of M4 from irinotecan", ["M4"], EV_M4_B, state="nucleus state" if what != "direction" else "cytosol state")
    if what == "direction":
        b["direction"] = "<"
    if what == "state":
        b["biological_state"] = "nucleus state"
    p = payload([a, b])
    R.consolidate_reactions(p, ctx())
    assert len(names(p)) == 2


def test_a_step_with_another_product_is_not_folded():
    p = payload([rx("CYP3A4 makes M4", ["M4"], EV_M4, [enz("CYP3A4", EV_M4)]), rx("formation of NPC from irinotecan", ["NPC"], EV_NPC_B)])
    R.consolidate_reactions(p, ctx())
    assert len(names(p)) == 2


def test_a_step_that_says_it_is_the_spontaneous_route_is_a_separate_route_and_is_not_folded():
    p = payload([rx("CYP3A4 makes M4", ["M4"], EV_M4, [enz("CYP3A4", EV_M4)]), rx("spontaneous formation of M4 from irinotecan", ["M4"], "M4 also forms spontaneously")])
    R.consolidate_reactions(p, ctx())
    assert len(names(p)) == 2


REVIEWER_27 = ["M4 also forms spontaneously", "M4 is formed by non-enzymatic oxidation", "M4 is formed nonenzymatically", "M4 is formed by non\u2011enzymatic oxidation",
               "M4 is formed by non\u2013enzymatic oxidation", "M4 is formed by an uncatalysed reaction", "M4 is formed by an uncatalyzed reaction",
               "M4 is formed by a non-catalyzed reaction", "M4 is formed without any enzyme", "M4 is formed in the absence of enzymes",
               "M4 forms independently of any enzyme", "this conversion does not require an enzyme", "M4 arises by autoxidation of irinotecan", "M4 arises by auto-oxidation",
               "M4 arises by photo-oxidation", "M4 is formed by chemical oxidation of irinotecan", "no enzyme is needed for M4 formation", "M4 forms by chemical hydrolysis at alkaline pH",
               "M4 is formed from irinotecan by an unknown enzyme", "M4 is formed by an as yet unidentified oxidase", "M4 is also formed by another enzyme",
               "a second, uncharacterised enzyme also converts irinotecan to M4", "the enzyme responsible for M4 formation from irinotecan is not known",
               "CES1 converts irinotecan to M4", "FMO3 also converts irinotecan to M4", "M4 is formed by a CYP3A4-independent pathway", "bacterial enzymes of the gut also convert irinotecan to M4"]
REAL_TWO = ["DHAA converts into antimalarial drug artemisinin (ART) by auto-oxidation",
            "phosphorylation of external ManNAc is not conducted by MNK but by a yet unknown sugar kinase"]


def pair(v_quote, e_quote):
    return payload([rx("CYP3A4-mediated conversion of irinotecan to M4", ["M4"], e_quote, [enz("CYP3A4", e_quote)]), rx("formation of M4 from irinotecan", ["M4"], v_quote)])


@pytest.mark.parametrize("sentence", REVIEWER_27 + REAL_TWO)
def test_no_sentence_of_another_route_folds_whether_the_other_row_quotes_another_sentence_or_the_same_one(sentence):
    for e_quote in ("CYP3A4/5 converts irinotecan to M4", sentence):  # another sentence / one sentence that states both routes
        p = pair(sentence, e_quote)
        R.consolidate_reactions(p, ctx())
        assert len(names(p)) == 2, (sentence, e_quote)


def test_a_plain_other_sentence_does_not_fold_and_the_pair_is_flagged_in_the_stage_report():
    p = pair("M4 is formed from irinotecan", "CYP3A4/5 converts irinotecan to M4")
    rep = R.consolidate_reactions(p, ctx())
    assert len(names(p)) == 2
    assert any(f.get("flag") == "enzymeless_step_other_sentence" and f["reaction"] == "formation of M4 from irinotecan" for f in rep["flagged"])
    assert p[R.CONSOLIDATION_FIELD]["flagged"] == rep["flagged"]


def test_one_quote_contained_in_the_other_is_the_same_sentence_and_the_normal_spelling_does_not_matter():
    p = pair("M4 is formed from irinotecan", "Irinotecan is oxidised: M4 is formed from  IRINOTECAN, as shown in Fig. 2.")
    R.consolidate_reactions(p, ctx())
    assert len(names(p)) == 1


def test_cofactors_that_differ_are_not_put_on_one_step_and_a_side_one_row_leaves_out_is_no_difference():
    a = rx("CYP3A4-mediated conversion of irinotecan to M4", ["M4"], SENT, [enz("CYP3A4", SENT)], inputs=["irinotecan", "NADPH"])
    b = rx("formation of M4 from irinotecan", ["M4"], SENT, inputs=["irinotecan", "NADH"])
    p = payload([a, b])
    p["entities"]["compounds"] += [{"name": "NADPH", "class": "compound"}, {"name": "NADH", "class": "compound"}]
    rep = R.consolidate_reactions(p, ctx())
    assert len(names(p)) == 2 and any(f.get("flag") == "enzymeless_step_other_cofactors" for f in rep["flagged"])
    c = rx("formation of M4 from irinotecan", ["M4"], SENT, inputs=["irinotecan"])
    q = payload([copy.deepcopy(a), c])
    q["entities"]["compounds"] += [{"name": "NADPH", "class": "compound"}]
    R.consolidate_reactions(q, ctx())
    assert len(names(q)) == 1


def test_the_several_flag_is_in_the_stage_report():
    p = payload([rx("CYP3A4 makes M4", ["M4"], SENT, [enz("CYP3A4", SENT)], reversible=False), rx("CES1 makes M4", ["M4"], SENT, [enz("CES1", SENT)], reversible=True),
                 rx("formation of M4 from irinotecan", ["M4"], SENT)])
    rep = R.consolidate_reactions(p, ctx())
    assert len(names(p)) == 3 and any(f.get("flag") == "no_enzyme_could_fold_into_several" for f in rep["flagged"])


def test_the_real_lpx_folds_stay_a_list_of_enzymes_that_names_the_kept_one_and_a_caption_that_holds_the_sentence():
    """PMC12444477 (lipid A): the quote of the enzyme-less row lists LpxH, LpxI or LpxG by organism, or is a whole figure caption that holds the sentence."""
    caption = ("The LpxA product is deacetylated by the committed enzyme in the lipid A pathway, LpxC. Other enzymes in the pathway have also been implicated. "
               "LpxB then forms a disaccharide, which is phosphorylated by LpxK to produce lipid IV A. " * 8 + "Next, WaaA adds a number of Kdo residues")
    for v_q, e_q, enzs in (("removal of UMP by LpxH, LpxI, or LpxG depending on the organism", "removal of UMP by LpxH", ["LpxH"]),
                           (caption, "WaaA adds a number of Kdo residues", ["WaaA"])):
        e = rx("lipid reaction", ["M4"], e_q, [enz(n, e_q) for n in enzs])
        p = payload([e, rx("formation of M4 from irinotecan", ["M4"], v_q)])
        p["entities"]["proteins"] += [{"name": n, "class": "protein"} for n in ("LpxH", "LpxI", "LpxG", "LpxC", "LpxK", "WaaA")]
        R.consolidate_reactions(p, ctx())
        assert len(names(p)) == 1, v_q[:40]


# -- round 10 (review 7): the guard reads EVERY quote of the enzyme-less step and the names of the copies merged into it --------------------------------
def _e():
    return rx("CYP3A4-mediated conversion of irinotecan to M4", ["M4"], SENT, [enz("CYP3A4", SENT)])


def _v(quote, name="formation of M4 from irinotecan", **kw):
    return rx(name, ["M4"], quote, **kw)


OTHER_ROUTE_SECOND_QUOTE = ["M4 also forms spontaneously from irinotecan", "M4 is also formed by an unknown enzyme", "CES1 converts irinotecan to M4",
                            "M4 arises from irinotecan by auto-oxidation", "DHAA can spontaneously oxidize to form ART"]


@pytest.mark.parametrize("q", OTHER_ROUTE_SECOND_QUOTE)
@pytest.mark.parametrize("how", ["evidence_list", "evidence_quotes_field", "second_copy"])
def test_a_second_quote_of_the_enzymeless_step_that_says_another_route_keeps_it_out(q, how):
    if how == "evidence_list":
        rows = [_e(), _v([SENT, q])]
    elif how == "evidence_quotes_field":
        rows = [_e(), _v(SENT, evidence_quotes=[{"reaction": "x", "quote": q}])]
    else:
        rows = [_e(), _v(SENT), _v(q, "M4 from irinotecan")]
    p = payload(rows)
    rep = R.consolidate_reactions(p, ctx())
    assert [r for r in p["processes"]["reactions"] if not r.get("enzymes")], names(p)
    assert rep["flagged"]


def test_a_copy_merged_into_the_enzymeless_step_that_is_only_named_spontaneous_keeps_it_out():
    p = payload([_e(), _v(SENT, "formation of the minor metabolite M4 from irinotecan"), _v(SENT, "M4 spontaneous")])
    R.consolidate_reactions(p, ctx())
    assert [r for r in p["processes"]["reactions"] if not r.get("enzymes")], names(p)


def test_a_long_paragraph_that_holds_the_shared_sentence_and_says_non_enzymatic_elsewhere_keeps_it_out():
    long_ = "Irinotecan is a camptothecin prodrug. " * 18 + "M4 forms from irinotecan by non-enzymatic oxidation in plasma. " + SENT + "."
    p = payload([_e(), _v(long_)])
    R.consolidate_reactions(p, ctx())
    assert len(names(p)) == 2


@pytest.mark.parametrize("a,b", [("M4", "M4 is formed from irinotecan"), ("irinotecan", "Patients given irinotecan had M4 in plasma"), ("", SENT), ("", "")])
def test_a_quote_that_is_no_sentence_is_not_the_same_sentence(a, b):
    p = payload([rx("CYP3A4-mediated conversion of irinotecan to M4", ["M4"], a, [enz("CYP3A4", a)]), _v(b)])
    R.consolidate_reactions(p, ctx())
    assert len(names(p)) == 2


@pytest.mark.parametrize("q", ["M4 is formed by CYP3A4 and, by a further oxidase in addition to it, from irinotecan", "irinotecan is converted to M4 by CYP3A4 or chemically",
                               "M4 is formed by CYP3A4 and by photolysis", "M4 is formed enzymatically by CYP3A4 and abiotically", "M4 is formed by CYP3A4 and by acid hydrolysis",
                               "M4 is formed by CYP3A4 or by heat", "M4 is formed by CYP3A4 or by other enzymes", "M4 is formed by CYP3A4 and another P450",
                               "besides CYP3A4, an unspecified oxidase forms M4", "a further kinase in addition to CYP3A4 is able to convert irinotecan to M4"])
def test_one_sentence_that_states_two_routes_does_not_fold(q):
    p = pair(q, q)
    R.consolidate_reactions(p, ctx())
    assert len(names(p)) == 2, q


# -- round 11 (review 7 delta): any quote of the enzyme-less step that states another, an additional or an unnamed agent or route keeps both steps ------------
SECOND_QUOTE_OTHER_AGENT = ["M4 is also formed by other enzymes", "M4 is also formed by a non-CYP route", "M4 is also formed by an additional enzyme", "M4 is also formed by a further oxidase",
                            "M4 is also formed by another P450", "M4 is also formed by an alternative pathway", "M4 is also formed by other pathways", "M4 is also formed by a non-enzymatic route",
                            "M4 can also arise by other routes"]


@pytest.mark.parametrize("q", SECOND_QUOTE_OTHER_AGENT)
@pytest.mark.parametrize("how", ["evidence_list", "evidence_quotes_field", "second_copy"])
def test_a_second_quote_that_states_another_additional_or_unnamed_agent_or_route_keeps_both_steps(q, how):
    rows = {"evidence_list": [_e(), _v([SENT, q])], "evidence_quotes_field": [_e(), _v(SENT, evidence_quotes=[{"reaction": "x", "quote": q}])],
            "second_copy": [_e(), _v(SENT), _v(q, "M4 from irinotecan")]}[how]
    p = payload(rows)
    R.consolidate_reactions(p, ctx())
    assert [r for r in p["processes"]["reactions"] if not r.get("enzymes")], names(p)


# -- OQ-41b: enzyme words matched by their ending (-ase, isoform, isoenzyme); ordinary words ending in -ase do not keep the rows apart ----------------------
OTHER_ENZYME_BY_ENDING = ["M4 is also formed by other dehydrogenases", "M4 is also formed by another esterase", "M4 is also formed by an additional carboxylesterase",
                          "M4 is also formed by a further isoform", "M4 is also formed by other isoenzymes", "M4 is also formed by other cytochrome isozymes",
                          "M4 is also formed by a different aldo-keto reductase", "M4 is also formed by an alternative synthase"]
ORDINARY_ASE_WORDS = ["M4 is formed from irinotecan in the other phase of the assay", "M4 is formed from irinotecan, another increase was seen", "M4 is formed from irinotecan in a different case",
                      "M4 is formed from irinotecan in an additional database", "M4 is formed from irinotecan with a further release", "M4 is formed from irinotecan in another disease model",
                      "M4 is formed from irinotecan, the other bases were unchanged", "M4 is formed from irinotecan, a further decrease followed"]


@pytest.mark.parametrize("q", OTHER_ENZYME_BY_ENDING)
@pytest.mark.parametrize("how", ["evidence_list", "evidence_quotes_field", "second_copy", "one_sentence"])
def test_another_enzyme_is_recognised_by_its_ending(q, how):
    if how == "one_sentence":
        p = pair(q, q)
    else:
        p = payload({"evidence_list": [_e(), _v([SENT, q])], "evidence_quotes_field": [_e(), _v(SENT, evidence_quotes=[{"reaction": "x", "quote": q}])],
                     "second_copy": [_e(), _v(SENT), _v(q, "M4 from irinotecan")]}[how])
    R.consolidate_reactions(p, ctx())
    assert [r for r in p["processes"]["reactions"] if not r.get("enzymes")], names(p)


@pytest.mark.parametrize("q", ORDINARY_ASE_WORDS)
def test_an_ordinary_word_ending_in_ase_does_not_keep_the_steps_apart(q):
    p = pair(q, q)
    R.consolidate_reactions(p, ctx())
    assert len(names(p)) == 1, q


# -- OQ-41b last three (review e1d76cca) -----------------------------------------------------------------------------------------------------------------
def test_a_hit_does_not_run_from_one_text_into_the_next():
    """The shared sentence ends in "another"; the name of the enzyme-less step starts with "enzyme": joined by a space they read "another enzyme" and blocked a true fold."""
    s = "M4 is formed from irinotecan and another"
    p = payload([rx("CYP3A4-mediated conversion of irinotecan to M4", ["M4"], s, [enz("CYP3A4", s)]), rx("enzyme mediated formation of M4 from irinotecan", ["M4"], s)])
    R.consolidate_reactions(p, ctx())
    assert len(names(p)) == 1


def test_further_as_an_adverb_does_not_block_a_true_fold():
    s = "M4 is further converted by CYP3A4 monooxygenase from irinotecan"
    p = pair(s, s)
    R.consolidate_reactions(p, ctx())
    assert len(names(p)) == 1


@pytest.mark.parametrize("q", ["M4 is also formed by another lyase", "M4 is also formed by other lyases", "M4 is also formed by a further lyase"])
def test_another_lyase_keeps_the_steps_apart(q):
    p = pair(q, q)
    R.consolidate_reactions(p, ctx())
    assert len(names(p)) == 2, q
