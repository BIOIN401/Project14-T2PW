"""The grounding check of the search loop: pure functions on literal strings (no network, no model, no fakes)."""
from t2pw_slim.llm.agent_ground import canon_id, ground
from t2pw_slim.llm.schema import step_from

QUOTE = "Hypotaurine is oxidised to taurine by flavin-containing monooxygenase 1 in the liver."
SHOWN = {"123": "Intro text. " + QUOTE.replace(" is ", "\n is ") + " More text."}  # whitespace differs from the quote
LINES = {"R12959": "R12959 | hypotaurine oxidase | Hypotaurine + NADPH + H+ + Oxygen <=> Taurine + NADP+ + H2O | EC 1.14.13.8",
         "RHEA:1": "RHEA:1 | H2O + ATP = ADP + phosphate | Approved"}


def step(ins, outs, enz=(), certainty="stated"):
    s, why = step_from({"inputs": ins, "outputs": outs, "enzymes": [{"name": e} for e in enz], "certainty": certainty})
    assert s is not None, why
    return s


def test_quote_found_names_compounds_is_stated():
    v = ground(step(["Hypotaurine"], ["Taurine"]), {"pmid": "PMID:123", "quote": QUOTE}, SHOWN, LINES)
    assert v.status == "stated" and v.evidence[0].paper == "PMID:123" and not v.reasons


def test_quote_not_in_shown_text_is_possible():
    v = ground(step(["Hypotaurine"], ["Taurine"]), {"pmid": "123", "quote": "Hypotaurine becomes taurine in the kidney of mice."}, SHOWN, LINES)
    assert v.status == "possible" and "not in the text shown" in v.reasons[0]
    assert v.evidence[0].kind == "common_sense"


def test_quote_of_a_pmid_no_tool_showed_is_possible():
    assert ground(step(["Hypotaurine"], ["Taurine"]), {"pmid": "999", "quote": QUOTE}, SHOWN, LINES).status == "possible"


def test_quote_must_name_two_things_of_the_step():
    v = ground(step(["Hypotaurine"], ["Cysteine"]), {"pmid": "123", "quote": QUOTE}, SHOWN, LINES)
    assert v.status == "possible" and "does not name two" in v.reasons[0]


def test_short_quote_is_possible():
    assert ground(step(["Hypotaurine"], ["Taurine"]), {"pmid": "123", "quote": "Hypotaurine to taurine"}, SHOWN, LINES).status == "possible"


def test_returned_id_naming_a_compound_is_filled():
    v = ground(step(["Hypotaurine", "NADPH"], ["Taurine"]), {"id": "r12959"}, SHOWN, LINES)
    assert v.status == "filled" and v.evidence[0].db == "KEGG" and v.evidence[0].accession == "R12959"


def test_id_no_tool_returned_is_possible():
    v = ground(step(["Hypotaurine"], ["Taurine"]), {"id": "R99999"}, SHOWN, LINES)
    assert v.status == "possible" and "no tool returned" in v.reasons[0]


def test_id_whose_line_names_no_compound_is_possible():
    assert ground(step(["Glucose"], ["Pyruvate"]), {"id": "R12959"}, SHOWN, LINES).status == "possible"


def test_rhea_id_forms_and_currency_only_line():
    assert canon_id("rhea 1") == "RHEA:1" and canon_id("RHEA:1") == "RHEA:1"
    assert ground(step(["ATP", "H2O"], ["ADP"]), {"id": "RHEA:1"}, SHOWN, LINES).status == "possible"  # only currency names match


def test_no_source_and_model_possible_stay_possible():
    assert ground(step(["Hypotaurine"], ["Taurine"]), {}, SHOWN, LINES).status == "possible"
    v = ground(step(["Hypotaurine"], ["Taurine"], certainty="possible"), {"pmid": "123", "quote": QUOTE}, SHOWN, LINES)
    assert v.status == "possible" and v.evidence[0].kind == "paper"


def test_quote_wins_over_id_and_both_evidences_kept():
    v = ground(step(["Hypotaurine"], ["Taurine"]), {"pmid": "123", "quote": QUOTE, "id": "R12959"}, SHOWN, LINES)
    assert v.status == "stated" and [e.kind for e in v.evidence] == ["paper", "db"]


def test_enzyme_name_does_not_count_as_the_compound():
    shown = {"7": "SQS1 Squalene synthase EC 2.5.1.21 At4g34640 is listed in the table of the sterol pathway genes."}
    s = step(["Presqualene diphosphate"], ["Squalene"], enz=["Squalene synthase"])
    v = ground(s, {"pmid": "7", "quote": "SQS1 Squalene synthase EC 2.5.1.21 At4g34640"}, shown, LINES)
    assert v.status == "possible" and "one compound and its enzyme" in v.reasons[0]
