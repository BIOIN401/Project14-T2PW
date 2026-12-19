"""The grounding check of the search loop: pure functions on literal strings (no network, no model, no fakes)."""
from t2pw_slim.llm.agent_ground import Seen, canon_id, ground, is_table
from t2pw_slim.llm.schema import step_from

QUOTE = "Hypotaurine is oxidised to taurine by flavin-containing monooxygenase 1 in the liver."
SHOWN = {"123": ["Intro text. " + QUOTE.replace(" is ", "\n is ") + " More text.", "Another passage about the kidney."]}
LINES = {"R12959": "R12959 | hypotaurine oxidase | Hypotaurine + NADPH + H+ + Oxygen <=> Taurine + NADP+ + H2O | EC 1.14.13.8",
         "RHEA:1": "RHEA:1 | H2O + ATP = ADP + phosphate | Approved"}
PARTS = {"R12959": ["Hypotaurine", "NADPH", "H+", "Oxygen", "Taurine", "NADP+", "H2O"], "RHEA:1": ["H2O", "ATP", "ADP", "phosphate"]}
SEEN = Seen(shown=SHOWN, lines=LINES, parts=PARTS)


def step(ins, outs, enz=(), certainty="stated"):
    s, why = step_from({"inputs": ins, "outputs": outs, "enzymes": [{"name": e} for e in enz], "certainty": certainty})
    assert s is not None, why
    return s


def test_quote_found_names_compounds_is_stated():
    v = ground(step(["Hypotaurine"], ["Taurine"]), {"pmid": "PMID:123", "quote": QUOTE}, SEEN)
    assert v.status == "stated" and v.evidence[0].paper == "PMID:123" and not v.reasons


def test_quote_not_in_shown_text_is_possible():
    v = ground(step(["Hypotaurine"], ["Taurine"]), {"pmid": "123", "quote": "Hypotaurine becomes taurine in the kidney of mice."}, SEEN)
    assert v.status == "possible" and "not in one passage" in v.reasons[0] and v.evidence[0].kind == "common_sense"


def test_quote_must_sit_in_one_passage():
    two = Seen(shown={"1": ["Hypotaurine is oxidised to taurine by", "flavin-containing monooxygenase 1 in the liver."]})
    assert ground(step(["Hypotaurine"], ["Taurine"]), {"pmid": "1", "quote": QUOTE}, two).status == "possible"


def test_quote_of_a_pmid_no_tool_showed_is_possible():
    assert ground(step(["Hypotaurine"], ["Taurine"]), {"pmid": "999", "quote": QUOTE}, SEEN).status == "possible"


def test_quote_must_name_two_things_of_the_step():
    v = ground(step(["Hypotaurine"], ["Cysteine"]), {"pmid": "123", "quote": QUOTE}, SEEN)
    assert v.status == "possible" and "does not name two" in v.reasons[0]


def test_short_quote_is_possible():
    assert ground(step(["Hypotaurine"], ["Taurine"]), {"pmid": "123", "quote": "Hypotaurine to taurine"}, SEEN).status == "possible"


def test_table_text_is_never_a_quote():
    row = "SQS1 Squalene synthase EC 2.5.1.21 At4g34640 is listed in the table of the sterol pathway genes."
    assert is_table(row) and not is_table(QUOTE) and is_table("Gene | Presqualene diphosphate | Squalene | the of a")
    shown = Seen(shown={"7": [row]})
    s = step(["Presqualene diphosphate"], ["Squalene"], enz=["Squalene synthase"])
    v = ground(s, {"pmid": "7", "quote": row}, shown)
    assert v.status == "possible" and v.tags == {"table"}
    assert ground(s, {"pmid": "7", "quote": row}, shown, strict=False).status == "stated"


def test_enzyme_name_does_not_count_as_the_compound():
    shown = Seen(shown={"7": ["The enzyme squalene synthase is found in the endoplasmic reticulum of all plant cells."]})
    s = step(["Presqualene diphosphate"], ["Squalene"], enz=["Squalene synthase"])
    v = ground(s, {"pmid": "7", "quote": "The enzyme squalene synthase is found in the endoplasmic reticulum of all plant cells."}, shown)
    assert v.status == "possible" and "one compound and its enzyme" in v.reasons[0]


def test_returned_id_naming_a_compound_is_filled():
    v = ground(step(["Hypotaurine", "NADPH"], ["Taurine"]), {"id": "r12959"}, SEEN)
    assert v.status == "filled" and v.evidence[0].db == "KEGG" and v.evidence[0].accession == "R12959"


def test_id_no_tool_returned_is_possible():
    v = ground(step(["Hypotaurine"], ["Taurine"]), {"id": "R99999"}, SEEN)
    assert v.status == "possible" and "no tool returned" in v.reasons[0]


def test_id_whose_line_names_no_compound_is_possible():
    assert ground(step(["Glucose"], ["Pyruvate"]), {"id": "R12959"}, SEEN).status == "possible"


def test_reaction_of_currency_only_cannot_ground_a_step():
    assert canon_id("rhea 1") == "RHEA:1" and canon_id("RHEA:1") == "RHEA:1"
    only = Seen(lines={"R1": "R1 | ATP hydrolysis | ATP + H2O <=> ADP + Orthophosphate"}, parts={"R1": ["ATP", "H2O", "ADP", "Orthophosphate"]})
    v = ground(step(["ATP", "Glucose"], ["ADP"]), {"id": "R00001"}, only)  # a step with a real compound, but the reaction has none
    assert v.status == "possible" and "no tool returned" in v.reasons[0]
    only.lines["R00001"], only.parts["R00001"] = "R00001 | x | Glucose + ATP <=> Glucose 6-phosphate + ADP", ["ATP", "ADP"]
    v = ground(step(["ATP", "Glucose"], ["ADP"]), {"id": "R00001"}, only)  # the line names glucose, the reaction's parts are only currency
    assert v.status == "possible" and v.tags == {"currency"}


def test_organism_without_a_gene_makes_a_filled_step_possible():
    no = Seen(shown=SHOWN, lines=LINES, parts=PARTS, organism=lambda ident: "ath has no gene for EC 1.14.13.8")
    v = ground(step(["Hypotaurine"], ["Taurine"]), {"id": "R12959"}, no)
    assert v.status == "possible" and v.tags == {"organism"} and "no gene" in v.reasons[0]
    assert ground(step(["Hypotaurine"], ["Taurine"]), {"id": "R12959"}, no, strict=False).status == "filled"


def test_no_source_and_model_possible_stay_possible():
    assert ground(step(["Hypotaurine"], ["Taurine"]), {}, SEEN).status == "possible"
    v = ground(step(["Hypotaurine"], ["Taurine"], certainty="possible"), {"pmid": "123", "quote": QUOTE}, SEEN)
    assert v.status == "possible" and v.evidence[0].kind == "paper"


def test_quote_wins_over_id_and_both_evidences_kept():
    v = ground(step(["Hypotaurine"], ["Taurine"]), {"pmid": "123", "quote": QUOTE, "id": "R12959"}, SEEN)
    assert v.status == "stated" and [e.kind for e in v.evidence] == ["paper", "db"]
