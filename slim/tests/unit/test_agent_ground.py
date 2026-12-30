"""The grounding check of the search loop: pure functions on literal strings (no network, no model, no fakes)."""
from t2pw_slim.llm.agent_ground import Seen, Verdict, canon_id, ground, is_table, split_amounts, subject_groups, take_ec, term_ids
from t2pw_slim.llm.agent_tools import entry_fields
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


def test_an_id_is_matched_on_its_equation_and_greek_letters_are_spelled_out():
    s = Seen(lines={"RHEA:2": "RHEA:2 | trpB: Tryptophan synthase | EC 4.2.1.20 | indole + serine = water"},
             parts={"RHEA:2": ["indole", "serine", "H2O"]})
    assert "names none" in ground(step(["Prephenate"], ["Tryptophan"]), {"id": "RHEA:2"}, s).reasons[0]
    g = Seen(lines={"RHEA:3": "RHEA:3 | α-D-glucose 1-phosphate = α-D-glucose 6-phosphate"},
             parts={"RHEA:3": ["α-D-glucose 1-phosphate", "α-D-glucose 6-phosphate"]})
    assert ground(step(["alpha-D-glucose 6-phosphate"], ["alpha-D-glucose 1-phosphate"]), {"id": "RHEA:3"}, g).status == "filled"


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


def _pw(second_status="possible", second_acc="R09250", second_outs=("c4",)):
    from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction
    ev = lambda acc: [Evidence(kind="db", db="KEGG", accession=acc)]  # noqa: E731
    pw = Pathway(name="plastoquinol", organism="Arabidopsis thaliana")
    pw.compounds = [Compound(id=f"c{i}", name=n, side=(n == "PPi")) for i, n in enumerate(["GPP", "IPP", "SPP", "FPP", "PPi"], 1)]
    pw.reactions = [Reaction(id="r6", inputs=[Participant("c1"), Participant("c2")], outputs=[Participant("c3"), Participant("c5")], status="filled", evidence=ev("R09250")),
                    Reaction(id="r7", inputs=[Participant("c1"), Participant("c2")], outputs=[Participant(x) for x in second_outs], status=second_status, evidence=ev(second_acc))]
    return pw


def test_k4_flip_that_copies_a_solid_step_is_named():
    from t2pw_slim.llm.agent_ground import copy_of_solid
    pw = _pw(second_outs=("c3", "c5"))
    assert "r6 already cites R09250" in copy_of_solid(pw, pw.reactions[1])


def test_same_main_compounds_make_a_copy_even_with_another_accession():
    from t2pw_slim.llm.agent_ground import copy_of_solid
    pw = _pw(second_acc="R00001", second_outs=("c3",))
    assert "same main compounds" in copy_of_solid(pw, pw.reactions[1])


def test_steps_of_cofactors_alone_are_copies_only_when_they_hold_the_same():
    from t2pw_slim.llm.agent_ground import copy_of_solid
    from t2pw_slim.model import Compound, Participant, Pathway, Reaction
    names = ["NAD+", "ATP", "NADP+", "ADP", "NADH", "NADPH", "NAD(+)", "H+"]
    pw = Pathway(name="NAD metabolism", organism="x", compounds=[Compound(id=n, name=n, side=True) for n in names])
    of = lambda i, a, b: Reaction(id=i, status="filled", inputs=[Participant(x) for x in a], outputs=[Participant(x) for x in b])  # noqa: E731
    pw.reactions = [of("r1", ["NAD+", "ATP"], ["NADP+", "ADP"]), of("r2", ["NADH", "ATP"], ["NADPH", "ADP"]),
                    of("r3", ["NAD(+)", "ATP"], ["NADP+", "ADP", "H+"])]
    assert copy_of_solid(pw, pw.reactions[1]) == "" and "r1 has the same" in copy_of_solid(pw, pw.reactions[2])


def test_a_new_step_is_no_copy_and_a_possible_step_is_no_copy_target():
    from t2pw_slim.llm.agent_ground import copy_of_solid
    pw = _pw(second_acc="R00001", second_outs=("c4",))
    assert copy_of_solid(pw, pw.reactions[1]) == ""
    pw.reactions[0].status = "possible"
    pw.reactions[1].evidence[0].accession = "R09250"
    assert copy_of_solid(pw, pw.reactions[1]) == ""


def test_k4_tag_only_when_an_id_outweighs_the_models_possible():
    ln = {"R12959": LINES["R12959"]}
    seen = Seen(lines=ln, parts=PARTS)
    assert "k4" in ground(step(["Hypotaurine"], ["Taurine"], certainty="possible"), {"id": "R12959"}, seen).tags
    assert "k4" not in ground(step(["Hypotaurine"], ["Taurine"], certainty="stated"), {"id": "R12959"}, seen).tags


def test_amount_is_read_off_a_shown_equation_only():
    lines = ["R07644 | ligase | 6 ATP + 3 L-Serine <=> Enterochelin + 6 AMP | EC 6.3.2.14",
             "RHEA:1 | 2 H(+) + 17beta-estradiol = 3 H2O + n H2O | Approved"]
    s = step(["6 ATP", "3 L-Serine", {"name": "2 H(+)", "coef": 4}], ["17 beta-estradiol", "3 H2O", "2 H2O", "n H2O"])
    split_amounts(s, lines[:1])
    assert [(p.name, p.coef) for p in s.inputs] == [("ATP", 6.0), ("L-Serine", 3.0), ("2 H(+)", 4.0)]
    split_amounts(s, lines)
    assert (s.inputs[2].name, s.inputs[2].coef) == ("H(+)", 4.0)  # the model's own coef stays
    # the database writes 17beta-estradiol, so "17 beta-estradiol" is no term and stays a name
    assert [p.name for p in s.outputs][1:] == ["H2O", "2 H2O", "n H2O"]  # not shown, and "n" is no amount


def test_term_ids_pairs_definition_names_with_equation_ids():
    entry = """ENTRY       R05146                      Reaction
DEFINITION  Dodecanoyl-[acyl-carrier protein] + KDO2-lipid IVA <=> Acyl-carrier
            protein + 2 H2O
EQUATION    C05223 + C06025 <=> C00229 + 2 C00001"""
    assert term_ids(entry, {}) == {"Dodecanoyl-[acyl-carrier protein]": "C05223", "KDO2-lipid IVA": "C06025",
                               "Acyl-carrier protein": "C00229", "H2O": "C00001"}


def test_term_ids_gives_nothing_for_a_side_whose_lines_do_not_match():
    assert term_ids("DEFINITION  A + B <=> Glycan\nEQUATION    C00001 <=> G00001", {}) == {}


def test_term_ids_sets_no_id_for_a_name_read_with_two_c_numbers():
    seen = {}
    for cid in ("C00146", "C15584", "C00146"):
        term_ids(f"DEFINITION  Phenol <=> Catechol\nEQUATION    {cid} <=> C00090", seen)
    assert seen == {"Phenol": "", "Catechol": "C00090"}


def test_two_molecules_written_as_one_name_are_two_participants():
    s, _ = step_from({"inputs": ["Fe2+ + O2", "NAD+", "(+)-limonene"], "outputs": [{"name": "H+ + 2 H2O", "coef": 3}]})
    split_amounts(s, ["R1 | x | A <=> H+ + 2 H2O"])
    assert [p.name for p in s.inputs] == ["Fe2+", "O2", "NAD+", "(+)-limonene"]
    assert [(p.name, p.coef) for p in s.outputs] == [("H+", None), ("H2O", 2.0)]


def test_a_cofactor_the_pathway_is_named_for_is_a_main_compound_except_where_it_is_cycled():
    assert subject_groups("NAD Metabolism") == {"nad"} and subject_groups("Pantothenate and CoA biosynthesis") == {"coa"}
    assert not subject_groups("Pentose phosphate pathway") and not subject_groups("Glycerol metabolism")
    parts = {"RHEA:4": ["NAD(+)", "ATP", "ADP", "NADP(+)", "H(+)"], "RHEA:5": ["NADH", "ATP", "ADP", "NADPH"],
             "RHEA:6": ["NADH", "H2O2", "NAD+", "H2O"]}
    s = Seen(lines={k: k for k in parts}, parts=parts, subject=subject_groups("NAD Metabolism"))
    kinase = step(["NAD+", "ATP"], ["NADP+", "ADP"])
    assert ground(kinase, {"id": "RHEA:4"}, s).status == ground(step(["NADH", "ATP"], ["NADPH", "ADP"]), {"id": "RHEA:5"}, s).status == "filled"
    assert ground(kinase, {"id": "RHEA:4"}, Seen(lines=s.lines, parts=parts)).status == "possible"  # no such subject
    assert ground(step(["NADH", "O2"], ["NAD+", "H2O"]), {"id": "RHEA:6"}, s).status == "possible"  # only cycled
    assert "names none" in ground(step(["Ethanol", "NAD+"], ["Acetaldehyde", "NADH"]), {"id": "RHEA:4"}, s).reasons[0]
    assert "names none" in ground(step(["NAD+", "H2O"], ["nicotinamide riboside", "phosphate"]), {"id": "RHEA:4"}, s).reasons[0]  # another main compound
    assert ground(step(["NADP+", "H2O"], ["NAD+", "phosphate"]), {"id": "RHEA:4"}, s).status == "possible"  # the kinase is not its phosphatase
    assert ground(step(["NADP+"], ["NAD+"]), {"id": "RHEA:4"}, s).status == "possible"  # nor with the phosphate left out



def test_a_step_takes_the_ec_of_its_own_record_only():
    s = Seen(sides={"RHEA:5": (["L-kynurenine", "H2O"], ["anthranilate", "L-alanine"])})
    taken = lambda st, ecs: (take_ec(st, v := Verdict("filled", record="RHEA:5"), s, lambda _: ecs), v)[1]  # noqa: E731
    mine = lambda ec, name="kynureninase": step_from({"inputs": ["kynurenine", "H2O"], "outputs": ["anthranilate", "alanine"],  # noqa: E731
                                                      "enzymes": [{"name": name, "ec": ec}]})[0]
    st = mine("EC 1.13.11.1")
    v = taken(st, ["3.7.1.3"])
    assert (st.enzymes[0].name, st.enzymes[0].ec, v.ec) == ("kynureninase", "3.7.1.3", ["3.7.1.3"]) and "1.13.11.1" in v.note
    assert taken(st := mine(None, "EC 1.1.1.1"), ["3.7.1.3"]).ec and st.enzymes[0].name == "EC 3.7.1.3"
    for ec, record in (("3.7.1.3", ["3.7.1.3", "1.1.1.1"]), ("1.13.11.1", []), ("1.13.11.1", ["3.7.1.-"])):
        assert not taken(st := mine(ec), record).ec and st.enzymes[0].ec == ec
    st = mine(None)
    assert taken(st, ["3.7.1.3"]).ec == ["3.7.1.3"] and st.enzymes[0].ec is None  # the reaction takes it, the protein does not
    paper = Seen(sides=s.sides, shown={"1": ["Kynureninase (EC 1.13.11.1) was assayed."]})
    take_ec(st := mine("1.13.11.1"), v := Verdict("stated", record="RHEA:5"), paper, lambda _: ["3.7.1.3"])
    assert not v.ec and st.enzymes[0].ec == "1.13.11.1"  # printed in a shown passage: the paper's, not the model's
    neighbour = step_from({"inputs": ["anthranilate"], "outputs": ["catechol"], "enzymes": [{"name": "x", "ec": "1.14.12.1"}]})[0]
    assert not taken(neighbour, ["3.7.1.3"]).ec  # one shared compound: the record is another reaction


def test_the_kegg_tool_reads_every_enzyme_number():
    d = entry_fields("ENTRY       R00001  Reaction\nNAME        a\nENZYME      2.3.1.24        2.3.1.291\n            2.3.1.299\nPATHWAY     rn00600\n            rn01100")
    assert d["ENZYME"] == "2.3.1.24 2.3.1.291 2.3.1.299" and d["NAME"] == "a" and d["ENTRY"] == "R00001 Reaction"


def test_the_pathways_own_nucleotide_made_from_its_partner_is_named_but_a_step_that_makes_the_partner_is_not():
    from t2pw_slim.llm.agent_ground import title_families
    p = ["ATP", "UDP", "ADP", "UTP"]
    s = Seen(lines={"R00156": "R00156"}, parts={"R00156": p, "R2": ["ATP", "UMP", "ADP", "UDP"]}, subject=subject_groups("Uridine triphosphate biosynthesis"),
             title=title_families("Uridine triphosphate biosynthesis"))
    assert title_families("Uridine triphosphate biosynthesis") == {"utp"}
    assert "names none" not in " ".join(ground(step(["ATP", "UDP"], ["ADP", "UTP"]), {"id": "R00156"}, s).reasons)
    s.lines["R2"] = "R2"
    assert "names none" in " ".join(ground(step(["ATP", "UMP"], ["ADP", "UDP"]), {"id": "R2"}, s).reasons)
    assert "names none" in " ".join(ground(step(["ATP", "UDP"], ["ADP", "UTP"]), {"id": "R00156"}, Seen(lines=s.lines, parts=s.parts, subject=s.subject)).reasons)
    assert ground(step(["ATP", "UDP"], ["ADP", "UTP"]), {"id": "R00156"}, s).status == "filled"  # the title made: passes both checks
    assert ground(step(["ATP", "UTP"], ["ADP", "UDP"]), {"id": "R00156"}, s).status == "possible"  # the title only consumed


def test_a_redox_or_currency_swap_does_not_make_the_pathways_title():
    from t2pw_slim.llm.agent_ground import title_families
    for name, i, o in (("NAD biosynthesis", ["NADH", "O2"], ["NAD+", "H2O"]), ("FAD biosynthesis", ["FADH2", "NAD+"], ["FAD", "NADH"]),
                       ("ATP biosynthesis", ["NADH", "NADP+"], ["NAD+", "NADPH"]), ("Uridine triphosphate biosynthesis", ["NADH", "NADP+"], ["NAD+", "NADPH"])):
        s = Seen(lines={"R00156": "R00156"}, parts={"R00156": i + o}, subject=subject_groups(name), title=title_families(name))
        assert ground(step(i, o), {"id": "R00156"}, s).status == "possible", name


def test_only_a_triphosphate_title_made_from_currency_alone_passes():
    from t2pw_slim.llm.agent_ground import title_families
    def status(name, i, o):
        s = Seen(lines={"R00156": "R00156"}, parts={"R00156": i + o}, subject=subject_groups(name), title=title_families(name))
        return ground(step(i, o), {"id": "R00156"}, s).status
    for name, i, o in (("AMP biosynthesis", ["ATP", "H2O"], ["AMP", "PPi"]), ("ADP biosynthesis", ["ATP", "H2O"], ["ADP", "Pi"]),
                       ("GMP biosynthesis", ["GTP", "H2O"], ["GMP", "PPi"]), ("UMP biosynthesis", ["UTP", "H2O"], ["UMP", "PPi"]),
                       ("Phosphate metabolism", ["ATP", "H2O"], ["ADP", "Pi"]), ("Diphosphate metabolism", ["ATP", "H2O"], ["AMP", "PPi"]),
                       ("Uridine triphosphate biosynthesis", ["ATP", "H2O"], ["ADP", "UTP", "glycerol"])):
        assert status(name, i, o) == "possible", name
    assert status("Uridine triphosphate biosynthesis", ["ATP", "UDP"], ["ADP", "UTP"]) == "filled"
    assert status("ATP biosynthesis", ["GTP", "ADP"], ["GDP", "ATP"]) == "filled"
