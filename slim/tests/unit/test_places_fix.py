"""Job 7 (ERRORS.md F1, F3, F4): a place is inferred only from both sides and never from a step that runs the
other way; spellings of one place are one key; a tissue or species stays on the step as a note, not as a place."""
from t2pw_slim.build import places as P
from t2pw_slim.build.merge import merge
from t2pw_slim.build.place_infer import infer
from t2pw_slim.llm.schema import parse_extraction
from t2pw_slim.model import Evidence, Pathway
from t2pw_slim.out.drawing import to_drawing_model


def step(ins, outs, enz=None, place=None):
    return {"kind": "reaction", "inputs": [{"name": n} for n in ins], "outputs": [{"name": n} for n in outs],
            "enzymes": [{"name": enz}] if enz else [], "place": place, "quote": "q"}


def build(steps):
    return merge(Pathway(name="t", organism="x"), parse_extraction({"steps": steps, "regulations": []}))


# proline run 20261215-015710: R1 glutamate -> P5C (no place), R4 P5C -> proline (no place); the breakdown route
# R6 proline -> P5C and R7 P5C -> glutamate sits in the mitochondrion
PROLINE = [step(["glutamate"], ["P5C"], "P5CS"), step(["P5C"], ["proline"], "P5CR"),
           step(["proline"], ["P5C"], "ProDH", "mitochondrion"), step(["P5C"], ["glutamate"], "P5CDH", "mitochondrion")]


def test_breakdown_neighbour_that_runs_the_other_way_gives_no_place():
    pw = build(PROLINE)
    assert infer(pw) == []
    assert pw.by_id()["r1"].place is None and pw.by_id()["r2"].place is None


def test_both_sides_agreeing_gives_the_place_and_keeps_the_note():
    pw = build([step(["A"], ["B"], "E1", "plastid"), step(["B"], ["C"], "E2"), step(["C"], ["D"], "E3", "plastid")])
    assert infer(pw) == ["r2"]
    r = pw.by_id()["r2"]
    assert r.place == "plastid" and r.place_inferred
    assert any(n.about == "r2" and n.text.startswith("Place inferred") for n in pw.notes)


def test_one_side_only_gives_a_place_only_at_the_end_of_the_route_and_disagreeing_sides_give_none():
    pw = build([step(["A"], ["B"], "E1", "plastid"), step(["B"], ["C"], "E2")])  # last step: a guess (job 14)
    assert infer(pw) == ["r2"] and pw.by_id()["r2"].place_from
    assert infer(build([step(["A"], ["B"], "E1"), step(["B"], ["C"], "E2", "plastid")])) == ["r1"]
    # two stated neighbours on the one side are no route-end guess; job 85 then spreads the place they share
    pw = build([step(["A"], ["B"], "E1", "plastid"), step(["X"], ["B"], "E4", "plastid"), step(["B"], ["C"], "E2")])
    assert infer(pw, guess=False) == [] and infer(pw) == ["r3"]
    assert infer(build([step(["A"], ["B"], "E1", "cytosol"), step(["B"], ["C"], "E2"),
                        step(["C"], ["D"], "E3", "plastid")])) == []


def test_spellings_of_one_place_are_one_key():
    assert P.key_for("endoplasmic reticulum (ER)") == P.key_for("endoplasmic reticulum") == "endoplasmic_reticulum"
    assert P.key_for("chloroplast") == P.key_for("Plastids") == P.key_for("chloroplastic") == "plastid"
    assert P.key_for("intermembrane space of mitochondria") == "mitochondrial_intermembrane_space"
    assert P.key_for("matrix") == P.key_for("Mitochondrial matrix") == P.key_for("mitochondria") == "mitochondrion"
    assert P.key_for("OEM") == P.key_for("outer envelope membrane") == "chloroplast_outer_membrane"
    assert P.key_for("odd place (a long bracket)") == "odd_place_a_long_bracket"  # not a short form
    assert P.key_for("thylakoid (lumen)") != P.key_for("thylakoid") and P.key_for("chloroplast (stroma)") != "plastid"
    assert P.key_for("Outer envelope membrane (OEM)") == "chloroplast_outer_membrane"
    assert P.key_for("plastid envelope") == "plastid_envelope" and P.seed_go("plastid_envelope") == "GO:0009526"
    for k in ("chloroplast_outer_membrane", "chloroplast_inner_membrane", "chloroplast_envelope"):
        assert P.seed_go(k).startswith("GO:")
    assert P.seed_go("chloroplast_outer_membrane") == "GO:0009707"


def test_a_tissue_or_species_stays_on_the_step_but_is_no_place():
    for name in ("melon fruit", "detached leaves", "bacteria and yeasts", "tomato", "petunia and rose petals"):
        assert P.is_context(name), name
    for name in ("cytosol", "root plastids", "thylakoid lumen", "Golgi", None, "tomato fruit chromoplasts",
                 "root amyloplasts", "root leucoplasts", "seedling glyoxysomes", "seed oil bodies", "petal tonoplast",
                 "leaf ER", "yeast microsomes"):
        assert not P.is_context(name), name
    pw = build([step(["A"], ["B"], "E1", "melon fruit"),
                {"kind": "transport", "cargo": ["B"], "from_place": "cytosol", "to_place": "tomato", "quote": "q"}])
    kinds = {p.key: p.kind for p in pw.places}
    assert kinds["melon_fruit"] == kinds["tomato"] == "tissue" and kinds["cytosol"] == "compartment"
    r = pw.by_id()["r1"]
    assert r.place is None
    assert any(n.about == "r1" and '"melon fruit"' in n.text for n in pw.notes)
    assert any(n.about == "t1" and '"tomato"' in n.text for n in pw.notes)
    dm = to_drawing_model(pw)
    assert not any("melon" in str(s.get("name", "")).lower() for s in dm["biological_states"])  # no area
    assert not any("tomato" in str(s.get("name", "")).lower() for s in dm["subcellular_locations"] + dm["cell_types"])
    assert Pathway.from_dict(pw.to_dict()).by_id()["r1"].place is None


def test_a_steps_place_is_a_compartment():
    """Job 82: a cell, a body fluid or a bare "membrane" is no place; a qualified compartment is the compartment."""
    for name in ("cells", "intracellular", "glial cells", "human feces", "urine", "membrane", "total membrane fraction"):
        assert P.is_context(name), name
    assert not P.is_context("cells", ends=True)  # a transport end is unchanged
    for name in ("follicle lumen", "secretory granules", "nuclear envelope", "bloodstream", "lipid droplets"):
        assert not P.is_context(name), name
    assert P.key_for("brain mitochondria") == P.key_for("Mitochondrion matrix") == "mitochondrion"
    assert P.key_for("liver microsomes") == "er_membrane" and P.key_for("plant cell wall") == "cell_wall"
    assert P.key_for("IMM") == "mitochondrial_inner_membrane" and P.key_for("cell matrix") == "cell_matrix"


def test_one_place_from_uniprot_values():
    from t2pw_slim.lookup.db_place import one_place
    assert one_place([["Cytoplasm, cytosol"]]) == "cytosol" == one_place([["Cytoplasm", "Nucleus"]])
    assert one_place([["Plastid, chloroplast membrane"]]) == "plastid"
    assert one_place([["Mitochondrion", "Mitochondrion inner membrane"]]) == "mitochondrion"
    assert one_place([["Cytoplasm", "Mitochondrion"]]) is None is one_place([["Membrane"]])
    assert one_place([["Cytoplasm", "Nucleus"], ["Nucleus"]]) is None
    assert one_place([["Membrane", "Plastid, chloroplast"]]) == "plastid"
    assert one_place([["Membrane"], ["Plastid, chloroplast"]]) is None  # another enzyme's "Membrane" still counts
    assert one_place([["Endoplasmic reticulum membrane", "Microsome"]]) == "er_membrane"
    assert one_place([["Cytoplasmic vesicle, secretory vesicle lumen"]]) is None


def test_a_tissue_end_of_a_transport_gives_no_step_a_place():
    pw = build([step(["A"], ["B"], "E1"),
                {"kind": "transport", "cargo": ["B"], "from_place": "hepatocytes", "to_place": "cytosol", "quote": "q"}])
    assert infer(pw) == [] and pw.by_id()["r1"].place is None
    pw = build([{"kind": "transport", "cargo": ["A"], "from_place": "cytosol", "to_place": "blood", "quote": "q"},
                step(["A"], ["B"], "E1")])
    assert infer(pw) == [] and pw.by_id()["r1"].place is None  # a guess never goes outside the cell


def test_reading_off_a_cell_word_makes_no_new_place():
    """Job 82 review: C1 to C3."""
    for name in ("cell envelope", "bacterial envelope", "tissue stroma"):
        assert P.key_for(name) not in P.KNOWN and not P.is_context(name), name
    assert P.key_for("host cytosol") != P.key_for("bacterial cytoplasm")
    for name in ("sarcolemma", "cristae", "lipid rafts", "microvilli", "plasmodesmata", "IMS side"):
        assert not P.is_context(name), name
    for name in ("whole body", "ketone bodies", "gastric wall"):
        assert P.is_context(name), name
    pw = build([{"kind": "transport", "cargo": ["glutamine"], "from_place": "astrocyte cytosol",
                 "to_place": "neuronal cytosol", "quote": "q"}])
    assert (pw.transports[0].from_place, pw.transports[0].to_place) == ("astrocyte_cytosol", "neuronal_cytosol")


def test_the_reviewed_entries_of_an_ec_decide_only_when_every_one_has_a_location():
    """Job 85: an entry with no location may be the isoform that sits elsewhere; a cut answer decides nothing."""
    from t2pw_slim.lookup.db_place import joined, one_place, step_ecs
    cyt, mito = {"P1": ["Cytoplasm, cytosol"]}, {"P2": ["Mitochondrion matrix"]}
    assert one_place(list(joined([cyt]).values())) == "cytosol"
    assert one_place(list(joined([cyt, mito]).values())) is None
    assert joined([{**cyt, "P3": []}]) == {} == joined([cyt, None]) == joined([{}])
    pw = build([step(["A"], ["B"], "E1")])
    r = pw.by_id()["r1"]
    p = pw.protein(r.enzymes[0])
    r.ec, p.ec = ["1.1.1.1", "1.1.1.-"], ["2.7.1.1", "1.1.1.1"]
    assert step_ecs(pw, r) == ["1.1.1.1", "2.7.1.1"]  # a paper enzyme's EC counts, a partial one does not
    p.evidence.append(Evidence(kind="db", db="UniProt", accession="Q1", note="name search, score 0.8"))
    assert step_ecs(pw, r) == ["1.1.1.1"]  # a loose UniProt name match is not trusted


def test_a_soluble_place_spreads_along_the_route_from_any_placed_neighbour():
    """Job 85: repeated until nothing changes, labelled as taken from the neighbours, never as paper or database."""
    from t2pw_slim.build.place_infer import spread
    pw = build([step(["A"], ["B"], "E1", "cytosol"), step(["B"], ["C"], "E2"), step(["C"], ["D"], "E3")])
    assert spread(pw) == ["r2", "r3"]
    r = pw.by_id()["r3"]
    assert r.place == "cytosol" and r.place_inferred and r.place_from == "the steps next to it (r2)"
    assert not any(e.kind == "db" for e in r.evidence)


def test_a_place_does_not_spread_from_a_membrane_across_a_transport_or_between_two_places():
    from t2pw_slim.build.place_infer import spread
    for place in ("plasma membrane", "mitochondrial outer membrane", "extracellular", "follicle lumen"):
        assert spread(build([step(["A"], ["B"], "E1", place), step(["B"], ["C"], "E2")])) == [], place
    moved = {"kind": "transport", "cargo": ["B"], "from_place": "cytosol", "to_place": "mitochondrion", "quote": "q"}
    assert spread(build([step(["A"], ["B"], "E1", "cytosol"), step(["B"], ["C"], "E2"), moved])) == []
    assert spread(build([step(["A"], ["B"], "E1", "cytosol"), step(["B"], ["C"], "E2"),
                         step(["C"], ["D"], "E3", "plastid")])) == []


def test_no_place_spreads_against_what_uniprot_says_of_the_step():
    from t2pw_slim.build.place_infer import spread
    for seen, got in ((["plasma_membrane"], []), (["mitochondrial_outer_membrane"], []), (["mitochondrial_inner_membrane"], ["r2"])):
        pw = build([step(["A"], ["B"], "E1", "mitochondrion"), step(["B"], ["C"], "E2")])
        pw.run["uniprot_places"] = {"r2": seen}
        assert spread(pw) == got, seen


def test_an_organelle_spreads_only_to_an_enzyme_uniprot_puts_there_and_a_guess_spreads_nowhere():
    from t2pw_slim.build.place_infer import spread
    for place in ("mitochondrion", "peroxisome"):
        assert spread(build([step(["A"], ["B"], "E1", place), step(["B"], ["C"], "E2")])) == [], place
    assert spread(build([step(["A"], ["B"], "E1", "plastid"), step(["B"], ["C"], "E2")])) == ["r2"]
    pw = build([step(["A"], ["B"], "E1", "cytosol"), step(["B"], ["C"], "E2")])
    pw.by_id()["r1"].place_from = "the one step next to it (a guess)"
    assert spread(pw) == []


def test_go_components_are_the_non_electronic_places_of_an_entry():
    from t2pw_slim.lookup.db_place import go_components
    def x(term, ev):
        return {"database": "GO", "properties": [{"key": "GoTerm", "value": term}, {"key": "GoEvidenceType", "value": ev}]}
    entry = {"uniProtKBCrossReferences": [
        x("C:cytosol", "IDA:UniProtKB"), x("C:nucleus", "IEA:Ensembl"), x("C:chloroplast", "ISM:TAIR"), x("F:kinase activity", "IDA:UniProtKB"),
        x("C:fatty acid synthase complex", "IDA:UniProtKB"), x("C:extracellular exosome", "HDA:UniProtKB"),
        {"database": "KEGG", "id": "hsa:1"}]}
    assert go_components(entry) == ["cytosol"] and go_components(None) == []
