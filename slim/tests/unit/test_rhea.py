from t2pw_slim.lookup.rhea import fill
from t2pw_slim.model import Compound, Participant, Pathway, Protein, Reaction

from sample import FakeFetcher, FakeLLM


def part(coef, molid, name):
    return (f'<span class="participant"><span class="stoichiometry">{coef}</span><a data-molid="{molid}">{name}</a>'
            f'<span class="location"></span></span>')


def record(rid, left, right):
    eq = " + ".join(p for p in left) + " = " + " + ".join(p for p in right)
    return {"id": rid, "equation": "eq", "htmlequation": eq, "status": "Approved", "balanced": True, "transport": False}


SDH = record(17737, [part("", "chebi:36208", "shikimate"), part("", "chebi:58349", "NADP(+)")],
             [part("", "chebi:16630", "3-dehydroshikimate"), part("", "chebi:15378", "H(+)"),
              part("", "chebi:57783", "NADPH")])
OTHER = record(99999, [part("", "chebi:1", "something")], [part("", "chebi:2", "else")])


def pathway():
    pw = Pathway(name="Shikimate", organism="Arabidopsis thaliana")
    pw.compounds += [Compound(id="c1", name="3-dehydroshikimate", chebi="CHEBI:16630"),
                     Compound(id="c2", name="shikimic acid", chebi="CHEBI:16119")]
    pw.proteins.append(Protein(id="p1", name="shikimate dehydrogenase", ec=["1.1.1.25"]))
    pw.reactions.append(Reaction(id="r1", inputs=[Participant("c1", 2.0)], outputs=[Participant("c2")], enzymes=["p1"]))
    pw.run["chebi_families"] = {"16119": ["36208"]}  # shikimic acid is the conjugate acid of shikimate
    return pw


def test_nadph_added_and_paper_coef_kept():
    f = FakeFetcher({"ec:1.1.1.25": {"results": [SDH, OTHER]}})
    pw = pathway()
    fill(pw, f, FakeLLM({}))
    r = pw.reactions[0]
    assert r.rhea == "RHEA:17737"
    names = {pw.compound(p.ref).name for p in r.inputs}
    assert "NADPH" in names and "H(+)" in names  # reverse orientation: dehydroshikimate side is the input
    assert r.inputs[0].coef == 2.0  # paper coefficient untouched
    assert set(pw.run["rhea_added"]["r1"]) == {p.ref for p in r.inputs[1:]} | {p.ref for p in r.outputs[1:]}
    assert len(r.inputs) >= 1 and r.outputs[0].ref == "c2"  # nothing the paper stated was removed


def test_tie_goes_to_llm_and_none_is_accepted():
    twin = dict(SDH, id=11111)
    f = FakeFetcher({"ec:1.1.1.25": {"results": [SDH, twin]}})
    pw = pathway()
    llm = FakeLLM({"rhea-pick": {"pick": "none", "why": "neither"}})
    fill(pw, f, llm)
    assert pw.reactions[0].rhea is None and llm.asked
    assert any("none was picked" in n.text for n in pw.notes)


def test_main_compound_on_wrong_side_does_not_match():
    f = FakeFetcher({"ec:1.1.1.25": {"results": [record(5, [part("", "chebi:16630", "x"), part("", "chebi:36208", "y")],
                                                         [part("", "chebi:3", "z")])]}})
    pw = pathway()
    fill(pw, f, FakeLLM({}))
    assert pw.reactions[0].rhea is None


# fix 5: a tighter fit -------------------------------------------------------------------------------------------------
LIGASE = record(10132, [part("", "chebi:16150", "benzoate"), part("", "chebi:30616", "ATP"), part("", "chebi:57287", "CoA")],
                [part("", "chebi:57369", "benzoyl-CoA"), part("", "chebi:456215", "AMP"),
                 part("", "chebi:33019", "diphosphate")])
HYDROLYSIS = record(40155, [part("", "chebi:57369", "benzoyl-CoA"), part("", "chebi:15377", "H2O")],
                    [part("", "chebi:16150", "benzoate"), part("", "chebi:57287", "CoA"), part("", "chebi:15378", "H(+)")])


def benzaldehyde(enzyme="thioesterase PhTE1"):
    pw = Pathway(name="Benzaldehyde biosynthesis", organism="Petunia x hybrida")
    pw.compounds += [Compound(id="c1", name="benzoyl-CoA", chebi="CHEBI:15515"),
                     Compound(id="c2", name="benzoate", chebi="CHEBI:16150"),
                     Compound(id="c3", name="CoA", chebi="CHEBI:15346", side=True)]
    pw.reactions.append(Reaction(id="r6", inputs=[Participant("c1")], outputs=[Participant("c2"), Participant("c3")]))
    if enzyme:
        pw.proteins.append(Protein(id="p1", name=enzyme))
        pw.reactions[0].enzymes.append("p1")
    pw.run["chebi_families"] = {"15515": ["57369"], "15346": ["57287"]}
    return pw


def test_benzaldehyde_r6_ligase_read_backwards_is_refused():
    f = FakeFetcher({"chebi:15515 chebi:16150": {"results": [LIGASE]}})
    pw = benzaldehyde()
    fill(pw, f, FakeLLM({"rhea-pick": {"pick": "RHEA:10132", "why": "x"}}))  # even a wrong LLM yes cannot bring it back
    assert pw.reactions[0].rhea is None
    assert not pw.run.get("rhea_added")


def test_single_fit_by_compounds_is_confirmed_by_the_llm():
    f = FakeFetcher({"chebi:15515 chebi:16150": {"results": [HYDROLYSIS]}})
    pw = benzaldehyde()
    llm = FakeLLM({"rhea-pick": {"pick": "RHEA:40155", "why": "thioester hydrolysis"}})
    fill(pw, f, llm)
    assert pw.reactions[0].rhea == "RHEA:40155" and llm.asked
    assert len(llm.asked) == 1
    pw2 = benzaldehyde()
    fill(pw2, FakeFetcher({"chebi:15515 chebi:16150": {"results": [HYDROLYSIS]}}),
         FakeLLM({"rhea-pick": {"pick": "none", "why": "no"}}))
    assert pw2.reactions[0].rhea is None
    assert any("did not confirm" in n.text for n in pw2.notes)


def test_record_that_makes_atp_adds_no_side_molecules_without_a_kinase():
    f = FakeFetcher({"chebi:15515 chebi:16150": {"results": [LIGASE]}})
    pw = benzaldehyde(enzyme=None)
    fill(pw, f, FakeLLM({"rhea-pick": {"pick": "RHEA:10132", "why": "x"}}))
    assert pw.reactions[0].rhea == "RHEA:10132"
    assert not pw.run.get("rhea_added")
    assert any("no kinase, ligase or synthetase is named" in n.text for n in pw.notes)


ACC = record(11308, [part("", "chebi:57288", "acetyl-CoA"), part("", "chebi:30616", "ATP"),
                     part("", "chebi:17544", "hydrogencarbonate")],
             [part("", "chebi:456216", "ADP"), part("", "chebi:15378", "H(+)"), part("", "chebi:57384", "malonyl-CoA"),
              part("", "chebi:43474", "phosphate")])


def test_hexadecanoic_r1_has_one_atp():
    pw = Pathway(name="Hexadecanoic acid biosynthesis", organism="Arabidopsis thaliana")
    pw.compounds += [Compound(id="c1", name="acetyl-CoA", chebi="CHEBI:15351"),
                     Compound(id="c2", name="ATP", chebi="CHEBI:15422", side=True),
                     Compound(id="c3", name="bicarbonate", chebi="CHEBI:17544"),
                     Compound(id="c4", name="malonyl-CoA", chebi="CHEBI:15531")]
    pw.proteins.append(Protein(id="p1", name="acetyl-CoA carboxylase", ec=["6.4.1.2"]))
    pw.reactions.append(Reaction(id="r1", inputs=[Participant("c1"), Participant("c2"), Participant("c3")],
                                 outputs=[Participant("c4")], enzymes=["p1"]))
    pw.run["chebi_families"] = {"15351": ["57288"], "15531": ["57384"]}
    fill(pw, FakeFetcher({"ec:6.4.1.2": {"results": [ACC]}}), FakeLLM({}))
    r = pw.reactions[0]
    assert r.rhea == "RHEA:11308"
    names = [pw.compound(p.ref).name for p in r.inputs + r.outputs]
    assert names.count("ATP") == 1 and not any("ATP(" in n for n in names)
    assert "ADP" in names and "phosphate" in names
    assert sum(1 for c in pw.compounds if "ATP" in c.name) == 1


def test_tie_goes_to_llm_with_the_leaner_record_first():
    lean = record(1, [part("", "chebi:36208", "shikimate"), part("", "chebi:58349", "NADP(+)")],
                  [part("", "chebi:16630", "3-dehydroshikimate"), part("", "chebi:57783", "NADPH")])
    fat = record(2, [part("", "chebi:36208", "shikimate"), part("", "chebi:58349", "NADP(+)"), part("", "chebi:99", "X")],
                 [part("", "chebi:16630", "3-dehydroshikimate"), part("", "chebi:57783", "NADPH")])
    pw = pathway()
    fill(pw, FakeFetcher({"ec:1.1.1.25": {"results": [fat, lean]}}), FakeLLM({"rhea-pick": {"pick": "none", "why": "?"}}))
    assert pw.reactions[0].rhea is None
    assert any("none was picked: RHEA:1, RHEA:2" in n.text for n in pw.notes)  # the extra part orders, it never decides


def test_refused_record_leaves_its_reason():
    pw = benzaldehyde()
    fill(pw, FakeFetcher({"chebi:15515 chebi:16150": {"results": [LIGASE]}}), FakeLLM({}))
    assert any("refused" in n.text and "thioesterase PhTE1" in n.text for n in pw.notes)


SCS = record(17661, [part("", "chebi:30031", "succinate"), part("", "chebi:30616", "ATP"), part("", "chebi:57287", "CoA")],
             [part("", "chebi:57292", "succinyl-CoA"), part("", "chebi:456216", "ADP"), part("", "chebi:43474", "phosphate")])


def test_tca_succinyl_coa_synthetase_making_atp_still_matches():
    pw = Pathway(name="TCA cycle", organism="Arabidopsis thaliana")
    pw.compounds += [Compound(id="c1", name="succinyl-CoA", chebi="CHEBI:57292"),
                     Compound(id="c2", name="succinate", chebi="CHEBI:30031")]
    pw.proteins.append(Protein(id="p1", name="succinyl-CoA synthetase", ec=["6.2.1.5"]))
    pw.reactions.append(Reaction(id="r1", inputs=[Participant("c1")], outputs=[Participant("c2")], enzymes=["p1"]))
    fill(pw, FakeFetcher({"ec:6.2.1.5": {"results": [SCS]}}), FakeLLM({}))
    r = pw.reactions[0]
    assert r.rhea == "RHEA:17661"
    assert {"ATP", "ADP", "phosphate", "CoA"} <= {pw.compound(p.ref).name for p in r.inputs + r.outputs}


def test_cyclohydrolase_releasing_water_matches():
    rec = record(18445, [part("", "chebi:58467", "FAICAR")], [part("", "chebi:58053", "IMP"), part("", "chebi:15377", "H2O")])
    pw = Pathway(name="Purine", organism="Arabidopsis thaliana")
    pw.compounds += [Compound(id="c1", name="FAICAR", chebi="CHEBI:58467"), Compound(id="c2", name="IMP", chebi="CHEBI:58053")]
    pw.proteins.append(Protein(id="p1", name="IMP cyclohydrolase", ec=["3.5.4.10"]))
    pw.reactions.append(Reaction(id="r1", inputs=[Participant("c1")], outputs=[Participant("c2")], enzymes=["p1"]))
    fill(pw, FakeFetcher({"ec:3.5.4.10": {"results": [rec]}}), FakeLLM({}))
    assert pw.reactions[0].rhea == "RHEA:18445"


# threonine (PMID 19455135): r1 puts aspartate kinase on aspartate -> aspartate semialdehyde (the AspP/ASA swap)
AK = record(13233, [part("", "chebi:29991", "L-aspartate"), part("", "chebi:30616", "ATP")],
            [part("", "chebi:57535", "4-phospho-L-aspartate"), part("", "chebi:456216", "ADP")])


def threonine():
    pw = Pathway(name="Threonine biosynthesis", organism="Arabidopsis thaliana")
    pw.compounds += [Compound(id="c1", name="aspartate", chebi="CHEBI:29991"),
                     Compound(id="c2", name="aspartate semialdehyde", chebi="CHEBI:537519")]
    pw.proteins.append(Protein(id="p1", name="aspartate kinase", ec=["2.7.2.4"]))
    pw.reactions.append(Reaction(id="r1", inputs=[Participant("c1")], outputs=[Participant("c2")], enzymes=["p1"]))
    return pw


def test_threonine_r1_warns_that_aspartate_kinase_makes_phosphoaspartate():
    pw = threonine()
    fill(pw, FakeFetcher({"ec:2.7.2.4": {"results": [OTHER, AK]}}), FakeLLM({}))
    ck = [c for c in pw.checks if c.name == "rhea_enzyme_expects"]
    assert len(ck) == 1 and ck[0].verdict == "flag" and ck[0].about == "r1"
    d = ck[0].detail
    assert d.startswith("aspartate kinase (EC 2.7.2.4) has 2 Rhea record(s)") and "RHEA:13233" in d
    assert "it makes 4-phospho-L-aspartate, which the step does not name" in d and "ADP" not in d.split("reads")[1].split(":")[1]
    assert pw.reactions[0].rhea is None and len(pw.reactions[0].outputs) == 1  # a warning only


def test_record_read_from_the_step_inputs_and_pair_queries_say_nothing():
    pw = threonine()
    rev = record(13233, AK["htmlequation"].split(" = ")[1:], AK["htmlequation"].split(" = ")[:1])  # written backwards
    fill(pw, FakeFetcher({"ec:2.7.2.4": {"results": [rev]}}), FakeLLM({}))
    assert "reads L-aspartate + ATP -> 4-phospho-L-aspartate + ADP" in pw.checks[0].detail
    pw = threonine()
    pw.proteins[0].ec = []  # no enzyme id: Rhea is asked by the ChEBI pair, which says nothing about the enzyme
    fill(pw, FakeFetcher({"chebi:29991 chebi:537519": {"results": [AK]}}), FakeLLM({}))
    assert not [c for c in pw.checks if c.name == "rhea_enzyme_expects"]


def test_no_flag_without_ids_or_shared_compounds_or_when_a_record_was_refused():
    pw = threonine()
    for c in pw.compounds:
        c.chebi = None
    fill(pw, FakeFetcher({"ec:2.7.2.4": {"results": [OTHER, AK]}}), FakeLLM({}))
    assert not [c for c in pw.checks if c.name == "rhea_enzyme_expects"]  # nothing to compare
    pw = threonine()
    fill(pw, FakeFetcher({"ec:2.7.2.4": {"results": [OTHER]}}), FakeLLM({}))
    assert not [c for c in pw.checks if c.name == "rhea_enzyme_expects"]  # shares no compound
    pw = threonine()  # aspartate -> 4-phospho-L-aspartate named a phosphatase: the record matches, then is refused
    pw.compounds[1].chebi, pw.compounds[1].name, pw.proteins[0].name = "CHEBI:57535", "4-phosphoaspartate", "X phosphatase"
    fill(pw, FakeFetcher({"ec:2.7.2.4": {"results": [AK]}}), FakeLLM({}))
    assert pw.reactions[0].rhea is None and any("refused" in n.text for n in pw.notes)
    assert not [c for c in pw.checks if c.name == "rhea_enzyme_expects"]


def test_count_per_query_and_names_compared_too():
    pw = threonine()
    pw.proteins[0].uniprot = "P00001"
    pw.compounds[0].chebi = "CHEBI:22660"  # a class id for aspartate: matched by name, not id
    pw.compounds.append(Compound(id="c3", name="ATP", chebi="CHEBI:30616", side=True))
    pw.reactions[0].inputs.append(Participant("c3"))
    fill(pw, FakeFetcher({"uniprot:P00001": {"results": [AK]}, "ec:2.7.2.4": {"results": [OTHER]}}), FakeLLM({}))
    d = next(c.detail for c in pw.checks if c.name == "rhea_enzyme_expects")
    assert d.startswith("aspartate kinase (UniProt P00001) has 1 Rhea record(s)")
    assert "it makes 4-phospho-L-aspartate, which the step does not name" in d and "it uses" not in d


def test_nothing_is_added_to_a_step_that_changes_nothing():
    from t2pw_slim.lookup.rhea import apply

    pw = pathway()
    r = pw.reactions[0]
    r.outputs = [Participant("c1")]  # the same compound on both sides
    water = [{"molid": "chebi:16630", "name": "3-dehydroshikimate"}, {"molid": "chebi:15377", "name": "H2O"}]
    best = {"hit": {"rhea_id": "RHEA:1", "equation": "eq"}, "matched": {("in", "c1"): 0}, "orientation": "forward",
            "in_side": water, "out_side": water}
    apply(pw, r, best, {}, "ec:1.1.1.25", sure=True)
    assert [p.ref for p in r.inputs] == ["c1"] == [p.ref for p in r.outputs]


def test_a_compound_on_both_sides_is_read_against_each_side_of_the_record():
    from t2pw_slim.lookup.rhea import apply, orient

    pw = pathway()
    pw.compounds.append(Compound(id="c3", name="H(+)", chebi="CHEBI:15378", side=True))
    r = pw.reactions[0]
    r.inputs, r.outputs = [Participant("c2"), Participant("c3")], [Participant("c1"), Participant("c3")]
    hydron = {"molid": "chebi:15378", "name": "H(+)", "coef": "2"}
    left = [{"molid": "chebi:36208", "name": "shikimate"}, hydron]  # the hydron is second here and third on the right
    right = [{"molid": "chebi:16630", "name": "3-dehydroshikimate"}, {"molid": "chebi:57783", "name": "NADPH"}, hydron]
    best = {**orient(pw, r, left, right, pw.run["chebi_families"]), "hit": {"rhea_id": "RHEA:1", "equation": "eq"}}
    assert best["matched"][("in", "c3")] == 1 and best["matched"][("out", "c3")] == 2 and best["score"] == 4
    apply(pw, r, best, pw.run["chebi_families"], "ec:1.1.1.25")
    assert r.inputs[1].coef == r.outputs[1].coef == 2.0
