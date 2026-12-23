"""Fix 4: names that mean one compound join; real isomers never do (no live calls)."""
from t2pw_slim.build import name_join as J
from t2pw_slim.build.merge import merge
from t2pw_slim.llm.schema import parse_extraction
from t2pw_slim.lookup.compounds import family_near, remerge_same_ids, same_molecule
from t2pw_slim.model import Compound, Participant, Pathway, Reaction


def step(ins, outs, enz=None):
    return {"kind": "reaction", "inputs": [{"name": n} for n in ins], "outputs": [{"name": n} for n in outs],
            "enzymes": [{"name": e} for e in (enz or [])], "place": "plastid", "quote": "q"}


def _merged(steps):
    return merge(Pathway(name="t", organism="Arabidopsis thaliana"), parse_extraction({"steps": steps}))


def _reach(pw, start, goal):
    """True when goal can be reached from start along reaction inputs -> outputs."""
    by = {c.name: c.id for c in pw.compounds}
    seen, todo = {by[start]}, [by[start]]
    while todo:
        x = todo.pop()
        for r in pw.reactions:
            if any(p.ref == x for p in r.inputs):
                for p in r.outputs:
                    if p.ref not in seen:
                        seen.add(p.ref)
                        todo.append(p.ref)
    return by[goal] in seen


def test_hexadecanoic_malonyl_acp_names_join():
    pw = _merged([step(["acetyl-CoA"], ["malonyl-CoA"], ["ACCase"]),
                  step(["malonyl-CoA"], ["malonyl-acyl carrier protein (ACP)"], ["MCAT"]),
                  step(["malonyl-ACP"], ["3-ketoacyl-ACP"], ["KAS"]),
                  step(["3-ketoacyl-ACP"], ["16:0-ACP"]), step(["16:0-ACP"], ["free fatty acids"], ["FATB"])])
    assert _reach(pw, "acetyl-CoA", "free fatty acids")
    assert any("short form" in n.text for n in pw.notes)


def test_proline_typo_and_locant_join_into_one_piece():
    pw = _merged([step(["glutamate"], ["γ-glutamyl phosphate"]),
                  step(["γ-glutamyl phosphate"], ["glutamic semialdehyde"]),
                  step(["glutamic semialdehyde"], ["Δ1-pyrroline-5-carboxlyate"]),
                  step(["Δ1-pyrroline-5-carboxlyate"], ["L-proline"]),
                  step(["ornithine"], ["glutamic-5-semialdehyde"]),
                  step(["proline"], ["Δ1-pyrroline-5-carboxylate"])])
    names = {c.name for c in pw.compounds}
    assert names == {"glutamate", "γ-glutamyl phosphate", "glutamic semialdehyde", "Δ1-pyrroline-5-carboxlyate",
                     "L-proline", "ornithine"}
    assert _reach(pw, "ornithine", "L-proline") and _reach(pw, "glutamate", "L-proline")


def test_threonine_lysine_reaches_lkr():
    pw = _merged([step(["dihydrodipicolinate"], ["lysine"]), step(["Lys", "α-ketoglutarate"], ["saccharopine"], ["LKR"])])
    assert _reach(pw, "dihydrodipicolinate", "saccharopine")


def test_trans_prefix_joins_only_without_cis():
    got = {(frozenset((a, b)), r) for a, b, r in J.pairs(["trans-cinnamic acid", "cinnamic acid", "Phe", "phenylalanine"])}
    assert got == {(frozenset(("Phe", "phenylalanine")), "abbreviation"),
                   (frozenset(("cinnamic acid", "trans-cinnamic acid")), "stereo prefix")}
    assert J.pairs(["trans-cinnamic acid", "cis-cinnamic acid", "cinnamic acid"]) == []
    assert J.pairs(["D-alanine", "L-alanine", "alanine"]) == []
    assert J.pairs(["Lys", "lysine", "D-lysine"]) == [] and J.pairs(["serine", "D-serine"]) == []
    assert J.pairs(["zeatin", "cis-zeatin", "(S)-reticuline", "(R)-reticuline"]) == []


def test_real_isomers_never_join():
    assert J.pairs(["hexadecanoate", "hexadecenoate", "octadecanoyl-ACP", "octadecenoyl-ACP"]) == []
    assert J.pairs(["glucose 6-phosphate", "glucose 1-phosphate", "glucose phosphate"]) == []
    assert J.pairs(["16:0-ACP", "18:0-ACP", "sulfate", "sulfite", "ATP", "ATP(4-)"]) == []
    assert J.pairs(["methylmalonyl-CoA", "ethylmalonyl-CoA"]) == []
    assert J.pairs(["dimethyl sulfide", "dimethyl sulfite", "N-acylethanolamine", "N-acylethanolamide"]) == []
    assert J.pairs(["hydroxybenzoate", "2-hydroxybenzoate", "NO", "NO3-", "GA", "GA3", "coenzyme Q", "coenzyme Q10",
                    "fructose bisphosphate", "fructose 1,6-bisphosphate"]) == []


def test_joined_names_that_chebi_splits_get_a_warning():
    from sample import FakeFetcher
    from t2pw_slim.lookup import compounds

    def ols(i, label):
        return {"response": {"docs": [{"obo_id": "CHEBI:" + i, "label": label, "synonym": []}]}}
    pw = _merged([step(["aconitate"], ["isocitrate"]), step(["trans-aconitate"], ["x"])])
    assert [r for *_, r in pw.run["name_joins"]] == ["stereo prefix"]
    f = FakeFetcher({"'q', 'aconitate'": ols("32805", "aconitate"), "'q', 'trans-aconitate'": ols("15708", "trans-aconitate")})
    compounds.fill_compounds(pw, f)
    acon = next(c for c in pw.compounds if c.name == "aconitate")
    assert acon.chebi == "CHEBI:32805"
    assert any(n.level == "warn" and "CHEBI:15708" in n.text for n in pw.notes if n.about == acon.id)


def test_two_hop_family_joins_charge_forms():
    fam = {"15422": {"57299"}, "30616": {"57299"}}  # ATP and ATP(4-) both link to ATP(3-)
    assert "30616" in family_near(fam, "15422")
    a = Compound(id="c1", name="pyruvic acid", chebi="CHEBI:1")
    b = Compound(id="c2", name="pyruvate", chebi="CHEBI:3")
    assert same_molecule(a, b, {"1": {"2"}, "3": {"2"}}) == "chebi_family"
    assert same_molecule(a, b, {"1": {"2"}, "3": {"4"}}) is None  # different ids, no family: never joined
    pw = Pathway(name="t", organism="x")
    pw.compounds = [a, b, Compound(id="c3", name="lactate")]
    pw.reactions = [Reaction(id="r1", inputs=[Participant(ref="c3")], outputs=[Participant(ref="c2")])]
    assert remerge_same_ids(pw, {"1": {"2"}, "3": {"2"}}) == 1
    assert [c.id for c in pw.compounds] == ["c1", "c3"] and pw.reactions[0].outputs[0].ref == "c1"
    assert "CHEBI:3" in pw.compounds[0].suggestions


def test_two_hop_family_never_joins_two_stereo_forms():
    a = Compound(id="c1", name="L-threonine", chebi="CHEBI:1", inchikey="AYFVYJQAPQTCCC-GBXIJSLDSA-N")
    b = Compound(id="c2", name="D-allothreonine", chebi="CHEBI:3", inchikey="AYFVYJQAPQTCCC-PWNYCUMCSA-N")
    pw = Pathway(name="t", organism="x")
    pw.compounds = [a, b]
    assert remerge_same_ids(pw, {"1": {"2"}, "3": {"2"}}) == 0 and len(pw.compounds) == 2


def test_two_spellings_of_one_side_molecule():
    c = lambda name, chebi=None: Compound(id="c1", name=name, chebi=chebi)  # noqa: E731
    assert same_molecule(c("NADH", "CHEBI:16908"), c("NADH(2-)", "CHEBI:57945")) == "currency_family"
    assert same_molecule(c("H+"), c("H(+)")) == "currency_family"
    for a, b in (("NAD+", "NADP+"), ("NADH", "NAD+"), ("ATP", "ADP"), ("H+", "D-serine"), ("D-serine", "L-serine")):
        assert same_molecule(c(a), c(b)) is None, (a, b)


def test_the_plain_side_molecule_is_the_one_kept():
    pw = Pathway(name="t", organism="x")
    pw.compounds = [Compound(id="c1", name="ammonium", chebi="CHEBI:28938", kegg="C01342"),
                    Compound(id="c2", name="Ammonia", chebi="CHEBI:16134", kegg="C00014")]
    assert remerge_same_ids(pw, {"16134": {"28938"}}) == 1
    assert [(c.name, c.kegg) for c in pw.compounds] == [("Ammonia", "C00014")]


def test_a_number_written_in_letters_and_a_trna_bracket_are_not_spelling():
    for a, b in (("Fe(II)-cytochrome b5", "Fe(III)-cytochrome b5"), ("Cob(I)yrinate diamide", "Cob(II)yrinate diamide"),
                 ("chromium(IV) picolinate", "chromium(VI) picolinate"),
                 ("glutaminyl-tRNA(Gln)", "L-glutamine")):
        assert J.pairs([a, b]) == [], (a, b)
    assert J.pairs(["glutaminyl-tRNA(Gln)", "glutaminyl-tRNA", "L-Glutamine", "Gln"]) == [("L-Glutamine", "Gln", "abbreviation")]
    for a, b in (("nitrogen monoxide", "nitrogen monooxide"), ("N(6)-acetyllysine", "N(6)-Acetyl-L-lysine"), ("adenosylhomocysteine", "Adenosyl-L-homocysteine"),
                 ("triiodothyronine", "triodothyronine")):
        assert [r for *_, r in J.pairs([a, b])] == ["one-letter difference"], (a, b)
