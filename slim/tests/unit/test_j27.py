"""Job 27 fixes. Pure-function checks only (no fake replies); the equations are real KEGG ones read 2026-12-19."""


def test_connect_counts_galactose_and_d_galactose_as_one_molecule_for_the_joined_check():
    from t2pw_slim.lookup.kegg_link import _loose
    from t2pw_slim.model import Compound, Pathway
    pw = Pathway(name="D-galactose degradation", organism="Arabidopsis thaliana")
    pw.compounds += [Compound(id="c1", name="galactose", kegg="C01582", synonyms=["Gal"]),
                     Compound(id="c8", name="raffinose", kegg="C00492"),
                     Compound(id="c26", name="D-Galactose", kegg="C00124"),
                     Compound(id="c30", name="D-serine", kegg="C00740"), Compound(id="c31", name="L-serine", kegg="C00065")]
    ours = {c.kegg: c for c in pw.compounds}
    ids_of = {k: {c.id for c in pw.compounds if c.kegg == k} for k in ours}
    wide = _loose(pw, ours, ids_of)
    assert wide["C00124"] == {"c26", "c1"} and wide["C00124"].isdisjoint(wide["C00492"])  # paper step raffinose -> galactose joins it
    assert wide["C00740"] & wide["C00065"]  # D- and L-serine overlap, so connect falls back to the strict sets for that pair


def test_ec_of_collects_the_reaction_and_its_enzymes():
    from sample import make
    from t2pw_slim.lookup.kegg import ec_of
    pw = make()  # r1 has enzyme p1, EC 1.1.1.1
    pw.reactions[0].ec = ["2.7.7.3"]
    assert ec_of(pw, pw.reactions[0]) == {"1.1.1.1", "2.7.7.3"}  # a map reaction with EC 3.6.1.9 shares none: not the same reaction


M00927 = """ENTRY       M00927            Pathway   Module
NAME        Gibberellin A12 biosynthesis, plants, GAPP => GA12
ORTHOLOGY   K04120  ent-copalyl diphosphate synthase [EC:5.5.1.13] [RN:R02068]
            K04122  ent-kaurene oxidase [EC:1.14.14.86][RN:R06291 R06292 R06293]
REACTION    R02068  C00353 -> C06089
            R06291  C06090 -> C11872
            R06292  C11872 -> C11873
            R06293  C11873 -> C11874
///
"""  # real KEGG text, read 2026-12-19, trimmed


def test_module_reactions_on_separate_lines_are_a_sequence_not_alternatives():
    from t2pw_slim.lookup.kegg import parse_module
    route, enz = parse_module(M00927)
    assert [r[0] for r in route] == [["R02068"], ["R06291"], ["R06292"], ["R06293"]]  # alternatives would be one comma list
    assert enz["R06293"] == "ent-kaurene oxidase" and route[2][1:] == (["C11872"], ["C11873"])


def test_a_biosynthesis_module_named_after_its_subject_fits_though_its_product_is_written_otherwise():
    from t2pw_slim.lookup.kegg import modules
    rows = [["M00927", "Gibberellin A12 biosynthesis, plants, GAPP => GA12"],
            ["M00928", "Gibberellin A4/A1 biosynthesis, plants, GA12/GA53 => GA4/GA1"]]
    assert [m for m, _ in modules(rows, "Gibberellin A12 biosynthesis")] == ["M00927"]
    # a module that makes the target is still first
    rows.insert(0, ["M00001", "Gibberellin A12 biosynthesis, other => gibberellin A12"])
    assert [m for m, _ in modules(rows, "Gibberellin A12 biosynthesis")][0] == "M00001"


def _pw():
    from t2pw_slim.model import Compound, Participant, Pathway, Place, Protein, Reaction
    pw = Pathway(name="T", organism="x")
    pw.places += [Place(key="cytosol", name="Cytosol"), Place(key="peroxisome", name="Peroxisome")]
    pw.compounds += [Compound(id="c1", name="acetyl-CoA", chebi="CHEBI:15351"), Compound(id="c2", name="malonyl-CoA"),
                     Compound(id="c3", name="bicarbonate"), Compound(id="c4", name="Acetyl coenzyme A", chebi="CHEBI:15351"),
                     Compound(id="c5", name="fatty acid", chebi="CHEBI:28868", is_class=True),
                     Compound(id="c6", name="fatty acids", chebi="CHEBI:28868", is_class=True)]
    pw.proteins += [Protein(id="p1", name="ACC"), Protein(id="p2", name="other")]
    P = Participant
    pw.reactions += [Reaction(id="r1", inputs=[P("c1"), P("c3")], outputs=[P("c2")], enzymes=["p1"], place="cytosol"),
                     Reaction(id="r2", inputs=[P("c4")], outputs=[P("c2")], place="cytosol")]  # the short copy, other name
    return pw


def test_rejoin_folds_the_short_copy_and_the_equal_step_left_after_a_compound_join():
    from t2pw_slim.build.rejoin import rejoin
    pw = _pw()  # r2 is the short copy of r1 (its input is c4, "Acetyl coenzyme A", the same ChEBI id as c1)
    pw.compounds.remove(pw.compounds[3])  # lookups/compounds.py remerge_same_ids has joined c4 into c1 already
    pw.reactions[1].inputs[0].ref = "c1"
    done = rejoin(pw)
    assert [r.id for r in pw.reactions] == ["r1"] and pw.reactions[0].enzymes == ["p1"]
    assert [d["kind"] for d in done] == ["reaction"] and pw.run["rejoined"] == done
    assert not [p for p in pw.check() if "missing" in p or "duplicate" in p]


def test_rejoin_keeps_apart_a_step_with_its_own_enzyme_and_a_step_in_another_place():
    from t2pw_slim.build.rejoin import rejoin
    pw = _pw()
    pw.compounds.remove(pw.compounds[3])  # c4 gone: r2 would use a missing compound
    pw.reactions.pop()
    from t2pw_slim.model import Participant as P, Reaction
    pw.reactions.append(Reaction(id="r2", inputs=[P("c1")], outputs=[P("c2")], enzymes=["p2"], place="cytosol"))  # own enzyme
    pw.reactions.append(Reaction(id="r3", inputs=[P("c1"), P("c3")], outputs=[P("c2")], enzymes=["p1"], place="peroxisome"))
    rejoin(pw)
    assert [r.id for r in pw.reactions] == ["r1", "r2", "r3"]


def test_rejoin_gives_a_placeless_copy_to_its_only_candidate():
    from t2pw_slim.build.rejoin import rejoin
    from t2pw_slim.model import Participant as P, Reaction
    pw = _pw()
    pw.reactions[1] = Reaction(id="r2", inputs=[P("c1"), P("c3")], outputs=[P("c2")], enzymes=["p1"], place=None)
    rejoin(pw)
    assert [r.id for r in pw.reactions] == ["r1"] and pw.reactions[0].place == "cytosol"


def test_rejoin_short_copy_in_a_parent_place_joins_the_step_in_the_inner_place():
    from t2pw_slim.build.rejoin import rejoin
    pw = _pw()
    pw.reactions[0].place = "mitochondrial_inner_membrane"
    pw.reactions[1].place = "mitochondrion"
    pw.compounds.remove(pw.compounds[3])
    pw.reactions[1].inputs[0].ref = "c1"
    rejoin(pw)
    assert [r.id for r in pw.reactions] == ["r1"] and pw.reactions[0].place == "mitochondrial_inner_membrane"


def test_scorer_folds_greek_letters_and_matches_run_synonyms():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "set"))
    from score import norm, score
    assert norm("ζ-carotene") == norm("zeta-carotene") == norm("Zeta carotene") and norm("β-carotene") == norm("beta-carotene")
    run = {"compounds": [{"id": "c1", "name": "phytoene"}, {"id": "c2", "name": "9,9'-di-cis-zeta-carotene", "synonyms": ["ζ-carotene"]}],
           "reactions": [{"id": "r1", "status": "stated", "inputs": [{"ref": "c1"}], "outputs": [{"ref": "c2"}]}]}
    gold = {"pw": "x", "steps": [{"inputs": ["phytoene"], "outputs": ["ζ-carotene"]}]}
    assert score(run, gold)["found"] == 1  # by the synonym; the name alone does not match
    assert score({**run, "compounds": [run["compounds"][0], {"id": "c2", "name": "other"}]}, gold)["found"] == 0


def test_shape_checks_flag_an_enzyme_transporter_and_junk_names_and_relabel_a_route_step():
    from t2pw_slim.checks import shape
    from t2pw_slim.model import Compound, Participant as P, Pathway, Protein, Reaction, Transport
    pw = Pathway(name="Ascorbate biosynthesis", organism="x")
    pw.compounds += [Compound(id="c1", name="glucose", chebi="CHEBI:1"), Compound(id="c2", name="GDP-mannose", kegg="C00096"), Compound(id="c3", name="ascorbate"),
                     Compound(id="c4", name="cis-("), Compound(id="c5", name="jasmonic acid (JA)"), Compound(id="c6", name="(JA)")]
    pw.proteins += [Protein(id="p1", name="GHB dehydrogenase", ec=["1.1.1.61"]), Protein(id="p2", name="GABA transporter")]
    pw.reactions += [Reaction(id="r1", inputs=[P("c1")], outputs=[P("c2")], scope="neighbour"),
                     Reaction(id="r2", inputs=[P("c2")], outputs=[P("c3")], scope="core")]
    pw.transports += [Transport(id="t1", cargo=["c1"], from_place=None, to_place=None, transporters=["p1"]),
                      Transport(id="t2", cargo=["c1"], from_place=None, to_place=None, transporters=["p2"])]
    for fn in (shape.transporter_is_enzyme, shape.junk_name, shape.route_scope):
        fn(pw)
    flagged = {(c.name, c.about) for c in pw.checks}
    assert flagged == {("transporter_is_enzyme", "t1"), ("junk_name", "c4"), ("junk_name", "c6"), ("route_scope", "r1")}
    assert [r.scope for r in pw.reactions] == ["core", "core"]


def test_connect_sees_a_chain_of_our_steps_as_already_joining_two_compounds():
    from t2pw_slim.lookup.kegg_link import _reach
    edges = {"kaurenoic": {"hydroxy"}, "hydroxy": {"aldehyde"}, "aldehyde": {"ga12"}}  # GA12 biosynthesis, job 27 live run
    assert _reach(edges, {"kaurenoic"}, {"ga12"}) and not _reach(edges, {"ga12"}, {"kaurenoic"})
    assert not _reach({"dahp": {"x"}}, {"dahp"}, {"dhq"})  # a real gap stays open (shikimate DAHP -> 3-dehydroquinate)


def test_stereo_is_found_anywhere_in_a_name():
    from t2pw_slim.lookup.chebi_pick import STEREO_NAME
    for n in ("UDP-D-glucose", "alpha-D-glucose", "(2S)-2-methylbutanoate", "(2R,3S)-isocitrate", "ent-kaurene", "L-alanine", "cis-zeatin"):
        assert STEREO_NAME.search(n), n
    for n in ("lactic acid", "glucose", "Dopamine", "taurine", "1-methylxanthine"):
        assert not STEREO_NAME.search(n), n


def test_rejoin_never_joins_a_hedged_step_with_a_sure_one_and_as_a_c3_candidate():
    from t2pw_slim.build.rejoin import rejoin
    from t2pw_slim.model import Participant as P, Reaction
    pw = _pw()
    pw.reactions[1] = Reaction(id="r2", inputs=[P("c1"), P("c3")], outputs=[P("c2")], enzymes=["p1"], place=None, status="possible")
    assert rejoin(pw) == [] and len(pw.reactions) == 2  # C3 candidate, but one is possible


def test_the_late_join_folds_only_one_step_drawn_twice():
    from t2pw_slim.build.rejoin import rejoin_late
    from t2pw_slim.model import Compound, Participant as P, Pathway, Reaction
    pw = Pathway(name="T", organism="x", run={"rejoined": ["first"]})
    pw.compounds += [Compound(id=f"c{i}", name=n) for i, n in enumerate(("a", "b", "water"), 1)]
    step = lambda i, out=("c2",), **k: Reaction(id=i, inputs=[P("c1")], outputs=[P(c) for c in out], **k)  # noqa: E731
    pw.reactions += [step("r1", place="cytosol", place_inferred=True, rhea="RHEA:1", status="filled"),
                     step("r2", place="cytosol", rhea="RHEA:2"),  # another Rhea record
                     step("r3", place="cytosol", out=("c2", "c3")),  # a molecule the others lack
                     step("r4", place="cytosol", summary_of=["r5", "r6"]),  # hidden, the others are shown
                     step("r7", place="cytosol", rhea="RHEA:1")]
    rejoin_late(pw)
    assert [r.id for r in pw.reactions] == ["r1", "r2", "r3", "r4"]
    kept = pw.reactions[0]
    assert (kept.status, kept.place, kept.place_inferred) == ("stated", "cytosol", False)
    assert [d if d == "first" else d["joined"] for d in pw.run["rejoined"]] == ["first", "r7"]
