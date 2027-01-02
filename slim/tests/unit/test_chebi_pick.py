"""Fix 3: one ChEBI id when a name matches several forms of one molecule (recorded replies, no live calls)."""
from sample import FakeFetcher

from t2pw_slim.lookup import chebi_pick, compounds
from t2pw_slim.lookup.http import FetchError
from t2pw_slim.model import Compound, Pathway


def rec(n, name, charge, ik, rel=()):
    return {"id": str(n), "name": name, "charge": charge, "inchikey": ik,
            "relations": [{"type": t, "id": str(i)} for t, i in rel]}


def hit(n, label, mt="exact_synonym"):
    return {"id": str(n), "label": label, "match_type": mt, "charged": False}


GLU = {"16015": rec(16015, "L-glutamic acid", 0, "WHUUTDBJXJRKMK-VKHMYHEASA-N", [("is conjugate acid of", 29985)]),
       "18237": rec(18237, "glutamic acid", 0, "WHUUTDBJXJRKMK-UHFFFAOYSA-N"),
       "14321": rec(14321, "glutamate(1-)", -1, "WHUUTDBJXJRKMK-UHFFFAOYSA-M"),
       "29987": rec(29987, "glutamate(2-)", -2, "WHUUTDBJXJRKMK-UHFFFAOYSA-L")}


def _pick(infos, labels, pb=frozenset()):
    return chebi_pick.pick([hit(n, lab) for n, lab in labels], infos, set(pb))


def test_glutamate_gets_the_neutral_l_form():
    got = _pick(GLU, [(n, r["name"]) for n, r in GLU.items()])
    assert got[0] == "16015" and "L-form" in got[1]


def test_ornithine_and_serine_get_the_l_form():
    orn = {"18257": rec(18257, "L-ornithine", 0, "AHLPHDHHMVZTML-BYPYZUCNSA-N"),
           "44667": rec(44667, "ornithine", 0, "AHLPHDHHMVZTML-UHFFFAOYSA-N")}
    ser = {"17822": rec(17822, "serine", 0, "MTCFGRXMJLQNBG-UHFFFAOYSA-N"),
           "17115": rec(17115, "L-serine", 0, "MTCFGRXMJLQNBG-REOHCLBHSA-N"),
           "33384": rec(33384, "L-serine zwitterion", 0, "MTCFGRXMJLQNBG-REOHCLBHSA-N")}
    assert _pick(orn, [("18257", "L-ornithine"), ("44667", "ornithine")])[0] == "18257"
    assert _pick(ser, [(n, r["name"]) for n, r in ser.items()])[0] == "17115"


def test_3pga_gets_the_neutral_stereo_form():
    pga = {"132960": rec(132960, "3-phosphoglycerate", -3, "OSJPPGNTCRNQQC-UHFFFAOYSA-K"),
           "57998": rec(57998, "3-phosphonato-D-glycerate(3-)", -3, "OSJPPGNTCRNQQC-UWTATZPHSA-K"),
           "17050": rec(17050, "3-phospho-D-glyceric acid", 0, "OSJPPGNTCRNQQC-UWTATZPHSA-N"),
           "17794": rec(17794, "3-phosphoglyceric acid", 0, "OSJPPGNTCRNQQC-UHFFFAOYSA-N")}
    assert _pick(pga, [(n, r["name"]) for n, r in pga.items()])[0] == "17050"


def test_ascorbate_gets_the_l_form():
    asc = {"22651": rec(22651, "ascorbate", -1, "CIWBSHSKHKDKBQ-UHFFFAOYSA-M", [("is conjugate base of", 29073)]),
           "38290": rec(38290, "L-ascorbate", -1, "CIWBSHSKHKDKBQ-JLAZNSOCSA-M")}
    got = _pick(asc, [("22651", "ascorbate"), ("38290", "L-ascorbate")])
    assert got[0] == "38290" and "amino" not in got[1]


def test_different_molecules_are_not_chosen():
    glc = {"17234": rec(17234, "glucose", 0, "WQZGKKKJIJFFOK-UHFFFAOYSA-N"),
           "42758": rec(42758, "aldehydo-D-glucose", 0, "GZCGUPFRVQAUEE-SLPGGIOYSA-N")}
    assert _pick(glc, [("17234", "glucose"), ("42758", "aldehydo-D-glucose")]) is None


def test_two_enantiomers_stay_a_tie():
    lac = {"422": rec(422, "(S)-lactic acid", 0, "JVTAAEKCZFNVCJ-REOHCLBHSA-N"),
           "421": rec(421, "(R)-lactic acid", 0, "JVTAAEKCZFNVCJ-UWTATZPHSA-N")}
    assert _pick(lac, [("422", "(S)-lactic acid"), ("421", "(R)-lactic acid")]) is None


def test_diastereomers_are_not_chosen():
    sug = {"17634": rec(17634, "D-glucose", 0, "WQZGKKKJIJFFOK-GASJEMHNSA-N"),
           "28260": rec(28260, "galactose", 0, "WQZGKKKJIJFFOK-SVZMEOIVSA-N"),
           "4167": rec(4167, "hexose", 0, "WQZGKKKJIJFFOK-UHFFFAOYSA-N")}
    assert _pick(sug, [(n, r["name"]) for n, r in sug.items()]) is None


def test_enantiomers_are_counted_before_the_charge_step():
    lac = {"16651": rec(16651, "(S)-lactate", -1, "JVTAAEKCZFNVCJ-REOHCLBHSA-M"),
           "42111": rec(42111, "(R)-lactic acid", 0, "JVTAAEKCZFNVCJ-UWTATZPHSA-N"),
           "28358": rec(28358, "lactic acid", 0, "JVTAAEKCZFNVCJ-UHFFFAOYSA-N")}
    assert _pick(lac, [(n, r["name"]) for n, r in lac.items()]) is None


def test_family_relation_links_records_without_inchikey():
    infos = {"1": rec(1, "x acid", 0, "", [("is conjugate acid of", 2)]), "2": rec(2, "x(1-)", -1, "")}
    assert _pick(infos, [("1", "x acid"), ("2", "x(1-)")])[0] == "1"


def test_pathbank_id_wins_first():
    got = _pick(GLU, [(n, r["name"]) for n, r in GLU.items()], pb={"18237"})
    assert got == ("18237", "the id PathBank uses")


def test_fill_compounds_sets_one_id_and_keeps_the_rest():
    ols = {"response": {"docs": [{"obo_id": "CHEBI:" + n, "label": r["name"], "synonym": ["glutamate"]}
                                 for n, r in GLU.items()]}}
    replies = {"ols4": ols}
    for n, r in GLU.items():
        replies[f"compound/{n}/"] = {"chebi_accession": "CHEBI:" + n, "id": int(n), "name": r["name"],
                                     "chemical_data": {"charge": r["charge"]},
                                     "default_structure": {"standard_inchi_key": r["inchikey"]},
                                     "ontology_relations": {"outgoing_relations": [
                                         {"relation_type": x["type"], "final_id": int(x["id"])} for x in r["relations"]]}}
    pw = Pathway(name="t", organism="Arabidopsis thaliana", taxon=3702)
    pw.compounds = [Compound(id="c1", name="glutamate")]
    compounds.fill_compounds(pw, FakeFetcher(replies))
    c = pw.compounds[0]
    assert c.chebi == "CHEBI:16015" and c.name == "glutamate"
    assert {"CHEBI:18237", "CHEBI:14321", "CHEBI:29987"} <= set(c.suggestions) and "CHEBI:16015" not in c.suggestions
    fam = pw.run["chebi_families"]["16015"]  # Rhea's charged forms still match the chosen id
    assert {"29985", "14321", "29987"} <= set(fam)


def test_a_short_symbol_is_not_guessed():
    hits = lambda *ids: [{"id": i} for i in ids]  # noqa: E731
    ids = lambda name, *h: [x["id"] for x in chebi_pick.unguessed(name, hits(*h))]  # noqa: E731
    assert ids("Pi", "53806", "35780") == [] and ids("pi", "53806", "35780") == []  # five molecules, none the currency one
    assert ids("CL", "23116") == []  # a single hit that only looks like chloride
    assert ids("CDP", "3611", "17239") == ["17239"] and ids("ADP", "16761", "1") == ["16761"]
    assert chebi_pick.unguessed("NAD(P)H", [{"id": "13392", "match_type": "exact_label"}])  # a family with no ids
    assert ids("T4", "75602", "18332") == [] and ids("GM4", "27499") == ["27499"]
    assert chebi_pick.stranger("CL", ["CHEBI:23116"], ["CHEBI:29310"]) and chebi_pick.stranger("T2", ["CHEBI:29298"], [])
    assert chebi_pick.stranger("CL", ["CHEBI:23116"], ["CHEBI:29310", "CHEBI:23116"])
    assert not chebi_pick.stranger("T4", ["CHEBI:75602", "CHEBI:18332"], ["CHEBI:18332"])
    assert not chebi_pick.stranger("T4", ["PW_C000169"], []) and not chebi_pick.stranger("thyroxine", ["CHEBI:1"], [])
    assert ids("zinc", "30185", "27363") == ["30185", "27363"]  # a word, not a symbol


def test_fallback_takes_the_one_hit_whose_label_is_the_name():  # job 137
    reduced = rec(2, "other form", 0, "AAAAAAAAAAAAAA-UHFFFAOYSA-N")
    own = rec(1, "thing III", 0, "BBBBBBBBBBBBBB-KQSRLDGLSA-N")
    records = {"1": own, "2": reduced}.get
    assert chebi_pick.fallback("thing III", [hit(2, "other form"), hit(1, "thing III", "exact_label")], records)[0]["id"] == "1"
    assert chebi_pick.fallback("thing III", [hit(2, "other form"), hit(1, "thing 3")], records)[0]["id"] == "2"


def test_fallback_takes_the_entry_the_kegg_record_links():  # job 443
    rs = {"1": rec(1, "singlet x", 0, "AAAAAAAAAAAAAA-UHFFFAOYSA-N"), "2": rec(2, "x atom", 0, "BBBBBBBBBBBBBB-UHFFFAOYSA-N"),
          "3": rec(3, "dix", 0, "CCCCCCCCCCCCCC-UHFFFAOYSA-N")}
    hs = [hit(1, "singlet x"), hit(2, "x atom"), hit(3, "dix")]
    assert chebi_pick.fallback("x", hs, rs.get, frozenset({"3"}))[0]["id"] == "3"
    assert chebi_pick.fallback("x", hs, rs.get)[0]["id"] == "1"  # no link: the old first
    assert chebi_pick.fallback("x", hs, rs.get, frozenset({"2", "3"}))[0]["id"] == "1"  # two linked: the old rules decide
    assert chebi_pick.fallback("x", hs, rs.get, frozenset({"9"}))[0]["id"] == "1"
    assert chebi_pick.kegg_chebi(None, "not an id", rs.get) == frozenset()


def test_respelled_is_chebis_spelling_and_keeps_every_mark():  # job 137
    from t2pw_slim.lookup.sources import respelled
    for name, want in (("N₂", "N2"), ("γ-butyrobetaine", "gamma-butyrobetaine"), ("Δ12-x", "delta12-x"),
                       ("D-arabinose-5-phosphate", "D-arabinose 5-phosphate"), ("para-amino benzoic acid", "para-aminobenzoic acid"),
                       ("4-hydroxy-phenylpyruvate", "4-hydroxyphenylpyruvate"), ("D-amino acid", "D-amino acid"),
                       ("3-hydroxy-β-ionone", "3-hydroxy-beta-ionone"), ("glucose 6-phosphate", "glucose 6-phosphate"),
                       ("acetyl-coenzyme A", "acetyl-CoA"), ("malonyl coenzyme A", "malonyl-CoA"), ("coenzyme A", "coenzyme A"),
                       ("2\u2011oxo\u2212x\u00ad", "2-oxo-x"), ("3\u2032-AMP", "3'-AMP")):
        assert respelled(name) == want, name
    assert not compounds.guarded("SO4(2-)") and compounds.guarded("Pi(x)")
    assert all(compounds.guarded(n, True) for n in ("P4", "B2", "D2")) and not any(compounds.guarded(n, True) for n in ("SO4(2-)", "NH3", "CO2"))


def test_joined_names_that_could_not_be_checked_say_so():  # job 137
    pw = Pathway(name="x", organism="y", run={"name_joins": [["a", "b", "r"]], "compounds": {}})
    fetch = FakeFetcher({"ebi.ac.uk": FetchError("timeout")})
    pw.compounds.append(Compound(id="c1", name="a", synonyms=["b"]))
    compounds.fill_compounds(pw, fetch)
    assert [(c.about, c.verdict) for c in pw.checks if c.name == "name_join_lookup"] == [("pathway", "unknown")]
