from t2pw_slim.lookup.kegg import modules


def ids(rows, name):
    return [m for m, _ in modules(rows, name)]


def test_several_products_a_bracket_and_a_later_clause():
    assert ids([["M1", "C21-Steroid hormone biosynthesis, progesterone => cortisol/cortisone"]], "Cortisol biosynthesis") == ["M1"]
    assert ids([["M2", "Alkaloid biosynthesis, a + b => fumitremorgin C/A"]], "Fumitremorgin biosynthesis") == ["M2"]
    assert ids([["M3", "Reductive acetyl-CoA pathway (Wood-Ljungdahl pathway)"]], "Reductive acetyl-CoA pathway") == ["M3"]
    assert ids([["M4", "C5 isoprenoid biosynthesis, non-mevalonate pathway"]], "Non-mevalonate pathway") == ["M4"]


def test_other_modules_stay_out():
    assert ids([["M5", "Synthesis, a => cortisol acetate/x"]], "Cortisol biosynthesis") == []
    assert ids([["M6", "Histidine degradation, histidine => glutamate"]], "Glutamate metabolism") == []


def test_substrate_clause_is_no_subject_and_whole_product_kept():
    assert ids([["M7", "UDP-ManNAcA biosynthesis, UDP-GlcNAc => UDP-ManNAcA"]], "UDP-GlcNAc biosynthesis") == []
    assert ids([["M8", "Proline biosynthesis, glutamate => proline"]], "Glutamate metabolism") == []
    assert ids([["M9", "3,6-Dimethylsalicylyl-CoA biosynthesis, malonyl-CoA => 3,6-dimethylsalicylyl-CoA"]], "3,6-Dimethylsalicylyl-CoA biosynthesis") == ["M9"]
