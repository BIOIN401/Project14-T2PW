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


def test_job_438_fix_loose_product_only_as_fallback():
    rows = [["M1", "Heme A biosynthesis, x => heme A"], ["M2", "Heme biosynthesis, y => heme"]]
    assert ids(rows, "Heme biosynthesis") == ["M2"]
    assert ids(rows[:1], "Heme biosynthesis") == ["M1"]


def test_job_438_fix_stereo_bracket_kept_in_subject():
    assert ids([["M3", "(S)-Reticuline biosynthesis, a => b"]], "(S)-Reticuline biosynthesis") == ["M3"]
    assert ids([["M4", "Reductive acetyl-CoA pathway (Wood-Ljungdahl pathway)"]], "Reductive acetyl-CoA pathway") == ["M4"]


def test_job_438_fix_comma_inside_digits_no_split():
    assert ids([["M5", "Z biosynthesis, a => 3,6-dimethylsalicylyl-CoA"]], "6-dimethylsalicylyl-CoA biosynthesis") == []
    assert ids([["M6", "Z biosynthesis, a => 3-chloro-4,5-x/ADP,ATP"]], "ATP biosynthesis") == ["M6"]
    assert ids([["M6", "Z biosynthesis, a => 3-chloro-4,5-x"]], "3-chloro-4 biosynthesis") == []
