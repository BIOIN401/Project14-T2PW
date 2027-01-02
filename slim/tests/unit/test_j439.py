from t2pw_slim.lookup.kegg_mod import by_substrate

FOUND = "cpd:C00011\tCO2; Carbon dioxide\ncpd:C1\tCarbon dioxide sensor"
ROWS = [["M1", "Methanogenesis, CO2 => methane"], ["M2", "Methanogenesis, methanol => methane"], ["M3", "Carbon fixation, CO2 => x"]]


def test_substrate_clause_reads_the_compounds_other_spelling():
    assert [m for m, _ in by_substrate(ROWS, "Methanogenesis", FOUND)] == ["M1"]


def test_no_compound_no_module():
    assert list(by_substrate(ROWS, "Methanogenesis", "")) == []
