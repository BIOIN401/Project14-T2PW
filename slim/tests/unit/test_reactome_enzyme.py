"""Job 143: which Reactome participant is a small molecule, which genes a catalyst names, and which records are dashed (literal records)."""
from t2pw_slim.lookup.reactome import _doubt, carbons, has_gene, small

MOL = {"schemaClass": "SimpleEntity", "referenceEntity": {"databaseName": "ChEBI", "identifier": "1"}}
ONE = {"schemaClass": "EntityWithAccessionedSequence", "referenceEntity": {"databaseName": "UniProt", "identifier": "P1"}}
RECORDS = {1: MOL, 2: ONE, 3: {"schemaClass": "DefinedSet", "hasMember": [1]}}


def test_a_set_of_small_molecules_is_small_and_a_set_with_a_protein_or_a_complex_is_not():
    assert small({"schemaClass": "DefinedSet", "hasMember": [1, 3]}, RECORDS.get)
    assert not small({"schemaClass": "DefinedSet", "hasMember": [1, 2]}, RECORDS.get)
    assert not small({"schemaClass": "Complex", "hasComponent": [1]}, RECORDS.get)
    assert not small({"schemaClass": "CandidateSet"}, RECORDS.get)


def test_genes_are_found_inside_a_complex_and_a_placeholder_or_a_cofactor_names_none():
    assert has_gene({"schemaClass": "Complex", "hasComponent": [3, 2]}, RECORDS.get)
    assert not has_gene({"schemaClass": "Complex", "hasComponent": [1]}, RECORDS.get)
    assert not has_gene({"schemaClass": "GenomeEncodedEntity"}, RECORDS.get)


def test_a_step_is_dashed_for_a_placeholder_or_foreign_enzyme_or_a_silent_black_box():
    r, enz = {"speciesName": "A a"}, {**ONE, "speciesName": "A a"}
    doubt = lambda cats, black=False: _doubt(r, black, cats, RECORDS.get)  # noqa: E731
    assert not doubt([enz]) and not doubt([])
    assert doubt([{**enz, "speciesName": "B b"}]) and doubt([{"schemaClass": "GenomeEncodedEntity", "speciesName": "A a"}])
    assert doubt([], black=True)


def test_a_record_that_gains_carbon_is_only_possible():
    forms = {"c3": "C3H4O3", "c4": "C4H4O5", "co2": "CO2", "nadph": "C21H26N7O17P3", "cl": "Cl", "r": "C2H3OR"}
    rec = {k: {"formula": v, "is_r_group": False} for k, v in forms.items()}.get
    side = lambda *ids: [{"chebi": i} for i in ids]
    doubt = lambda a, b: _doubt({}, False, [], None, side(*a), side(*b), rec)
    assert carbons(side("c3", "c3", "nadph", "cl"), rec) == 6
    assert "more carbon" in doubt(["c3"], ["c4"])
    assert not doubt(["c4"], ["c3", "co2"]) and not doubt(["c4"], ["c3"])  # a CO2 written or not
    assert not doubt(["c3", "nadph"], ["c3"]) and not doubt(["c3"], ["c3", "nadph"])
    assert not doubt([], ["c4"]) and not doubt(["nadph"], ["c4"])  # nothing counted on a side
    assert not doubt(["c3"], ["c4", "r"]) and not doubt(["c3"], ["c4", "unread"]) and carbons([{"chebi": None}], rec) is None
