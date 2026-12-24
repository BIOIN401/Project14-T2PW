"""Job 143: which Reactome participant is a small molecule, which genes a catalyst names, and which records are dashed (literal records)."""
from t2pw_slim.lookup.reactome import _doubt, has_gene, small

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


def test_a_step_is_dashed_for_a_placeholder_or_foreign_enzyme_a_silent_black_box_or_classes_alone():
    r, enz = {"speciesName": "A a"}, {**ONE, "speciesName": "A a"}
    x, y, z, atp = ({"name": n, "chebi": None, "set": False} for n in ("x", "y", "z", "ATP"))
    doubt = lambda cats, ins=[x], outs=[y], black=False: _doubt(r, black, cats, RECORDS.get, ins, outs)  # noqa: E731
    assert not doubt([enz]) and not doubt([])
    assert doubt([{**enz, "speciesName": "B b"}]) and doubt([{"schemaClass": "GenomeEncodedEntity", "speciesName": "A a"}])
    assert doubt([], black=True)
    sx, sy = {**x, "set": True}, {**y, "set": True}
    assert doubt([enz], [sx, atp], [sy]) and not doubt([enz], [sx, z], [sy])
