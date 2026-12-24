"""Job 143: which Reactome participant is a small molecule, and which genes a catalyst names (literal records)."""
from t2pw_slim.lookup.reactome import genes_of, small

MOL = {"schemaClass": "SimpleEntity", "referenceEntity": {"databaseName": "ChEBI", "identifier": "1"}}
ONE = {"schemaClass": "EntityWithAccessionedSequence", "referenceEntity": {"databaseName": "UniProt", "identifier": "P1"}}
RECORDS = {1: MOL, 2: ONE, 3: {"schemaClass": "DefinedSet", "hasMember": [1]}}


def test_a_set_of_small_molecules_is_small_and_a_set_with_a_protein_or_a_complex_is_not():
    assert small({"schemaClass": "DefinedSet", "hasMember": [1, 3]}, RECORDS.get)
    assert not small({"schemaClass": "DefinedSet", "hasMember": [1, 2]}, RECORDS.get)
    assert not small({"schemaClass": "Complex", "hasComponent": [1]}, RECORDS.get)
    assert not small({"schemaClass": "CandidateSet"}, RECORDS.get)


def test_genes_are_found_inside_a_complex_and_a_placeholder_or_a_cofactor_names_none():
    assert genes_of({"schemaClass": "Complex", "hasComponent": [3, 2]}, RECORDS.get) == [("UniProt", "P1")]
    assert genes_of({"schemaClass": "GenomeEncodedEntity"}, RECORDS.get) == []
