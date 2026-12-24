"""Job 153: a protein read as a compound is drawn as a protein (A145)."""
from t2pw_slim.model import Compound, Evidence, Pathway, Protein, Transport
from t2pw_slim.out.drawing import to_drawing_model


def test_a_compound_under_a_protein_name_is_drawn_as_a_protein():
    ev = [Evidence(kind="paper")]
    pw = Pathway(name="x", organism="y")
    pw.proteins = [Protein("p1", "Some transferase", gene="ABC1", uniprot="P00000", evidence=ev),
                   Protein("p2", "glutathione", evidence=ev)]
    pw.compounds = [Compound("c1", "ABC1", evidence=ev), Compound("c2", "glutathione", chebi="CHEBI:1", evidence=ev),
                    Compound("c3", "abc", evidence=ev)]
    pw.transports = [Transport("t1", ["c1", "c2", "c3"], None, None, evidence=ev)]
    m = to_drawing_model(pw)
    moved = [e["entity_type"] for e in m["processes"]["transports"][0]["transport_elements"]]
    assert moved == ["protein", "compound", "compound"]  # a molecule with an id stays one, whatever a protein is called
    assert [e["key"] for e in m["entities"]["compounds"]] == ["c2", "c3"]
