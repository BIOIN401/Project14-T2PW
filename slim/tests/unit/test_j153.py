"""Job 153: a protein read as a compound is drawn as a protein (A145); a defined short name joins its long name (A146)."""
from t2pw_slim.build.rejoin import join_defined
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Protein, Reaction, Transport
from t2pw_slim.out.drawing import to_drawing_model
from t2pw_slim.out.sbml import write_sbml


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


def test_the_papers_long_name_joins_the_compound_of_that_name():
    ev = [Evidence(kind="paper")]
    pw = Pathway(name="x", organism="y", run={"short_names": {"MCFA": "medium-chain fatty acid", "XY": "x-ose", "QQ": "q-ose"}})
    pw.compounds = [Compound("c1", "MCFAs", chebi="CHEBI:5", evidence=ev),
                    Compound("c2", "Medium-chain fatty acid", chebi="CHEBI:5", kegg="C1", evidence=ev),
                    Compound("c3", "XY", chebi="CHEBI:1", evidence=ev), Compound("c4", "x-ose", chebi="CHEBI:2", evidence=ev),
                    Compound("c5", "QQ", evidence=ev), Compound("c6", "other", synonyms=["q-ose"], evidence=ev)]
    pw.reactions = [Reaction("r1", [Participant("c1")], [Participant("c3")], evidence=ev)]
    join_defined(pw)
    assert [c.id for c in pw.compounds] == ["c2", "c3", "c4", "c5", "c6"]  # other ids and a synonym do not join
    assert [p.ref for p in pw.reactions[0].inputs] == ["c2"] and "MCFAs" in pw.compounds[0].synonyms


def test_the_name_join_keeps_ids_and_structure():
    ev = [Evidence(kind="paper")]
    pw = Pathway(name="x", organism="y", run={"short_names": {"AB": "a-bose", "a-bose": "x", "CD": "c-dose"}})
    pw.compounds = [Compound("c1", "AB", chebi="CHEBI:1", formula="C2", evidence=ev), Compound("c2", "a-bose", evidence=ev),
                    Compound("c3", "CD", pubchem="1", evidence=ev), Compound("c4", "c-dose", pubchem="2", evidence=ev)]
    join_defined(pw)
    assert [(c.id, c.chebi, c.formula) for c in pw.compounds] == [("c2", "CHEBI:1", "C2"), ("c3", None, None), ("c4", None, None)]


def test_the_sbml_writes_a_moved_protein(tmp_path):
    ev = [Evidence(kind="paper")]
    pw = Pathway(name="x", organism="y")
    pw.proteins = [Protein("p1", "Some transferase", gene="ABC1", uniprot="P00000", evidence=ev)]
    pw.compounds = [Compound("c1", "ABC1", evidence=ev)]
    pw.transports = [Transport("t1", ["c1"], None, None, evidence=ev)]
    assert write_sbml(pw, tmp_path / "p.sbml") == []
    assert "identifiers.org/uniprot:P00000" in (tmp_path / "p.sbml").read_text(encoding="utf-8")
