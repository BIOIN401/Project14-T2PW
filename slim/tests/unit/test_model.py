from t2pw_slim.model import (Check, Compound, Evidence, Participant, Pathway, Place, Protein,
                             Reaction, Regulation, Transport)


def make() -> Pathway:
    ev = [Evidence(kind="paper", paper="PMID:1", quote="A makes B")]
    pw = Pathway(name="Test", organism="Homo sapiens", taxon=9606, lineage="Eukaryota")
    pw.places.append(Place(key="cytosol", name="Cytosol", go="GO:0005829", evidence=ev))
    pw.compounds += [Compound(id="c1", name="A", chebi="CHEBI:1", evidence=ev),
                     Compound(id="c2", name="B", evidence=ev)]
    pw.proteins.append(Protein(id="p1", name="enzyme A", ec=["1.1.1.1"], evidence=ev))
    pw.reactions.append(Reaction(id="r1", inputs=[Participant("c1")], outputs=[Participant("c2", 2.0)],
                                 enzymes=["p1"], place="cytosol", evidence=ev))
    pw.transports.append(Transport(id="t1", cargo=["c2"], from_place="cytosol", to_place=None, evidence=ev))
    pw.regulations.append(Regulation(id="g1", regulator="c2", target="r1", effect="inhibits", evidence=ev))
    pw.checks.append(Check(name="chebi_agrees", about="c1", verdict="pass", source="chebi", field="chebi"))
    pw.note("pathway", "info", "hello")
    return pw


def test_round_trip(tmp_path):
    pw = make()
    pw.save(tmp_path / "p.json")
    back = Pathway.load(tmp_path / "p.json")
    assert back == pw
    assert isinstance(back.places[0], Place) and isinstance(back.checks[0], Check)
    assert back.reactions[0].outputs[0].coef == 2.0 and back.reactions[0].inputs[0].coef is None


def test_check_reports_missing_compound_and_removes_nothing():
    pw = make()
    pw.reactions[0].inputs.append(Participant("c99"))
    pw.reactions[0].place = "nowhere"
    pw.checks.append(Check(name="x", about="c77", verdict="flag", source="rule"))
    before = pw.to_dict()
    problems = pw.check()
    assert any("c99" in p for p in problems)
    assert any("nowhere" in p for p in problems)
    assert any("c77" in p for p in problems)
    assert pw.to_dict() == before


def test_clean_pathway_has_no_problems():
    assert make().check() == []


def test_note_dedupes_and_next_id():
    pw = make()
    pw.note("pathway", "info", "hello")
    assert len(pw.notes) == 1
    assert pw.next_id("c") == "c3"


def test_add_check_replaces_same_key():
    pw = make()
    pw.add_check("chebi_agrees", "c1", "flag", "chebi", "x", field="chebi")
    assert len([c for c in pw.checks if c.name == "chebi_agrees"]) == 1
    assert pw.checks[0].verdict == "flag"
