from t2pw_slim.model import Check, Participant, Pathway, Place

from sample import make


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
