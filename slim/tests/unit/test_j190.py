"""Job 190: every recorded place of a step with no place, on literal values."""
from t2pw_slim.lookup.db_place import place_names, record
from t2pw_slim.model import Compound, Participant, Pathway, Protein, Reaction
from t2pw_slim.out.describe import describe
from t2pw_slim.out.drawing import to_drawing_model
from t2pw_slim.vendor.diagram import render as R

RECORDED = [{"enzyme": "p1", "accession": "A1", "source": "UniProt", "places": ["Mitochondrion inner membrane", "Cytoplasm"]},
            {"enzyme": "p2", "accession": "A2", "source": "GO", "places": ["cytosol", "perikaryon"]}]
NAMES = [["Mitochondrial inner membrane", "UniProt"], ["Cytosol", "UniProt"], ["perikaryon", "GO"]]


def test_place_names():
    assert place_names(RECORDED) == NAMES
    assert place_names(RECORDED[::-1])[0] == ["Cytosol", "UniProt"]  # a place both give is UniProt's
    assert place_names([]) == []


def test_only_a_solid_step_with_no_place_and_two_places_shows_them():
    def drawn(**kw):
        r = Reaction("r1", [Participant("c1")], [Participant("c2")], **kw)
        pw = Pathway("p", "o", compounds=[Compound("c1", "a"), Compound("c2", "b")], reactions=[r])
        return to_drawing_model(pw)["processes"]["reactions"][0].get("recorded")

    assert drawn(recorded_places=RECORDED) == NAMES
    assert drawn(recorded_places=RECORDED, place="cytosol") is None
    assert drawn(recorded_places=RECORDED, status="possible") is None
    assert drawn(recorded_places=[dict(RECORDED[0], places=["Membrane"])]) is None
    assert drawn() is None


def test_only_a_solid_step_with_no_place_keeps_a_record():
    ps = [Protein("p1", "e", uniprot="A1")]
    rs = [Reaction("r1", [], [], enzymes=["p1"], place="cytosol", recorded_places=RECORDED),
          Reaction("r2", [], [], enzymes=["p1"], status="possible", recorded_places=RECORDED)]
    record(Pathway("p", "o", proteins=ps, reactions=rs), None)  # no fetcher: nothing may be asked for either
    assert [r.recorded_places for r in rs] == [[], []]


def test_the_description_and_the_drawing_name_the_same_steps():
    r = Reaction("r1", [Participant("c1")], [Participant("c2")], recorded_places=RECORDED)
    pw = Pathway("p", "o", compounds=[Compound("c1", "a"), Compound("c2", "b")], reactions=[r])
    assert f"Place recorded but not chosen, R1: {'; '.join(n for n, _ in place_names(RECORDED))}." in describe(pw)
    r.recorded_places = []
    assert "Place not known: R1." in describe(pw)


def test_recorded_note_names_every_place_over_lines_and_the_hover_text_names_all():
    j = R.Node("j", "junction", "R1")
    j.tip, j.pbnote, j.recorded = "a -> b", "place: not stated", NAMES[1:] + [["cytosol", "GO"]]
    R.recorded_note(j)
    assert j.pbnote == "recorded in: Cytosol, perikaryon" and "none chosen: Cytosol (UniProt); perikaryon (GO)" in j.tip
    j.recorded += [[f"x{i}", "GO"] for i in range(12)]
    R.recorded_note(j)
    lines = j.pbnote.split("\n")
    assert len(lines) > 1 and all(R.tw(s, True) <= R.REC_W for s in lines) and "x11" in j.pbnote and "x11 (GO)" in j.tip
    assert j.pbnote.replace(",\n", ", ").count(", ") == 13
    j.pbnote, j.recorded = "place: not stated", []
    R.recorded_note(j)
    assert j.pbnote == "place: not stated"
