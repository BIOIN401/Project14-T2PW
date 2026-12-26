"""Job 190: every recorded place of a step with no place, on literal values."""
from t2pw_slim.lookup.db_place import place_names
from t2pw_slim.model import Compound, Participant, Pathway, Reaction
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


def test_recorded_note_names_each_source_and_keeps_the_whole_list_in_the_hover_text():
    j = R.Node("j", "junction", "R1")
    j.tip, j.recorded = "a -> b", NAMES + [["cytosol", "GO"]] + [[f"x{i}", "GO"] for i in range(12)]
    R.recorded_note(j)
    note = " ".join(j.recnote)
    assert note.startswith("recorded in, none chosen: Mitochondrial inner membrane, Cytosol (UniProt); perikaryon,")
    assert "and 9 more (see hover)" in note and "x11" not in note and "x11 (GO)" in j.tip
    j.row, rowh = 1, 40
    room, extra = R.row_room([j], rowh)
    assert extra >= 15 * len(R.captions(j)) - rowh / 2
    assert room(1) == 0 and room(1.5) == extra  # the list's own step stays; a stub below it moves down
