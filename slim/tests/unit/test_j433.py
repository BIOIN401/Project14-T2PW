from t2pw_slim.model import Compound, Participant, Pathway, Place, Reaction, Transport
from t2pw_slim.out.where import NOWHERE, Where


def _pw(places, tx=()):
    """A -> B -> C -> D; the step i has places[i-1]."""
    pw = Pathway(name="T", organism="x")
    pw.places += [Place(key=k, name=k) for k in ("cytosol", "plastid", "er_membrane", "endoplasmic_reticulum")]
    pw.compounds += [Compound(id=i, name=i) for i in "abcd"]
    pw.reactions = [Reaction(id=f"r{n}", inputs=[Participant(x)], outputs=[Participant(y)], place=p, status="stated")
                    for n, (x, y, p) in enumerate(zip("abc", "bcd", places), 1)]
    pw.transports = list(tx)
    return pw


def _count(pw, **kw):
    w = Where(pw)
    ins = {r.id: {p.ref for p in r.inputs} for r in w.rx}
    outs = {r.id: {p.ref for p in r.outputs} for r in w.rx}
    return w, w.pieces(w.rx, ins, outs, **kw)


def test_today_every_molecule_is_written_where_its_step_is():
    w, n = _count(_pw(["cytosol", None, "cytosol"]))
    r2 = w.rx[1]
    assert (w.of(r2, "b"), w.of(r2, "c"), w.of(w.rx[0], "b")) == (None, None, "cytosol")
    assert n == 3  # b is written twice (cytosol, not stated) and c twice, and nothing joins them


def test_a_solid_transport_joins_two_places():
    t = Transport(id="t1", cargo=["b"], from_place="cytosol", to_place="plastid", status="stated")
    _, n = _count(_pw(["cytosol", "plastid", "plastid"], [t]))
    assert n == 1
    _, n = _count(_pw(["cytosol", "plastid", "plastid"]))
    assert n == 2


def test_a_dashed_transport_joins_nothing():
    t = Transport(id="t1", cargo=["b"], from_place="cytosol", to_place="plastid", status="possible")
    assert _count(_pw(["cytosol", "plastid", "plastid"], [t]))[1] == 2


def test_a_part_of_an_organelle_is_written_in_the_organelle():
    w, n = _count(_pw(["er_membrane", "endoplasmic_reticulum", "endoplasmic_reticulum"]))
    assert w.of(w.rx[0], "b") == "endoplasmic_reticulum" and n == 1
    assert NOWHERE == "not_stated"


def _from(place_from, inferred):
    pw = _pw(["cytosol", "cytosol", "cytosol"])
    pw.reactions[1].place_from, pw.reactions[1].place_inferred = place_from, inferred
    w = Where(pw)
    return w.of(w.rx[1], "b"), w.of(w.rx[1], "c"), w.rx[1].place


def test_rule_a_keeps_a_place_from_the_paper_or_a_reactome_record():
    assert _from(None, False) == ("cytosol", "cytosol", "cytosol")
    assert _from("Reactome R-X-1", True)[0] == "cytosol"
    assert _from("Plant Reactome R-X-1", True)[0] == "cytosol"


def test_rule_a_drops_the_molecules_place_for_any_other_source_and_keeps_the_step_place():
    for src, inferred in (("UniProt P1", True), ("UniProt P1 (GO component)", True), ("Reactome R-X-1 (the enzyme's place)", True),
                          ("the steps next to it (r1)", True), ("the one step next to it (a guess)", True), (None, True)):
        assert _from(src, inferred) == (None, None, "cytosol"), src
