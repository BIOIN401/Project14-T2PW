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


def test_a_molecule_nobody_places_is_written_not_stated():
    w, n = _count(_pw(["cytosol", None, None]))
    r2 = w.rx[1]
    assert (w.of(r2, "b"), w.of(r2, "c"), w.of(w.rx[2], "c")) == ("cytosol", None, None)
    assert n == 1  # r2 joins b in the cytosol to c, which no step places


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


def test_rule_b_points_a_molecule_of_an_unplaced_step_to_the_one_place_others_have_it():
    w, n = _count(_pw(["cytosol", None, "cytosol"]))
    r2 = w.rx[1]
    assert (w.of(r2, "b"), w.of(r2, "c"), w.pointed) == ("cytosol", "cytosol", {"r2": ["b", "c"]}) and n == 1


def test_rule_b_leaves_two_places_and_no_place_not_stated():
    w, _ = _count(_pw(["cytosol", None, "plastid"], [Transport(id="t1", cargo=["c"], from_place="cytosol", to_place="plastid", status="stated")]))
    assert w.of(w.rx[1], "c") is None  # c is written in two places
    assert w.of(w.rx[1], "b") == "cytosol"
    w, _ = _count(_pw([None, None, None]))
    assert w.pointed == {} and w.of(w.rx[0], "a") is None


def test_rule_b_counts_an_unplaced_step_between_two_real_places_as_a_break():
    pw = _pw(["cytosol", None, "plastid"])  # r2 is b -> c; b is only in the cytosol, c only in the plastid
    w = Where(pw)
    ins = {r.id: {p.ref for p in r.inputs} for r in w.rx}
    outs = {r.id: {p.ref for p in r.outputs} for r in w.rx}
    assert (w.pieces(w.rx, ins, outs, cut=False), w.pieces(w.rx, ins, outs)) == (1, 2)


def _rec(places, *values):
    pw = _pw(places)
    pw.reactions[1].recorded_places = [{"enzyme": "", "accession": "X", "source": "UniProt", "places": list(values)}]
    return Where(pw)


def test_rule_b_does_not_point_against_the_steps_own_record():
    assert _rec(["cytosol", None, "cytosol"], "Cytoplasm, cytosol").pointed == {"r2": ["b", "c"]}  # the record names the place
    w = _rec(["cytosol", None, "cytosol"], "Plastid")  # the record names another place
    assert w.pointed == {} and w.of(w.rx[1], "b") is None
    w = _rec(["er_membrane", None, "er_membrane"], "Endoplasmic reticulum")  # the record names the organelle around the place
    assert w.pointed == {"r2": ["b", "c"]}
