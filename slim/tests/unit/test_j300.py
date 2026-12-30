"""Job 300: the Rhea record's id for a step's one unpaired molecule. Literals, no network."""
from t2pw_slim.lookup import rhea
from t2pw_slim.lookup.rhea_id import may_take
from t2pw_slim.model import Compound, Participant, Pathway, Reaction

REC_IN = [{"molid": "chebi:1", "name": "2-oxobutanedioate"}, {"molid": "chebi:2", "name": "4-aminobutanoate"}]
REC_OUT = [{"molid": "chebi:3", "name": "succinate semialdehyde"}]


def _apply(name, rec_in=REC_IN, extra_in=(), **kw):
    """A step "<name> + acid -> product", only the last two with a ChEBI id, and its record."""
    mols = [Compound(id="c1", name="acid", chebi="CHEBI:1"), Compound(id="c2", name=name, **kw),
            Compound(id="c3", name="product", chebi="CHEBI:3"), *extra_in]
    r = Reaction(id="r1", inputs=[Participant(ref=c.id) for c in mols if c.id != "c3"], outputs=[Participant(ref="c3")])
    pw = Pathway(name="p", organism="o", compounds=mols, reactions=[r])
    best = {"hit": {"rhea_id": "RHEA:9", "equation": "e"}, "orientation": "forward", "in_side": rec_in,
            "out_side": REC_OUT, "matched": {("in", "c1"): 0, ("out", "c3"): 0}}
    rhea.apply(pw, r, best, {}, "ec:1.1.1.1")
    return pw.run.get("rhea_left")


def test_the_one_molecule_left_on_each_side_is_proposed():
    assert _apply("GABA") == {"c2": {"2": "RHEA:9"}}
    assert _apply("GABA", pathbank="PW_C1") == {"c2": {"2": "RHEA:9"}}  # another id does not stop it
    assert _apply("2,3-bisphosphoglycerate") and _apply("N,N-dimethylglycine")  # locants are one molecule
    assert _apply("GABA", extra_in=[Compound(id="c4", name="H2O")])  # water the record lacks is not "left"
    assert _apply("GABA", REC_IN + [{"molid": "chebi:15378", "name": "H(+)"}])


def test_nothing_is_proposed():
    for name in ("GSA/P5C", "(de)guanosine", "GM1,GA1", "Fuc-GM1, Fuc-GA1", "NAD(P)H", "glucose and fructose", "a fatty acid"):
        assert _apply(name) is None, name
    assert _apply("GABA", chebi="CHEBI:7") is None  # never over an id
    assert _apply("GABA", is_class=True) is None
    assert _apply("GABA", extra_in=[Compound(id="c4", name="other")]) is None  # two molecules of the step are unpaired
    assert _apply("GABA", REC_IN + [{"molid": "chebi:8", "name": "another"}]) is None  # two of the record are
    assert _apply("GABA", [REC_IN[0], {"molid": "generic:1", "name": "an acceptor"}]) is None  # no ChEBI id


def _info(name, **kw):
    return {"name": name, "inchikey": "AAAAAAAAAAAAAA-BBBBBBBBSA-N", "formula": "C4H9NO2", **kw}


def test_the_record_of_the_id_must_fit():
    c, d = Compound(id="c2", name="D-alanine"), Compound(id="c1", name="alanine", chebi="CHEBI:2")
    pw = Pathway(name="p", organism="o", compounds=[d, c])
    assert may_take(pw, c, "2", _info("D-alanine"), {})
    assert not may_take(pw, c, "2", _info("L-alanine"), {})
    assert not may_take(pw, c, "2", None, {})  # ChEBI gave no answer
    assert not may_take(pw, c, "2", {"name": "halide anion"}, {})  # a class: no structure
    pw.reactions = [Reaction(id="r1", inputs=[Participant(ref="c1")], outputs=[Participant(ref="c2")])]
    assert not may_take(pw, c, "2", _info("D-alanine"), {})  # a step converts the holder of the id into it
    assert not may_take(pw, c, "5", _info("D-alanine"), {"5": {"2"}})  # the same through a charge form
