"""Job 47 (ERRORS.md F5, F3): a one-sided transport gets the other side of its membrane, marked inferred;
cell types and organs are context, not compartments."""
from t2pw_slim.build import places as P
from t2pw_slim.build.merge import merge
from t2pw_slim.build.place_infer import sides
from t2pw_slim.llm.schema import parse_extraction
from t2pw_slim.model import Pathway


def build(frm, to, quote="q", enz="T1"):
    st = {"kind": "transport", "cargo": ["x"], "from_place": frm, "to_place": to, "enzymes": [{"name": enz}], "quote": quote}
    return merge(Pathway(name="t", organism="x"), parse_extraction({"steps": [st], "regulations": []}))


def test_organelle_side_gives_cytosol():
    pw = build("lysosome", None)
    assert sides(pw) == ["t1"]
    t = pw.transports[0]
    assert (t.from_place, t.to_place, t.inferred_side) == ("lysosome", "cytosol", "to")
    assert pw.place("cytosol") is not None and pw.check() == []


def test_named_plasma_membrane_gives_the_outside():
    pw = build(None, "cytosol", "imported across the plasma membrane")
    sides(pw)
    t = pw.transports[0]
    assert (t.from_place, t.to_place, t.inferred_side) == ("extracellular", "cytosol", "from")


def test_cytosol_without_a_named_membrane_stays_one_sided():
    pw = build(None, "cytosol", "taken up into the cytoplasm")
    assert sides(pw) == [] and pw.transports[0].from_place is None


def test_two_sides_or_none_untouched():
    assert sides(build("cytosol", "vacuole")) == [] and sides(build(None, None, "plasma membrane")) == []


def test_cell_types_and_organs_are_context():
    for name in ("hepatocytes", "proximal tubule", "RPTECs", "sebaceous glands", "liver and kidney", "astrocytes"):
        assert P.is_context(name), name
    for name in ("brain mitochondria", "neuronal mitochondria", "gut lumen", "cytosol"):
        assert not P.is_context(name), name


def test_outside_without_a_named_membrane_stays_one_sided():
    assert sides(build("extracellular", None, "urea leaves")) == []
