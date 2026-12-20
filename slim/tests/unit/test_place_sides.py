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


def test_nuclear_envelope_is_not_the_chloroplast_envelope():
    pw = build(None, "cytosol", "moved across the nuclear envelope membrane")
    assert sides(pw) == []
    pw = build(None, "cytosol", "moved across the chloroplast inner envelope")
    assert sides(pw) == ["t1"] and pw.transports[0].from_place == "chloroplast_stroma"


def test_quote_naming_another_compartment_blocks_the_cytosol_fallback():
    assert sides(build("endoplasmic_reticulum", None, "moves from the ER to the Golgi")) == []
    assert sides(build("endoplasmic_reticulum", None, "moves out of the ER")) == ["t1"]


def test_t_tubule_is_a_compartment():
    assert not P.is_context("T-tubules") and not P.is_context("transverse tubules") and P.is_context("proximal tubule")


def test_a_transport_end_keeps_a_cell_type_a_step_loses_it():
    st = lambda **k: {"kind": "transport", "cargo": ["x"], "enzymes": [], "quote": "q", **k}
    pw = merge(Pathway(name="t", organism="x"), parse_extraction({"steps": [st(from_place="hepatocytes", to_place="cytosol")]}))
    assert pw.transports[0].from_place == "hepatocytes"
    pw = merge(Pathway(name="t", organism="x"), parse_extraction({"steps": [
        {"kind": "reaction", "inputs": [{"name": "a"}], "outputs": [{"name": "b"}], "enzymes": [], "place": "hepatocytes", "quote": "q"}]}))
    assert pw.reactions[0].place is None
