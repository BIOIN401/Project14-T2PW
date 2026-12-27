"""Job 251: one enzyme box per step on the full drawing, and regulation links that still end at it. Literal inputs only."""
import importlib

from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Protein, Reaction, Regulation
from t2pw_slim.out.drawing import to_drawing_model

render = importlib.import_module("t2pw_slim.vendor.diagram.render")


def _pw():
    pw = Pathway(name="Dee biosynthesis", organism="Testus")
    pw.compounds = [Compound(id=n, name=n) for n in ("Aye", "Bee", "Cee", "Kay")]
    pw.proteins = [Protein(id="p1", name="EC 1.1.1.1"), Protein(id="p2", name="Beta synthase; BS", uniprot="P00002"),
                   Protein(id="p3", name="Gamma synthase")]

    def step(i, a, b, enz):
        return Reaction(id=i, inputs=[Participant(a)], outputs=[Participant(b)], enzymes=enz, status="stated",
                        evidence=[Evidence(kind="common_sense")])
    pw.reactions = [step("r1", "Aye", "Bee", ["p1", "p2", "p3"]), step("r2", "Bee", "Cee", ["p3"]),
                    step("r3", "Aye", "Bee", ["p2"])]  # r3 is r1 again: drawn as one step, so one box
    pw.regulations = [Regulation(id="g1", regulator="Kay", target="p3", effect="inhibits"),
                      Regulation(id="g2", regulator="p1", target="r2", effect="activates")]
    return pw


def test_one_box_per_step_and_the_links_follow():
    dm = to_drawing_model(_pw())
    box = {p["key"]: p for p in dm["entities"]["proteins"]}["box_rxn_r1"]
    assert box["name"] == "Beta synthase +2 more (2 of 3 without id)" and not box["no_database_id"]  # a name before a number
    assert all(n in box["fold_note"] for n in ("EC 1.1.1.1", "Beta synthase; BS [UniProt P00002]", "Gamma synthase"))
    it = dm["processes"]["interactions"][0]
    assert it["right"]["entity_key"] == "box_rxn_r1" and it["name"] == "Kay inhibits Gamma synthase"
    reg = dm["processes"]["reactions"][1]["regulators"][0]
    assert reg["entity_key"] == "box_rxn_r1" and reg["evidence"] == "enzyme EC 1.1.1.1"
    m = render.build(dm)
    steps = [n for n in m.nodes.values() if n.kind == "junction"]
    assert [[z.ent for z in n.enz] for n in steps] == [["box_rxn_r1"], ["p3"]]
    assert {n.ent for n in m.nodes.values() if n.kind == "protein"} == {"box_rxn_r1", "p3"}  # no extra drawing for a link
    assert "+N more" in importlib.import_module("t2pw_slim.vendor.diagram").render_html(dm, title="t")  # explained in the legend


def test_a_complex_first_named_stays_one_entity_of_its_box():
    pw = _pw()
    pw.proteins.append(Protein(id="p4", name="Alpha complex", members=["p2", "p3"]))
    pw.reactions[1].enzymes = ["p4", "p1"]
    dm = to_drawing_model(pw)
    box = {p["key"]: p for p in dm["entities"]["protein_complexes"]}["box_rxn_r2"]
    assert box["name"] == "Alpha complex +1 more" and box["members"] == ["p2", "p3"]
    assert "EC 1.1.1.1" in box["fold_note"] and dm["processes"]["reactions"][1]["enzymes"] == [
        {"entity_type": "protein_complex", "entity_key": "box_rxn_r2"}]
