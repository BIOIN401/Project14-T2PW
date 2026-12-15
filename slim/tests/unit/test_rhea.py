from t2pw_slim.lookup.rhea import fill
from t2pw_slim.model import Compound, Participant, Pathway, Protein, Reaction

from sample import FakeFetcher, FakeLLM


def part(coef, molid, name):
    return (f'<span class="participant"><span class="stoichiometry">{coef}</span><a data-molid="{molid}">{name}</a>'
            f'<span class="location"></span></span>')


def record(rid, left, right):
    eq = " + ".join(p for p in left) + " = " + " + ".join(p for p in right)
    return {"id": rid, "equation": "eq", "htmlequation": eq, "status": "Approved", "balanced": True, "transport": False}


SDH = record(17737, [part("", "chebi:36208", "shikimate"), part("", "chebi:58349", "NADP(+)")],
             [part("", "chebi:16630", "3-dehydroshikimate"), part("", "chebi:15378", "H(+)"),
              part("", "chebi:57783", "NADPH")])
OTHER = record(99999, [part("", "chebi:1", "something")], [part("", "chebi:2", "else")])


def pathway():
    pw = Pathway(name="Shikimate", organism="Arabidopsis thaliana")
    pw.compounds += [Compound(id="c1", name="3-dehydroshikimate", chebi="CHEBI:16630"),
                     Compound(id="c2", name="shikimic acid", chebi="CHEBI:16119")]
    pw.proteins.append(Protein(id="p1", name="shikimate dehydrogenase", ec=["1.1.1.25"]))
    pw.reactions.append(Reaction(id="r1", inputs=[Participant("c1", 2.0)], outputs=[Participant("c2")], enzymes=["p1"]))
    pw.run["chebi_families"] = {"16119": ["36208"]}  # shikimic acid is the conjugate acid of shikimate
    return pw


def test_nadph_added_and_paper_coef_kept():
    f = FakeFetcher({"ec:1.1.1.25": {"results": [SDH, OTHER]}})
    pw = pathway()
    fill(pw, f, FakeLLM({}))
    r = pw.reactions[0]
    assert r.rhea == "RHEA:17737"
    names = {pw.compound(p.ref).name for p in r.inputs}
    assert "NADPH" in names and "H(+)" in names  # reverse orientation: dehydroshikimate side is the input
    assert r.inputs[0].coef == 2.0  # paper coefficient untouched
    assert set(pw.run["rhea_added"]["r1"]) == {p.ref for p in r.inputs[1:]} | {p.ref for p in r.outputs[1:]}
    assert len(r.inputs) >= 1 and r.outputs[0].ref == "c2"  # nothing the paper stated was removed


def test_tie_goes_to_llm_and_none_is_accepted():
    twin = dict(SDH, id=11111)
    f = FakeFetcher({"ec:1.1.1.25": {"results": [SDH, twin]}})
    pw = pathway()
    llm = FakeLLM({"rhea-pick": {"pick": "none", "why": "neither"}})
    fill(pw, f, llm)
    assert pw.reactions[0].rhea is None and llm.asked
    assert any("none was picked" in n.text for n in pw.notes)


def test_main_compound_on_wrong_side_does_not_match():
    f = FakeFetcher({"ec:1.1.1.25": {"results": [record(5, [part("", "chebi:16630", "x"), part("", "chebi:36208", "y")],
                                                         [part("", "chebi:3", "z")])]}})
    pw = pathway()
    fill(pw, f, FakeLLM({}))
    assert pw.reactions[0].rhea is None
