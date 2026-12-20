"""Job 44 (ERRORS D8): the arrow reading, the EC filter and the promotion rule of build/orient.py are pure; the turning of whole runs is checked by the replay on the final43 runs."""
from t2pw_slim.build.orient import _cites, _promote, _verdict, parse_kgml
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction

KGML = '''<reaction id="1" name="rn:R02391 rn:R02393" type="irreversible"><substrate id="2" name="cpd:C00500"/><product id="3" name="cpd:C00486"/></reaction>
<reaction id="4" name="rn:R02394" type="irreversible"><substrate id="5" name="cpd:C00486"/><product id="6" name="cpd:C00500"/></reaction>'''


def heme() -> Pathway:
    ev = [Evidence(kind="db", db="KEGG", accession="R02391", note="KEGG map map00860 (Porphyrin), reaction R02391, EC 1.3.1.24; hsa genes for EC 1.3.1.24: 644"),
          Evidence(kind="db", db="KEGG", accession="R02394", note="KEGG map map00860 (Porphyrin), reaction R02394, EC 1.3.3.5")]
    cs = [Compound(id="c1", name="bilirubin", kegg="C00486"), Compound(id="c2", name="biliverdin", kegg="C00500"),
          Compound(id="c3", name="heme", kegg="C00032")]
    return Pathway(name="x", organism="o", compounds=cs, reactions=[
        Reaction(id="r1", inputs=[Participant("c1")], outputs=[Participant("c2")], status="possible", ec=["1.3.1.24"], evidence=ev),
        Reaction(id="r2", inputs=[Participant("c3")], outputs=[Participant("c2")], status="filled", evidence=[])])


def test_kgml_arrows_and_shared_reaction_names():
    a = parse_kgml(KGML, {})
    assert a["R02393"] == [("irreversible", {"C00500"}, {"C00486"})] and a["R02394"][0][1] == {"C00486"}


def test_the_step_is_turned_by_the_arrow_of_its_own_ec_only():
    pw, a = heme(), parse_kgml(KGML, {})
    r = pw.reactions[0]
    # R02394 (EC 1.3.3.5, oxygen) draws bilirubin -> biliverdin, the same way as the step; it is not the NAD step and must not count
    assert _verdict(pw, r, a, _cites(r))[0] == "opposite"
    r.ec = []  # no EC to tell them apart: the arrows disagree, so nothing is said
    assert _verdict(pw, r, a, _cites(r))[0] == ""


def test_a_turned_step_is_filled_only_next_to_the_chain_with_a_gene():
    pw = heme()
    r = pw.reactions[0]
    r.inputs, r.outputs = r.outputs, r.inputs  # turned: biliverdin -> bilirubin, and r2 makes biliverdin
    out: dict = {"promoted": []}
    _promote(pw, r, {"C00500"}, {"C00486"}, [pw.reactions[1]], {"C00500"}, {"C00032"}, out)
    assert r.status == "filled" and out["promoted"] == ["r1"]
    r.status = "possible"
    r.evidence = [Evidence(kind="db", db="KEGG", accession="R02391", note="KEGG map map00860, reaction R02391, EC 1.3.1.24")]  # no gene named
    _promote(pw, r, {"C00500"}, {"C00486"}, [pw.reactions[1]], {"C00500"}, {"C00032"}, {"promoted": []})
    assert r.status == "possible"
