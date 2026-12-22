"""drawing._post on a literal SVG (notice on a strip, canvas grown, title); draw() on a real pathway (possible transports dashed)."""
import xml.etree.ElementTree as ET

from t2pw_slim.out.drawing import _post

SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" class="dg" viewBox="0 0 400 200" width="400" height="200" data-core="400 200">\n'
    '<title id="b-t">b</title>\n<defs></defs>\n'
    '<g class="view-core"><g class="nodes">'
    '<g class="jn transport prov-possible" data-p="T1" data-k="tr_t1"><rect x="1" y="1" width="2" height="2"/></g>'
    '<g class="jn transport" data-p="T2" data-k="tr_t2"><rect x="1" y="1" width="2" height="2"/></g></g>'
    '<path class="e xin" data-p="T1" data-ek="xin" data-e="compound:c1" d="M1,1 L2,2"/>'
    '<path class="e xout" data-p="T1" data-ek="xout" data-e="compound:c2" d="M1,1 L2,2"/>'
    '<path class="e xin" data-p="T2" data-ek="xin" data-e="compound:c1" d="M1,1 L2,2"/>'
    '<g class="legend"><rect class="legendbg" x="0" y="150.0" width="400" height="48.0"/>'
    '<line class="sep" x1="0" x2="400" y1="150.0" y2="150.0"/>'
    '<text x="16" y="170">molecule</text>'
    '<text x="100" y="170">a legend line much too long for a canvas that is only four hundred pixels wide, as in a narrow drawing</text>'
    '</g>\n</g>\n</svg>')


def test_post():
    out = _post(SVG, "My <title>", "2 dashed (possible) steps of 50 are not drawn: pathway.json lists every step.")
    ET.fromstring(out)
    assert "<title id=\"b-t\">My &lt;title&gt;</title>" in out
    assert 'class="capnote"' in out and 'transform="translate(0,' in out
    w, h = map(int, out.split('data-core="')[1].split('"')[0].split())
    assert w > 400 and h > 200 + 24  # widened for the legend line, a legend row and the strip
    assert f'viewBox="0 0 {w} {h}"' in out


def test_draw_a_real_pathway(tmp_path):  # a markup change in the renderer breaks this
    from sample import make

    from t2pw_slim.out.drawing import draw
    pw = make()
    assert pw.transports
    for t in pw.transports:
        t.status = "possible"
    assert draw(pw, tmp_path) == []
    svg = (tmp_path / "pathway.svg").read_text(encoding="utf-8")
    ET.fromstring(svg)
    dashed = [x for x in svg.split("<path") if 'data-poss="1"' in x]
    assert dashed and all(x.startswith(' class="e x') for x in dashed)  # only the transports' lines (no reaction is possible here)
    assert "possible step: unclear, unconfirmed, or not in the paper" in svg  # the renderer's legend line
    assert 'data-poss="1"' in (tmp_path / "pathway.html").read_text(encoding="utf-8")
    for t in pw.transports:
        t.status = "stated"
    assert draw(pw, tmp_path) == [] and 'data-poss="1"' not in (tmp_path / "pathway.svg").read_text(encoding="utf-8")


def test_draw_above_the_cap_with_no_solid_step(tmp_path):  # used to raise "max() iterable argument is empty": no SVG at all
    import copy

    from sample import make

    from t2pw_slim.out.drawing import DRAW_MAX, draw
    pw = make()
    pw.reactions = [copy.replace(pw.reactions[0], id=f"r{i}") for i in range(DRAW_MAX + 2)]
    for s in pw.reactions + pw.transports:
        s.status = "possible"
    problems = draw(pw, tmp_path)
    assert len(problems) == 1 and f"first {DRAW_MAX} of {DRAW_MAX + 3} steps" in problems[0]
    svg = (tmp_path / "pathway.svg").read_text(encoding="utf-8")
    ET.fromstring(svg)
    assert f"[{DRAW_MAX} dashed steps of {DRAW_MAX + 3} drawn]" in svg and f"only the first {DRAW_MAX} of {DRAW_MAX + 3}" in svg
    assert 'data-poss="1"' in svg


def test_drawing_model_follows_the_payload():
    from sample import make

    from t2pw_slim.model import Evidence, Participant, Place, Reaction, Regulation
    from t2pw_slim.out.drawing import to_drawing_model

    pw = make()
    pw.places.append(Place(key="urine", name="Urine", kind="tissue"))
    db = [Evidence(kind="db", db="Rhea", accession="RHEA:1")]
    pw.reactions.append(Reaction(id="r2", inputs=[Participant("c2")], outputs=[Participant("c1")], place="urine",
                                 status="filled", evidence=db))
    pw.reactions.append(Reaction(id="r3", inputs=[Participant("c1")], outputs=[Participant("c1")]))  # changes nothing
    pw.regulations += [Regulation(id="g2", regulator="c1", target="p1", effect="activates"),
                       Regulation(id="g3", regulator="c1", target="r3", effect="inhibits")]  # its step is not drawn
    dm = to_drawing_model(pw)
    rx = {x["key"]: x for x in dm["processes"]["reactions"]}
    assert set(rx) == {"rxn_r1", "rxn_r2"}
    assert rx["rxn_r2"]["db_step"]["source"] == "Rhea" and "db_step" not in rx["rxn_r1"]
    assert rx["rxn_r2"]["biological_state_key"] == "bs_urine"  # a tissue a step names is drawn
    [i] = dm["processes"]["interactions"]
    assert i["key"] == "int_g2" and i["right_biological_state_key"] == "bs_cytosol"  # where the enzyme is drawn


def test_post_widens_for_a_box_past_the_edge():
    out = _post(SVG.replace('<rect x="1"', '<rect x="900"', 1), "t", "")
    assert int(out.split('data-core="')[1].split()[0]) >= 902


def test_a_step_that_changes_nothing_is_named(tmp_path):
    from sample import make

    from t2pw_slim.model import Participant, Reaction
    from t2pw_slim.out.drawing import draw

    pw = make()
    pw.reactions.append(Reaction(id="r2", inputs=[Participant("c1")], outputs=[Participant("c1")], enzymes=["p1"]))
    assert draw(pw, tmp_path) == ["Not drawn and not in the SBML, because no compound changes: R2 (A -> A, enzyme enzyme A)"]
    assert 'class="capnote"' in (tmp_path / "pathway.svg").read_text(encoding="utf-8")


def test_the_drawing_names_who_gave_a_place():
    from t2pw_slim.model import Compound, Participant, Pathway, Place, Reaction
    from t2pw_slim.out.drawing import to_drawing_model

    pw = Pathway(name="x", organism="Homo sapiens", compounds=[Compound(id="c1", name="a"), Compound(id="c2", name="b")],
                 places=[Place(key="cytosol", name="Cytosol")],
                 reactions=[Reaction(id="r1", inputs=[Participant("c1")], outputs=[Participant("c2")], place="cytosol",
                                     place_inferred=True, place_from="UniProt Q16613")])
    assert to_drawing_model(pw)["processes"]["reactions"][0]["place_from"] == "UniProt Q16613"
