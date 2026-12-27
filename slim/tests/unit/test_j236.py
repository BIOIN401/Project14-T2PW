"""Jobs 232 and 236: dashed steps that join no solid step are listed under the full drawing: which steps, what the list says,
and that the map stays as it was."""
import re
import xml.etree.ElementTree as ET

from t2pw_slim.model import Compound, Participant, Pathway, Protein, Reaction, Transport
from t2pw_slim.out.apart import _wrap, entries, groups, under
from t2pw_slim.out.drawing import draw
from t2pw_slim.vendor import diagram


def _r(i, ins, outs, dashed=True, **kw):
    return Reaction(id=i, inputs=[Participant(c) for c in ins.split()], outputs=[Participant(c) for c in outs.split()],
                    status="possible" if dashed else "stated", **kw)


def _pw(steps, transports=(), **names):
    ids = dict.fromkeys([p.ref for r in steps for p in r.inputs + r.outputs] + [c for t in transports for c in t.cargo])
    comps = [Compound(c, names.get(c, f"mol {c}")) for c in ids]
    return Pathway(name="p", organism="o", compounds=comps, reactions=steps, transports=list(transports))


def _ids(pw):
    return [[r.id for r in g] for g in groups(pw, pw.reactions, pw.transports)]


def test_a_dashed_step_joined_to_a_solid_one_directly_or_through_dashed_steps_stays():
    pw = _pw([_r("r1", "a", "b", dashed=False), _r("r2", "b", "c"), _r("r3", "d", "e"), _r("r4", "c", "d"),
              _r("r5", "x", "y"), _r("r6", "y", "z"), _r("r7", "m", "n")])
    assert _ids(pw) == [["r5", "r6"], ["r7"]]


def test_a_side_molecule_or_a_currency_one_beside_another_joins_nothing():
    pw = _pw([_r("r1", "a atp", "b adp", dashed=False), _r("r2", "c atp", "d adp"), _r("r3", "e s", "f"), _r("r4", "s g", "a2")],
             atp="ATP", adp="ADP")
    pw.compound("s").side = True
    assert _ids(pw) == [["r2"], ["r3"], ["r4"]]


def test_a_currency_molecule_alone_on_its_side_joins():
    pw = _pw([_r("r1", "nad", "nadp", dashed=False), _r("r2", "nad x", "y"), _r("r3", "nad", "z")], nad="NAD+", nadp="NADP+")
    assert _ids(pw) == [["r2"]]


def test_one_molecule_under_two_names_joins_by_the_codes_identity_test():
    pw = _pw([_r("r1", "a", "b", dashed=False), _r("r2", "b2", "c"), _r("r3", "b3", "d")], b="acetyl-CoA", b2="acetyl CoA", b3="other")
    assert _ids(pw) == [["r3"]]


def test_a_link_through_a_step_that_is_not_drawn_still_counts():
    steps = [_r("r1", "a", "b", dashed=False), _r("r2", "b", "c"), _r("r3", "c", "d"), _r("r4", "x", "y"), _r("r5", "y", "z")]
    pw = _pw(steps)
    assert [[r.id for r in g] for g in groups(pw, pw.reactions, [], {"r1", "r3", "r4"})] == [["r4"]]


def test_a_kegg_id_joins_two_names_and_a_transport_follows_the_same_rule():
    pw = _pw([_r("r1", "a", "b", dashed=False), _r("r2", "b2", "c")],
             [Transport("t1", ["b"], "x", "y", status="possible"), Transport("t2", ["q"], "x", "y", status="possible")])
    pw.compound("b").kegg = pw.compound("b2").kegg = "C99999"
    assert _ids(pw) == [["t2"]]


def test_no_solid_step_changes_nothing():
    assert _ids(_pw([_r("r1", "a", "b"), _r("r2", "x", "y")])) == []


def test_the_list_says_every_molecule_enzyme_and_place_by_name():
    steps = [_r("r1", "a", "b", dashed=False), _r("r2", "x atp", "y adp", enzymes=["p1"], reversible=True),
             _r("r3", "y", "z p2", ec=["1.1.1.1"])]
    pw = _pw(steps, [Transport("t1", ["z"], "cyt", None, status="possible")], atp="ATP", adp="ADP")
    pw.proteins = [Protein("p1", "kinase <k>; other name"), Protein("p2", "insulin")]
    pw.reactions[1].inputs[1].coef = 2
    pw.reactions[2].scope = "neighbour"
    found = groups(pw, pw.reactions, pw.transports)
    said = [s for g in entries(pw, found, {"r2": "R2", "r3": "R2", "t1": "T1"}) for s in g]
    assert said == [
        "R2:  mol x + 2 ATP  ↔  mol y + ADP.  Enzyme: kinase <k>.  Place: not stated.",
        "R2:  mol y  →  mol z + insulin.  Enzyme: EC 1.1.1.1.  Place: not stated.  Part of another pathway.",
        "T1:  mol z  →  mol z.  Transporter: not named.  Place: transport from cyt to a place not known."]


def test_a_word_too_long_for_the_width_is_cut_and_nothing_is_lost():
    got = _wrap("a " + "methyl" * 30, 100)
    assert all(diagram._R.tw(x) <= 100 for x in got) and "".join(got) == "a" + "methyl" * 30


def test_under_adds_one_group_per_view_and_changes_only_the_heights():
    view = ('<g class="view-{}"><g class="nodes"><g class="jn reaction" data-p="R2" data-k="rxn_r2"></g></g>'
            '<g class="legend"></g>\n</g>')
    svg = ('<svg viewBox="0 0 500 80" width="500" height="80" data-core="500 80" data-full="600 90">'
           + view.format("core") + "\n" + view.format("full") + "\n</svg>")
    pw = _pw([_r("r1", "a", "b", dashed=False), _r("r2", "x", "y")])
    out = under(svg, pw)
    tall = dict(re.findall(r'data-(core|full)="\d+ (\d+)"', out))
    assert re.findall(r'y="(\d+)" width="(\d+)"', out) == [("80", "500"), ("90", "600")]
    assert f'viewBox="0 0 500 {tall["core"]}" width="500" height="{tall["core"]}"' in out
    back = re.sub(r'<g class="apart">.*?</g>', "", out)
    for k, h in (("core", "80"), ("full", "90")):
        back = back.replace(tall[k], h)
    assert back == svg
    assert under(svg, _pw([_r("r1", "a", "b", dashed=False), _r("r2", "b", "y")])) == svg
    assert under(svg, _pw([_r("r2", "x", "y")])) == svg


def test_the_drawing_holds_the_list_in_the_svg_and_the_page(tmp_path):
    pw = _pw([_r("r1", "a", "b", dashed=False), _r("r2", "x", "y")])
    assert draw(pw, tmp_path) == []
    svg, page = ((tmp_path / f"pathway.{x}").read_text("utf-8") for x in ("svg", "html"))
    ET.fromstring(svg)
    assert "join no confirmed step (1)" in svg and '<g class="apart">' in page and "R2:  mol x" in svg


def test_the_note_names_steps_joined_only_through_a_step_that_is_not_drawn_and_says_steps_are_left_out():
    jn = '<g class="jn reaction" data-p="R{0}" data-k="rxn_r{0}"></g>'
    svg = ('<svg viewBox="0 0 900 80" width="900" height="80" data-core="900 80"><g class="view-core">'
           + jn.format(1) + jn.format(3) + jn.format(4) + '</g></svg>')
    steps = [_r("r1", "a", "b", dashed=False), _r("r2", "b", "c"), _r("r3", "c", "d"), _r("r4", "x", "y")]
    said = " ".join(re.findall(r">([^<]*)</text>", under(svg, _pw(steps))))
    assert "no confirmed step (1)" in said and "Joined only through steps that are not drawn: R3." in said
    assert "leaves out are not in this list" in said
    said = " ".join(re.findall(r">([^<]*)</text>", under(svg, _pw([steps[0], steps[3]]))))
    assert "no confirmed step (1)" in said and "not drawn" not in said and "leaves out" not in said
