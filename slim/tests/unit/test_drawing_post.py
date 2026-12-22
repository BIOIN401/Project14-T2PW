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
    assert "possible step: the paper calls it unclear" in svg  # the renderer's own legend line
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
