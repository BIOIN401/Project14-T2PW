"""Job 273: mainroute marks the route's lines, pills and end boxes on a finished SVG, adds one legend row and moves nothing above it."""
import pytest

from t2pw_slim.out.mainroute import mark

VIEW = ('<g class="view-core">\n<rect class="canvas" x="0" y="0" width="500" height="200"/>\n'
        '<rect class="spine" x="0" y="0.0" width="500" height="100.0"/>\n<text class="spinelbl" x="10" y="14">main chain</text>\n'
        '<path class="e sub" data-p="R1" data-ek="sub" data-e="compound:a" d="M10,50 L40,50" marker-start="url(#arrs)"></path>\n'
        '<path class="e prod" data-p="R1" data-ek="prod" data-e="compound:b" d="M60.0,50.0 L90.0,50.0" marker-end="url(#arr)"></path>\n'
        '<path class="e sub" data-p="R1" data-ek="sub" data-e="compound:atp" d="M50.0,20.0 L50.0,40.0"></path>\n'
        '<g class="jn reaction" data-p="R1" data-k="rxn_r1"><title>t</title><rect x="40.0" y="42.0" width="20" height="16"/></g>\n'
        '<g class="n compound" data-ent="compound:a" data-comp="c" data-p="R1"><rect/></g>\n'
        '<g class="n compound" data-ent="compound:atp" data-comp="c" data-p="R1"><rect/></g>\n'
        '<g class="legend"><rect class="legendbg" x="0" y="150.0" width="500.0" height="36.0"/></g>\n'
        '<g class="apart"><text>list</text></g></g>')
SVG = ('<svg viewBox="0 0 500 200" width="500" height="200" data-core="500 200">\n<defs><pattern height="14"/></defs>\n' + VIEW + "\n</svg>")


def test_marks_the_route_only():
    out = mark(SVG, [("r1", "a", "b")], True)
    assert out.count('class="mr e ') == 2  # the two route links, not the ATP one
    assert 'class="mr e sub" data-p="R1" data-ek="sub" data-e="compound:a"' in out and "url(#arrs)" not in out
    assert 'class="mr jn reaction"' in out and 'class="mr n compound" data-ent="compound:a"' in out
    assert 'class="n compound" data-ent="compound:atp"' in out  # a side molecule of a route step stays as it is
    assert "order was chosen by a model" in out and "picked by code" in mark(SVG, [("r1", "a", "b")], False)


def test_grows_by_one_row_and_keeps_the_strip_caption_of_an_exact_strip():
    out = mark(SVG, [("r1", "a", "b")], True)
    assert 'viewBox="0 0 500 224" width="500" height="224" data-core="500 224"' in out and '<pattern height="14"/>' in out
    assert 'height="224"/>' in out and 'height="60.0"/>' in out and 'class="apart" transform="translate(0,24)"' in out
    assert ">main chain</text>" in out  # the strip holds R1 and nothing else
    other = SVG.replace('<g class="legend">', '<g class="jn reaction" data-p="R2" data-k="rxn_r2"><rect x="80.0" y="42.0" width="20" height="16"/></g><g class="legend">')
    assert ">main chain</text>" not in mark(other, [("r1", "a", "b")], True)


@pytest.mark.parametrize("route", [[("r9", "a", "b")], [("r1", "a", "zz")]])  # no pill; no line to a molecule
def test_a_step_that_cannot_be_marked_raises(route):
    with pytest.raises(ValueError, match="route step r"):
        mark(SVG, route, True)


def test_no_route_no_change():
    assert mark(SVG, [], True) == SVG
