"""VIS-43: the auto style choice scores band order, very long lines and the main-row end (synthetic drawings, no pipeline)."""
from types import SimpleNamespace as NS

from t2pw.vision import diagram as D
from t2pw.vision.checks import layout_metrics as LM

SVG = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 500"><g class="view-core"><g class="edges">%s</g>'
       '<g class="nodes"/></g></svg>')


def _svg(*lengths):
    return SVG % "".join('<path class="e" d="M 10 %d L %d %d"/>' % (20 + 30 * i, 10 + n, 20 + 30 * i) for i, n in enumerate(lengths))


def test_band_order_cost_zero_when_clean_positive_when_interleaved():
    assert LM.band_order_cost([]) == 0
    assert LM.band_order_cost([("cell", None)]) == 0
    assert LM.band_order_cost([("cytosol", "a"), ("organelle", "a"), ("cytosol", "b"), ("organelle", "b")]) > 0  # kind alternates
    assert LM.band_order_cost([("cytosol", "a"), ("cytosol", "b"), ("organelle", "a"), ("organelle", "b")]) > 0  # a's bands split
    assert LM.band_order_cost([("cytosol", "a"), ("organelle", "a"), ("organelle", "b")]) == 0  # one block per cell type, kinds in runs


def test_long_px_zero_on_short_lines_positive_on_a_very_long_one():
    assert LM.svg_layout_metrics(_svg(300, 900))["long_px"] == 0
    q = LM.svg_layout_metrics(_svg(300, LM.LONG_PX + 1500))
    assert q["long_px"] == 1500
    assert LM.layout_score(q) > LM.layout_score(LM.svg_layout_metrics(_svg(300, 900)))


def test_draw_prefers_the_style_without_interleaved_bands(monkeypatch):
    bands = [dict(role=r, key=("f", g), tier=0) for r, g in (("cytosol", "a"), ("organelle", "b"), ("cytosol", "b"), ("organelle", "a"))]
    plain = lambda b: NS(bands=b, nodes={}, edges=[])  # noqa: E731

    def render(ir, s, ident, tiers=1, order="flow"):
        return _svg(300), plain(bands if s == "bands" else []), dict(W=1000, H=500)

    monkeypatch.setattr(D._R, "metrics", lambda ir: {"n_nodes": 1})
    monkeypatch.setattr(D._R, "pick_style", lambda k: ("bands",))
    monkeypatch.setattr(D._R, "render", render)
    assert D._draw({}, None)[0] == "cell"  # same drawing otherwise; bands comes first and used to win the tie
    assert D.model_cost(plain(bands))[0] > 0
    assert D.model_cost(plain([]))[0] == 0
