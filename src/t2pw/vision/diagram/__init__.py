"""Pathway diagram from a PWML IR dict. Moved as-is from the v2 prototype (render.py); screenshots and the batch/page
drivers are not part of the package."""
import math
import re
from html import escape as _esc
from importlib import resources

from . import metrics as _M
from . import render as _R
from .selfcheck import check_svg

__all__ = ["render_svg", "render_html", "diagram_metrics", "selfcheck", "drawing_geometry"]


def _css():
    return resources.files(__package__).joinpath("diagram.css").read_text(encoding="utf-8")


STYLES = ("bands", "cell", "spine")
WIDE, WIDE_COST = 3000, 0.04  # D6: a drawing wider than WIDE px is read by scrolling; each px over costs this much score
BIG = 150  # molecule drawings; above this only the auto-picked style (and its wraps) is rendered: each candidate costs a
# full route plus an O(texts^2) score, so a very large pathway would take ten times as long for a small gain


def model_cost(m):
    """VIS-43 (score, band order units) of a drawn model: bands of one kind coming back / a cell type's bands split apart
    (first tier only). Cheap: no extra draw."""
    from t2pw.vision.checks import layout_metrics as LM
    b = LM.band_order_cost([(x["role"], x["key"][1]) for x in getattr(m, "bands", []) if not x.get("tier") and x["role"] != "iface"])
    return LM.BAND_W * b, b


def candidates(ir, style=None, ident="b"):
    """Every drawing _draw ranks: (style, order, tiers, svg, model, layout, svg metrics, score). For each style and band
    order the UNWRAPPED drawing (tiers=1) is always a candidate; wrapped ones (2..6 tiers, bands and spine only) are
    added next to it when it is wider than 2.5:1. A wrap never replaces the unwrapped drawing, it competes with it."""
    from t2pw.vision.checks.layout_metrics import SCORE_W, layout_score, svg_layout_metrics
    k = _R.metrics(ir)
    first = _R.pick_style(k)[0]
    big = k["n_nodes"] > BIG
    styles = [style] if style else [first] if big else [first] + [s for s in STYLES if s != first]
    for s, order in [(s, o) for s in styles for o in (("flow", "anat") if s == "bands" and not big else ("flow",))]:
        tiers = [1]
        while tiers:
            t = tiers.pop(0)
            svg, m, lay = _R.render(ir, s, ident, tiers=t, order=order)
            if order == "flow" and s == "bands" and not big and any(b["role"] == "membrane" for b in m.bands):
                break  # a cell envelope is read outside to inside: with membrane bands only the anatomical order competes
            q = svg_layout_metrics(svg)
            # OQ-60: svg_layout_metrics reads the first view only; a node overlap in the toggle's other view counts the same
            other = _R.checks(m.full)["node_overlaps"] if getattr(m, "full", None) is not None else 0
            yield s, order, t, svg, m, lay, q, (layout_score(q) + SCORE_W["node_overlaps"] * other
                                                + WIDE_COST * max(0.0, lay["W"] - WIDE) + model_cost(m)[0])
            if t == 1 and s != "cell" and ((q["aspect_ratio"] or 0) > 2.5 or lay["W"] > WIDE):
                r = ((q["aspect_ratio"] or 0) / 2.5) ** 0.5
                tiers = sorted({min(6, max(2, int(r))), min(6, max(2, int(r) + 1)), min(6, max(2, math.ceil(lay["W"] / WIDE)))})


def _draw(ir, style=None, ident="b"):
    """Best of several (DRAW-RENDERER): every style (or the one asked for), unwrapped and wrapped, scored by the
    readability gate (layout_metrics.layout_score, weights in SCORE_W); the lowest score wins (ties: the old auto-pick
    first). Deterministic: same IR, same drawing."""
    best = None
    for s, order, t, svg, m, lay, q, sc in candidates(ir, style, ident):
        if best is None or sc < best[0]:
            best = (sc, s, svg, m, lay)
    return best[1:]


def render_svg(ir: dict, *, style: str | None = None, ident: str = "b") -> str:
    """Standalone SVG with the diagram CSS inlined. style: bands|cell|spine fixes the style; default: the best-scoring
    drawing over every style, band order and wrap count (see _draw; above BIG molecules only the auto-picked style)."""
    svg = _draw(ir, style, ident)[1]
    return re.sub(r"(<svg [^>]*>)", lambda m: m.group(1) + "<style>" + _css() + "</style>", svg, count=1)


def render_html(ir: dict, *, title: str | None = None, style: str | None = None) -> str:
    """One self-contained page: the SVG (with its regulation toggle and legend) inside a minimal shell."""
    t = _esc(title or (ir.get("pathway") or {}).get("name") or "T2PW pathway diagram")
    svg = _draw(ir, style)[1]
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{t}</title><style>{_css()}\nbody{{background:var(--bg);color:var(--ink);margin:0;padding:16px;font-family:system-ui,sans-serif}}"
            f"h1{{font-size:1.2rem}}.scroll{{overflow:auto;background:var(--canvas)}}.scroll svg{{max-width:none}}</style></head>"
            f'<body><h1>{t}</h1><div class="scroll">{svg}</div></body></html>')


def _palette() -> dict:
    """The renderer's light palette: the variables of the first ``:root`` block of diagram.css, {name: "#rrggbb"}."""
    block = re.search(r":root\{(.*?)\}", _css(), re.S)
    return dict(re.findall(r"--([a-z-]+):\s*(#[0-9A-Fa-f]{6})", block.group(1))) if block else {}


def drawing_geometry(ir: dict, *, style: str | None = None) -> dict:
    """The coordinates of the drawing ``render_svg`` serves for this model (same ``_draw`` choice), for the SBML layout (VIS-37 phase 2):
    ``render.geometry`` of the default (core) view, each compartment given the ``place`` its states name (the drawing model's own
    state -> place table), and the palette. The SVG is not changed."""
    chosen, _svg, m, lay = _draw(ir, style)
    g = _R.geometry(m, lay)
    if getattr(m, "full", None) is not None:  # the other view, the toggle's (with the regulation links when they are hidden by default; it can hold molecules only a link names)
        g["full"] = _R.geometry(m.full, m.lay_full)
    place = {s["key"]: s.get("place") or "" for s in ir.get("biological_states", [])}
    for v in [g] + ([g["full"]] if "full" in g else []):
        for c in v["comps"]:
            c["place"] = next((place[k] for k in c["states"] if place.get(k)), "")
        v["palette"] = _palette()
    return g


def diagram_metrics(ir: dict, *, style: str | None = None) -> dict:
    """Crossings, bends, enzyme links of the default view. When the page has a regulation toggle: ``reg_default`` ("shown" up to
    REG_DEFAULT_MAX links, else "hidden"), ``other_view`` (the numbers of the view the toggle switches to), and, as before when the links
    are hidden by default, ``full_view`` (that other view, with the links) and ``hidden_links``."""
    style, _, m, lay = _draw(ir, style)
    out = dict(style=style, W=round(lay["W"]), H=round(lay["H"]), **_M.model_metrics(m))
    if getattr(m, "full", None) is not None:
        fm = _M.model_metrics(m.full)
        other = {k: fm[k] for k in ("crossings", "bends", "enzyme_links_gt200")}
        out["reg_default"], out["other_view"] = m.reg_default, other
        if m.reg_default == "hidden":
            out["full_view"], out["hidden_links"] = other, len(m.reg["keys"])
    return out


def selfcheck(ir: dict, svg: str) -> dict:
    """Faithfulness of the drawing against the IR. {'failures': [...]}; empty list = pass."""
    f = check_svg(ir, svg)
    return {"ok": not f, "failures": f}
