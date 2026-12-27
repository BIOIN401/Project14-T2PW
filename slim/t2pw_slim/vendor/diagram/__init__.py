"""Pathway diagram from a PWML IR dict. Moved as-is from the v2 prototype (render.py); screenshots and the batch/page
drivers are not part of the package."""
import math
import re
from html import escape as _esc
from importlib import resources

from . import metrics as _M
from . import render as _R
from .selfcheck import check_svg
from .stubs import crowded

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
    from .. import layout_metrics as LM
    b = LM.band_order_cost([(x["role"], x["key"][1]) for x in getattr(m, "bands", []) if not x.get("tier") and x["role"] != "iface"])
    return LM.BAND_W * b, b


def _score(q, m, lay, other):
    """The number every candidate is ranked by: the readability gate's score of the drawing (its first view), the node overlaps of the
    toggle's other view, a cost per px of width past WIDE, and the band-order cost."""
    from ..layout_metrics import SCORE_W, layout_score
    return layout_score(q) + SCORE_W["node_overlaps"] * other + WIDE_COST * max(0.0, lay["W"] - WIDE) + model_cost(m)[0]


def _ring_rows(ir, ident, best):
    """OQ-61: the pathway's closed loop drawn as a ring (render.layout_ring), in each shape, when it has a loop the ring can take (render.ring_pick).
    Given the best ordinary drawing, only a ring that is no worse than it on crossings and on backward product arrows, and whose selfcheck
    has no failure (or strictly fewer than the best drawing's), is offered; ``_draw`` then takes it only when its score is lower. A pathway with no such loop offers nothing, so it
    is drawn exactly as before. A ring that cannot be laid out is not offered (never raises)."""
    from ..layout_metrics import svg_layout_metrics
    try:
        if _R.ring_pick(_R.build(ir))[0] is None:
            return
    except Exception:  # noqa: BLE001  the loop search is an extra: whatever it trips over, the pathway is drawn as it always was
        return
    for shape in _R.RING_SHAPES:
        try:  # the drawing, its numbers, the gate and the score: whatever raises, this ring is simply not a candidate
            _, m, lay = _R.render(ir, "ring", ident, order=shape)
            svg = m.whole()
            q = svg_layout_metrics(svg)
            other = _R.node_overlaps(m.full) if getattr(m, "full", None) is not None else 0
            if best is not None:
                fails, fails_best = len(check_svg(ir, svg)), len(check_svg(ir, best[4].whole()))
                if (q["crossings"] > best[6]["crossings"] or q["backward_products"] > best[6]["backward_products"]
                        or fails and fails >= fails_best):  # a ring with a selfcheck failure must have strictly fewer than the best drawing
                    continue
            row = "ring", shape, 1, svg, m, lay, q, _score(q, m, lay, other)
        except Exception:  # noqa: BLE001
            continue
        yield row


def candidates(ir, style=None, ident="b"):
    """Every drawing _draw ranks: (style, order, tiers, svg, model, layout, svg metrics, score). For each style and band
    order the UNWRAPPED drawing (tiers=1) is always a candidate; wrapped ones (2..6 tiers, bands and spine only) are
    added next to it when it is wider than 2.5:1. A wrap never replaces the unwrapped drawing, it competes with it.
    OQ-61: a pathway with a closed loop the ring layout can take (render.ring_pick) gets its ring drawings last (see _ring_rows).
    A row that could not beat the best so far keeps the first view only, and a score without the toggle view's texts (never too high)."""
    from ..layout_metrics import svg_layout_metrics
    ring = style in (None, "ring")  # OQ-61: the ring is one more candidate of the automatic choice; style="ring" asks for it outright
    if style == "ring":
        rows = list(_ring_rows(ir, ident, None))
        if rows:
            yield from rows
            return
        style = None  # the pathway has no loop the ring can take: the ordinary choice
    k = _R.metrics(ir)
    first = _R.pick_style(k)[0]
    big = k["n_nodes"] > BIG
    styles = [style] if style else [first] if big else [first] + [s for s in STYLES if s != first]
    best = None
    for s, order in [(s, o) for s in styles for o in (("flow", "anat") if s == "bands" and not big else ("flow",))]:
        tiers = [1]
        while tiers:
            t = tiers.pop(0)
            svg, m, lay = _R.render(ir, s, ident, tiers=t, order=order)
            if order == "flow" and s == "bands" and not big and any(b["role"] == "membrane" for b in m.bands):
                break  # a cell envelope is read outside to inside: with membrane bands only the anatomical order competes
            q = svg_layout_metrics(svg)
            # OQ-60: svg_layout_metrics reads the first view only; a node overlap in the toggle's other view counts the same
            other = _R.node_overlaps(m.full) if getattr(m, "full", None) is not None else 0
            row = (s, order, t, svg, m, lay, q, _score(q, m, lay, other))
            if m.full is not None and (best is None or row[7] < best[7]):  # jargon_text counts the texts of both views
                svg = m.whole()
                q = svg_layout_metrics(svg)
                row = (s, order, t, svg, m, lay, q, _score(q, m, lay, other))
            if best is None or row[7] < best[7]:
                best = row
            yield row
            if t == 1 and s != "cell" and ((q["aspect_ratio"] or 0) > 2.5 or lay["W"] > WIDE):
                r = ((q["aspect_ratio"] or 0) / 2.5) ** 0.5
                tiers = sorted({min(6, max(2, int(r))), min(6, max(2, int(r) + 1)), min(6, max(2, math.ceil(lay["W"] / WIDE)))})
    if ring and not big and best is not None:
        yield from _ring_rows(ir, ident, best)


def _draw(ir, style=None, ident="b"):
    """Best of several (DRAW-RENDERER): every style (or the one asked for), unwrapped and wrapped, scored by the
    readability gate (layout_metrics.layout_score, weights in SCORE_W); the lowest score wins (ties: the old auto-pick
    first). Deterministic: same IR, same drawing."""
    best = None
    for s, order, t, svg, m, lay, q, sc in candidates(ir, style, ident):
        if best is None or sc < best[0]:
            best = (sc, s, svg, m, lay, order, t)
    s, svg, m, lay, order, t = best[1:]
    extra = {}  # added to the chosen drawing only, so neither changes which style is chosen
    first = svg, m, lay
    try:
        if _R.also_at(m):  # slim job 257
            extra["captions"] = True
            _, m, lay = _R.render({**ir, **extra}, s, ident, tiers=t, order=order)
        if any(crowded(v.nodes.values()) for v in (m, getattr(m, "full", None)) if v is not None):  # slim job 259
            extra["clear_labels"] = True
            _, m, lay = _R.render({**ir, **extra}, s, ident, tiers=t, order=order)
        if extra:
            svg = m.whole()
    except Exception as e:  # noqa: BLE001  slim job 262: a ring can have no room for the larger boxes; the drawing already chosen stands
        svg, m, lay = first
        svg = svg.replace("<svg ", f'<svg data-kept="{_esc(f"{type(e).__name__}: {e}")}" ', 1)  # draw() reports it
    return s, svg, m, lay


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
