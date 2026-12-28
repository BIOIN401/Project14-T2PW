"""Job 273: the stored main route marked on the finished map, both views. A last step on the SVG: nothing moves, classes, one style
block and one legend row are added. The steps and molecule boxes are the "Main route" part of overview.svg (overview.chains)."""
from __future__ import annotations

import re

from ..model import Pathway
from .overview import chains, further, route_steps

ROW = 24  # the one legend row added (render.LEG_ROW); what stands under the legend moves down by it
TEXT = {True: "main route, as in the text; its order was chosen by a model",
        False: "main route, as in the text: a chain of confirmed steps picked by code"}
# the route colour: not a molecule's, an activation's or an inhibition's. The arrowhead keeps its size while the line grows.
STYLE = ('<style>:root{--route:#B000D0}'
         '@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--route:#F27CFF}}'
         ':root[data-theme="dark"]{--route:#F27CFF}'
         '.dg .e.mr,.dg .hop.mr,.dg .hopv.mr{stroke:var(--route);stroke-width:4}'
         '.dg .mk-mr{fill:var(--route)}'
         '.dg .nodes g.jn.mr>rect{fill:var(--route);stroke:var(--route);stroke-width:3}'
         '.dg .nodes g.jn.mr>rect.inner{fill:none;stroke:var(--canvas);stroke-width:1}'
         '.dg .nodes g.jn.mr>text:not(.xcap){fill:var(--canvas)}'
         '.dg .nodes g.n.mr>rect,.dg .nodes g.n.mr>polygon{stroke:var(--route);stroke-width:4}</style>\n'
         '<defs><marker id="mr" viewBox="0 0 10 10" refX="9" refY="5" markerUnits="userSpaceOnUse" markerWidth="13" markerHeight="13" '
         'orient="auto-start-reverse"><path class="mk-mr" d="M0,0 L10,5 L0,10 z"/></marker></defs>\n')


def route_of(pw: Pathway) -> list[tuple[str, str, str]]:
    """(step id, molecule before, molecule after) of the "Main route" part of overview.svg; [] with none."""
    got = route_steps(pw)
    if got is None or not got[0]:
        return []
    main = got[0][0]
    parts = chains(pw, [main, *further(pw, main)])[0]  # the very call overview.svg makes, so both tell one route
    return [(r.id, ms[k], ms[k + 1]) for steps, ms, _ in parts for k, r in enumerate(steps)]


def _add(tag: str) -> str:
    return tag.replace('class="', 'class="mr ', 1)


def _view(v: str, route: list[tuple[str, str, str]], text: str) -> str:
    """One view's SVG, marked."""
    jns = re.findall(r'<g class="jn [^"]*" data-p="([^"]*)" data-k="([^"]*)"', v)
    ends: dict[str, set[str]] = {}  # step label (R#) -> its molecules on the route
    for rid, a, b in route:
        for label, keys in jns:
            if f"rxn_{rid}" in keys.split():
                ends.setdefault(label, set()).update((a, b))
    drawn: list[str] = []  # the d of every marked line
    reached: set[tuple[str, str]] = set()  # (label, molecule) that got a line

    def line(m: re.Match) -> str:
        tag, label, mol = m[0], m[1], m[2]
        if mol not in ends.get(label, ()):
            return tag
        drawn.append(re.search(r' d="([^"]*)"', tag)[1])
        reached.add((label, mol))
        return _add(re.sub(r"url\(#arrs?\)", "url(#mr)", tag))

    v = re.sub(r'<path class="e (?:sub|prod)[^"]*" data-p="([^"]*)" data-ek="(?:sub|prod)" data-e="[a-z_]+:([^"]*)"[^>]*>', line, v)
    label_of = {k: label for label, keys in jns for k in keys.split()}
    if lost := [rid for rid, a, b in route if not {(label_of.get(f"rxn_{rid}"), a), (label_of.get(f"rxn_{rid}"), b)} <= reached]:
        raise ValueError(f"no pill or line on the map for route step {', '.join(lost)}")  # a part mark would mislead

    def node(m: re.Match) -> str:
        return _add(m[0]) if any(m[1] in ends.get(p, ()) for p in m[2].split()) else m[0]

    v = re.sub(r'<g class="n [^"]*" data-ent="[a-z_]+:([^"]*)" data-comp="[^"]*" data-p="([^"]*)"[^>]*>', node, v)
    v = re.sub(r'<g class="jn [^"]*" data-p="([^"]*)"[^>]*>', lambda m: _add(m[0]) if m[1] in ends else m[0], v)

    # the line bridges drawn over a route line: straight pieces of every marked d, then the arc or stub that lies on one
    flat, upright = [], []
    for d in drawn:
        pen = (0.0, 0.0)
        for cmd, xs in re.findall(r"([MLQ])([^MLQ]*)", d):
            n = [float(x) for x in re.findall(r"-?[\d.]+", xs)]
            end = (n[-2], n[-1])
            if cmd == "L" and abs(end[1] - pen[1]) < 0.5:
                flat.append((end[1], *sorted((pen[0], end[0]))))
            elif cmd == "L" and abs(end[0] - pen[0]) < 0.5:
                upright.append((end[0], *sorted((pen[1], end[1]))))
            pen = end

    def bridge(m: re.Match) -> str:
        x, y = float(m[2]) + 6, float(m[3])  # render.hops_svg: the gap starts HOP + 1 left of the crossing
        stub, arc = m[4], m[5]
        if any(abs(x - a) < 0.2 and lo - 0.2 <= y <= hi + 0.2 for a, lo, hi in upright):
            stub = _add(stub)
        if any(abs(y - a) < 0.2 and lo - 0.2 <= x <= hi + 0.2 for a, lo, hi in flat):
            arc = _add(arc)
        return m[1] + stub + arc

    v = re.sub(r'(<path class="hopgap [^"]*" d="M([\d.]+),([\d.]+) [^"]*"/>)(<path class="hopv [^>]*>)(<path class="hop [^>]*>)', bridge, v)

    # the strip's caption goes blank when the strip does not hold exactly the route
    strips = [(float(y), float(y) + float(h)) for y, h in re.findall(r'<rect class="spine" x="0" y="([\d.]+)" width="[\d.]+" height="([\d.]+)"', v)]
    on = {label for label, y, h in re.findall(r'<g class="(?:mr )?jn [^"]*" data-p="([^"]*)"[^>]*>(?:<title>[^<]*</title>)?<rect x="[-\d.]+" y="([\d.]+)" width="[\d.]+" height="([\d.]+)"', v)
          if any(top <= float(y) + float(h) / 2 <= low for top, low in strips)}
    if strips and on != set(ends):
        v = re.sub(r'(<text class="spinelbl"[^>]*>)[^<]*', r"\1", v)

    # one legend row at the foot of the legend; the list under it (out/apart.py) and the canvas move down with it
    legend = re.search(r'<g class="legend"><rect class="legendbg" x="0" y="([\d.]+)" width="[\d.]+" height="([\d.]+)"/>', v)
    top, tall = float(legend[1]), float(legend[2])
    cy = top + tall + 8
    entry = f'<path class="e prod mr" d="M16,{cy:.1f} h28" marker-end="url(#mr)"/><text x="54" y="{cy + 4:.1f}">{text}</text>'
    v = v.replace(legend[0], legend[0].replace(f'height="{legend[2]}"', f'height="{tall + ROW:.1f}"') + entry, 1)
    v = v.replace('<g class="apart">', f'<g class="apart" transform="translate(0,{ROW})">', 1)
    return re.sub(r'(<rect class="canvas" x="0" y="0" width="[\d.]+" height=")(\d+)', lambda m: f"{m[1]}{int(m[2]) + ROW}", v, count=1)


def mark(svg: str, route: list[tuple[str, str, str]], by_model: bool) -> str:
    """The finished drawing with ``route`` marked in each view. The same string with no route."""
    if not route:
        return svg
    head, *views = re.split(r'(?=<g class="view-(?:core|full)")', svg)
    head = re.sub(r"<svg [^>]*>", lambda t: re.sub(r'((?:data-core|data-full)="\d+ |viewBox="0 0 \d+ | height=")(\d+)',
                                                   lambda m: f"{m[1]}{int(m[2]) + ROW}", t[0]), head, count=1)  # the root tag only
    return head + STYLE + "".join(_view(v, route, TEXT[by_model]) for v in views)


def marked(svg: str, pw: Pathway) -> str:
    return mark(svg, route_of(pw), (pw.run.get("main_route") or {}).get("from") == "model")
