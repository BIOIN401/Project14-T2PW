"""The dashed steps of the full drawing that join no confirmed step, listed in words under the map (jobs 232 and 236). Such a
step shares no molecule with a solid step, not directly and not through other dashed steps. A molecule joins two steps by the
code's link test (_Text.link: not a side molecule or carrier, nor a currency one beside another) and is the same molecule under
two names by its identity tests (KEGG id, lookup/compounds.same_molecule). The map itself and every other output stay as they are."""
from __future__ import annotations

import html
import itertools
import re
from typing import Any

from ..lookup.compounds import same_molecule
from ..model import Participant, Pathway, Reaction, clean
from ..vendor import diagram
from .describe_terms import _Text
from .placewords import words
from .sbml import shown

M, ROW, LINE = 16, 17, 1900  # margin, line height and longest line, px: a wider map keeps its list readable at its left


def _as_step(x: Any) -> Reaction:
    """A transport as a step that takes and gives its cargo."""
    if isinstance(x, Reaction):
        return x
    cargo = [Participant(c) for c in x.cargo]
    return Reaction(id=x.id, inputs=cargo, outputs=list(cargo), enzymes=list(x.transporters), place=f"tr_{x.id}", status=x.status)


def groups(pw: Pathway, reactions: list, transports: list, drawn: set[str] | None = None) -> list[list[Reaction]]:
    """The steps that join no solid step, in connected groups. The rule reads every step given; ``drawn``: the ids the drawing
    holds, the only ones returned. None when nothing is solid."""
    t = _Text(pw)
    steps = [_as_step(x) for x in [*reactions, *transports]]
    links = {r.id: t.link(r.inputs) | t.link(r.outputs) for r in steps}
    alias = {i: {i} for i in set().union(*links.values())} if links else {}
    for a, b in itertools.combinations([t.comp[i] for i in sorted(alias) if i in t.comp], 2):
        if (a.kegg and a.kegg == b.kegg) or same_molecule(a, b):
            both = alias[a.id] | alias[b.id]
            alias.update(dict.fromkeys(both, both))
    parts: list[tuple[set, list]] = []  # (molecules, steps) of each connected piece
    for r in steps:
        mine = {min(alias[i]) for i in links[r.id]}
        hit = [p for p in parts if p[0] & mine]
        parts = [p for p in parts if not p[0] & mine]
        parts.append((mine.union(*(p[0] for p in hit)), [s for p in hit for s in p[1]] + [r]))
    if all(r.status == "possible" for r in steps):
        return []
    at = {r.id: n for n, r in enumerate(steps)}
    left = [sorted((r for r in p if drawn is None or r.id in drawn), key=lambda r: at[r.id])
            for _, p in parts if all(r.status == "possible" for r in p)]
    return sorted(filter(None, left), key=lambda g: at[g[0].id])


def entries(pw: Pathway, found: list[list[Reaction]], labels: dict[str, str]) -> list[list[str]]:
    """Per group, one sentence per step. ``labels``: the number the map shows for each step id."""
    t = _Text(pw)
    moves = {x.id: x for x in pw.transports}
    other = {x.id for x in [*pw.reactions, *pw.transports] if x.scope == "neighbour"}  # the map fades these

    def name(i: str) -> str:
        return clean(t.prot[i].name.split(";")[0].strip()) if i in t.prot else t.name(i)

    def side(parts: list) -> str:
        return " + ".join((f"{p.coef:g} " if p.coef and p.coef != 1 else "") + name(p.ref) for p in parts)

    out = []
    for group in found:
        said = []
        for r in group:
            move = moves.get(r.id)
            if move:
                place = f"transport from {t.place(move.from_place)} to {t.place(move.to_place)}"
            else:
                place = t.places[r.place] + (f" ({words(r.place_from)})" if r.place_inferred else "") if r.place in t.places else "not stated"
            by = ", ".join(map(name, r.enzymes)) or ", ".join(f"EC {e}" for e in r.ec) or "not named"
            arrow = "↔" if r.reversible else "→"
            who = "Transporter" if move else "Enzyme"
            said.append(f"{labels[r.id]}:  {side(r.inputs)}  {arrow}  {side(r.outputs)}.  {who}: {by}.  Place: {place}."
                        + "  Part of another pathway." * (r.id in other))
        out.append(said)
    return out


def _wrap(s: str, width: float) -> list[str]:
    """Lines no wider than ``width`` px by the renderer's text width; a word longer than that is cut where it must be."""
    tw, out = diagram._R.tw, []
    for line in diagram._R.wrap(s, width, 10**6)[0]:
        while tw(line) > width and len(line) > 1:
            n = next(n for n in range(len(line) - 1, 0, -1) if n == 1 or tw(line[:n]) <= width)
            out.append(line[:n])
            line = line[n:]
        out.append(line)
    return out


def _panel(said: list[list[str]], hidden: list[str], left: bool, width: float, top: float) -> tuple[str, int]:
    """(SVG group from y ``top``, its height). Flat: a background, lines and texts, styled by the drawing's own CSS."""
    body: list[str] = []
    y = top + 6

    def say(s: str, style: str = "", hang: int = 0) -> None:
        nonlocal y
        room = (min(width, LINE) - 2 * M - hang) * (0.9 if style else 1)  # bold is wider than measured
        for n, line in enumerate(_wrap(s, room)):
            y += ROW
            attr = f' style="{style}"' if style else ""
            body.append(f'<text x="{M + hang * bool(n)}" y="{y:.0f}"{attr}>{html.escape(line)}</text>')

    say(f"Dashed steps on this map that join no confirmed step ({sum(map(len, said))})", "font-weight:700")
    say("These steps are also drawn on the map above. Two steps join when they share a main molecule, directly or through "
        "other dashed steps. A shared carrier such as ATP or water, or a regulation line, is not a join. The map can draw one "
        "molecule in several places, so a joined step may show no line. Two names for one molecule can hide a join. A rule "
        "across the list separates groups."
        + " Dashed steps that the map leaves out are not in this list. The strip above the map gives their count." * left)
    for group in said:
        y += 8
        body.append(f'<line class="sep" x1="{M}" x2="{width - M:.0f}" y1="{y:.0f}" y2="{y:.0f}"/>')
        for s in group:
            y += 3
            say(s, hang=24)
    if hidden:
        y += 8
        say(f"Joined only through steps that are not drawn: {', '.join(hidden)}.")
    h = int(y - top) + M
    back = f'<rect class="legendbg" x="0" y="{top:.0f}" width="{width:.0f}" height="{h}"/>'
    return f'<g class="apart">{back}{"".join(body)}</g>', h


def under(svg: str, pw: Pathway) -> str:
    """The finished drawing with the list under each of its views and the canvas that much taller. The same string when the
    map holds no such step."""
    labels = {k.split("_", 1)[1]: label for label, keys in re.findall(r'data-p="([^"]*)" data-k="((?:rxn|tr)_[^"]*)"', svg)
              for k in keys.split()}
    steps = [r for r in pw.reactions if shown(r)]
    found = groups(pw, steps, pw.transports, set(labels))
    if not found:
        return svg
    said = entries(pw, found, labels)
    every = [*steps, *pw.transports]
    # joined by the data, but only through steps the map does not draw: unjoined when the rule reads the drawn steps alone
    alone = groups(pw, [r for r in steps if r.id in labels], [t for t in pw.transports if t.id in labels])
    cut = {r.id for g in alone for r in g} - {r.id for g in found for r in g}
    hidden = list(dict.fromkeys(labels[x.id] for x in every if x.id in cut))
    left = any(x.status == "possible" and x.id not in labels for x in every)
    head, *views = re.split(r'(?=<g class="view-(?:core|full)")', svg)
    for n, v in enumerate(views):
        key = re.match(r'<g class="view-(core|full)"', v).group(1)
        dims = re.search(rf'data-{key}="([\d.]+) ([\d.]+)"', head)
        width, height = float(dims[1]), float(dims[2])
        moved = re.match(r'<g class="view-\w+" transform="translate\(0,([\d.]+)\)"', v)  # the notice strip above
        panel, more = _panel(said, hidden, left, width, height - (float(moved[1]) if moved else 0))
        end = v.rindex("</g>")
        views[n] = v[:end] + panel + v[end:]
        tall = f"{height + more:.0f}"
        head = head.replace(dims[0], f'data-{key}="{dims[1]} {tall}"', 1)
        if n == 0:  # the canvas as first shown
            head = re.sub(r'(viewBox="0 0 \d+ )\d+(" width="\d+" height=")\d+"', lambda m: f'{m[1]}{tall}{m[2]}{tall}"', head, count=1)
    return head + "".join(views)
