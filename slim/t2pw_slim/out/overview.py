"""overview.svg (jobs 227, 252): a pathway's second picture, every confirmed step as a plain chain read left to right that
wraps: molecule, step, molecule. First the main route (run["main_route"], out/route.py), then the other confirmed steps in
further chains, each step once. No layout engine and no line routing. Every other input and output of a step is written at the
step. pathway.json, the SBML and pathway.svg are not touched; pathway.html shows it above the full drawing."""
from __future__ import annotations

import html
import re
import textwrap
from pathlib import Path

from ..lookup.db_place import place_names
from ..model import Participant, Pathway, Reaction, clean
from .describe import _Route, _solid
from .describe_terms import _spans
from .describe_terms import _Text
from .route import _links
from .sbml import shown

PER_ROW = 4  # steps per row: the picture stays WIDTH wide, so at 1900 px the print is at its own size
WIDTH, MARGIN, BOX, GAP = 1900, 15, 200, 217
MOL, SMALL = 16, 14  # px of the print

STYLE = (
    "text{font-family:Arial,Helvetica,sans-serif;fill:#1B2631;font-size:14px;text-anchor:middle}"
    ".bg{fill:#FBFCFD}.mol rect{fill:#FCE9C4;stroke:#9A6A12;stroke-width:1.5}.mol text{font-size:16px}"
    ".enz{fill:#2F5F96;font-weight:600}.num{font-weight:700;font-size:15px}.muted{fill:#5B6877}.head{font-size:18px;font-weight:700;text-anchor:start}"
    ".left{text-anchor:start}.e{stroke:#35424F;stroke-width:2;fill:none}.dash{stroke-dasharray:7 5}.tip{fill:#35424F;stroke:none}"
)


def _confirmed(pw: Pathway) -> tuple[dict[str, Reaction], list]:
    return ({r.id: r for r in pw.reactions if shown(r) and r.status != "possible"},
            [x for x in pw.transports if x.status != "possible" and x.cargo])


def route_steps(pw: Pathway) -> tuple[list[list[str]], str] | None:
    """([the main route as ids of drawn steps], or [] with none; the caption), or None below 2 confirmed steps."""
    by = {r.id: r for r in pw.reactions if shown(r)}
    solid, moves = _confirmed(pw)
    total = len(solid) + len(moves)
    if total < 2:
        return None
    said = (pw.run.get("main_route") or {}).get("routes") or []
    main = next((kept for p in said if (kept := [i for i in p if i in by])), [])
    n = sum(i in solid for i in main)
    cap = f"All {total} confirmed steps" + (f": {n} on the main route, {total - n} off it." if main else ", as chains.")
    if k := len(main) - n:
        cap += f" The main route also has {k} step{'s' * (k > 1)} not confirmed."
    return [main] if main else [], cap + " Other steps that are not confirmed are left out. pathway.json lists every step."


def further(pw: Pathway, drawn: list[str]) -> list[list[str]]:
    """Every confirmed reaction not in ``drawn``, once, in chains, longest first."""
    by = _confirmed(pw)[0]
    route = _Route(_Text(pw), list(by.values()))
    left, out = [i for i in by if i not in drawn], []
    while left:
        starts = sorted(left, key=lambda i: any(i in route.nxt[a] for a in left))  # a step nothing left feeds, first
        out.append(route.longest(left, starts, route.nxt))
        left = [i for i in left if i not in out[-1]]
    return sorted(out, key=len, reverse=True)


def organic(t: _Text, ids: list[str], parts) -> list[str]:
    """For an end of a chain: ``ids`` without the molecules whose formula has no carbon while one on that side has it."""
    has = {p.ref: bool(re.search(r"C(?![a-z])", t.comp[p.ref].formula)) for p in parts if p.ref in t.comp and t.comp[p.ref].formula}
    if not any(has.values()):
        return ids
    return [i for i in ids if has.get(i, True)] or [i for i in has if has[i]]


def meets(t: _Text, steps: list[Reaction], before: list[Reaction]) -> str:
    """Where a further chain leaves or meets the steps drawn before it, in words ("" when it shares no molecule)."""
    def mols(r: Reaction, side: str) -> list[str]:
        return [i for i in t.main(getattr(r, side))
                if i not in t.carriers and (i in t.targets or i not in t.comp or not t.currency(i))]

    ins, outs = ([m for r in steps for m in mols(r, side)] for side in ("inputs", "outputs"))
    said = []
    for m in dict.fromkeys(ins + outs):
        made, used = ([r.id.upper() for r in before if m in mols(r, side)] for side in ("outputs", "inputs"))
        if m in ins and made:
            said.append(f"from {t.name(m)}, made in {', '.join(made)}")
        elif m in outs and used:
            said.append(f"to {t.name(m)}, used in {', '.join(used)}")
        elif made or used:
            said.append(f"{t.name(m)}, also {'made' if made else 'used'} in {', '.join(made or used)}")
    return "; ".join(said)


def chains(pw: Pathway, routes: list[list[str]]) -> list[list[tuple[list[Reaction], list[str | None], bool]]]:
    """Per route its unbroken chains: (steps as the route reads them, the len(steps)+1 molecules between them, closes a cycle).
    A chain breaks where no molecule leads from one step to the next."""
    t = _Text(pw)
    by = {r.id: r for r in pw.reactions if shown(r)}
    on = {i for p in routes for i in p}
    ins, outs = _links(t, {i: r for i, r in by.items() if i in on or _solid(r)})
    ring = (pw.run.get("main_route") or {}).get("shape") == "cycle"
    out = []
    for path in routes:
        route = _Route(t, [by[i] for i in path])
        route.orient(path)
        steps = [route.by[i] for i in path]

        def join(a: Reaction, b: Reaction) -> str | None:
            taken = {p.ref for p in b.inputs}
            both = [c for c in t.main(a.outputs) if c in taken]
            return next((c for c in both if c in outs[a.id] and c in ins[b.id]),
                        next((c for c in both if c in route.outs[a.id] & route.ins[b.id]), None))

        def end(r: Reaction, side: str) -> str:
            ids = organic(t, t.main(getattr(r, side)), getattr(r, side))
            joins = (ins if side == "inputs" else outs)[r.id]
            return next((c for c in ids if c in t.targets and c in joins), next((c for c in ids if c in joins), ids[0]))

        parts: list[list[Reaction]] = []
        mids: list[list[str | None]] = []
        for r in steps:
            mol = join(parts[-1][-1], r) if parts else None
            if mol is None:
                if parts:
                    mids[-1].append(end(parts[-1][-1], "outputs"))
                parts.append([r])
                mids.append([end(r, "inputs")])
            else:
                parts[-1].append(r)
                mids[-1].append(mol)
        mids[-1].append(end(parts[-1][-1], "outputs"))
        closed = None
        if ring and len(parts) == 1 and len(steps) > 2 and (closed := join(steps[-1], steps[0])):
            mids[0][0] = mids[0][-1] = closed
        out.append([(p, m, bool(closed)) for p, m in zip(parts, mids)])
    return out


def sides(r: Reaction, left: str, right: str) -> list[tuple[str, str, float | None]]:
    """(sign, molecule, amount) of everything the step takes or gives besides the two boxes of the chain."""
    out = []
    for sign, parts, boxed in (("+", r.inputs, left), ("-", r.outputs, right)):
        seen = False
        for p in parts:
            if p.ref == boxed and not seen:
                seen = True
            else:
                out.append((sign, p.ref, p.coef))
    return out


def amounts(r: Reaction, left: str, right: str) -> list[tuple[str, str, float]]:
    """("uses" or "makes", molecule, amount) of the chain's two boxes, where the step's amount is not 1."""
    out = []
    for verb, parts, boxed in (("uses", r.inputs, left), ("makes", r.outputs, right)):
        coef = next((p.coef for p in parts if p.ref == boxed), None)  # the one sides() leaves to the box
        if coef and coef != 1:
            out.append((verb, boxed, coef))
    return out


def _wrap(s: str, width: float, size: int) -> list[str]:
    """Lines of at most about ``width`` px. Nothing is cut off."""
    return textwrap.wrap(s, max(8, int(width / (size * 0.54)))) or [""]


def _text(x: float, y: float, s: str, cls: str = "") -> str:
    attr = f' class="{cls}"' if cls else ""
    return f'<text x="{x:.0f}" y="{y:.0f}"{attr}>{html.escape(s)}</text>'


def _lines(x: float, y: float, rows: list[tuple[str, str]], step: int) -> str:
    return "".join(_text(x, y + i * step, s, cls) for i, (s, cls) in enumerate(rows))


def _enzyme(t: _Text, r: Reaction) -> tuple[list[tuple[str, str]], str]:
    """One enzyme name and "+n more"; the hover text names them all."""
    names = [clean(t.prot[e].name.split(";")[0].strip()) if e in t.prot else e for e in r.enzymes]
    names.sort(key=lambda n: (n.startswith("EC "), n.endswith("-")))  # a name before a number, a whole number before "2.3.1.-"
    if not names:
        names = [f"EC {e}" for e in r.ec]
    if not names:
        return [("enzyme not named", "muted")], ""
    rows = [(line, "enz") for line in _wrap(names[0], GAP - 16, SMALL)]
    if len(names) > 1:
        rows.append((f"+{len(names) - 1} more", "enz"))
    return rows, ", ".join(names)


def _place(t: _Text, r: Reaction) -> tuple[list[tuple[str, str]], str]:
    """The step's place in the full drawing's words."""
    tip = ""
    if r.place in t.places:
        said = t.places[r.place] + (" (from the pathway)" if r.place_inferred else "")
    elif r.status != "possible" and len(names := [clean(n) for n, _ in place_names(r.recorded_places)]) > 1:
        said = "recorded in: " + ", ".join(names)
        if len(_wrap(said, GAP - 16, SMALL)) > 2:
            said, tip = f"recorded in {len(names)} places", ", ".join(names)
    else:
        said = "place: not stated"
    return [(line, "muted") for line in _wrap(said, GAP - 16, SMALL)], tip


def _side_lines(t: _Text, r: Reaction, left: str, right: str) -> list[tuple[str, str, list[str]]]:
    """(kind, molecule, lines) under the arrow: the other molecules, then the amounts of the two boxed ones."""
    out = []
    for sign, cid, coef in sides(r, left, right):
        amount = f"{coef:g} " if coef and coef != 1 else ""
        out.append(("side", cid, _wrap(f"{sign} {amount}{t.name(cid)}", GAP - 4, SMALL)))
    for verb, cid, coef in amounts(r, left, right):
        out.append(("amount", cid, _wrap(f"(amount: {verb} {coef:g} {t.name(cid)})", GAP - 4, SMALL)))
    return out


def _arrow(x1: float, x2: float, y: float, dashed: bool, both: bool) -> str:
    tip = lambda x, d: f'<path class="tip" d="M{x:.0f} {y:.0f}l{-11 * d} -6v12z"/>'
    return (f'<path class="e{" dash" if dashed else ""}" d="M{x1 + (10 if both else 0):.0f} {y:.0f}H{x2 - 10:.0f}"/>'
            + tip(x2, 1) + (tip(x1, -1) if both else ""))


def _row(t: _Text, top: float, steps: list[Reaction], mols: list[str], above_box: str = "", below_box: str = "",
         x0: float = MARGIN, moves: dict[str, str] | None = None) -> tuple[str, float]:
    """One row from x ``x0``, y ``top``: (its SVG, its height). above_box marks the first box, below_box the last one."""
    boxes = [_wrap(t.name(m), BOX - 16, MOL) for m in mols]
    heads, tails = [], []
    for k, r in enumerate(steps):
        enz, enz_tip = _enzyme(t, r)
        place, place_tip = _place(t, r)
        if said := (moves or {}).get(r.id):  # a transport: where it moves, and no enzyme to miss
            enz = enz if r.enzymes else []
            place = [(line, "muted") for line in _wrap(said, GAP - 16, SMALL)]
        dashed = [("not confirmed", "muted")] if r.status == "possible" else []
        dashed += [("neighbour pathway", "muted")] if r.scope == "neighbour" else []
        heads.append(([(r.id.upper(), "num"), *enz, *place, *dashed], " | ".join(x for x in (enz_tip, place_tip) if x)))
        tails.append(_side_lines(t, r, mols[k], mols[k + 1]))
    half = max(len(b) for b in boxes) * 19 / 2 + 8
    above = max(half + 18, 17 * max(len(h) for h, _ in heads) + 12)
    below = max(half + 22, 17 * max(sum(len(lines) for _, _, lines in s) for s in tails) + 26)
    y = top + above
    out = []
    for k, (m, lines) in enumerate(zip(mols, boxes)):
        x = x0 + k * (BOX + GAP)
        h = len(lines) * 19 + 12
        out.append(f'<g class="mol" data-mol="{html.escape(m)}"><title>{html.escape(t.name(m))}</title>'
                   f'<rect x="{x}" y="{y - h / 2:.0f}" width="{BOX}" height="{h}" rx="8"/>'
                   + _lines(x + BOX / 2, y - h / 2 + 21, [(s, "") for s in lines], 19) + "</g>")
    for k, mark, over in ((0, above_box, True), (len(mols) - 1, below_box, False)):
        if mark:
            x, h = x0 + k * (BOX + GAP) + BOX / 2, len(boxes[k]) * 19 + 12
            out.append(_text(x, y - h / 2 - 6 if over else y + h / 2 + 16, mark, "muted"))
    for k, r in enumerate(steps):
        x1 = x0 + k * (BOX + GAP) + BOX
        mid = x1 + GAP / 2
        head, tip = heads[k]
        out.append(f'<g class="step" data-k="rxn_{html.escape(r.id)}">' + (f"<title>{html.escape(tip)}</title>" if tip else "")
                   + _arrow(x1, x1 + GAP, y, r.status == "possible", bool(r.reversible))
                   + _lines(mid, y - 17 * len(head) + 6, head, 17))
        at = y + 22
        for kind, cid, lines in tails[k]:
            cls = "muted" if kind == "amount" else ""
            out.append(f'<g class="{kind}" data-ref="{html.escape(cid)}">' + _lines(mid, at, [(s, cls) for s in lines], 17) + "</g>")
            at += 17 * len(lines)
        out.append("</g>")
    return "".join(out), above + below


def svg(pw: Pathway, routes: list[list[str]], caption: str) -> str:
    """The main route (routes[0], if any), then every other confirmed step: chains of two or more, then single steps in pairs."""
    t = _Text(pw)
    main = routes[:1]
    paths = main + further(pw, [i for p in main for i in p])
    got = chains(pw, paths)
    body: list[str] = []
    y = 0.0

    def say(s: str, cls: str = "left", size: int = SMALL) -> None:
        nonlocal y
        for line in _wrap(s, WIDTH - 2 * MARGIN, size):
            y += size + 8
            body.append(_text(MARGIN, y, line, cls))

    def head(s: str) -> None:
        nonlocal y
        y += 14
        say(s, "head", 18)

    def chain(part: list[Reaction], ms: list[str], closed: bool) -> None:
        nonlocal y
        for a in range(0, len(part), PER_ROW):
            b = min(a + PER_ROW, len(part))
            under = "continues below" if b < len(part) else f"back to the first box (cycle): {t.name(ms[0])}" if closed else ""
            drawn, height = _row(t, y + 6, part[a:b], ms[a:b + 1], "carried on from above" if a else "", under)
            body.append(drawn)
            y += height + 6

    need = ", ".join(f"PMID {k}" for k in pw.run.get("needs_pdf") or {})  # the full drawing's tag
    say(f"{clean(pw.name)} [confirmed steps]" + (f" [ABSTRACT ONLY, needs PDF: {need}]" if need else ""), "head", 18)
    say(caption)
    moved = _confirmed(pw)[1]
    both = any(r.reversible for route in got for p, _, _ in route for r in p)
    say("Read each row left to right. Under an arrow, + is also taken in and - also comes out. A dashed arrow is not confirmed."
        + (" An arrow with two heads is a step that runs both ways." if both else ""))
    before: list[Reaction] = []  # the steps drawn so far, as drawn
    singles: list[tuple[Reaction, list[str]]] = []
    for route in got[:len(main)]:
        head("Main route")
        last = None
        for part, ms, closed in route:
            if last:
                say(f"No molecule joins {last.id.upper()} to {part[0].id.upper()}: a new start.")
            last = part[-1]
            chain(part, ms, closed)
            before += part
    for part, ms, closed in (x for route in got[len(main):] for x in route):
        if len(part) == 1:
            singles.append((part[0], ms))
            continue
        head(f"{'Other confirmed' if main else 'Confirmed'} steps: {t.name(ms[0])} to {t.name(ms[-1])} ({_spans([r.id for r in part])})")
        if said := meets(t, part, before):
            say(said)
        chain(part, ms, closed)
        before += part
    moves = {}
    for x in moved:
        places = (f"from {t.place(x.from_place)} to {t.place(x.to_place)}" if x.from_place or x.to_place else "between places not known")
        moves[x.id] = f"moves {places}"
        cargo = [Participant(c) for c in x.cargo]
        r = Reaction(id=x.id, inputs=cargo, outputs=cargo, enzymes=x.transporters, status=x.status, scope=x.scope)
        singles.append((r, organic(t, x.cargo, cargo)[:1] * 2))
    if singles:
        head("Other confirmed steps: single steps" if before else "Confirmed steps: single steps")
        cell = 2 * BOX + GAP  # two to a row, the space between them stays clear
        for a in range(0, len(singles), 2):
            tall = 0.0
            for k, (r, ms) in enumerate(singles[a:a + 2]):
                x0 = MARGIN + k * (WIDTH / 2)
                said = _wrap(meets(t, [r], before), cell, SMALL) if meets(t, [r], before) else []
                body.extend(_text(x0, y + 22 + n * 17, line, "left muted") for n, line in enumerate(said))
                under = 17 * len(said) + 8
                drawn, height = _row(t, y + under, [r], ms, x0=x0, moves=moves)
                body.append(drawn)
                tall = max(tall, under + height)
                before.append(r)
            y += tall + 6
    h = int(y) + 20
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {h}" width="{WIDTH}" height="{h}">'
            f'<style>{STYLE}</style><rect class="bg" width="{WIDTH}" height="{h}"/>' + "".join(body) + "</svg>")


def write_overview(pw: Pathway, out_dir: Path) -> None:
    """overview.svg and its picture on pathway.html, when route_steps gives any."""
    got = route_steps(pw)
    if got is None:
        return
    (out_dir / "overview.svg").write_text(svg(pw, *got), encoding="utf-8")
    page = out_dir / "pathway.html"
    s = page.read_text(encoding="utf-8")
    # its own scroll box, so write_description's text still goes above it; an <img>, so the two SVGs share no ids or styles
    block = '<div class="scroll"><img src="overview.svg" alt="confirmed steps"></div>'
    page.write_text(s.replace('<div class="scroll">', block + '<div class="scroll">', 1), encoding="utf-8")
