"""overview.svg (jobs 227, 252): every confirmed step as plain chains, molecule, step, molecule, the main route (out/route.py)
first. No layout engine. Other inputs and outputs are written at the step. No other output is touched."""
from __future__ import annotations

import html
import re
import textwrap
from pathlib import Path

from ..llm.second_look import _norm
from ..lookup.db_place import place_names
from ..model import Participant, Pathway, Reaction, clean
from .describe import _Route, _solid
from .describe_terms import _Text, _spans
from .route import _links
from .sbml import shown

PER_ROW = 3  # steps per row
MARGIN, BOX, GAP = 15, 200, 217
WIDTH = 2 * MARGIN + (PER_ROW + 1) * BOX + PER_ROW * GAP  # what a full row takes
FIT = 'style="max-width:100%;height:auto"'  # a narrower page shrinks the picture; a wider one shows it at its own size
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


def ends(t: _Text, parts) -> list[str]:
    """What a chain's end box or a route's end may hold: no carrier or currency molecule while a main one (or the title's) stands on
    that side, and among those none without carbon (by formula) while one has it."""
    real = [p for p in parts if p.ref in t.targets or p.ref not in t.carriers and not (p.ref in t.comp and t.currency(p.ref))] or parts
    ids = t.main(real)
    has = {p.ref: bool(re.search(r"C(?![a-z])", t.comp[p.ref].formula)) for p in real if p.ref in t.comp and t.comp[p.ref].formula}
    return [i for i in ids if has.get(i, True)] or [i for i in has if has[i]] if any(has.values()) else ids


def meets(t: _Text, steps: list[Reaction], ms: list[str], before: list[Reaction]) -> str:
    """Where the chain ``steps`` with boxes ``ms`` meets the steps drawn before it, in words; "" when nothing is drawn before."""
    def mols(r: Reaction, side: str) -> list[str]:
        main = t.main(getattr(r, side))  # a molecule in this chain's own box counts, carrier or not
        return [i for i in dict.fromkeys(p.ref for p in getattr(r, side)) if i in ms or i in main and i not in t.carriers
                and (i in t.targets or i not in t.comp or not t.currency(i))]

    ins, outs = ([m for r in steps for m in mols(r, side)] for side in ("inputs", "outputs"))
    said = []
    for m in dict.fromkeys(ins + outs):
        made, used = ([r.id.upper() for r in before if r.inputs != r.outputs and m in mols(r, side)] for side in ("outputs", "inputs"))
        moved = [r.id.upper() for r in before if r.inputs == r.outputs and m in mols(r, "inputs")]  # a transport makes nothing
        if m in ins and made:
            lead, other = "from " * (m == ms[0]), f"made in {', '.join(made)}"
        elif m in outs and used:
            lead, other = "to " * (m == ms[-1]), f"used in {', '.join(used)}"
        elif made or used:
            lead, other = "", f"also {'made' if made else 'used'} in {', '.join(made or used)}"
        elif moved:
            lead, other = "", f"moved at {', '.join(moved)}"
        else:
            continue
        side, verb = ("inputs", "goes in") if m in ins else ("outputs", "comes out")
        here = ", ".join(r.id.upper() for r in steps if m in mols(r, side))
        where = lead + t.name(m) if m in (ms[0], ms[-1]) else f"{t.name(m)} {verb} at {here}"  # a molecule the reader can find
        said.append(f"{where}, {other}")
    return "; ".join(said) or ("Shares no main molecule with the steps drawn above." if before else "")


def named(t: _Text, steps: list[Reaction], moves: list, boxes: set) -> tuple[dict[str, str], list[str]]:
    """The molecules the title names: (the words under their boxes, the lines under the caption). A wrong line is worse than none."""
    def unnamed(name: str, form: str) -> bool:  # a D- or L- form the title does not name
        return name.lower().startswith(form) and not re.search(rf"\b{form}", t.pw.name.lower())

    # no mirror (D-) form at all, and no compound that is just the title
    targets = [c for c in t.pw.compounds if c.id in t.targets and _norm(c.name) != _norm(t.pw.name) and not unnamed(c.name, "d-")]

    def stands(name: str, refs, itself: bool = False) -> bool:  # the name's words in a name or synonym; itself: a form of it
        want, names = _norm(name), [_norm(x) for i in refs if i in t.comp for x in (t.comp[i].name, *t.comp[i].synonyms)]
        return any(want == re.sub(r"^((l|d|dl|s|r|alpha|beta) )+", "", x) if itself else f" {want} " in f" {x} " for x in names)

    words, lines = {}, []
    for name in dict.fromkeys(t.name(c.id) for c in targets):
        ids = {c.id for c in targets if t.name(c.id) == name}
        goes, comes = ([r.id.upper() for r in steps if ids & {p.ref for p in getattr(r, side)}] for side in ("inputs", "outputs"))
        produced = [p.ref for r in steps for p in r.outputs + (r.inputs if r.reversible else [])]
        words.update(dict.fromkeys(ids, "named in the title"))
        whole = any(map(t.whole, ids))
        if unnamed(name, "l-"):  # the box keeps its mark; no line is built on a form the title does not name
            continue
        if not goes and not comes:
            if whole and not stands(name, [p.ref for r in steps for p in r.inputs + r.outputs]):
                at = ", ".join(x.id.upper() for x in moves if ids & set(x.cargo))
                lines.append(f"No confirmed step here makes or uses {name}, named in the title." + (f" It is only moved, at {at}." if at else ""))
            continue
        if whole and re.search(r"(?i)synthesis", t.pw.name) and not ids & set(produced) and not stands(name, produced, True):
            lines.append(f"No confirmed step here makes {name}, named in the title.")
        if not ids & boxes:
            at = " and ".join(f"{verb} at {', '.join(x)}" for verb, x in (("goes in", goes), ("comes out", comes)) if x)
            lines.append(f"{name}, named in the title, has no box of its own: it {at}.")
    return words, lines


def chains(pw: Pathway, routes: list[list[str]]) -> list[list[tuple[list[Reaction], list[str | None], bool]]]:
    """Per route its unbroken chains: (steps as the route reads them, the len(steps)+1 molecules between them, closes a cycle).
    A chain breaks where no molecule leads from one step to the next."""
    t = _Text(pw)
    by = {r.id: r for r in pw.reactions if shown(r)}
    ins, outs = _links(t, {i: r for i, r in by.items() if _solid(r) or any(i in p for p in routes)})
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
            ids = ends(t, getattr(r, side))
            joins = (ins if side == "inputs" else outs)[r.id]
            return next((c for c in ids if c in t.targets and c in joins), next((c for c in ids if c in joins), ids[0]))

        parts, mids = [], []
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
        first = next((p for p in parts if p.ref == boxed), None)
        out += [(sign, p.ref, p.coef) for p in parts if p is not first]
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
    names = [n for n, _ in t.enzymes(r)]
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
         x0: float = MARGIN, moves: dict[str, str] | None = None, marks: dict[str, str] | None = None) -> tuple[str, float]:
    """One row from x ``x0``, y ``top``: (its SVG, its height). above_box marks the first box, below_box the last one."""
    boxes = [_wrap(t.name(m), BOX - 16, MOL) for m in mols]
    named_as = [_wrap((marks or {})[m], BOX, SMALL) if m in (marks or {}) else [] for m in mols]
    heads, tails = [], []
    for k, r in enumerate(steps):
        enz, enz_tip = _enzyme(t, r)
        place, place_tip = _place(t, r)
        if said := (moves or {}).get(r.id):  # a transport: where it moves, and no enzyme to miss
            enz = enz if r.enzymes else []
            place = [(line, "muted") for line in _wrap(said, GAP - 16, SMALL)]
        flags = ["not confirmed"] * (r.status == "possible") + ["neighbour pathway"] * (r.scope == "neighbour")
        heads.append(([(r.id.upper(), "num"), *enz, *place, *((f, "muted") for f in flags)], " | ".join(x for x in (enz_tip, place_tip) if x)))
        tails.append(_side_lines(t, r, mols[k], mols[k + 1]))
    half = max(len(b) for b in boxes) * 19 / 2 + 8
    above = max(half + 18, 17 * max(len(h) for h, _ in heads) + 12)
    below = max(half + 22 + 17 * max(map(len, named_as)), 17 * max(sum(len(lines) for _, _, lines in s) for s in tails) + 26)
    y = top + above
    out = []
    for k, (m, lines) in enumerate(zip(mols, boxes)):
        x = x0 + k * (BOX + GAP)
        h = len(lines) * 19 + 12
        out.append(f'<g class="mol" data-mol="{html.escape(m)}"><title>{html.escape(t.name(m))}</title>'
                   f'<rect x="{x}" y="{y - h / 2:.0f}" width="{BOX}" height="{h}" rx="8"/>'
                   + _lines(x + BOX / 2, y - h / 2 + 21, [(s, "") for s in lines], 19)
                   + _lines(x + BOX / 2, y + h / 2 + 16, [(s, "muted") for s in named_as[k]], 17) + "</g>")
    for k, mark, over in ((0, above_box, True), (len(mols) - 1, below_box, False)):
        if mark:
            x, h = x0 + k * (BOX + GAP) + BOX / 2, len(boxes[k]) * 19 + 12
            out.append(_text(x, y - h / 2 - 6 if over else y + h / 2 + 16 + 17 * len(named_as[k]), mark, "muted"))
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
    got = chains(pw, main + further(pw, [i for p in main for i in p]))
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

    moves, moved = {}, []
    for x in _confirmed(pw)[1]:
        way = f"from {t.place(x.from_place)} to {t.place(x.to_place)}" if x.from_place or x.to_place else "between places not known"
        moves[x.id] = f"moves {way}"
        cargo = [Participant(c) for c in x.cargo]
        r = Reaction(id=x.id, inputs=cargo, outputs=cargo, enzymes=x.transporters, status=x.status, scope=x.scope)
        moved.append(([r], ends(t, cargo)[:1] * 2, False))
    first = [b for route in got[:len(main)] for b in route]
    rest = [b for route in got[len(main):] for b in route]
    singles = [b for b in rest if len(b[0]) == 1] + moved
    marks, notes = named(t, [r for p, _, _ in first + rest for r in p if r.status != "possible"], _confirmed(pw)[1],
                         {m for _, ms, _ in first + rest + moved for m in ms})

    need = ", ".join(f"PMID {k}" for k in pw.run.get("needs_pdf") or {})  # the full drawing's tag
    say(f"{clean(pw.name)} [confirmed steps]" + (f" [ABSTRACT ONLY, needs PDF: {need}]" if need else ""), "head", 18)
    for line in [caption, *notes]:
        say(line)
    say("Read each row left to right. Under an arrow, + is also taken in and - also comes out. A dashed arrow is not confirmed."
        + (" An arrow with two heads is a step that runs both ways." if any(r.reversible for p, _, _ in first + rest for r in p) else ""))
    before: list[Reaction] = []  # the steps drawn so far, as drawn

    def chain(part: list[Reaction], ms: list[str], closed: bool) -> None:
        nonlocal y
        for a in range(0, len(part), PER_ROW):
            b = min(a + PER_ROW, len(part))
            under = "continues below" if b < len(part) else f"back to the first box (cycle): {t.name(ms[0])}" if closed else ""
            drawn, height = _row(t, y + 6, part[a:b], ms[a:b + 1], "carried on from above" if a else "", under, marks=marks)
            body.append(drawn)
            y += height + 6
        before.extend(part)

    for k, (part, ms, closed) in enumerate(first):
        if not k:
            head("Main route")
        else:
            say(f"No molecule joins {before[-1].id.upper()} to {part[0].id.upper()}: a new start.")
        chain(part, ms, closed)
    for part, ms, closed in (b for b in rest if len(b[0]) > 1):
        head(f"{'Other confirmed' if main else 'Confirmed'} steps: {t.name(ms[0])} to {t.name(ms[-1])} ({_spans([r.id for r in part])})")
        if said := meets(t, part, ms, before):
            say(said)
        chain(part, ms, closed)
    if singles:
        head("Other confirmed steps: single steps" if before else "Confirmed steps: single steps")
        for a in range(0, len(singles), 2):  # two to a row, the space between them stays clear
            tall = 0.0
            for k, (part, ms, _) in enumerate(singles[a:a + 2]):
                x0 = MARGIN + k * (WIDTH / 2)
                said = [line for line in _wrap(meets(t, part, ms, before), 2 * BOX + GAP, SMALL) if line]
                body.extend(_text(x0, y + 22 + n * 17, line, "left muted") for n, line in enumerate(said))
                under = 17 * len(said) + 8
                drawn, height = _row(t, y + under, part, ms, x0=x0, moves=moves, marks=marks)
                body.append(drawn)
                tall = max(tall, under + height)
                before.extend(part)
            y += tall + 6
    h = int(y) + 20
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {h}" width="{WIDTH}" height="{h}" {FIT}>'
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
    block = f'<div class="scroll"><img src="overview.svg" alt="confirmed steps" {FIT}></div>'
    page.write_text(s.replace('<div class="scroll">', block + '<div class="scroll">', 1), encoding="utf-8")
