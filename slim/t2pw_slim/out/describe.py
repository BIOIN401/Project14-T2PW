"""A plain description of the finished Pathway: description.md, and the same text at the top of pathway.html.

Written by code from the Pathway alone, so it can name nothing that is not in the file. Four parts: at a glance, follow it (the
main route, then branches and separate pieces), places, and where the account cannot go on (``loose_ends``, also as data).
The route is told over the solid core steps; with none it is told over the other steps, each said to be dashed or neighbour.
"""
from __future__ import annotations

import copy
import html
import re
from pathlib import Path
from typing import Any

from ..llm.second_look import gaps, target_ids
from ..model import Pathway, Reaction, clean
from ..vendor.currency import is_currency
from .sbml import shown

MAX_PERIOD = 8  # steps in one round of a repeating chain
MIN_ROUNDS = 3  # rounds before it is told once
# chain length roots of chemical names (general nomenclature): two names that differ only in these are "the same kind"
CHAIN = re.compile(r"(?:hexacos|tetracos|docos|eicos|icos|nonadec|octadec|heptadec|hexadec|pentadec|tetradec|tridec|dodec|undec|dec|"
                   r"palmit|stear|myrist|laur|non|oct|hept|hex|pent|butyr|but|prop)(?:an)?")


def _solid(r: Reaction) -> bool:
    return r.status != "possible" and r.scope == "core"


def _and(words: list[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def _ids(ids: list[str]) -> str:
    return _and([i.upper() for i in ids])


def _spans(ids: list[str]) -> str:
    """_ids for a long list: four or more numbers in a row become "R5 to R9"."""
    runs: list[list[str]] = []
    for i in ids:
        if runs and int(i[1:]) == int(runs[-1][-1][1:]) + 1:
            runs[-1].append(i)
        else:
            runs.append([i])
    return _and([w for r in runs for w in ([f"{r[0].upper()} to {r[-1].upper()}"] if len(r) > 3 else [i.upper() for i in r])])


class _Text:
    """The names and main molecules of one Pathway."""

    def __init__(self, pw: Pathway):
        self.pw = pw
        self.comp = {c.id: c for c in pw.compounds}
        self.prot = {p.id: p for p in pw.proteins}
        self.targets = target_ids(pw)

    def name(self, cid: str) -> str:
        c = self.comp.get(cid)
        return clean(c.name if c else cid)

    def names(self, ids: list[str]) -> str:
        return _and([self.name(i) for i in ids])

    def currency(self, cid: str) -> bool:
        c = self.comp[cid]
        return is_currency(c.name, chebi=c.chebi, kegg=c.kegg)

    def main(self, parts: list[Any]) -> list[str]:
        """What a sentence names: the participants that are not side molecules (all of them when every one is)."""
        ids = list(dict.fromkeys(p.ref for p in parts))
        return [i for i in ids if not (i in self.comp and self.comp[i].side)] or ids

    def link(self, parts: list[Any]) -> set[str]:
        """What joins two steps: the main molecules without the currency ones, unless nothing else is left."""
        m = self.main(parts)
        return {i for i in m if i in self.targets or not self.currency(i)} or set(m)

    def step(self, r: Reaction) -> str:
        enz = [clean(self.prot[e].name) for e in r.enzymes if e in self.prot]
        by = f" (enzyme: {', '.join(enz[:2])}{', and others' if len(enz) > 2 else ''})" if enz else ""
        tag = "" if _solid(r) else " (dashed)" if r.status == "possible" else " (neighbour pathway)"
        back = ", and back" if r.reversible else ""
        return f"{r.id.upper()}{tag} turns {self.names(self.main(r.inputs))} into {self.names(self.main(r.outputs))}{back}{by}."


def _routes(t: _Text, steps: list[Reaction]):
    ins = {r.id: t.link(r.inputs) for r in steps}
    outs = {r.id: t.link(r.outputs) for r in steps}
    # b follows a when it uses what a makes, unless b only turns it straight back
    nxt = {a.id: [b.id for b in steps if b is not a and outs[a.id] & ins[b.id] and not outs[b.id] <= ins[a.id]] for a in steps}
    return ins, outs, nxt


def _longest(order: list[str], nxt: dict, pool: set[str], starts: list[str], score) -> list[str]:
    """The best of the shortest paths from each start to each step it reaches (a chain or a cycle comes out whole)."""
    best, key = [], None
    for s in starts:
        paths = {s: [s]}
        queue = [s]
        for a in queue:
            for b in nxt[a]:
                if b in pool and b not in paths:
                    paths[b] = paths[a] + [b]
                    queue.append(b)
        for p in paths.values():
            k = score(p)
            if key is None or k > key:
                best, key = p, k
    return best


def _main_route(t: _Text, steps: list[Reaction], ins: dict, outs: dict, nxt: dict) -> list[str]:
    order = [r.id for r in steps]
    fed = {b for a in order for b in nxt[a]}
    made = set().union(*outs.values()) if outs else set()
    # ties: a step nothing feeds, then one that takes something no step makes, then file order
    starts = sorted(order, key=lambda i: (i in fed, not (ins[i] - made)))
    return _longest(order, nxt, set(order), starts, lambda p: (any(outs[i] & t.targets for i in p), len(p)))


def _pieces(order: list[str], ins: dict, outs: dict) -> list[set[str]]:
    groups: list[tuple[set[str], set[str]]] = []  # (steps, molecules)
    for i in order:
        ids, mols = {i}, ins[i] | outs[i]
        for g in [g for g in groups if g[1] & mols]:
            ids |= g[0]
            mols |= g[1]
            groups.remove(g)
        groups.append((ids, mols))
    return sorted((g[0] for g in groups), key=len, reverse=True)


def _kind(t: _Text, r: Reaction) -> tuple:
    """A step with the chain lengths taken out of its names."""
    def bare(cid: str) -> str:
        s = t.name(cid).casefold().replace("[acp]", "[acyl-carrier protein]").replace("butyryl", "butanoyl")
        return CHAIN.sub("#", re.sub(r"\([^)]*\)|\b(cis|trans)\b|[\d,'-]", "", s))
    return (tuple(sorted(map(bare, t.main(r.inputs)))), tuple(sorted(map(bare, t.main(r.outputs)))))


def _rounds(kinds: list[tuple]) -> tuple[int, int, int]:
    """(first step, steps in a round, rounds) of the longest repeating run, or (0, 0, 0)."""
    best = (0, 0, 0)
    for p in range(1, MAX_PERIOD + 1):
        i = 0
        while i + p < len(kinds):
            j = i
            while j + p < len(kinds) and kinds[j] == kinds[j + p]:
                j += 1
            n = (j - i + p) // p
            if n >= MIN_ROUNDS and n * p > best[1] * best[2] and all("#" in str(k) for k in kinds[i:i + p]):
                best = (i, p, n)
            i = j + 1
    return best


def _tell(t: _Text, path: list[str], by: dict, ins: dict, outs: dict) -> list[str]:
    """One line per step; a chain that repeats is told once, then each further round in one line. Ends with a cycle line."""
    i, p, n = _rounds([_kind(t, by[x]) for x in path])
    if not n:
        i = len(path)  # no repeating run: every step gets its own line
    lines = [f"- {t.step(by[x])}" for x in path[:i + p]]
    if n:
        lines.append(f"- The same kind of round then comes {n - 1} more times on chains of other lengths:")
        for k in range(1, n):
            ids = path[i + k * p:i + (k + 1) * p]
            odd = [x for x in ids if not _solid(by[x])]
            note = f" ({_ids(odd)}: dashed or neighbour)" if odd else ""
            lines.append(f"  - {_ids(ids)} give{'s' if len(ids) == 1 else ''} {t.names(t.main(by[ids[-1]].outputs))}{note}.")
    lines += [f"- {t.step(by[x])}" for x in path[i + p * n:]] if n else []
    closing = [(b - a, a, b) for a in range(len(path)) for b in range(a + 2, len(path)) if outs[path[b]] & ins[path[a]]]
    if closing:
        _, a, b = max(closing)
        back = t.names(sorted(outs[path[b]] & ins[path[a]]))
        lines.append(f"- {path[b].upper()} gives back {back}, which {path[a].upper()} uses: this is a cycle.")
    return lines


def _follow(t: _Text, steps: list[Reaction], route: list[str], ins: dict, outs: dict, nxt: dict) -> list[str]:
    by = {r.id: r for r in steps}
    prev = {a: [b for b in nxt if a in nxt[b]] for a in nxt}
    out = ["### Main route", ""] + _tell(t, route, by, ins, outs)
    told = list(route)
    left = [r.id for r in steps if r.id not in told]
    singles: list[str] = []
    longer: list[str] = []
    while left:
        pool = set(left)
        made = {m: a for a in reversed(told) for m in outs[a]}
        used = {m: a for a in reversed(told) for m in ins[a]}
        # how a step hangs on what was told: after it, before it, or beside it
        for where, side, seen in (("after", ins, made), ("into", outs, used), ("also", ins, used), ("twin", outs, made)):
            hit = next((x for x in left if side[x] & set(seen)), None)
            if hit:
                break
        if hit is None:
            break
        m = sorted(side[hit] & set(seen))[0]
        x, a = t.name(m), seen[m].upper()
        head = {"after": f"From {x}, made by {a}", "into": f"Into {x}, which {a} uses",
                "also": f"Also from {x}, which {a} uses", "twin": f"Another way to {x}, which {a} makes"}[where]
        if where in ("into", "twin"):
            path = _longest(left, prev, pool, [hit], len)[::-1]
        else:
            path = _longest(left, nxt, pool, [hit], len)
        if len(path) == 1:
            singles.append(f"- {head}: {t.step(by[hit])}")
        else:
            longer += ["", f"{head}:", ""] + _tell(t, path, by, ins, outs)
        told += path
        left = [x for x in left if x not in path]
    if longer:
        out += ["", "### Branches"] + longer
    if singles:
        out += ["", "### Single side steps", ""] + singles
    alone: list[str] = []
    for piece in _pieces(left, ins, outs):
        sub = [by[x] for x in left if x in piece]
        if len(sub) == 1:
            alone.append(f"- {t.step(sub[0])}")
            continue
        rest = sub
        out += ["", "### Another separate piece", ""]
        while rest:
            path = _main_route(t, rest, ins, outs, nxt)
            out += _tell(t, path, by, ins, outs)
            rest = [r for r in rest if r.id not in path]
    if alone:
        out += ["", "### Steps that stand alone", ""] + alone
    return out


def _glance(t: _Text, core: list[Reaction], steps: list[Reaction], route: list[str], ins: dict, outs: dict,
            others: int) -> str:
    pw = t.pw
    by = {r.id: r for r in steps}
    title = f"{clean(pw.name)} in {clean(pw.organism)}"
    if not steps:
        return f"We built no step for {title}."
    first, last = by[route[0]], by[route[-1]]
    cycle = len(route) > 2 and outs[last.id] & ins[first.id]
    end = sorted(t.targets & set().union(*(outs[i] for i in route))) or t.main(last.outputs)
    run = (f"goes round a cycle of {len(route)} steps from {t.names(t.main(first.inputs))}" if cycle else
           f"starts from {t.names(t.main(first.inputs))} and reaches {t.names(end)} in {len(route)} step{'s' * (len(route) != 1)}")
    n = len(_pieces([r.id for r in steps], ins, outs))
    hold = "holds together as one piece" if n == 1 else f"is in {n} separate pieces"
    if core:
        a = f"In our file for {title}, the main route {run}."
        extra = f", beside {others} dashed or neighbour step{'s' * (others != 1)}" if others else ""
        b = f"It has {len(core)} solid step{'s' * (len(core) != 1)}{extra}, and the solid part {hold}."
    else:
        a = f"In our file for {title}, no step is confirmed; the longest dashed or neighbour route {run}."
        b = f"Its {len(steps)} step{'s' * (len(steps) != 1)} {hold.replace('holds', 'hold').replace('is in', 'are in')}."
    made = set().union(*(outs[r.id] for r in core)) if core else set()
    missed = sorted(t.targets - made)
    c = f" No solid step makes {t.names(missed)}." if missed and core and re.search(r"(?i)synthesis", pw.name) else ""
    return f"{a} {b}{c}"


def loose_ends(pw: Pathway) -> list[dict]:
    """Where the solid core steps cannot go on: a main molecule used but not made, or made but not used (llm/second_look.gaps,
    on the drawn steps). Each is {compound, name, side: "unmade"|"unused", kind: "continues"|"carrier"|"start"|"end"|"unknown",
    at: solid steps that hold it, by: dashed or neighbour steps that carry it on}."""
    t = _Text(pw)
    q = copy.copy(pw)
    q.reactions = [r for r in pw.reactions if shown(r)]
    core = [r for r in q.reactions if _solid(r)]
    if not core:
        return []
    ins, outs, nxt = _routes(t, core)
    route = _main_route(t, core, ins, outs, nxt)
    by = {r.id: r for r in core}
    start = {p.ref for p in by[route[0]].inputs} | t.targets
    building = re.search(r"(?i)synthesis", pw.name)  # then only the molecule it is named for is an end
    end = t.targets if building else t.targets | {p.ref for p in by[route[-1]].outputs}
    found = []
    for side, ids in zip(("unmade", "unused"), gaps(q, all_ends=True)):
        for cid in ids:
            c = t.comp[cid]
            have, want = ("inputs", "outputs") if side == "unmade" else ("outputs", "inputs")
            on = [r.id for r in q.reactions if not _solid(r) and any(
                p.ref == cid for p in getattr(r, want) + (getattr(r, have) if r.reversible else []))]
            kind = ("continues" if on else "carrier" if t.currency(cid) or pw.protein_named(c) else
                    "start" if side == "unmade" and cid in start else "end" if side == "unused" and cid in end else "unknown")
            found.append({"compound": cid, "name": t.name(cid), "side": side, "kind": kind,
                          "at": [r.id for r in core if any(p.ref == cid for p in getattr(r, have))], "by": on})
    return found


def _end_line(e: dict, by: dict) -> str:
    x, at = e["name"], _ids(e["at"])
    made = e["side"] == "unused"
    if e["kind"] == "continues":
        on = _and([f"{i.upper()} ({'dashed' if by[i].status == 'possible' else 'neighbour pathway'})" for i in e["by"]])
        return f"- {x}: {'goes on in' if made else 'comes from'} {on}."
    if e["kind"] == "carrier":
        return f"- {x}: a carrier or common molecule ({at})."
    if e["kind"] == "start":
        return f"- {x}: where it starts ({at})."
    if e["kind"] == "end":
        return f"- {x}: an end product ({at})."
    if made:
        return f"- We do not know what happens to {x} after {at}."
    return f"- We do not know what makes {x}, which {at} use{'s' if len(e['at']) == 1 else ''}."


def _places(t: _Text, steps: list[Reaction]) -> list[str]:
    pw = t.pw
    place = {p.key: clean(p.name) for p in pw.places}
    unsure = {n.about for n in pw.notes if "They are not one known compartment" in n.text}
    groups: dict[str, list[Reaction]] = {}
    for r in steps:
        head = (f"In {place.get(r.place, r.place)}" if r.place else
                "A place is recorded but not chosen (the records name more than one)" if r.id in unsure else "Place not known")
        groups.setdefault(head, []).append(r)
    out = []
    for head, rs in groups.items():
        guess = [r.id for r in rs if r.place and r.place_inferred]
        tail = ("" if not guess else f" (inferred for {_spans(guess)})" if len(guess) < len(rs) else
                " (all inferred)" if len(rs) > 1 else " (inferred)")
        out.append(f"- {head}: {_spans([r.id for r in rs])}{tail}.")
    for x in pw.transports:
        side = lambda k: place.get(k, k) if k else "a place not known"  # noqa: E731
        way = (f"from {side(x.from_place)} to {side(x.to_place)}" if x.from_place or x.to_place else
               "between places not known")
        tag = " (dashed)" if x.status == "possible" else " (neighbour pathway)" if x.scope == "neighbour" else ""
        out.append(f"- {x.id.upper()}{tag} moves {t.names(x.cargo)} {way}.")
    return out


def describe(pw: Pathway) -> str:
    """The description as markdown."""
    t = _Text(pw)
    all_steps = [r for r in pw.reactions if shown(r)]
    core = [r for r in all_steps if _solid(r)]
    steps = core or all_steps
    ins, outs, nxt = _routes(t, steps)
    route = _main_route(t, steps, ins, outs, nxt) if steps else []
    out = [f"## {clean(pw.name)} at a glance", "", _glance(t, core, steps, route, ins, outs, len(all_steps) - len(core))]
    if steps:
        out += ["", "## Follow it", ""] + _follow(t, steps, route, ins, outs, nxt)
    rest = [r for r in all_steps if r not in steps]
    for head, ids in (("Also in the file, dashed (not confirmed)", [r.id for r in rest if r.status == "possible"]),
                      ("Also in the file, from a neighbour pathway", [r.id for r in rest if r.status != "possible"]),
                      ("In the file but not drawn, because no compound changes",
                       [r.id for r in pw.reactions if not shown(r) and not r.summary_of])):
        if ids:
            out += ["", f"{head}: {_spans(ids)}."]
    if all_steps or pw.transports:
        out += ["", "## Places", ""] + _places(t, all_steps)
    out += ["", "## Where the account cannot go on", ""]
    if not core:
        out.append("No step is confirmed, so no loose end is listed.")
    else:
        by = {r.id: r for r in all_steps}
        ends = sorted(loose_ends(pw), key=lambda e: ["unknown", "continues", "start", "end", "carrier"].index(e["kind"]))
        out += [_end_line(e, by) for e in ends] or ["Every main molecule is both made and used."]
    return "\n".join(out) + "\n"


def to_html(text: str) -> str:
    """The few marks describe() writes (headings, two levels of list) as HTML."""
    out, depth = [], 0
    for line in text.splitlines():
        item = re.match(r"( *)- (.*)", line)
        want = len(item.group(1)) // 2 + 1 if item else 0
        out += ["<ul>"] * (want - depth) + ["</ul>"] * (depth - want)
        depth = want
        head = re.match(r"(#+) (.*)", line)
        if item:
            out.append(f"<li>{html.escape(item.group(2))}</li>")
        elif head:
            out.append(f"<h{len(head.group(1))}>{html.escape(head.group(2))}</h{len(head.group(1))}>")
        elif line:
            out.append(f"<p>{html.escape(line)}</p>")
    return "\n".join(out + ["</ul>"] * depth)


def write_description(pw: Pathway, run_dir: Path) -> None:
    """description.md, and the same text above the drawing in pathway.html when there is one."""
    text = describe(pw)
    (run_dir / "description.md").write_text(text, encoding="utf-8")
    page = run_dir / "pathway.html"
    if page.exists():
        body = f'<section class="description" style="max-width:60em">\n{to_html(text)}\n</section>\n'
        s = page.read_text(encoding="utf-8")
        page.write_text(s.replace('<div class="scroll">', body + '<div class="scroll">', 1), encoding="utf-8")
