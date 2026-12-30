"""description.md and the words on pathway.html, written by code from the Pathway, so it names nothing else: at a glance, follow
it (main route as prose, then branches), where it stops (``loose_ends``, also data), details (step ids). The route runs over
the solid core steps, along run["main_route"] (out/route.py) when the file has it; with none, over the others, each said to be dashed or neighbour. A general carrier joins no two steps."""
from __future__ import annotations

import copy
import dataclasses
import html
import itertools
import re
from pathlib import Path

from ..llm.second_look import gaps
from ..lookup.db_place import place_names
from ..model import Pathway, Reaction, clean
from .describe_terms import _Text, _and, _solid, _spans
from .drawing import DRAW_MAX
from .sbml import shown
from .title import named, title_made

BUDGET = 200  # words of the glance and the main route together; a longer route has its middle named as a group
class _Route:
    """The steps as a graph, and sentences for chains of them. ``at``: the place last said (said again when it changes)."""

    def __init__(self, t: _Text, steps: list[Reaction]):
        self.t, self.at, self.by = t, None, {r.id: r for r in steps}
        self.ins = {r.id: t.link(r.inputs) for r in steps}
        self.outs = {r.id: t.link(r.outputs) for r in steps}
        self._join()

    def _join(self) -> None:
        # b follows a when it uses what a makes, unless b only turns it straight back
        self.nxt = {a: [b for b in self.by if b != a and self.outs[a] & self.ins[b] and not self.outs[b] <= self.ins[a]] for a in self.by}
        self.prev = {a: [b for b in self.by if a in self.nxt[b]] for a in self.by}

    def orient(self, path: list[str]) -> None:
        """A step that goes both ways is told the way the route runs through it."""
        for k, x in enumerate(path):
            r = self.by[x]
            if not r.reversible or len(path) < 2:
                continue
            if k:
                made = self.outs[path[k - 1]]
                back = not made & self.ins[x] and made & self.outs[x]
            else:
                y = path[1]
                used = self.ins[y] | (self.outs[y] if self.by[y].reversible else set())
                back = not self.outs[x] & used and self.ins[x] & used
            if back:
                self.by[x] = dataclasses.replace(r, inputs=r.outputs, outputs=r.inputs)
                self.ins[x], self.outs[x] = self.outs[x], self.ins[x]
        self._join()

    def longest(self, pool: list[str], starts: list[str], nxt: dict, score=len) -> list[str]:
        """The best of the shortest paths from each start to each step it reaches (a chain or a cycle comes out whole)."""
        found = []
        for s in starts:
            paths, queue = {s: [s]}, [s]
            for a in queue:
                for b in nxt[a]:
                    if b in pool and b not in paths:
                        paths[b] = paths[a] + [b]
                        queue.append(b)
            found += paths.values()
        return max(found, key=score)  # the first of the best

    def main_path(self, pool: list[str]) -> list[str]:
        made = set().union(*(self.outs[i] for i in pool))
        # ties: a step nothing feeds, then one that takes something no step makes, then file order
        starts = sorted(pool, key=lambda i: (any(i in self.nxt[a] for a in pool), not (self.ins[i] - made)))
        return self.longest(pool, starts, self.nxt, lambda p: (any(self.outs[i] & self.t.targets for i in p), len(p)))

    def pieces(self) -> int:
        groups: list[set] = []  # molecules of each piece
        for i in self.by:
            mols = self.ins[i] | self.outs[i]
            if self.idle(i):
                continue
            joined = [g for g in groups if g & mols]
            groups = [g for g in groups if not g & mols] + [mols.union(*joined)]
        return max(len(groups), 1)

    def idle(self, i: str) -> bool:  # only carriers or currency turn over: no piece of the pathway
        return all(m in self.t.comp and self.t.currency(m) and m not in self.t.targets for m in self.ins[i] | self.outs[i])

    def carried(self, a: str, b: str) -> str | None:
        both = self.outs[a] & self.ins[b]
        return next((i for i in self.t.main(self.by[a].outputs) if i in both), None)

    def where(self, r: Reaction) -> str:
        if r.place == self.at:
            return ""
        self.at = r.place
        return f"In {self.t.place(r.place)}, " if r.place else "At a place not known, "

    def chain(self, path: list[str], carry: str | None = None, lead: str = "then") -> list[str]:
        t, out, n, prev = self.t, [], 0, None
        for x in path:
            r = self.by[x]
            if prev:
                carry, lead = self.carried(prev, x), "then"
            place, ins = self.where(r), t.main(r.inputs)
            if carry not in ins:
                out.append(f"{place}{t.names(ins)} {'make' if len(ins) > 1 else 'becomes'} {t.names(t.main(r.outputs))} {t.tag(r)}")
                n = 1
            elif prev and not place and n < 3 and t.main(self.by[prev].outputs) == [carry]:
                out[-1] += f", which {t.does(r, carry)}"
                n += 1
            else:
                out.append(f"{place}{t.name(carry)} {lead} {t.does(r, carry)}")
                n = 1
            prev = x
        return [o + "." for o in out]

    def tell(self, path: list[str], carry: str | None = None, lead: str = "then", keep: int = 0, ring: bool = False) -> list[str]:
        """A path as sentences. With ``keep`` only that many steps at each end are told and the middle is one named group.
        Ends with a sentence on the loop it closes, if any."""
        t = self.t
        a, b = (keep, len(path) - keep) if keep and len(path) > 2 * keep else (len(path),) * 2
        out = self.chain(path[:a], carry, lead)
        if mid := path[a:b]:
            last = self.carried(mid[-1], path[b])
            reach = t.name(last) if last else t.names(t.main(self.by[mid[-1]].outputs))
            group = _spans(mid) + ("" if all(_solid(self.by[x]) for x in mid) else ", not all confirmed")
            out.append(f"{len(mid)} more step{'s' * (len(mid) > 1)} ({group}) then lead to {reach}.")
            out += self.chain(path[b:], last)
        if loops := [(b - a, a, b) for a in range(len(path)) for b in range(a + 2, len(path)) if self.outs[path[b]] & self.ins[path[a]]]:
            _, a, b = max(loops)
            back = t.names(sorted(self.outs[path[b]] & self.ins[path[a]]))
            out.append(f"That closes a loop, because {back} is used again (made by {path[b].upper()}, used by {path[a].upper()}).")
        elif ring:
            out.append("The last step leads back to the first, so this is a ring.")
        return out

    def branches(self, told: list[str]) -> list[str]:
        """Every step off the main route once: chains as paragraphs, single steps one line per molecule they hang on."""
        t, by, ins, outs = self.t, self.by, self.ins, self.outs
        left = [x for x in by if x not in told]
        self.at = None
        singles: dict[tuple, list[Reaction]] = {}
        chains, lines, alone = [], [], []
        while left:
            made, used = (set().union(*(side[a] for a in told)) for side in (outs, ins))
            # how a step hangs on what was told: after it, before it, or beside it
            hit, where, m = next(((x, where, sorted(side[x] & seen)[0]) for where, side, seen in
                                  (("after", ins, made), ("into", outs, used), ("also", ins, used), ("twin", outs, made))
                                  for x in left if side[x] & seen), (None, None, None))
            back, lead = where in ("into", "twin"), "also" if m in used else "then"
            # no link: a separate piece starts
            path = self.longest(left, [hit], self.prev if back else self.nxt)[::-1 if back else 1] if hit else self.main_path(left)
            if len(path) == 1 and hit:
                singles.setdefault((back, m, by[hit].place, "" if where == "into" else lead), []).append(by[hit])
            elif len(path) == 1:
                alone.append(f"- {'Carriers only' if self.idle(path[0]) else 'A separate piece'}: {self.chain(path)[0]}")
            else:
                said = self.tell(path, None if back else m, lead)
                if hit is None:
                    said[0] = f"A separate piece: {said[0]}"
                elif back:
                    said[0] = f"{'Feeding in at' if where == 'into' else 'Another way to'} {t.name(m)}: {said[0]}"
                chains += [" ".join(said), ""]
            self.at = None  # each paragraph and line says its own place
            told = told + path
            left = [x for x in left if x not in path]
        for (back, m, _, lead), rs in singles.items():
            self.at = None
            place = self.where(rs[0])
            if back:
                # every input, side ones too: "dADP is made from Thioredoxin" alone would be false
                froms = "; ".join(f"from {t.names(dict.fromkeys(p.ref for p in r.inputs))}"
                                  + (f", with {t.names(more)}" if (more := [i for i in t.main(r.outputs) if i != m]) else "")
                                  + f" {t.tag(r)}" for r in rs)
                lines.append(f"- {place}{t.name(m)} is {'also ' * bool(lead)}made {froms}.")
            else:
                lines.append(f"- {place}{t.name(m)} {lead} {'; and '.join(t.does(r, m) for r in rs)}.")
        out = chains + lines + alone
        return ["### Branches and separate pieces", ""] + out if out else []


def loose_ends(pw: Pathway) -> list[dict]:
    """Main molecules a solid core step uses and none makes, or the reverse (second_look.gaps on the drawn steps). kind:
    continues (a dashed or neighbour step ``by`` makes or uses it), carrier or open. A step that goes both ways leaves no end."""
    t = _Text(pw)
    q = copy.copy(pw)
    q.reactions = [r for r in pw.reactions if shown(r)]
    core = [r for r in q.reactions if _solid(r)]
    found = []
    for side, ids in zip(("unmade", "unused"), gaps(q, all_ends=True) if core else ([], [])):
        have, want = ("inputs", "outputs") if side == "unmade" else ("outputs", "inputs")
        for cid in ids:
            at = [r for r in core if any(p.ref == cid for p in getattr(r, have))]
            if any(r.reversible for r in at):
                continue
            by = [r for r in q.reactions if not _solid(r) and any(p.ref == cid for p in getattr(r, want) + (r.reversible and getattr(r, have) or []))]
            carrier = cid not in t.targets and (cid in t.carriers or t.currency(cid) or pw.protein_named(t.comp[cid]))
            found.append({"compound": cid, "name": t.name(cid), "side": side,
                          "kind": "carrier" if carrier else "continues" if by else "open", "at": [r.id for r in at],
                          "by": [r.id for r in by], "dashed": [r.id for r in by if r.status == "possible"]})
    return found


def _stops(ends: list[dict]) -> list[str]:
    """Only what the file says, one sentence a kind; carriers are left out."""
    on = [e for e in ends if e["kind"] == "continues"]
    bare = [e for e in ends if e["kind"] == "open"]
    out = []
    for head, es, ids in (("Waiting on unconfirmed steps", [e for e in on if e["dashed"]], "dashed"),
                          ("Only neighbour pathway steps make or use", [e for e in on if not e["dashed"]], "by"),
                          ("Nothing in this file makes", [e for e in bare if e["side"] == "unmade"], None),
                          ("Nothing in this file uses", [e for e in bare if e["side"] == "unused"], None)):
        if es:
            out += [f"{head}: {', '.join(e['name'] + (f' ({_spans(e[ids])})' if ids else '') for e in es)}.", ""]
    return out


def chain_shape(route: _Route, path: list[str]) -> str:
    return "cycle" if len(path) > 2 and route.outs[path[-1]] & route.ins[path[0]] else "line"


def _main(route: _Route) -> tuple[list[list[str]], bool, str]:
    """The main route or routes, whether it is a ring, and who chose it ("" when the file does not say: the longest chain)."""
    said = route.t.pw.run.get("main_route") or {}
    paths = [list(p) for p in said.get("routes") or [] if p and all(i in route.by for i in p)]
    if paths:
        for p in paths:
            route.orient(p)
        return paths, said.get("shape") == "cycle", said.get("from", "model")
    path = route.main_path(list(route.by)) if route.by else []
    return ([path] if path else []), chain_shape(route, path) == "cycle" if path else False, ""


def _way(route: _Route, path: list[str], loop: bool) -> tuple[list[str], list[str], str]:
    """(start molecules, end molecules, "starts from ..." words) of one route."""
    t, by = route.t, route.by
    from .overview import ends  # job 252: the same rule as the chain picture's end boxes
    first, last = (ends(t, x) for x in (by[path[0]].inputs, by[path[-1]].outputs))
    links = list(dict.fromkeys(m for a, b in zip(path, path[1:]) if (m := route.carried(a, b)) and m not in first + last))
    through = links if len(links) <= 3 else [links[k * (len(links) - 1) // 2] for k in range(3)]
    parts = [f"starts from {t.names(first)}"] + ([f"passes through {t.names(through)}"] if through else [])
    parts += [] if loop else [f"ends in {t.names(last)}"]
    return first, last, "goes round a loop that " * loop + _and(parts)


def _glance(route: _Route, paths: list[list[str]], ring: bool, confirmed: bool, ends: list[dict]) -> str:
    t = route.t
    name, organism = clean(t.pw.name), clean(t.pw.organism)
    if not paths:
        return f"We built no step for {name} in {organism}."
    by = route.by
    ways = [_way(route, p, ring) for p in paths]
    first, last = [m for w in ways for m in w[0]], [m for w in ways for m in w[1]]
    how = ("" if confirmed else "has no confirmed step; its chosen unconfirmed route ") + ways[0][2]
    if len(ways) > 1:
        how = f"has two main routes. The first {ways[0][2]}. The second {ways[1][2]}"
    places = list(dict.fromkeys(t.place(by[x].place) for p in paths for x in p if by[x].place))
    where = f" It runs in {_and(places[:3])}{' and elsewhere' * (len(places) > 3)}." if places else ""
    n = route.pieces()
    wait = [e for e in ends if e["kind"] == "continues" and e["dashed"]]
    stop = ""  # said when the title's product is not made or that cannot be told, else when a dashed step would carry on
    if not confirmed:
        stop = "nothing in it is confirmed"
    elif (says := title_made(t)) == "no":
        stop = f"no confirmed step makes {_and(sorted({t.name(i) for i in t.targets if t.whole(i)}))}"
    elif says == "cannot tell" and re.search(r"(?i)synthesis", t.pw.name):
        stop = "it cannot be told whether a confirmed step makes " + (
            f"{_and(sorted({t.name(i) for i in t.targets}))}, as the file gives no full formula under that name" if t.targets else
            "its product, as no molecule in the file has its name")
    elif here := [e for e in wait if e["compound"] in first + last]:
        stop = "an unconfirmed step would carry the route on at " + _and([f"{e['name']} ({_spans(e['dashed'])})" for e in here])
    state = "Its steps are all joined" if n == 1 else f"It is in {n} separate pieces"
    return f"{name} in {organism} {how}.{where} {state}{f', and {stop}' if stop else ''}."


IDS = ("chebi", "kegg", "hmdb", "pubchem", "inchikey")


def _twins(t: _Text) -> list[str]:
    """Pairs that look like one molecule: a shared id, or one's name a synonym of the other; never when an id differs."""
    used = {p.ref for r in t.pw.reactions if shown(r) for p in r.inputs + r.outputs} | {
        c for x in t.pw.transports for c in x.cargo}
    out = []
    for a, b in itertools.combinations([c for c in t.pw.compounds if c.id in used], 2):
        both = [(getattr(a, k), getattr(b, k)) for k in IDS if getattr(a, k) and getattr(b, k)]
        named = any(len(x.name) > 2 and x.name.casefold() in [s.casefold() for s in y.synonyms + [y.name]]
                    for x, y in ((a, b), (b, a)))
        if all(x == y for x, y in both) and (both or named):
            x, y = t.name(a.id), t.name(b.id)
            what = f"{x} twice, as two molecules" if x == y else f"what looks like one molecule under two names, {x} and {y}"
            out.append(f"- The file holds {what}.")
    return out


CHOSEN = {"model": "- The order of the main route was chosen by a model from the steps in this file.",
          "longest chain": "- The main route is a chain of steps in this file picked by code, because the model gave no usable order."}


def _details(t: _Text, steps: list[Reaction]) -> list[str]:
    unsure = {r.id: "; ".join(n for n, _ in names) for r in steps  # a place name may hold a comma
              if not r.place and r.status != "possible" and len(names := place_names(r.recorded_places)) > 1}  # as out/drawing.py shows them
    groups = (("Dashed, not confirmed", [r for r in steps if r.status == "possible"]),
              ("From a neighbour pathway", [r for r in steps if r.status != "possible" and r.scope == "neighbour"]),
              ("In the file but not drawn, because no compound changes",
               [r for r in t.pw.reactions if not shown(r) and not r.summary_of]),
              ("Place inferred, not stated", [r for r in steps if r.place and r.place_inferred]),
              ("Place not known", [r for r in steps if not r.place and r.id not in unsure]))
    out = [f"- {head}: {_spans([r.id for r in rs])}." for head, rs in groups if rs]
    for names in dict.fromkeys(unsure.values()):  # job 190: every place by name, the drawing may show only how many there are
        out.append(f"- Place recorded but not chosen, {_spans([i for i in unsure if unsure[i] == names])}: {names}.")
    if len(steps) + len(t.pw.transports) > DRAW_MAX and any(r.status == "possible" and not r.unconfirmed for r in steps):
        out.append(f"- The drawing has more than {DRAW_MAX} steps to show, so it leaves out most dashed ones; pathway.json lists them.")
    for x in t.pw.transports:
        known = x.from_place or x.to_place
        way = f"from {t.place(x.from_place)} to {t.place(x.to_place)}" if known else "between places not known"
        tag = " (dashed)" if x.status == "possible" else " (neighbour pathway)" if x.scope == "neighbour" else ""
        out.append(f"- {x.id.upper()}{tag} moves {t.names(x.cargo)} {way}.")
    return out


def _enzymes(t: _Text, steps: list[Reaction]) -> list[str]:
    """Every enzyme of each drawn step with two or more: the map prints one name and "+N more" (out/onebox.py)."""
    if len(steps) + len(t.pw.transports) > DRAW_MAX:  # as drawing.draw leaves them out
        steps = [r for r in steps if r.status != "possible" or r.unconfirmed] or steps[:DRAW_MAX]
    drawn: dict[tuple, list[Reaction]] = {}  # identical steps are one step on the map, with one box
    for r in steps:
        sig = (frozenset(p.ref for p in r.inputs), frozenset(p.ref for p in r.outputs), r.place, r.reversible)
        drawn.setdefault(sig, []).append(r)
    out = []
    for rs in drawn.values():
        ids = list(dict.fromkeys(e for r in rs for e in r.enzymes))
        if len(ids) > 1:
            names = " | ".join(clean(t.prot[e].name) if e in t.prot else t.name(e) for e in ids)
            out.append(f"- {_and([r.id.upper() for r in rs])}: {names}")
    return out


def describe(pw: Pathway) -> str:
    t = _Text(pw)
    all_steps = [r for r in pw.reactions if shown(r)]
    core = [r for r in all_steps if _solid(r)]
    route = _Route(t, core or all_steps)
    paths, ring, chosen = _main(route)
    ends = loose_ends(pw)
    glance = _glance(route, paths, ring, bool(core), ends)
    out = [f"## {clean(pw.name)} at a glance", "", glance]
    if paths:
        # each step is told once: the second route leaves out what it shares with the first
        rest = [x for x in paths[1] if x not in paths[0]] if len(paths) > 1 else []
        for keep in (0, 4, 3, 2, 1):  # the first that fits the word budget
            route.at = None
            said = route.tell(paths[0], keep=keep, ring=ring)
            other = route.tell(rest, keep=keep) if rest else []
            if len(t.uncounted(" ".join([glance] + said + other)).split()) < BUDGET:
                break
        out[2] = named(route, glance)  # job 276: after the budget, so the route is told as before
        if rest:
            shared = [x for x in paths[1] if x in paths[0]]
            other[0] = f"The second route: {other[0]}"
            other += [f"It shares {_spans(shared)} with the first route."] if shared else []
        cut = (len(said) + 1) // 2 if len(said) > 5 and not rest else len(said)  # one or two paragraphs
        out += ["", "## Follow it", "", " ".join(said[:cut]), "", " ".join(said[cut:] + other), ""] + route.branches(paths[0] + rest)
    stops = _stops(ends) if core else ["No step is confirmed, so no loose end is listed."]
    out += ["", "## Where it stops", ""] + (stops or ["Nothing to list."]) + _twins(t)
    if enzymes := _enzymes(t, all_steps):
        out += ["", "## Steps with several enzymes", ""] + enzymes
    if details := ([CHOSEN[chosen]] if chosen in CHOSEN else []) + _details(t, all_steps):
        out += ["", "## Details", ""] + details
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)) + "\n"


def to_html(text: str) -> str:  # only the marks describe() writes: headings, lists, paragraphs
    out = []
    for is_item, lines in itertools.groupby(text.splitlines(), key=lambda s: s.startswith("- ")):
        if is_item:
            out += ["<ul>"] + [f"<li>{html.escape(s[2:])}</li>" for s in lines] + ["</ul>"]
            continue
        for s in filter(None, lines):
            head = re.match(r"(#+) (.*)", s)
            tag, body = (f"h{len(head[1])}", head[2]) if head else ("p", s)
            out.append(f"<{tag}>{html.escape(body)}</{tag}>")
    return "\n".join(out)


def _section(text: str) -> str:
    return f'<section class="description" style="max-width:60em">\n{to_html(text)}\n</section>\n'


def write_description(pw: Pathway, run_dir: Path) -> None:
    """description.md, and on pathway.html (job 272) the glance and route above the pictures, the rest under them."""
    text = describe(pw)
    (run_dir / "description.md").write_text(text, encoding="utf-8")
    page = run_dir / "pathway.html"
    if page.exists():
        cut = re.search(r"(?m)^(### Branches and separate pieces|## Where it stops)$", text)  # the second is always there
        more = "Branches and where it stops" if "Branches" in cut[0] else "Where it stops"  # the headings below
        s = page.read_text(encoding="utf-8")
        top = _section(f"{text[:cut.start()]}{more}: see below{' the full map' * ('<svg' in s)}.")
        s = s.replace('<div class="scroll">', top + '<div class="scroll">', 1)  # the chain picture, else the map
        end = s.rfind("</body>")
        page.write_text(s[:end] + _section(text[cut.start():]) + s[end:], encoding="utf-8")
