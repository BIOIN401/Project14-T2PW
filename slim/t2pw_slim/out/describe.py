"""description.md and the top of pathway.html, written by code from the Pathway, so it names nothing else: at a glance, follow
it (main route as prose, then branches), where it stops (``loose_ends``, also data), details (step ids). The route runs over
the solid core steps; with none, over the others, each said to be dashed or neighbour."""
from __future__ import annotations

import copy
import html
import itertools
import re
from pathlib import Path
from typing import Any

from ..llm.second_look import gaps, target_ids
from ..model import Pathway, Reaction, clean
from ..vendor.currency import is_currency
from .sbml import shown

BUDGET = 200  # words of the glance and the main route together; a longer route has its middle named as a group
# chain length roots of chemical names (general nomenclature): two names that differ only in these are "the same kind"
CHAIN = re.compile(r"(?:hexacos|tetracos|docos|eicos|icos|nonadec|octadec|heptadec|hexadec|pentadec|tetradec|tridec|dodec|undec|dec|"
                   r"palmit|stear|myrist|laur|non|oct|hept|hex|pent|butyr|but|prop)(?:an)?")
IDS = ("chebi", "kegg", "hmdb", "pubchem", "inchikey")


def _solid(r: Reaction) -> bool:
    return r.status != "possible" and r.scope == "core"


def _and(words: list[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def _spans(ids: list[str]) -> str:  # four or more numbers in a row become "R5 to R9"
    runs = [[x.upper() for _, x in g] for _, g in itertools.groupby(enumerate(ids), lambda p: int(p[1][1:]) - p[0])]
    return _and([w for r in runs for w in ([f"{r[0]} to {r[-1]}"] if len(r) > 3 else r)])


class _Text:
    """The names, main molecules and places of one Pathway."""

    def __init__(self, pw: Pathway):
        self.pw, self.targets = pw, target_ids(pw)
        self.comp = {c.id: c for c in pw.compounds}
        self.prot = {p.id: p for p in pw.proteins}
        self.places = {p.key: clean(p.name) for p in pw.places}

    def name(self, cid: str) -> str:
        return clean(self.comp[cid].name if cid in self.comp else cid)

    def names(self, ids) -> str:
        return _and([self.name(i) for i in ids])

    def place(self, key: str | None) -> str:
        return self.places.get(key, key) if key else "a place not known"

    def currency(self, cid: str) -> bool:
        return is_currency(self.comp[cid].name, chebi=self.comp[cid].chebi, kegg=self.comp[cid].kegg)

    def main(self, parts: list[Any]) -> list[str]:
        """What a sentence names: the participants that are not side molecules (all of them when every one is)."""
        ids = list(dict.fromkeys(p.ref for p in parts))
        return [i for i in ids if not (i in self.comp and self.comp[i].side)] or ids

    def link(self, parts: list[Any]) -> set[str]:
        """What joins two steps: the main molecules without the currency ones, unless nothing else is left."""
        m = self.main(parts)
        return {i for i in m if i in self.targets or not self.currency(i)} or set(m)

    def tag(self, r: Reaction) -> str:
        """(short enzyme name, step id): the shortest gene or name that is not an EC number, else an EC number."""
        said = [clean(x.split(";")[0].strip()) for e in r.enzymes if e in self.prot
                for x in (self.prot[e].gene, self.prot[e].name) if x]
        short = [x for x in said if x and not re.match(r"EC[ :]?\d", x)]
        words = [min(short, key=len)] if short else (said or [f"EC {e}" for e in r.ec])[:1]
        flags = [] if _solid(r) else ["dashed" if r.status == "possible" else "neighbour pathway"]
        return f"({', '.join(words + [r.id.upper()] + flags + ['both ways'] * bool(r.reversible))})"

    def does(self, r: Reaction, carry: str) -> str:
        """The verb phrase of a step whose subject is ``carry``."""
        others = [i for i in self.main(r.inputs) if i != carry]
        how = f"joins {self.names(others)} to make" if others else "becomes"
        return f"{how} {self.names(self.main(r.outputs))} {self.tag(r)}"


class _Route:
    """The steps as a graph, and sentences for chains of them. ``at``: the place last said (said again when it changes)."""

    def __init__(self, t: _Text, steps: list[Reaction]):
        self.t, self.at, self.by = t, None, {r.id: r for r in steps}
        self.ins = {r.id: t.link(r.inputs) for r in steps}
        self.outs = {r.id: t.link(r.outputs) for r in steps}
        # b follows a when it uses what a makes, unless b only turns it straight back
        self.nxt = {a: [b for b in self.by if b != a and self.outs[a] & self.ins[b] and not self.outs[b] <= self.ins[a]]
                    for a in self.by}
        self.prev = {a: [b for b in self.by if a in self.nxt[b]] for a in self.by}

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
            joined = [g for g in groups if g & mols]
            groups = [g for g in groups if not g & mols] + [mols.union(*joined)]
        return len(groups)

    def carried(self, a: str, b: str) -> str | None:
        both = self.outs[a] & self.ins[b]
        return next((i for i in self.t.main(self.by[a].outputs) if i in both), None)

    def where(self, r: Reaction) -> str:
        if not r.place or r.place == self.at:
            return ""
        self.at = r.place
        return f"In {self.t.place(r.place)}, "

    def chain(self, path: list[str], carry: str | None = None, lead: str = "then") -> list[str]:
        t, out, n, prev = self.t, [], 0, None
        for x in path:
            r = self.by[x]
            if prev:
                carry, lead = self.carried(prev, x), "then"
            place, ins = self.where(r), t.main(r.inputs)
            if carry not in ins:
                out.append(f"{place}{t.names(ins)} {'make' if len(ins) > 1 else 'becomes'} "
                           f"{t.names(t.main(r.outputs))} {t.tag(r)}")
                n = 1
            elif prev and not place and n < 3 and t.main(self.by[prev].outputs) == [carry]:
                out[-1] += f", which {t.does(r, carry)}"
                n += 1
            else:
                out.append(f"{place}{t.name(carry)} {lead} {t.does(r, carry)}")
                n = 1
            prev = x
        return [o + "." for o in out]

    def tell(self, path: list[str], carry: str | None = None, lead: str = "then", keep: int = 0) -> list[str]:
        """A path as sentences. A repeating chain is told once; with ``keep`` only that many steps at each end are told
        and the middle is one named group. Ends with a sentence on the loop it closes, if any."""
        t = self.t
        i, p, n = _rounds([_kind(t, self.by[x]) for x in path])
        a, b = (keep, len(path) - keep) if keep and len(path) > 2 * keep else (i + p, i + p * n) if n else (len(path),) * 2
        out = self.chain(path[:a], carry, lead)
        if mid := path[a:b]:
            last = self.carried(mid[-1], path[b]) if b < len(path) else None
            reach = t.name(last) if last else t.names(t.main(self.by[mid[-1]].outputs))
            group = _spans(mid) + ("" if all(_solid(self.by[x]) for x in mid) else ", not all confirmed")
            out.append(f"{len(mid)} more step{'s' * (len(mid) > 1)} ({group}) then lead to {reach}." if keep else
                       f"The same round of steps repeats {n - 1} more times on chains of other lengths ({group}), "
                       f"reaching {reach}.")
            out += self.chain(path[b:], last) if path[b:] else []
        loops = [(b - a, a, b) for a in range(len(path)) for b in range(a + 2, len(path))
                 if self.outs[path[b]] & self.ins[path[a]]]
        if loops:
            _, a, b = max(loops)
            back = t.names(sorted(self.outs[path[b]] & self.ins[path[a]]))
            out.append(f"That closes a loop, because {back} is used again (made by {path[b].upper()}, "
                       f"used by {path[a].upper()}).")
        return out

    def branches(self, told: list[str]) -> list[str]:
        """Every step off the main route once: chains as paragraphs, single steps one line per molecule they hang on."""
        t, by, ins, outs = self.t, self.by, self.ins, self.outs
        left = [x for x in by if x not in told]
        singles: dict[tuple, list[Reaction]] = {}
        chains: list[str] = []
        alone: list[str] = []
        while left:
            made, used = (set().union(*(side[a] for a in told)) for side in (outs, ins))
            # how a step hangs on what was told: after it, before it, or beside it
            hit, where, m = next(((x, where, sorted(side[x] & seen)[0]) for where, side, seen in
                                  (("after", ins, made), ("into", outs, used), ("also", ins, used), ("twin", outs, made))
                                  for x in left if side[x] & seen), (None, None, None))
            back, lead = where in ("into", "twin"), "also" if m in used else "then"
            path = (self.longest(left, [hit], self.prev if back else self.nxt)[::-1 if back else 1] if hit else
                    self.main_path(left))  # no link: a separate piece starts
            if len(path) == 1 and hit:
                singles.setdefault((back, m, by[hit].place, "" if where == "into" else lead), []).append(by[hit])
            elif len(path) == 1:
                alone.append(f"- {self.chain(path)[0]}")
            else:
                said = self.tell(path, None if back else m, lead)
                if hit is None:
                    said[0] = f"A separate piece: {said[0]}"
                elif back:
                    said[0] = f"{'Feeding in at' if where == 'into' else 'Another way to'} {t.name(m)}: {said[0]}"
                chains += [" ".join(said), ""]
            told = told + path
            left = [x for x in left if x not in path]
        lines = []
        for (back, m, _, lead), rs in singles.items():
            place = self.where(rs[0])
            if back:
                # every input, side ones too: "dADP is made from Thioredoxin" alone would be false
                froms = "; ".join(f"from {t.names(dict.fromkeys(p.ref for p in r.inputs))} {t.tag(r)}" for r in rs)
                lines.append(f"- {place}{t.name(m)} is {'also ' * bool(lead)}made {froms}.")
            else:
                lines.append(f"- {place}{t.name(m)} {lead} {'; and '.join(t.does(r, m) for r in rs)}.")
        out = chains + lines + alone
        return ["### Branches and separate pieces", ""] + out if out else []


def _kind(t: _Text, r: Reaction) -> tuple:
    def bare(cid: str) -> str:  # the name without its chain length
        s = t.name(cid).casefold().replace("[acp]", "[acyl-carrier protein]").replace("butyryl", "butanoyl")
        return CHAIN.sub("#", re.sub(r"\([^)]*\)|\b(cis|trans)\b|[\d,'-]", "", s))
    return tuple(tuple(sorted(map(bare, t.main(side)))) for side in (r.inputs, r.outputs))


def _rounds(kinds: list[tuple]) -> tuple[int, int, int]:
    """(first step, steps in a round, rounds) of the longest run of three or more rounds, or (0, 0, 0)."""
    best = (0, 0, 0)
    for p in range(1, 9):
        i = 0
        while i + p < len(kinds):
            j = i
            while j + p < len(kinds) and kinds[j] == kinds[j + p]:
                j += 1
            n = (j - i + p) // p
            if n >= 3 and n * p > best[1] * best[2] and all("#" in str(k) for k in kinds[i:i + p]):
                best = (i, p, n)
            i = j + 1
    return best


def loose_ends(pw: Pathway) -> list[dict]:
    """Main molecules a solid core step uses and none makes, or the reverse (second_look.gaps on the drawn steps), as {compound,
    name, side: unmade|unused, kind: continues|carrier|start|end|unknown, at: solid steps, by: dashed or neighbour steps}."""
    t = _Text(pw)
    q = copy.copy(pw)
    q.reactions = [r for r in pw.reactions if shown(r)]
    core = [r for r in q.reactions if _solid(r)]
    if not core:
        return []
    route = _Route(t, core)
    path = route.main_path(list(route.by))
    start = {p.ref for p in route.by[path[0]].inputs} | t.targets
    building = re.search(r"(?i)synthesis", pw.name)  # then only the molecule it is named for is an end
    end = t.targets if building else t.targets | {p.ref for p in route.by[path[-1]].outputs}
    found = []
    for side, ids in zip(("unmade", "unused"), gaps(q, all_ends=True)):
        have, want = ("inputs", "outputs") if side == "unmade" else ("outputs", "inputs")
        for cid in ids:
            on = [r.id for r in q.reactions if not _solid(r) and any(
                p.ref == cid for p in getattr(r, want) + (getattr(r, have) if r.reversible else []))]
            kind = ("continues" if on else "carrier" if t.currency(cid) or pw.protein_named(t.comp[cid]) else
                    "start" if side == "unmade" and cid in start else "end" if side == "unused" and cid in end else "unknown")
            found.append({"compound": cid, "name": t.name(cid), "side": side, "kind": kind,
                          "at": [r.id for r in core if any(p.ref == cid for p in getattr(r, have))], "by": on})
    return found


def _glance(route: _Route, path: list[str], confirmed: bool, ends: list[dict]) -> str:
    t = route.t
    name, organism = clean(t.pw.name), clean(t.pw.organism)
    if not path:
        return f"We built no step for {name} in {organism}."
    by, ins, outs = route.by, route.ins, route.outs
    first, last = t.main(by[path[0]].inputs), t.main(by[path[-1]].outputs)
    loop = len(path) > 2 and bool(outs[path[-1]] & ins[path[0]])
    links = list(dict.fromkeys(m for a, b in zip(path, path[1:]) if (m := route.carried(a, b)) and m not in first + last))
    through = links if len(links) <= 3 else [links[k * (len(links) - 1) // 2] for k in range(3)]
    if goal := next((m for m in links if m in t.targets and m not in through), None):
        through = [m for m in links if m in through[:2] + [goal]]
    parts = [f"starts from {t.names(first)}"] + ([f"passes through {t.names(through)}"] if through else [])
    parts += [] if loop else [f"ends in {t.names(last)}"]
    how = ("" if confirmed else "has no confirmed step; its longest unconfirmed route ") + "goes round a loop that " * loop
    places = list(dict.fromkeys(t.place(by[x].place) for x in path if by[x].place))
    where = f" It runs in {_and(places[:3])}{' and elsewhere' * (len(places) > 3)}." if places else ""
    n = route.pieces()
    missed = sorted(t.targets - set().union(*outs.values()))
    on_route = set().union(*(ins[x] | outs[x] for x in path))
    stops = [e for e in ends if e["kind"] == "unknown"]
    if not confirmed:
        stop = "nothing in it is confirmed"
    elif missed and re.search(r"(?i)synthesis", t.pw.name):
        stop = f"no confirmed step makes {t.names(missed)}"
    elif stops:  # on the main route first, then where the route ends, then the one most steps touch
        e = max(stops, key=lambda e: (e["compound"] in on_route, path[-1] in e["at"], len(e["at"])))
        stop = (f"the main place it stops is {e['name']}: " +
                ("what happens to it next is not known" if e["side"] == "unused" else "what makes it is not known"))
    else:
        on = next((e["name"] for e in ends if e["kind"] == "continues"), None)
        stop = f"it goes on only through unconfirmed or neighbour steps at {on}" if on else "nothing is left unexplained"
    state = "It is whole" if n == 1 else f"It is in {n} separate pieces"
    return f"{name} in {organism} {how}{_and(parts)}.{where} {state}, and {stop}."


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
            out.append(f"- The file holds {x} twice, as two molecules." if x == y else
                       f"- The file holds what looks like one molecule under two names, {x} and {y}.")
    return out


def _end_line(e: dict, by: dict) -> str:
    x, made = e["name"], e["side"] == "unused"
    if e["kind"] == "continues":
        steps = "a neighbour step" if all(by[i].status != "possible" for i in e["by"]) else "unconfirmed steps"
        return f"- {x} {'goes on' if made else 'comes'} only {'in' if made else 'from'} {steps} ({_spans(e['by'])})."
    at = _spans(e["at"])
    if e["kind"] == "unknown":
        return f"- We do not know what {'happens to' if made else 'makes'} {x} ({at})."
    word = {"carrier": "a carrier or common molecule", "start": "where it starts", "end": "an end product"}[e["kind"]]
    return f"- {x} is {word} ({at})."


def _details(t: _Text, steps: list[Reaction]) -> list[str]:
    unsure = {n.about for n in t.pw.notes if "They are not one known compartment" in n.text}
    groups = (("Dashed, not confirmed", [r for r in steps if r.status == "possible"]),
              ("From a neighbour pathway", [r for r in steps if r.status != "possible" and r.scope != "core"]),
              ("In the file but not drawn, because no compound changes",
               [r for r in t.pw.reactions if not shown(r) and not r.summary_of]),
              ("Place inferred, not stated", [r for r in steps if r.place and r.place_inferred]),
              ("Place recorded but not chosen", [r for r in steps if not r.place and r.id in unsure]),
              ("Place not known", [r for r in steps if not r.place and r.id not in unsure]))
    out = [f"- {head}: {_spans([r.id for r in rs])}." for head, rs in groups if rs]
    for x in t.pw.transports:
        way = (f"from {t.place(x.from_place)} to {t.place(x.to_place)}" if x.from_place or x.to_place else
               "between places not known")
        tag = " (dashed)" if x.status == "possible" else " (neighbour pathway)" if x.scope == "neighbour" else ""
        out.append(f"- {x.id.upper()}{tag} moves {t.names(x.cargo)} {way}.")
    return out


def describe(pw: Pathway) -> str:
    t = _Text(pw)
    all_steps = [r for r in pw.reactions if shown(r)]
    core = [r for r in all_steps if _solid(r)]
    route = _Route(t, core or all_steps)
    path = route.main_path(list(route.by)) if route.by else []
    ends = sorted(loose_ends(pw), key=lambda e: ["unknown", "continues", "start", "end", "carrier"].index(e["kind"]))
    glance = _glance(route, path, bool(core), ends)
    out = [f"## {clean(pw.name)} at a glance", "", glance]
    if path:
        for keep in (0, 4, 3, 2, 1):  # the first that fits the word budget
            route.at = None
            said = route.tell(path, keep=keep)
            if len(" ".join([glance] + said).split()) < BUDGET:
                break
        cut = (len(said) + 1) // 2 if len(said) > 5 else len(said)  # one or two paragraphs
        out += ["", "## Follow it", "", " ".join(said[:cut]), "", " ".join(said[cut:]), ""] + route.branches(path)
    by = {r.id: r for r in all_steps}
    stops = ([_end_line(e, by) for e in ends] or ["Every main molecule is both made and used."] if core else
             ["No step is confirmed, so no loose end is listed."])
    out += ["", "## Where it stops", ""] + stops + _twins(t)
    if details := _details(t, all_steps):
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


def write_description(pw: Pathway, run_dir: Path) -> None:
    text = describe(pw)
    (run_dir / "description.md").write_text(text, encoding="utf-8")
    page = run_dir / "pathway.html"
    if page.exists():
        body = f'<section class="description" style="max-width:60em">\n{to_html(text)}\n</section>\n'
        s = page.read_text(encoding="utf-8")
        page.write_text(s.replace('<div class="scroll">', body + '<div class="scroll">', 1), encoding="utf-8")
