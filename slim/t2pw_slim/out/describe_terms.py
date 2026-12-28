"""The words of description.md for one Pathway: names, main molecules, general carriers, step tags."""
from __future__ import annotations

import itertools
import re
from typing import Any

from ..llm.second_look import target_ids
from ..lookup.kegg_split import CARRIERS
from ..model import Pathway, Protein, Reaction, clean
from ..vendor.currency import CURRENCY, family, is_currency
from .onebox import _first_order
from .sbml import shown

# words that only say which of its two forms a carrier is in (reduced/oxidized, ferro/ferri, quinone/quinol, dithiol/disulfide)
FORM = re.compile(r"\b(reduced|oxidi[sz]ed|disulfide|dithiol)\b|ferr[oi](?=cyt)|(?<=quin)(?:one|ol)\b|[\W_]")


def _solid(r: Reaction) -> bool:
    return r.status != "possible" and r.scope != "neighbour"


def _and(words: list[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def _carriers(pw: Pathway) -> set[str]:
    """By KEGG id (kegg_split.CARRIERS), or by shape: taken in one form and given back in the other beside another change, or the
    tail of a currency molecule that is taken in (ATP, triphosphate)."""
    comp = {c.id: c for c in pw.compounds}
    found = {c.id for c in pw.compounds if c.kegg in CARRIERS}
    for r in pw.reactions:
        ins, outs = ([comp[p.ref] for p in side if p.ref in comp] for side in (r.inputs, r.outputs))
        for a, b in itertools.product(ins, outs):
            fam = family(a.name, chebi=a.chebi, kegg=a.kegg)
            tail = b.name.lower()
            if fam and tail.endswith("phosphate") and any(x.endswith(" " + tail) and family(x) == fam for x in CURRENCY):
                found.add(b.id)
            if a.id != b.id and len(ins) > 1 and len(outs) > 1 and FORM.sub("", a.name.lower()) == FORM.sub("", b.name.lower()):
                found |= {a.id, b.id}
    return found


def _spans(ids: list[str]) -> str:  # four or more numbers in a row become "R5 to R9"
    runs = [[x.upper() for _, x in g] for _, g in itertools.groupby(enumerate(ids), lambda p: int(p[1][1:]) - p[0])]
    return _and([w for r in runs for w in ([f"{r[0]} to {r[-1]}"] if len(r) > 3 else r)])


def _named(pw: Pathway, steps: dict[str, Reaction]) -> set[tuple[str, str | None]]:
    """(element, place) of every end of a regulation the map draws (out/drawing.py): onebox prints such an enzyme first."""
    places = {p.key for p in pw.places}
    drawn_at: dict[str, str | None] = {}
    for r in steps.values():
        for eid in [p.ref for p in r.inputs + r.outputs] + r.enzymes:
            drawn_at.setdefault(eid, r.place)
    for x in pw.transports:
        for eid in x.cargo:
            drawn_at.setdefault(eid, x.from_place)
    molecules = {x.id for x in pw.compounds} | {x.id for x in pw.proteins}
    found = []
    for g in pw.regulations:
        if g.target in steps:  # on a step: only the regulator is an element
            found.append((g.regulator, steps[g.target].place))
        elif g.target in molecules:
            found += [(g.regulator, drawn_at.get(g.regulator, drawn_at.get(g.target))),
                      (g.target, drawn_at.get(g.target, drawn_at.get(g.regulator)))]
    return {(e, at if at in places else None) for e, at in found}


class _Text:
    def __init__(self, pw: Pathway):
        self.pw, self.targets = pw, target_ids(pw)
        found = _carriers(pw)
        # a pathway about one still tells it, and so does one that turns it into what it is named for (FMN to FAD)
        source = {p.ref for r in pw.reactions if self.targets & {p.ref for p in r.outputs}
                  and not found & {p.ref for p in r.outputs} for p in r.inputs}
        self.carriers = found - self.targets - source
        self.comp = {c.id: c for c in pw.compounds}
        self.prot = {p.id: p for p in pw.proteins}
        self.places = {p.key: clean(p.name) for p in pw.places}
        self.steps = {r.id: r for r in pw.reactions if shown(r)}
        self.named = _named(pw, self.steps)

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

    def real(self, ids: list[str]) -> list[str]:  # without the carriers, unless nothing else is there
        return [i for i in ids if i not in self.carriers] or ids

    def link(self, parts: list[Any]) -> set[str]:
        """What joins two steps: the main molecules without carriers, and without currency ones unless nothing else is left."""
        free = {i for i in self.main(parts) if i not in self.carriers}
        return {i for i in free if i in self.targets or i not in self.comp or not self.currency(i)} or free

    def enzymes(self, r: Reaction) -> list[tuple[str, str]]:
        """(name, entry id) of the step's enzymes in the map's order (out/onebox.py), so text, chain picture and map lead with
        one: an enzyme a drawn regulation names, then a name before a number."""
        names = [(clean(self.prot[e].name.split(";")[0].strip()) if e in self.prot else e, e) for e in r.enzymes]
        here = r.place if r.place in self.places else None
        # a transport row of the chain picture is no step: the map does not box its transporters
        return sorted(names, key=lambda n: (r.id not in self.steps or (n[1], here) not in self.named, _first_order({"name": n[0]})[1]))

    def _number(self, p: Protein) -> list[str]:  # job 214: a name we looked up keeps its number beside it
        return [f"EC {x.accession}" for x in p.evidence if x.db == "ENZYME"][-1:]

    def _close(self, r: Reaction, words: list[str]) -> str:
        flags = [] if _solid(r) else ["dashed" if r.status == "possible" else "neighbour pathway"]
        return f"({', '.join(words + [r.id.upper()] + flags + ['both ways'] * bool(r.reversible))})"

    def tag(self, r: Reaction) -> str:
        """(enzyme name, its gene, step id), both of the entry the pictures lead with."""
        p = next((self.prot[e] for _, e in self.enzymes(r) if e in self.prot), None)
        name, gene = (clean(x.split(";")[0].strip()) if x else "" for x in ((p.name, p.gene) if p else ("", "")))
        words = [w for w in (name, "" if gene.casefold() == name.casefold() else gene) if w]
        number = self._number(p) if p else []
        return self._close(r, words + [n for n in number if n not in words] if words else [f"EC {e}" for e in r.ec][:1])

    def asked(self, r: Reaction) -> str:
        """The words of the route question (shortest gene or name). Cached answers hang on them: do not change."""
        said = [clean(x.split(";")[0].strip()) for e in r.enzymes if e in self.prot
                for x in (self.prot[e].gene, self.prot[e].name) if x]
        short = [x for x in said if x and not re.match(r"EC[ :]?\d", x)]
        numbers = {clean(p.name.split(";")[0].strip()): n for e in r.enzymes if (p := self.prot.get(e)) for n in self._number(p)}
        own = [x for x in short if x not in numbers]  # a gene or a name from a paper leads, not a shorter one we looked up
        words = [min(own or short, key=len)] if short else (said or [f"EC {e}" for e in r.ec])[:1]
        return self._close(r, words + [numbers[w] for w in words if w in numbers])

    def uncounted(self, text: str) -> str:
        """For the word budget: a looked-up name and its number count as the bare number did, so no step is grouped away for them."""
        for p in self.prot.values():
            name, gene = (clean((x or "").split(";")[0].strip()) for x in (p.name, p.gene))
            for n in self._number(p):
                text = text.replace(f"{name}, {gene}, {n}", f"{gene}, {n}").replace(f"{name}, {n}", n)
        return text

    def does(self, r: Reaction, carry: str) -> str:
        others = [i for i in self.main(r.inputs) if i != carry]
        how = f"joins {self.names(others)} to make" if others else "becomes"
        return f"{how} {self.names(self.main(r.outputs))} {self.tag(r)}"
