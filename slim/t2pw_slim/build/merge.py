"""Merge extracted steps into one Pathway. Only true duplicates join; nothing is ever deleted.

Rules (plan, stage 5):
1. Name key: casefold, Greek letters to words, drop spaces, hyphens, commas, a leading "the", a trailing "(s)",
   square brackets round the whole name.
2. LLM synonym pairs join two keys, and so do the name pairs from build/name_join.py (a trailing
   abbreviation, amino acid codes, one stereo prefix, one locant, a one-letter typo). The first spelling seen
   is the display name.
3. A name used as both a compound and a protein stays two elements, with an info note.
   (Replaces pwml/prefreeze_resolution.py:804-880, which stopped the catecholamine run.)
4. Two reactions with the same main inputs, main outputs and place are one step; enzymes, side molecules
   and evidence join, but not the molecules of two rival database records (``rivals``). Steps that differ in
   any main compound stay separate.
5. Places go through build/places.py.
"""
from __future__ import annotations

import re
from typing import Optional

from ..llm.schema import Extraction, Step
from ..model import Compound, Evidence, Participant, Pathway, Place, Protein, Reaction, Regulation, Transport
from ..vendor.currency import family, is_currency
from . import places as P

GREEK = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "ζ": "zeta", "η": "eta",
         "θ": "theta", "κ": "kappa", "λ": "lambda", "μ": "mu", "ω": "omega", "ψ": "psi", "σ": "sigma"}
MAX_QUOTE_WORDS = 40


def name_key(name: str) -> str:
    s = name.casefold().strip()
    for g, w in GREEK.items():
        s = s.replace(g, w)
    s = re.sub(r"^the\s+", "", s)
    s = re.sub(r"\(s\)$", "", s.strip())
    s = re.sub(r"^\[((?:[^\[\]]|\[[^\[\]]*\])*)\]$", r"\1", s)  # job 139: "[x]" is "x"; "[a]-[b]" and "[a]-b" stay as written
    s = re.sub(r"[\s\-,_]+", "", s)
    return s


def short_quote(q: str) -> str:
    words = q.split()
    return q.strip() if len(words) <= MAX_QUOTE_WORDS else " ".join(words[:MAX_QUOTE_WORDS]) + " ..."


class _Keys:
    """Union-find over name keys, so synonym pairs join."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, k: str) -> str:
        self.parent.setdefault(k, k)
        while self.parent[k] != k:
            self.parent[k] = self.parent[self.parent[k]]
            k = self.parent[k]
        return k

    def join(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


class Merger:
    def __init__(self, pw: Pathway, synonyms: list[tuple[str, str]]):
        self.pw = pw
        self._ctx: list[str] = []  # tissue or experiment names of the step being added (see place)
        self.keys = _Keys()
        for a, b in synonyms:
            self.keys.join(name_key(a), name_key(b))
        self.comp_by_key: dict[str, Compound] = {}
        self.prot_by_key: dict[str, Protein] = {}
        for c in pw.compounds:
            self.comp_by_key[self.keys.find(name_key(c.name))] = c
        for p in pw.proteins:
            self.prot_by_key[self.keys.find(name_key(p.name))] = p
        self.step_keys: set[str] = set()  # compound keys that steps use; merge() fills it before the regulations

    # ---- elements ----
    def compound(self, name: str, ev: Evidence) -> Compound:
        k = self.keys.find(name_key(name))
        c = self.comp_by_key.get(k)
        if c is None:
            c = Compound(id=self.pw.next_id("c"), name=name.strip(), side=is_currency(name))
            self.pw.compounds.append(c)
            self.comp_by_key[k] = c
            if k in self.prot_by_key:
                self.pw.note(c.id, "info", f'"{name}" is used both as a compound and as a protein; kept as two elements')
        elif name.strip() != c.name and name.strip() not in c.synonyms:
            c.synonyms.append(name.strip())
        _add_ev(c.evidence, ev)
        return c

    def protein(self, name: str, gene: Optional[str], ec: Optional[str], ev: Evidence) -> Protein:
        k = self.keys.find(name_key(name))
        p = self.prot_by_key.get(k)
        if p is None and gene:
            p = self.prot_by_key.get(self.keys.find(name_key(gene)))
        if p is None:
            p = Protein(id=self.pw.next_id("p"), name=name.strip())
            self.pw.proteins.append(p)
            self.prot_by_key[k] = p
            if k in self.comp_by_key:
                self.pw.note(p.id, "info", f'"{name}" is used both as a compound and as a protein; kept as two elements')
        if gene and not p.gene:
            p.gene = gene
            self.prot_by_key.setdefault(self.keys.find(name_key(gene)), p)
        if ec:
            for e in re.split(r"[;,/ ]+", ec):
                e = e.strip().removeprefix("EC").strip(" :")
                if re.fullmatch(r"\d+\.[\d\-]+\.[\d\-]+\.[\dn\-]+", e) and e not in p.ec:
                    p.ec.append(e)
        _add_ev(p.evidence, ev)
        return p

    def place(self, name: Optional[str], ev: Optional[Evidence], end: bool = False, peel: bool = True) -> Optional[str]:
        key = P.key_for(name, peel)
        if key is None:
            return None
        if P.is_context(name, end):  # a tissue, species or experiment: a place of kind tissue, never a step's place
            tp = self.pw.place(key)
            if tp is None:
                tp = Place(key=key, name=P.display(key, name or key), kind="tissue")
                self.pw.places.append(tp)
            if ev is not None:
                _add_ev(tp.evidence, ev)
            self._ctx.append((name or key).strip())
            return None
        pl = self.pw.place(key)
        if pl is None:
            pl = Place(key=key, name=P.display(key, name or key))
            self.pw.places.append(pl)
        if ev is not None:
            _add_ev(pl.evidence, ev)
        return key

    def _flush_context(self, eid: str) -> None:
        for n in dict.fromkeys(self._ctx):
            self.pw.note(eid, "info", f'Tissue or context stated by the paper: "{n}". It is not a compartment, so it '
                                      "makes no area in the drawing.")
        self._ctx = []

    # ---- steps ----
    def add_step(self, st: Step, ev: Optional[Evidence] = None) -> Optional[Reaction]:
        """``ev`` replaces the paper evidence made from the step (the KEGG frame, lookup/kegg.py, has no quote). Returns the reaction
        the step became or was joined into (job 31), None for a transport."""
        ev = ev or Evidence(kind="paper", paper=st.paper or None, quote=short_quote(st.quote) if st.quote else None)
        status = "possible" if st.certainty == "possible" else "stated"
        enz = [self.protein(e.name, e.gene, e.ec, ev).id for e in st.enzymes]
        if st.kind == "transport":
            cargo = [self.compound(n, ev).id for n in st.cargo]
            peel = not P.peeled_together(st.from_place, st.to_place)
            t = Transport(id=self.pw.next_id("t"), cargo=_uniq(cargo), from_place=self.place(st.from_place, ev, True, peel),
                          to_place=self.place(st.to_place, ev, True, peel), transporters=_uniq(enz), status=status, evidence=[ev],
                          scope=st.scope)
            dup = self._same_transport(t)
            self._flush_context(t.id if dup is None else dup.id)
            if dup is None:
                self.pw.transports.append(t)
            else:
                _join_list(dup.transporters, t.transporters)
                _add_ev(dup.evidence, ev)
                if status == "stated":
                    dup.status = "stated"
                if st.scope == "core":
                    dup.scope = "core"  # one copy read as part of the pathway is enough
            return
        ins = self._parts(st.inputs, ev)
        outs = self._parts(st.outputs, ev)
        r = Reaction(id=self.pw.next_id("r"), inputs=ins, outputs=outs, enzymes=_uniq(enz),
                     place=self.place(st.place, ev), reversible=st.reversible, status=status, evidence=[ev],
                     scope=st.scope)
        for e in st.enzymes:
            if e.ec and e.ec not in r.ec and re.fullmatch(r"\d+\.[\d\-]+\.[\d\-]+\.[\dn\-]+", e.ec.strip()):
                r.ec.append(e.ec.strip())
        dup = self._same_reaction(r)
        self._flush_context(r.id if dup is None else dup.id)
        if dup is None:
            self.pw.reactions.append(r)
            return r
        other = rivals(self.pw, dup, r)
        _join_list(dup.enzymes, followed(self.pw, dup, r) if other == "cofactor" else r.enzymes)
        _join_list(dup.ec, [] if other == "cofactor" else r.ec)
        for side_new, side_old in () if other else ((r.inputs, dup.inputs), (r.outputs, dup.outputs)):
            have = {p.ref: p for p in side_old}
            for p in side_new:
                if p.ref not in have:
                    side_old.append(p)  # a side molecule one copy named and the other did not
                elif have[p.ref].coef is None and p.coef is not None:
                    have[p.ref].coef = p.coef
        if dup.reversible is None:
            dup.reversible = r.reversible
        if status == "stated":
            dup.status = "stated"
        if st.scope == "core" or not dup.scope:
            dup.scope = st.scope
        _add_ev(dup.evidence, ev)
        return dup

    def _parts(self, parts, ev: Evidence) -> list[Participant]:
        out: list[Participant] = []
        seen: dict[str, Participant] = {}
        for p in parts:
            c = self.compound(p.name, ev)
            if c.id in seen:
                if seen[c.id].coef is None:
                    seen[c.id].coef = p.coef
                continue
            part = Participant(ref=c.id, coef=p.coef)
            seen[c.id] = part
            out.append(part)
        return out

    def _main(self, parts: list[Participant]) -> frozenset[str]:
        out = set()
        for p in parts:
            c = self.pw.compound(p.ref)
            if c is not None and not c.side:
                out.add(c.id)
        return frozenset(out)

    def _same_reaction(self, r: Reaction) -> Optional[Reaction]:
        mi, mo = self._main(r.inputs), self._main(r.outputs)
        if not mi and not mo:  # only side molecules: compare everything
            mi, mo = frozenset(p.ref for p in r.inputs), frozenset(p.ref for p in r.outputs)
        for old in self.pw.reactions:
            oi, oo = self._main(old.inputs), self._main(old.outputs)
            if not oi and not oo:
                oi, oo = frozenset(p.ref for p in old.inputs), frozenset(p.ref for p in old.outputs)
            if oi == mi and oo == mo and old.place == r.place:
                return old
        return None

    def _same_transport(self, t: Transport) -> Optional[Transport]:
        for old in self.pw.transports:
            if set(old.cargo) == set(t.cargo) and old.from_place == t.from_place and old.to_place == t.to_place:
                return old
        return None

    def add_regulation(self, regulator: str, target_enzyme: Optional[str], effect: str, quote: str,
                       paper: str, kind: str = "") -> None:
        ev = Evidence(kind="paper", paper=paper or None, quote=short_quote(quote) if quote else None)
        rk = self.keys.find(name_key(regulator))
        reg: Compound | Protein
        if rk in self.prot_by_key:
            reg = self.prot_by_key[rk]
        elif kind == "protein" and rk not in self.step_keys:  # a step already uses the name as a compound: keep it
            reg = self.protein(regulator, None, None, ev)
        else:
            reg = self.compound(regulator, ev)
            if kind == "protein":
                self.pw.note(reg.id, "warn", f'the paper reads "{regulator}" as a protein regulator, but a step uses '
                                             "the same name as a compound; kept as the compound")
            elif kind == "other":
                self.pw.note(reg.id, "warn", f'"{regulator}" is a condition, not a molecule or a protein; '
                                             "kept as a compound so the regulation is not lost")
        if isinstance(reg, Protein):
            _add_ev(reg.evidence, ev)
        target_id: Optional[str] = None
        if target_enzyme:
            prot = self.prot_by_key.get(self.keys.find(name_key(target_enzyme)))
            if prot is None:
                prot = self.protein(target_enzyme, None, None, ev)
            rx = [r for r in self.pw.reactions if prot.id in r.enzymes]
            target_id = rx[0].id if len(rx) == 1 else prot.id
        if target_id is None:
            self.pw.note(reg.id, "warn", f'"{regulator}" regulates something the paper does not name clearly; '
                                         f"kept without a target: {short_quote(quote)}")
            return
        for g in self.pw.regulations:
            if g.regulator == reg.id and g.target == target_id and g.effect == effect:
                _add_ev(g.evidence, ev)
                return
        self.pw.regulations.append(Regulation(id=self.pw.next_id("g"), regulator=reg.id, target=target_id,
                                              effect=effect, evidence=[ev]))  # type: ignore[arg-type]


def _reg_kind(ks: set[str]) -> str:
    """One kind for all mentions of a regulator: a protein unless some mention calls it a compound."""
    if "protein" in ks and "compound" not in ks:
        return "protein"
    if "other" in ks and "protein" not in ks and "compound" not in ks:
        return "other"
    return "compound" if "compound" in ks else ""


def merge(pw: Pathway, ex: Extraction) -> Pathway:
    from .name_join import pairs  # imported here: name_join uses name_key from this module
    joins = pairs([p.name for st in ex.steps for p in st.inputs + st.outputs] + [c for st in ex.steps for c in st.cargo])
    m = Merger(pw, list(ex.synonyms) + [(a, b) for a, b, _ in joins])
    pw.run["name_joins"] = [[a, b, rule] for a, b, rule in joins]
    for a, b, rule in joins:
        pw.note("pathway", "info", f'"{a}" and "{b}" were joined as one compound ({rule}).')
    for st in ex.steps:
        m.add_step(st)
    m.step_keys = set(m.comp_by_key)
    kinds: dict[str, set[str]] = {}  # every mention decides together, so the order of the regulations does not
    for rg in ex.regulations:
        kinds.setdefault(m.keys.find(name_key(rg.regulator)), set()).add(rg.kind)
    for rg in ex.regulations:
        m.add_regulation(rg.regulator, rg.target_enzyme, rg.effect, rg.quote, rg.paper,
                         _reg_kind(kinds[m.keys.find(name_key(rg.regulator))]))
    if ex.organism_in_text and ex.organism_in_text.casefold() != pw.organism.casefold():
        pw.note("pathway", "info", f'The paper names the organism as "{ex.organism_in_text}"; '
                                   f'the run uses "{pw.organism}".')
    return pw


def rivals(pw: Pathway, old: Reaction, new: Reaction) -> str:
    """Two database records of one step, each with a molecule the other lacks (ATP or GTP, NADH or NADPH; water and H+ do not count):
    two ways to run it, so their molecules are never added together. "" when they are not two such records; "cofactor" when each has a
    side molecule the other lacks (the enzyme then differs too); else "other" (one electron source written two ways)."""
    a, b = ({(s, p.ref): f for s, ps in (("in", r.inputs), ("out", r.outputs)) for p in ps
             if (c := pw.compound(p.ref)) and (f := family(c.name, c.chebi, c.kegg)) not in ("h+", "h2o")} for r in (old, new))
    if not (all(e.kind == "db" for e in old.evidence + new.evidence) and a.keys() - b.keys() and b.keys() - a.keys()):
        return ""
    return "cofactor" if all(any(m[k] for k in m.keys() - o.keys()) for m, o in ((a, b), (b, a))) else "other"


def followed(pw: Pathway, keep: Reaction, drop: Reaction) -> list[str]:
    """Job 130: the enzymes of a record with other side molecules (``rivals``: "cofactor") that the step still takes: those a paper names. Its own enzymes and EC
    numbers belong to the molecules that were left out; a note names them."""
    named = [e for e in drop.enzymes if (p := pw.protein(e)) and any(v.kind == "paper" for v in p.evidence)]
    left = [p.name for e in drop.enzymes if e not in keep.enzymes + named and (p := pw.protein(e))]
    if left:
        pw.note(keep.id, "info", f"Enzyme of the other database record, whose molecules are not on this step: {', '.join(left)}.")
    return named


def _uniq(ids: list[str]) -> list[str]:
    out: list[str] = []
    for i in ids:
        if i not in out:
            out.append(i)
    return out


def _join_list(old: list, new: list) -> None:
    for x in new:
        if x not in old:
            old.append(x)


def _add_ev(lst: list[Evidence], ev: Evidence) -> None:
    if ev not in lst:
        lst.append(ev)
