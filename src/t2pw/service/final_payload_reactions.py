"""OQ-40: anchor every reaction to a Rhea record and complete it with what the record has and the paper did not state.

Decision D-OQ1: participants the paper does not state (cofactors, by-products, stoichiometry) MAY be added when they come from a
curated database record, each labelled with its source and accession. An LLM never writes an equation: it may only choose among the
Rhea records listed to it, and "none" is always an allowed answer. A wrong anchor puts false chemistry into the output with a
database's authority behind it, so when in doubt the reaction is NOT anchored and is left exactly as the paper states it.

One stage of ``final_payload_stages.STAGES``: ``anchor_reactions(payload, ctx) -> report``. It is OFF unless the environment has
``T2PW_RHEA_ANCHORING=1`` (review 1 of OQ-40: a participant added to an existing compound row cannot yet be told from a stated one by
the drawing and the SBML writer; switch it on in the kit and the server environment once OQ-60 / OQ-70 show the label). For each reaction:

0. A reaction whose step has no evidence for its direction is not anchored (``direction_not_evidenced``): the L8 flags
   ``no_evidence``, ``evidence_is_pathway_name``, ``evidence_is_article_header``, ``evidence_names_no_participant`` and
   ``evidence_not_in_paper`` (``final_payload_evidence``), or no evidence quote at all.
1. Main participants = its stated inputs / outputs that are not side molecules (``vision.currency``: ATP, water, H+, CoA ...).
2. Candidates from Rhea (JSON search), in this order, the first tier that has a fitting record decides: the accessions of the
   reaction's enzymes (``uniprot:``); their EC numbers (``ec:``); only when NO enzyme of the reaction has an identifier: a ChEBI
   pair (``chebi:A chebi:B``, Rhea expands each id to its conjugate acids / bases / tautomers), then free text of the enzyme name.
3. A candidate anchors the reaction only if EVERY main input matches a participant of one side and EVERY main output one of the other
   (``same_molecule``), no stated participant sits on the wrong side, the equation is a plain approved, non-transport, integer
   -coefficient record, and the enzyme fits: the candidate came from the enzyme's own accession or EC, or no enzyme has an identifier
   and exactly one candidate fits. A specific record must also balance by the ChEBI formulas (all participants having one).
3b. "Exactly one fitting record" is evidence only when the list is the whole list: if any query of the tiers looked at went unanswered
   or came back cut at its ``limit`` (the pair and text queries pass one; uniprot and ec queries do not, and Rhea then sends every
   record), the reaction is not anchored (``candidates_incomplete``).
4. More than one fitting candidate: only when ``ctx["offline"]`` is false and ``_llm_gate`` allows, ask the model to choose one of the
   listed ids or "none". Otherwise: not anchored, the candidates are recorded.
5. An anchor writes ``reaction["completion"]`` (shape in ``completion_shape`` below), adds the participants the paper did not state to
   ``inputs`` / ``outputs`` (an existing compound row is reused, a new one is a compound row labelled database / Rhea / accession,
   placed in the reaction's own state) and appends a lineage entry (a reaction with no lineage first gets the entry its evidence quote
   gave it implicitly, so it stays "paper" in ``vision.payload.row_provenance`` and in the paper-only view). A failure after the first
   write puts the reaction, the compound rows and the locations back as they were. Nothing the paper stated is removed or renamed; a stated
   participant the record lacks stays and is listed under ``completion.paper_only``. Coefficients live in ``completion`` only.
6. Generic record (class placeholders such as "an alcohol", or Rhea components such as a reduced ferredoxin): ``source`` is
   ``rhea_generic``, a stated main may match a placeholder through ChEBI's "is a" ancestry, and only the concrete small molecules
   are added; the placeholders left out are listed.
7. No anchor is a normal result: ``completion = {"source": "none", "reason": ..., "candidates": [...]}``, nothing else changes.

Fail-safe rules: with no fetcher, a spent budget and nothing cached, the payload is byte-identical (no ``completion`` is written
when no Rhea lookup was answered); a reaction already carrying a ``rhea`` / ``rhea_generic`` completion is left alone (idempotent,
also on a replay of a saved final_mapped.json, where names are canonical); direction is always the paper's; transports are not
anchored; spontaneous reactions are not anchored. This module makes no LLM call unless the gate allows and a candidate list has
more than one fitting record.
"""
from __future__ import annotations

import copy
import datetime
import hashlib
import json
import os
import re
import unicodedata
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from t2pw.clean_model.fill import sources as S
from t2pw.clean_model.fill.cache import Cache, request_key
from t2pw.pipeline import lineage as LIN
from t2pw.vision import currency as CUR

STAGE_NAME = "reaction_anchoring"
SWITCH = "T2PW_RHEA_ANCHORING"   # OFF in code: set to 1 / true / yes / on once the drawing and the SBML show which participants a database added (OQ-60 / OQ-70)
SOURCE_SPECIFIC, SOURCE_GENERIC, SOURCE_NONE = "rhea", "rhea_generic", "none"
RHEA_URI = "https://www.rhea-db.org/rhea/{}"
FAMILY_DEPTH, FAMILY_MAX = 6, 25      # conjugate acid / base / tautomer hops from one ChEBI id, and the most ids kept
ANCESTOR_DEPTH, ANCESTOR_MAX = 6, 80  # "is a" hops when a stated main is matched to a class placeholder
NAME_IDS_MAX = 6                      # an exact name that fits more ChEBI entries than this is too ambiguous to use
PAIR_QUERIES_MAX = 4
MAX_CANDIDATES_RECORDED = 8
ENZYME_QUERIES_MAX = 8  # accession / EC queries asked for ONE enzyme that no record vouches for yet
MODEL_CHOICES_MAX = 6                 # more fitting records than this: not anchored, the model is not asked
PROMPT_ID = "oq40-anchor-choice-v1"

completion_shape = """reaction["completion"] = {
  "source": "rhea" | "rhea_generic" | "none",
  # source != "none":
  "rhea_id": "RHEA:14781", "rhea_uri": "https://www.rhea-db.org/rhea/14781", "ec": "6.2.1.14" | null,
  "equation": "<exactly as Rhea prints it>", "orientation": "as_written" (paper's substrate side is Rhea's left) | "reversed",
  "via": "uniprot" | "ec" | "chebi_pair" | "text", "via_query": "uniprot:Q6GE10", "chosen_by": "only_fitting_record" | "model",
  "retrieved": "<date of the Rhea answer>",
  "participants": [{"side": "input" | "output", "name": "<as Rhea prints it>", "chebi_id": "CHEBI:30616" | null, "rhea_component": "rhea-comp:10001" | null,
                    "coefficient": 1, "stated_by_paper": bool, "matched_by": "chebi_id" | "chebi_family" | "generic_parent" | "name" |
                    "currency_family" | "chebi_class" | null, "payload_name": "<the name used in inputs/outputs>" | null,
                    "added": bool, "placeholder": bool}, ...],   # Rhea's order, inputs first
  "paper_only": [{"side": ..., "name": ...}],                 # stated by the paper, not in the record: kept, never removed
  "placeholders_not_added": [{"side": ..., "name": ..., "reason": ...}],   # generic only
  "balance": "balanced" | "not_checked: <why>",
  # source == "none":
  "reason": "<code>", "detail": "<text>", "candidates": [{"rhea_id": ..., "equation": ..., "via": ...}]
}"""

_TAG = re.compile(r"<[^>]+>")
_CHARGE_TAIL = re.compile(r"\(\d*[+\-−]\)$")
_GREEK = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ω": "omega"}
_UNIPROT_AC = re.compile(r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})$")
_EC = re.compile(r"^\d+\.\d+\.\d+\.\d+$")
_FORMULA = re.compile(r"[A-Z][a-z]?\d*")
_MIN_NAME = 3  # a normalised name shorter than this is never evidence of identity ("pi", "h", "r")


# ---- names and ids -------------------------------------------------------------------------------------------------------

def _nk(name: Any) -> str:
    """One normal form for a molecule name: no markup, case, charge tail "(4-)", punctuation, greek letters."""
    s = unicodedata.normalize("NFKC", _TAG.sub("", str(name or ""))).casefold().replace("−", "-")
    for g, w in _GREEK.items():
        s = s.replace(g, w)
    return re.sub(r"[^a-z0-9]", "", _CHARGE_TAIL.sub("", s.strip()))


def _spell(name: Any) -> str:
    k = _nk(name)
    for a, b in _SPELLING:
        k = k.replace(a, b)
    return k


def _digits(x: Any) -> str:
    return re.sub(r"\D", "", str(x if x is not None else ""))


def _as_list(x: Any) -> list:
    return [] if x is None else (list(x) if isinstance(x, (list, tuple, set, frozenset)) else [x])


def _descriptor(x: Any) -> Tuple[Set[str], Set[str]]:
    """(ChEBI ids as digit strings, normalised names) of a string ("CHEBI:15422" or a name), an int id, or a dict with
    ``ids`` / ``chebi`` and ``names`` / ``name``."""
    if isinstance(x, dict):
        ids = {_digits(i) for i in _as_list(x.get("ids", x.get("chebi")))} - {""}
        names = {_nk(n) for n in _as_list(x.get("names", x.get("name")))}
    elif isinstance(x, int):
        ids, names = {str(x)}, set()
    else:
        m = re.fullmatch(r"\s*(?i:chebi):\s*(\d+)\s*", str(x))
        ids, names = ({m.group(1)}, set()) if m else (set(), {_nk(x)})
    return ids, {n for n in names if len(n) >= _MIN_NAME}


def _same_skeleton(skeleton: Any, xs: Any, ys: Any) -> bool:
    """Some id of ``xs`` and some id of ``ys`` have the same, known, non-empty heavy-atom skeleton."""
    return any(bool(k) and k == skeleton(j) for k in (skeleton(i) for i in xs) for j in ys)


def same_molecule(a: Any, b: Any, family: Any = None, parents: Any = None, skeleton: Any = None) -> Optional[str]:
    """THE identity function of the stage (``_Run._match`` calls it; OQ-41 and the scorer lean on it). Why ``a`` and ``b`` are one
    molecule, or None. Each is a name, a ChEBI id ("CHEBI:15422", 15422) or a dict ``{"ids": [...], "names": [...], "cur": <currency
    family or None>}``. The answer is the first that holds:

    * ``"currency_family"``: a dict carries ``cur`` (a side molecule such as ATP, water, NADH): two side molecules are one only when
      their ``cur`` is the same, and a side molecule never matches a main molecule.
    * ``"chebi_id"``: an id in common.
    * ``"chebi_family"``: ids joined through ``family`` (a callable id -> iterable of ids: the id's conjugate acids, bases and
      tautomers; the id itself may be left out). Without it, ids are compared as they stand.
    * ``"generic_parent"`` (needs ``parents`` and ``skeleton``): one id is a direct ChEBI "is a" parent of the other's family AND they
      have the same heavy-atom skeleton (``skeleton``: id -> hashable or None): "arginine" and "L-arginine"; a class ("amino acid") never
      matches a molecule. ``parents``: a callable iterable-of-ids -> set of the ids' parents.
    * ``"name"``: a normalised name or synonym in common (case, markup, hyphens, spaces, a charge tail "(4-)" and greek letters do not
      matter; names under 3 characters never count). With ``skeleton`` given a name is not enough: both sides need ids and one pair
      must have the same skeleton, so a wrong synonym cannot join two different molecules. Without ``skeleton`` this is names only,
      and not stereo-aware: "L-arginine" and "arginine" are different names."""
    (ia, na), (ib, nb) = _descriptor(a), _descriptor(b)
    ca, cb = (x.get("cur") if isinstance(x, dict) else None for x in (a, b))
    if ca or cb:
        return "currency_family" if ca and ca == cb else None
    if ia & ib:
        return "chebi_id"
    if family is not None and ia and ib:
        fa = set().union(*({str(j) for j in _as_list(family(i))} | {i} for i in ia))
        fb = set().union(*({str(j) for j in _as_list(family(i))} | {i} for i in ib))
        if fa & ib or fb & ia or fa & fb:
            return "chebi_family"
        if parents is not None and skeleton is not None:
            for x, y, fy in ((ia, ib, fb), (ib, ia, fa)):  # x names the unspecific entry, y the specific form
                if _same_skeleton(skeleton, {str(p) for p in parents(fy)} & x, y):
                    return "generic_parent"
    if na & nb:
        if skeleton is None:
            return "name"
        if _same_skeleton(skeleton, ia, ib):
            return "name"
    return None


def _parse_formula(s: Any) -> Optional[Counter]:
    if not isinstance(s, str) or not re.fullmatch(r"(?:[A-Z][a-z]?\d*)+", s):
        return None
    c: Counter = Counter()
    for tok in _FORMULA.findall(s):
        el, n = re.match(r"([A-Z][a-z]?)(\d*)", tok).groups()
        c[el] += int(n or 1)
    return c


# ---- cached, budget-aware access to Rhea and ChEBI ------------------------------------------------------------------------

class _NoAnswer(Exception):
    """A request could not be answered: nothing cached, and no fetcher / the fetcher refused or failed / not found."""


class _Net:
    """The fetcher the stage gets, behind the on-disk cache. ``get_json`` is what ``clean_model.fill.sources`` calls. A cached answer
    is free and always used; a live request is made only with a fetcher, and never again once the fetcher refused one (budget spent,
    circuit open) or three failed in a row. A failure and a "not found" are never cached."""

    def __init__(self, fetcher: Any, cache: Any, today: str) -> None:
        self.fetcher, self.cache, self.today = fetcher, cache, today
        self.hits = self.requests = self.unanswered = self.errors = self.rhea_answers = 0
        self.errors_in_a_row = 0
        self.stopped = ""
        self.dates: Dict[str, str] = {}

    def get_json(self, url: str, params: Optional[Dict[str, Any]] = None) -> Any:
        key = request_key("json", url, params)
        hit = self.cache.get(key)
        if isinstance(hit, dict) and hit.get("value") is not None:
            self.hits += 1
            self.dates[key] = str(hit.get("retrieved") or self.today)
            return hit["value"]
        if self.fetcher is None or self.stopped or getattr(self.fetcher, "circuit_open", False):
            self.unanswered += 1
            raise _NoAnswer(self.stopped or "no_fetcher")
        before = int(getattr(self.fetcher, "refused", 0) or 0)
        self.requests += 1
        try:
            value = self.fetcher.get_json(url, params)
        except Exception:  # noqa: BLE001 - FetchError, a refused request, a fake's error: all "no answer"
            self.errors += 1
            self.errors_in_a_row += 1
            if int(getattr(self.fetcher, "refused", 0) or 0) > before:
                self.stopped = "fetcher_refused"  # budget spent or circuit open
            elif self.errors_in_a_row >= 3:
                self.stopped = "fetch_errors"
            self.unanswered += 1
            raise _NoAnswer("fetch_error")
        self.errors_in_a_row = 0
        if value is None:
            self.unanswered += 1
            raise _NoAnswer("not_found")
        try:
            self.cache.put(key, url, params, value, self.today)
        except OSError:
            pass
        self.dates[key] = self.today
        return value


class _Chebi:
    """ChEBI records (one request each, cached), the one-molecule-in-several-forms family of an id, and "is a" ancestry.
    ``gaps`` counts every look-up that ended without a record, each time one is asked for (a remembered "no answer" counts again):
    the caller compares it before and after judging a reaction, so a rival record that could not be judged is never silent."""

    def __init__(self, net: _Net) -> None:
        self.net, self._rec, self._fam, self.gaps = net, {}, {}, 0

    def rec(self, cid: Any) -> Optional[Dict[str, Any]]:
        cid = _digits(cid)
        if not cid:
            return None
        if cid not in self._rec:
            try:
                self._rec[cid] = S.chebi_compound(self.net, cid)
            except _NoAnswer:
                self._rec[cid] = None
        if self._rec[cid] is None:
            self.gaps += 1
        return self._rec[cid]

    def names(self, cid: Any) -> Set[str]:
        r = self.rec(cid)
        if not r:
            return set()
        return {n for n in ({_nk(r.get("ascii_name")), _nk(r.get("name"))} | {_nk(s) for s in r.get("synonyms") or []}) if len(n) >= _MIN_NAME}

    def skeleton(self, cid: Any) -> Optional[tuple]:
        """The formula without hydrogens: two forms of one molecule differ only in protons."""
        r = self.rec(cid)
        c = _parse_formula(r.get("formula")) if r else None
        return tuple(sorted((k, v) for k, v in c.items() if k != "H")) if c else None

    def concrete(self, cid: Any) -> Optional[bool]:
        """True for a molecule with a defined structure, False for a class placeholder ("an alcohol", "R-H"), None when unknown."""
        r = self.rec(cid)
        if not r:
            return None
        c = _parse_formula(r.get("formula"))
        return bool(c) and not r.get("is_r_group") and "*" not in str(r.get("smiles") or "") and "R" not in c

    def family(self, cid: Any) -> frozenset:
        """The id and the ChEBI entries joined to it by conjugate-acid / conjugate-base / tautomer links with the same heavy-atom
        formula (water is not hydroxide's neighbour in a metabolite, hydron has no neighbours). Bounded; best effort."""
        cid = _digits(cid)
        if cid in self._fam:
            fam, lost = self._fam[cid]
            self.gaps += lost
            return fam
        before = self.gaps
        seen, queue = {cid}, deque([(cid, 0)])
        base = self.skeleton(cid)
        while queue and len(seen) < FAMILY_MAX:
            n, depth = queue.popleft()
            r = self.rec(n)
            if not r or depth >= FAMILY_DEPTH or base is None or not base:
                continue
            for rel in r.get("relations") or []:
                m = _digits(rel.get("id"))
                if rel.get("type") in S.CHEBI_FAMILY_RELATIONS and m and m not in seen and self.skeleton(m) == base:
                    seen.add(m)
                    queue.append((m, depth + 1))
        self._fam[cid] = (frozenset(seen), self.gaps - before)
        return self._fam[cid][0]

    def parents(self, ids: Any) -> Set[str]:
        out: Set[str] = set()
        for i in ids:
            r = self.rec(i)
            out |= {_digits(x["id"]) for x in (r or {}).get("relations") or [] if x.get("type") == "is a"}
        return out

    def is_a(self, starts: Any, targets: Set[str]) -> bool:
        """Is any ChEBI entry of ``targets`` an ancestor ("is a", transitively) of any of ``starts`` (or of their forms)?"""
        seen: Set[str] = set()
        for s in starts:
            seen |= set(self.family(s))
        queue = deque((i, 0) for i in seen)
        while queue and len(seen) < ANCESTOR_MAX:
            n, depth = queue.popleft()
            if n in targets:
                return True
            if depth >= ANCESTOR_DEPTH:
                continue
            for p in self.parents([n]):
                if p not in seen:
                    seen.add(p)
                    queue.append((p, depth + 1))
        return bool(seen & targets)


# ---- the payload's own molecules ------------------------------------------------------------------------------------------

@dataclass
class Mol:
    """A stated participant: its row (if any), the ChEBI ids it stands for, its normalised names, its currency family."""
    label: str
    row: Optional[Dict[str, Any]]
    ids: List[str] = field(default_factory=list)
    names: Set[str] = field(default_factory=set)
    cur: Optional[str] = None
    id_source: str = "none"
    notes: List[str] = field(default_factory=list)
    gap: int = 0  # look-ups that went unanswered while this molecule was identified (counted again on every use)

    @property
    def main(self) -> bool:
        return not self.cur


def _row_names(row: Dict[str, Any]) -> List[str]:
    out = [row.get("name"), row.get("raw_name")]
    out += _as_list(row.get("synonyms"))[:12] + _as_list(row.get("aliases"))[:6]
    return [str(n) for n in out if isinstance(n, str) and n.strip()]


def _row_chebi(row: Dict[str, Any]) -> List[str]:
    mid = row.get("mapped_ids") if isinstance(row.get("mapped_ids"), dict) else {}
    return list(dict.fromkeys(i for i in (_digits(row.get("chebi_id")), _digits(mid.get("chebi")), _digits(mid.get("chebi_id"))) if i))


class _Run:
    def __init__(self, payload: Dict[str, Any], net: _Net, chebi: _Chebi) -> None:
        self.payload, self.net, self.chebi = payload, net, chebi
        ents = payload.get("entities") if isinstance(payload.get("entities"), dict) else {}
        self.ents = ents
        self.compounds: List[Any] = ents["compounds"] if isinstance(ents.get("compounds"), list) else []
        self.index: Dict[str, Dict[str, Any]] = {}
        for row in self.compounds:
            self.index_row(row)
        self._mols: Dict[str, Mol] = {}
        self._search: Dict[Any, Any] = {}
        self._match_memo: Dict[Any, Tuple[Optional[str], int]] = {}  # result and the unanswered look-ups behind it
        self._class_memo: Dict[Any, Tuple[bool, int]] = {}
        self.stats: Counter = Counter()

    def index_row(self, row: Any) -> None:
        if isinstance(row, dict):
            for n in _row_names(row):
                if len(_nk(n)) >= _MIN_NAME:
                    self.index.setdefault(_nk(n), row)

    # -- stated molecules ---------------------------------------------------------------------------------------------------
    def mol(self, name: str) -> Mol:
        key = _nk(name)
        if key in self._mols:
            self.chebi.gaps += self._mols[key].gap
            return self._mols[key]
        before = self.chebi.gaps
        row = self.index.get(key)
        names = {_nk(n) for n in _row_names(row)} if row else set()
        names.add(key)
        names = {n for n in names if len(n) >= _MIN_NAME}
        m = Mol(label=name, row=row, names=names)
        if row:
            m.cur = CUR.family(name, row.get("chebi_id"), row.get("kegg_id"))
            if not m.cur and isinstance(row.get("raw_name"), str) and row["raw_name"].strip():
                m.cur = CUR.family(row["raw_name"], row.get("chebi_id"), row.get("kegg_id"))
        else:
            m.cur = CUR.family(name)
        if not m.cur:
            self._identify(m)
        m.gap = self.chebi.gaps - before
        self._mols[key] = m
        return m

    def _memo(self, store: Dict[Any, Tuple[Any, int]], key: Any, fn: Any) -> Any:
        """``fn()`` once per key; the unanswered ChEBI look-ups it needed are counted again on every later use."""
        if key not in store:
            before = self.chebi.gaps
            store[key] = (fn(), self.chebi.gaps - before)
            return store[key][0]
        self.chebi.gaps += store[key][1]
        return store[key][0]

    def _identify(self, m: Mol) -> None:
        """ChEBI ids of a stated molecule: the row's own id when ChEBI's names for it agree with the row's, else the ChEBI entries
        whose label or synonym is exactly the name (only when few: a name that fits many entries identifies nothing)."""
        for cid in _row_chebi(m.row) if m.row else []:
            known = self.chebi.names(cid)
            if known and not known & m.names:  # the row may name another form of the molecule (N-acetylglutamic acid for the (2-) entry)
                for f in sorted(self.chebi.family(cid) - {cid}):
                    known = known | self.chebi.names(f)
            if not known:  # ChEBI could not be asked: keep the id as the payload has it, it can only match what ChEBI also tells
                m.ids.append(cid)
                m.id_source = "row_unverified"
            elif known & m.names:
                m.ids.append(cid)
                m.id_source = "row"
            else:
                m.notes.append(f"row id CHEBI:{cid} is named {self.chebi.rec(cid).get('ascii_name')!r} in ChEBI, not like this row: ignored")
                self.stats["id_conflicts"] += 1
        if m.ids:
            return
        found: Dict[str, Any] = {}
        # the paper's own spellings only: the label, the raw name, and the label without a trailing abbreviation "(CPT-11)"
        tried = [m.label] + ([str(m.row["raw_name"])] if m.row and m.row.get("raw_name") else [])
        tried += [re.sub(r"\s*\([^()]*\)\s*$", "", t) for t in tried]
        for n in list(dict.fromkeys(t for t in tried if len(_nk(t)) >= _MIN_NAME))[:4]:
            try:
                for h in S.chebi_by_name(self.net, n):
                    found[str(h["id"])] = h
            except _NoAnswer:
                self.chebi.gaps += 1
        if 0 < len(found) <= NAME_IDS_MAX:
            m.ids, m.id_source = sorted(found), "name_lookup"
        elif found:
            m.notes.append(f"name fits {len(found)} ChEBI entries: no id used")

    # -- Rhea participant against a stated molecule -------------------------------------------------------------------------
    def part(self, p: Dict[str, Any]) -> Dict[str, Any]:
        """A Rhea participant as the stage uses it: ChEBI id (digits) or None, currency family."""
        mid = str(p.get("molid") or "")
        chebi = _digits(mid.split(":", 1)[1]) if mid.startswith("chebi:") else None
        return {**p, "chebi": chebi, "cur": CUR.family(p.get("name"), chebi)}

    def match(self, s: Mol, p: Dict[str, Any]) -> Optional[str]:
        return self._memo(self._match_memo, (_nk(s.label), p["molid"], p["name"]), lambda: self._match(s, p))

    def _match(self, s: Mol, p: Dict[str, Any]) -> Optional[str]:
        """The stage's identity rule IS ``same_molecule`` with ChEBI's relations behind it: the stated molecule against the Rhea participant."""
        q = p["chebi"]
        if not q and not (s.cur or p["cur"]):
            return None  # a Rhea component without a ChEBI id (a reduced ferredoxin) is matched by nothing but a class
        return same_molecule({"ids": s.ids, "names": s.names, "cur": s.cur},
                             {"ids": [q] if q else [], "names": ({_nk(p["name"])} | self.chebi.names(q)) if q else {_nk(p["name"])}, "cur": p["cur"]},
                             family=self.chebi.family, parents=self.chebi.parents, skeleton=self.chebi.skeleton)

    def class_match(self, s: Mol, p: Dict[str, Any]) -> bool:
        """A stated main is an instance of a class placeholder of a generic record ("an alcohol"): ChEBI "is a" ancestry."""
        return self._memo(self._class_memo, (_nk(s.label), p["molid"]),
                          lambda: bool(s.ids and p["chebi"] and self.chebi.concrete(p["chebi"]) is False and self.chebi.is_a(s.ids, {p["chebi"]})))

    # -- Rhea ---------------------------------------------------------------------------------------------------------------
    def search(self, query: str, limit: Optional[int] = None) -> Optional[List[Dict[str, Any]]]:
        """Rhea records for ``query`` (each tagged with the date of the answer), [] when Rhea has none, None when not answered."""
        k = (query, limit)
        if k not in self._search:
            try:
                res = S.rhea_reactions(self.net, query, limit)
            except _NoAnswer:
                res = None
            if res is not None:
                self.net.rhea_answers += 1
                date = self.net.dates.get(request_key("json", S.RHEA, {"query": query, "format": "json", **({"limit": limit} if limit else {})}), self.net.today)
                for r in res:
                    r["retrieved"] = date
            self._search[k] = res
        return self._search[k]


# ---- evaluating one candidate -----------------------------------------------------------------------------------------------

def _concrete(run: _Run, p: Dict[str, Any]) -> Optional[bool]:
    """True: a defined small molecule; False: a Rhea component without a ChEBI id or a class placeholder; None: ChEBI unavailable."""
    return False if not p["chebi"] else run.chebi.concrete(p["chebi"])


def _balance(run: _Run, parts: List[Tuple[int, Dict[str, Any]]]) -> str:
    """"balanced", or "not_checked: ..." (a participant has no usable formula), or "imbalanced: ..." ; parts = [(+1|-1, participant)]."""
    total: Counter = Counter()
    charge = 0
    for sign, p in parts:
        r = run.chebi.rec(p["chebi"]) if p["chebi"] else None
        f = _parse_formula(r.get("formula")) if r else None
        if not r or f is None or not isinstance(r.get("charge"), int):
            return f"not_checked: {p['name']} has no ChEBI formula"
        for el, n in f.items():
            total[el] += sign * (p["coef"] or 0) * n
        charge += sign * (p["coef"] or 0) * r["charge"]
    off = {k: v for k, v in total.items() if v}
    if off or charge:
        return "imbalanced: " + ", ".join(f"{k}{v:+d}" for k, v in sorted(off.items())) + (f", charge {charge:+d}" if charge else "")
    return "balanced"


def _group(fam: Optional[str]) -> Optional[str]:
    """The cofactor pair a currency family belongs to; every NAD / NADP form is one group (a paper's "NAD(P)H" is not a licence to add NADH)."""
    return "nad*" if fam in ("nad+", "nadh", "nadp+", "nadph", "nad(p)") else (CUR.pair_group(fam) if fam else None)


def _orient(run: _Run, ins: List[Mol], outs: List[Mol], in_side: List[Dict], out_side: List[Dict]) -> Dict[str, Any]:
    """Match the stated participants to one orientation of a record. {"ok": bool, "reason": str, "matched": [(side, mol, idx, why)],
    "paper_only": [(side, mol)], "score": int}."""
    matched: List[Tuple[str, Mol, int, str]] = []
    paper_only: List[Tuple[str, Mol]] = []
    used: Dict[str, Set[int]] = {"input": set(), "output": set()}
    fail = ""
    for side, mols, here, there in (("input", ins, in_side, out_side), ("output", outs, out_side, in_side)):
        for m in mols:
            hit = next(((i, w) for i, p in enumerate(here) if i not in used[side] and (w := run.match(m, p))), None)
            if hit is None and m.main:  # a stated main may be an instance of a class placeholder of a generic record
                hit = next(((i, "chebi_class") for i, p in enumerate(here) if i not in used[side] and run.class_match(m, p)), None)
            if hit:
                used[side].add(hit[0])
                matched.append((side, m, hit[0], hit[1]))
            elif any(run.match(m, p) for p in there):
                fail = fail or f"{side} {m.label!r} is on the other side of the record"
            elif m.main:
                fail = fail or f"main {side} {m.label!r} is not a participant of the record"
            else:
                paper_only.append((side, m))
    if not fail:  # a stated cofactor the record does not have, while the record has ANOTHER member of its cofactor pair (NADPH vs NADH, PPi vs Pi): a different reaction
        left_over = [p for i, p in enumerate(in_side) if i not in used["input"]] + [p for i, p in enumerate(out_side) if i not in used["output"]]
        for side, m in paper_only:
            g = _group(m.cur)
            clash = next((p for p in left_over if g and _group(p["cur"]) == g), None)
            if clash:
                fail = f"stated {side} {m.label!r} is not in the record, which has {clash['name']!r} of the same cofactor pair"
                break
    return {"ok": not fail, "reason": fail, "matched": matched, "paper_only": paper_only, "score": len(matched)}


def _fit(run: _Run, ins: List[Mol], outs: List[Mol], cand: Dict[str, Any], strict: bool = False) -> Tuple[Optional[Dict[str, Any]], str]:
    """(fit, "") when the record anchors the reaction, else (None, reason). ``strict`` (no enzyme identifier ties the record to the
    step): the record must hold EVERY stated participant, on the sides as Rhea writes them (a master record is undirected, so a
    record that only fits read backwards is a different reaction as often as not)."""
    if cand.get("status") != "approved":
        return None, f"record status is {cand.get('status')!r}"
    if cand.get("transport") or cand.get("left") is None or cand.get("right") is None:
        return None, "transport record" if cand.get("transport") else "equation is not a plain 'A + B = C + D'"
    left, right = [run.part(p) for p in cand["left"]], [run.part(p) for p in cand["right"]]
    if any(p["location"] for p in left + right):
        return None, "transport record (compartment marks in the equation)"
    if any(p["coef"] is None for p in left + right):
        return None, "polymer or fractional coefficient"
    concrete = {id(p): _concrete(run, p) for p in left + right}
    if any(v is None for v in concrete.values()):
        return None, "ChEBI could not be asked about a participant"
    results = {}
    for orient, (a, b) in (("as_written", (left, right)), ("reversed", (right, left))):
        results[orient] = _orient(run, ins, outs, a, b)
    good = [o for o, r in results.items() if r["ok"]]
    if len(good) == 2:
        return None, "both orientations fit (the stated substrates and products are on both sides)"
    if not good:
        best = max(results.values(), key=lambda r: r["score"])
        return None, best["reason"]
    orient = good[0]
    r = results[orient]
    if strict and (orient != "as_written" or r["paper_only"]):
        return None, ("no enzyme identifier and the record only fits read backwards" if orient != "as_written"
                      else f"no enzyme identifier and the record lacks the stated {r['paper_only'][0][1].label!r}")
    in_side, out_side = (left, right) if orient == "as_written" else (right, left)
    placeholder = lambda p: not concrete[id(p)]  # noqa: E731
    generic = any(placeholder(p) for p in left + right)
    balance = "not_checked: generic record"
    if not generic:
        balance = _balance(run, [(1, p) for p in left] + [(-1, p) for p in right])
        if balance.startswith("imbalanced"):
            return None, f"{balance} by the ChEBI formulas (a molecule was matched wrongly or the record is mis-parsed)"
    return {"cand": cand, "orient": orient, "result": r, "in": in_side, "out": out_side, "generic": generic, "balance": balance,
            "placeholder": {id(p): placeholder(p) for p in left + right}}, ""


# ---- enzymes -----------------------------------------------------------------------------------------------------------------

def _enzyme_ids(payload: Dict[str, Any], rx: Dict[str, Any]) -> Tuple[List[str], List[str], List[str], Dict[str, str], Dict[str, str]]:
    """(UniProt accessions, EC numbers, enzyme names, {accession: its protein's EC}, {accession or EC: the reaction's enzyme it came
    from}) of the reaction's enzymes, through complexes to their component proteins."""
    ents = payload.get("entities") if isinstance(payload.get("entities"), dict) else {}
    prot = {_nk(r.get("name")): r for r in ents.get("proteins") or [] if isinstance(r, dict)}
    cplx = {_nk(r.get("name")): r for r in ents.get("protein_complexes") or [] if isinstance(r, dict)}
    accs: List[str] = []
    ecs: List[str] = []
    names: List[str] = []
    acc_ec: Dict[str, str] = {}
    who: Dict[str, str] = {}
    current: List[str] = [""]

    def take(row: Dict[str, Any], extra: Optional[Dict[str, Any]] = None) -> None:
        found: List[str] = []
        for src in (row, extra or {}):
            mid = src.get("mapped_ids") if isinstance(src.get("mapped_ids"), dict) else {}
            found.extend(a for a in (str(src.get("uniprot") or ""), str(src.get("uniprot_id") or ""), str(mid.get("uniprot") or "")) if _UNIPROT_AC.match(a))
        e: Any = row.get("enrichment")
        for k in ("protein", "uniprot"):
            e = e.get(k) if isinstance(e, dict) else None
        e = e if isinstance(e, dict) else {}
        mine = [str(x) for x in _as_list(row.get("ec_numbers")) + _as_list(row.get("ec_number")) + _as_list(e.get("enzyme_commission")) if _EC.match(str(x))]
        accs.extend(found)
        ecs.extend(mine)
        for k in found + mine:
            who.setdefault(k, current[0])
        for a in found:  # the EC of the protein an accession belongs to, not of another enzyme of the step
            if mine:
                acc_ec.setdefault(a, mine[0])

    for en in rx.get("enzymes") or []:
        name = en.get("entity") if isinstance(en, dict) else en
        if not isinstance(name, str) or not name.strip():
            continue
        names.append(name)
        current[0] = name
        k = _nk(name)
        if k in cplx:
            for comp in cplx[k].get("components") or []:
                cn = comp.get("name") if isinstance(comp, dict) else comp
                row = prot.get(_nk(cn))
                if row is not None:
                    take(row, comp if isinstance(comp, dict) else None)
                elif isinstance(comp, dict):
                    take({}, comp)
        elif k in prot:
            take(prot[k])
    return list(dict.fromkeys(accs)), list(dict.fromkeys(ecs)), list(dict.fromkeys(names)), acc_ec, who


# ---- the choice among several fitting records (the only place a model may be asked) -----------------------------------------

_SYSTEM = (
    "You help anchor one step of a published pathway to a curated Rhea reaction record. You are given the paper's evidence quote, the "
    "step as extracted (substrates, products, enzymes) and a numbered list of candidate Rhea records, each with its id and equation. "
    "Choose the ONE record that is the same chemical conversion the paper describes. You never write, edit or complete an equation: "
    "you only copy one id from the list. If two or more records could be right, or none is clearly right, answer \"none\"; \"none\" "
    "is always an allowed answer and a wrong choice is worse than none. Reply with JSON only: "
    "{\"items\": [{\"id\": 0, \"choice\": \"<an id from the list, exactly as listed, or none>\", \"reason\": \"<one short sentence>\"}]}")


CHOICE_STAGE_NAME = "Reaction anchoring (Rhea) choice"   # the call's own label in the cost accounting
CHOICE_MAX_TOKENS = 400                                 # one id and a sentence
CHOICE_MODEL_ENV_VAR = "OPENROUTER_RHEA_CHOICE_MODEL"   # this call's own model; unset: the client's default (OPENROUTER_MODEL), not the Stage-1 model


def _ask(C: Any, system: str, user: str, chat_fn: Any) -> Dict[str, Any]:
    """The one model call, as ``final_payload_compartments._ask`` makes it (same client, timeout, JSON reply) but under its own stage
    name, its own model variable and a token limit that fits an answer of one id."""
    if chat_fn is None:
        from t2pw.llm.client import chat_detailed as chat_fn  # noqa: PLW2901
    res = chat_fn([{"role": "system", "content": system}, {"role": "user", "content": user}], temperature=0.0, max_tokens=CHOICE_MAX_TOKENS,
                  response_json=True, model_env_var=CHOICE_MODEL_ENV_VAR, stage_name=CHOICE_STAGE_NAME, timeout=C.LLM_TIMEOUT_S)
    parsed = json.loads(str(getattr(res, "text", res)))
    if not isinstance(parsed, dict) or not isinstance(parsed.get("items"), list):
        raise ValueError("reply is not {\"items\": [...]}")
    return parsed


def _choose(ctx: Dict[str, Any], rx: Dict[str, Any], fits: List[Dict[str, Any]], cache: Any, today: str,
            report: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The fit the model picked from ``fits``, else None. A cached reply is used even when no call may be made."""
    from t2pw.service import final_payload_compartments as C

    ids = [f["cand"]["rhea_id"] for f in fits]
    user = json.dumps({"items": [{"id": 0, "paper_step": {"name": rx.get("name"), "inputs": rx.get("inputs"), "outputs": rx.get("outputs"),
                                                          "enzymes": [e.get("entity") for e in rx.get("enzymes") or [] if isinstance(e, dict)],
                                                          "evidence_quote": rx.get("evidence")},
                                  "candidates": [{"rhea_id": f["cand"]["rhea_id"], "equation": f["cand"]["equation"]} for f in fits]}]},
                      ensure_ascii=False)
    sha = hashlib.sha256((_SYSTEM + "\n" + user).encode("utf-8")).hexdigest()
    key = request_key("llm", PROMPT_ID, {"sha256": sha})
    hit = cache.get(key)
    if isinstance(hit, dict) and isinstance(hit.get("value"), dict):
        reply = hit["value"]
    else:
        if ctx.get("offline"):
            report["model_skipped"] = report.get("model_skipped", 0) + 1
            return None
        chat_fn = ctx.get("chat_fn")
        if C._llm_gate(ctx.get("state"), chat_fn, ctx.get("fetcher")):
            report["model_skipped"] = report.get("model_skipped", 0) + 1
            return None
        report["model_calls"] = report.get("model_calls", 0) + 1
        try:
            reply = _ask(C, _SYSTEM, user, chat_fn)
        except Exception as exc:  # noqa: BLE001 - the step goes on without the model
            report["model_errors"] = report.get("model_errors", 0) + 1
            report["model_last_error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
            return None
        try:
            cache.put(key, PROMPT_ID, {"sha256": sha}, reply, today)
        except OSError:
            pass
    answers = [a for a in reply.get("items") or [] if isinstance(a, dict) and a.get("id") == 0]
    choice = str(answers[0].get("choice") or "").strip() if answers else ""
    return next((f for f in fits if f["cand"]["rhea_id"] == choice), None) if choice in ids else None


# ---- writing an anchor -------------------------------------------------------------------------------------------------------

def _new_row(run: _Run, p: Dict[str, Any], rhea_id: str, state: Optional[str]) -> Dict[str, Any]:
    chebi = p["chebi"]
    rec = run.chebi.rec(chebi) or {}
    clean = lambda t: _TAG.sub("", str(t or "")).strip()  # noqa: E731 - ChEBI synonyms carry HTML ("H<small><sup>+</small></sup>")
    entry = LIN.LineageEntry(
        stage="gap_resolution", origin="database_grounded", support="direct", paper_explicit="not_explicit",
        reason=f"participant of Rhea record {rhea_id} for a step the paper states without it (D-OQ1)", review_required=False,
        sources=(LIN.LineageSource(source_id=rhea_id, source_type="rhea", uri=RHEA_URI.format(rhea_id.split(":")[1]), locator="equation participant"),
                 LIN.LineageSource(source_id=f"CHEBI:{chebi}", source_type="chebi", locator="participant id in the Rhea record")))
    row: Dict[str, Any] = {
        "name": p["name"], "class": "compound", "confidence": 1.0, "provenance": "enriched",
        "chebi_id": chebi, "mapped_ids": {"chebi": chebi},
        "synonyms": [n for n in dict.fromkeys(clean(t) for t in [rec.get("ascii_name")] + list(rec.get("synonyms") or [])[:5]) if n and n != p["name"]],
        "db_added": {"source": "rhea", "accession": rhea_id, "chebi_id": f"CHEBI:{chebi}", "chebi_name": clean(rec.get("ascii_name") or rec.get("name"))},
        LIN.LINEAGE_KEY: [entry.as_dict()]}
    if state:
        row["element_states"] = [{"biological_state": state}]
    return row


def _state_of(rx: Dict[str, Any]) -> Optional[str]:
    s = rx.get("biological_state")
    return s.strip() if isinstance(s, str) and s.strip() else None


def _place(payload: Dict[str, Any], row: Dict[str, Any], state: Optional[str], rhea_id: str) -> None:
    """The compound is in the reaction's own state: on the row (``element_states``) and in ``element_locations.compound_locations``."""
    if not state:
        return
    es = row.setdefault("element_states", [])
    if isinstance(es, list) and not any(isinstance(e, dict) and e.get("biological_state") == state for e in es):
        es.append({"biological_state": state})
    el = payload.setdefault("element_locations", {})
    locs = el.setdefault("compound_locations", []) if isinstance(el, dict) else None
    if isinstance(locs, list) and not any(isinstance(x, dict) and x.get("compound") == row["name"] and x.get("biological_state") == state for x in locs):
        locs.append({"compound": row["name"], "biological_state": state, "evidence": f"{rhea_id} (Rhea)", "source": "rhea", "accession": rhea_id})


def _slot(names: Any, name: Any) -> Optional[int]:
    """Where ``name`` stands in a reaction's ``inputs`` / ``outputs`` list."""
    return next((i for i, t in enumerate(names) if t == name), None) if isinstance(names, list) else None


def current_name(payload: Dict[str, Any], rx: Dict[str, Any], entry: Dict[str, Any]) -> Optional[str]:
    """The name a ``completion`` participant (or ``paper_only``) entry has in the reaction NOW, else None. The pre-freeze resolver renames
    compound rows and rewrites ``inputs`` / ``outputs`` in place, one entry for one entry and in the same order, but it does not know
    ``completion``: ``name_at_anchoring`` is what the stage wrote, ``slot`` is the position that survives. The slot is trusted only
    while the entry there is still that molecule: a compound row of that name has ``name_at_anchoring`` as its name, ``raw_name``, a
    synonym or an alias (the resolver keeps the old name in them); with no such row the spelling must be unchanged. After a step that
    merges, drops or reorders participants the answer is None, never another participant's name."""
    names = rx.get("inputs" if entry.get("side") == "input" else "outputs")
    i, was = entry.get("slot"), entry.get("name_at_anchoring")
    if not (isinstance(names, list) and isinstance(i, int) and 0 <= i < len(names) and isinstance(names[i], str) and isinstance(was, str)):
        return None
    ents = payload.get("entities") if isinstance(payload.get("entities"), dict) else {}
    rows = [r for r in ents.get("compounds") or [] if isinstance(r, dict) and _nk(r.get("name")) == _nk(names[i])]
    if not rows:
        return names[i] if _nk(names[i]) == _nk(was) else None
    own = lambda r: {_nk(n) for n in [r.get("name"), r.get("raw_name")] + _as_list(r.get("synonyms")) + _as_list(r.get("aliases"))}  # noqa: E731
    return names[i] if any(_nk(was) in own(r) for r in rows) else None


def _apply(run: _Run, rx: Dict[str, Any], fit: Dict[str, Any], via: str, via_query: str, ec: Optional[str], chosen_by: str,
           enzyme: Optional[str] = None, enzyme_basis: str = "identifier", enzymes_stated: Optional[List[str]] = None) -> Dict[str, Any]:
    cand = fit["cand"]
    rid = cand["rhea_id"]
    state = _state_of(rx)
    r = fit["result"]
    by_part = {(side, idx): (m, why) for side, m, idx, why in r["matched"]}
    parts: List[Dict[str, Any]] = []
    not_added: List[Dict[str, Any]] = []
    added_names: List[str] = []
    for side, plist in (("input", fit["in"]), ("output", fit["out"])):
        target = rx.setdefault("inputs" if side == "input" else "outputs", [])
        for idx, p in enumerate(plist):
            m, why = by_part.get((side, idx), (None, None))
            entry = {"side": side, "name": p["name"], "chebi_id": f"CHEBI:{p['chebi']}" if p["chebi"] else None,
                     "rhea_component": p["molid"] if not p["chebi"] else None, "coefficient": p["coef"], "stated_by_paper": m is not None,
                     "matched_by": why, "name_at_anchoring": m.label if m else None, "slot": _slot(target, m.label) if m else None, "added": False,
                     "placeholder": bool(fit["placeholder"][id(p)])}
            if m is None:
                if entry["placeholder"]:
                    not_added.append({"side": side, "name": p["name"], "reason": "class placeholder or Rhea component: no defined small molecule in ChEBI"})
                else:
                    row, how = _find_row(run, p)
                    if row is None:
                        row = _new_row(run, p, rid, state)
                        if not isinstance(run.payload.get("entities"), dict):
                            run.payload["entities"] = run.ents
                        if not isinstance(run.ents.get("compounds"), list):
                            run.ents["compounds"] = run.compounds
                        run.compounds.append(row)
                        run.index_row(row)
                        run.stats["compounds_added"] += 1
                    else:
                        run.stats["compounds_reused"] += 1
                    _place(run.payload, row, state, rid)
                    name = str(row["name"])
                    if name not in [t for t in target if isinstance(t, str)]:
                        target.append(name)
                        added_names.append(f"{side}: {name}")
                    entry.update(name_at_anchoring=name, slot=_slot(target, name), added=True, matched_by=how)
            parts.append(entry)
    comp = {"source": SOURCE_GENERIC if fit["generic"] else SOURCE_SPECIFIC, "rhea_id": rid, "rhea_uri": RHEA_URI.format(rid.split(":")[1]), "ec": ec,
            "equation": cand["equation"], "orientation": fit["orient"], "via": via, "via_query": via_query, "chosen_by": chosen_by,
            "enzyme": enzyme, "enzyme_basis": enzyme_basis, "enzymes_stated": list(enzymes_stated or []),
            "retrieved": cand.get("retrieved"), "participants": parts,
            "paper_only": [{"side": s, "name_at_anchoring": m.label, "slot": _slot(rx.get("inputs" if s == "input" else "outputs"), m.label)}
                           for s, m in r["paper_only"]], "balance": fit["balance"]}
    if fit["generic"]:
        comp["placeholders_not_added"] = not_added
    rx["completion"] = comp
    _keep_paper_label(rx)
    LIN.record(rx, LIN.LineageEntry(
        stage="gap_resolution", origin="database_grounded", support="direct", paper_explicit="not_explicit",
        reason=f"reaction anchored to Rhea record {rid}" + (f"; added {', '.join(added_names)}" if added_names else "; nothing to add"),
        review_required=False, sources=(LIN.LineageSource(source_id=rid, source_type="rhea", uri=RHEA_URI.format(rid.split(":")[1]),
                                                          locator=cand["equation"][:200]),)))
    run.stats["participants_added"] += len(added_names)
    return {"added": added_names, "generic": fit["generic"]}


def _snapshot(run: _Run, rx: Dict[str, Any]):
    """Everything ``_apply`` may write, saved; the returned function puts it all back (rows in place, so references stay valid)."""
    saved_rx = copy.deepcopy(rx)
    saved_rows = [(row, copy.deepcopy(row)) for row in run.compounds if isinstance(row, dict)]
    n, stats = len(run.compounds), Counter(run.stats)
    payload, ents, comp = run.payload, run.payload.get("entities"), run.ents.get("compounds")
    el = copy.deepcopy(payload["element_locations"]) if "element_locations" in payload else None

    def undo() -> None:
        rx.clear()
        rx.update(saved_rx)
        for row, snap in saved_rows:
            row.clear()
            row.update(snap)
        del run.compounds[n:]
        if ents is None:
            payload.pop("entities", None)
        elif comp is None:
            run.ents.pop("compounds", None)
        if el is None:
            payload.pop("element_locations", None)
        else:
            payload["element_locations"] = el
        run.index = {}
        for row in run.compounds:
            run.index_row(row)
        run._mols.clear(), run._match_memo.clear(), run._class_memo.clear()
        run.stats = stats

    return undo


def _keep_paper_label(rx: Dict[str, Any]) -> None:
    """A reaction with no lineage is read from its evidence quote as "paper" (``vision.payload.row_provenance``); once ANY entry is
    appended that reading stops, so the entry it would have had is written first (a RAG-admitted row keeps its other-paper label)."""
    if rx.get(LIN.LINEAGE_KEY):
        return
    rp = rx.get("rag_provenance")
    if isinstance(rp, dict) and str(rp.get("source_id") or "").strip():
        LIN.record(rx, LIN.LineageEntry(
            stage="rag_retrieval", origin="rag_literature", support="indirect", paper_explicit="not_evaluated",
            reason="the step came in through RAG (rag_provenance); recorded before the Rhea anchor so the label stays",
            review_required=False, sources=(LIN.LineageSource(source_id=str(rp["source_id"]), source_type=str(rp.get("source_type") or "paper")),)))
    elif _evidence_text(rx):
        LIN.record(rx, LIN.LineageEntry(
            stage="paper_extraction", origin="paper_stated", support="direct", paper_explicit="explicit",
            reason="the paper's evidence quote states this step; recorded before the Rhea anchor so the label stays",
            review_required=False, sources=(LIN.LineageSource(source_id="paper", source_type="paper", locator="evidence quote"),)))


def _evidence_text(rx: Dict[str, Any]) -> str:
    ev = rx.get("evidence")
    if isinstance(ev, list) and ev:
        ev = ev[0].get("text") if isinstance(ev[0], dict) else ev[0]
    return ev.strip() if isinstance(ev, str) else ""


_NO_DIRECTION_EVIDENCE = ("no_evidence", "evidence_is_pathway_name", "evidence_is_article_header", "evidence_names_no_participant", "evidence_not_in_paper")


def _unevidenced_direction(rx: Dict[str, Any]) -> str:
    """The L8 evidence flags (``final_payload_evidence``) that say no quote of the paper backs this step's participants, else "". A
    Rhea record is read in the direction of the extracted step; with no quote behind that direction the stage would put a database
    label on a guess (an extractor that wrote the reverse reaction gets the reverse chemistry, with Rhea's accession on it)."""
    flags = [str(c.get("check")) for c in rx.get("evidence_checks") or [] if isinstance(c, dict) and c.get("kind", "reaction") == "reaction"]
    flags += [str(r).split(":", 1)[0] for r in rx.get("review_reasons") or []]
    hit = [f for f in dict.fromkeys(flags) if f in _NO_DIRECTION_EVIDENCE]
    if not _evidence_text(rx) and "no_evidence" not in hit:
        hit.append("no_evidence")
    return ", ".join(hit)


def _find_row(run: _Run, p: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """(row, how it matched) of an existing compound row that is the Rhea participant ``p``: never a second row for one molecule."""
    for row in list(run.compounds):
        if isinstance(row, dict) and row.get("name"):
            why = run.match(run.mol(str(row["name"])), p)
            if why:
                return row, why
    return None, None


# ---- the stage ---------------------------------------------------------------------------------------------------------------

def _stated(run: _Run, names: Any) -> List[Mol]:
    out: List[Mol] = []
    seen: Set[str] = set()
    for n in names if isinstance(names, list) else []:
        if isinstance(n, str) and n.strip() and _nk(n) not in seen:
            seen.add(_nk(n))
            out.append(run.mol(n))
    return out


def _queries(mains_in: List[Mol], mains_out: List[Mol], accs: List[str], ecs: List[str], enz_names: List[str]):
    """Yield (tier, query, limit) in the order of the brief: enzyme accession, EC number; only without either, the substrate/product
    ChEBI pair, then the enzyme's name as free text."""
    if accs or ecs:
        for acc in accs[:4]:
            yield "uniprot", f"uniprot:{acc}", None
        for ec in ecs[:4]:
            yield "ec", f"ec:{ec}", None
        return
    a_ids = next((m.ids[:2] for m in mains_in if m.ids), [])
    b_ids = next((m.ids[:2] for m in mains_out if m.ids), [])
    for a, b in [(a, b) for a in a_ids for b in b_ids][:PAIR_QUERIES_MAX]:
        yield "chebi_pair", f"chebi:{a} chebi:{b}", 50
    for n in enz_names[:2]:
        text = re.sub(r"\b(complex|reaction|enzyme)\b", " ", n, flags=re.I).strip()
        if len(text) >= 4:
            yield "text", text, 30


def _process(run: _Run, ctx: Dict[str, Any], rx: Dict[str, Any], cache: Any, today: str, report: Dict[str, Any]) -> Dict[str, Any]:
    """Decide one reaction. {"outcome": "anchored" | "none" | "unavailable" | "already", ...}; an anchor is applied here."""
    prev = rx.get("completion")
    if isinstance(prev, dict) and prev.get("source") in (SOURCE_SPECIFIC, SOURCE_GENERIC):
        return {"outcome": "already", "rhea_id": prev.get("rhea_id")}
    if rx.get("source_route") or rx.get("router_added"):  # F3: a step the source router added or completed has its own source; a second pass must not overwrite it
        return {"outcome": "already", "rhea_id": None}
    unevidenced = _unevidenced_direction(rx)
    if unevidenced:
        return {"outcome": "none", "reason": "direction_not_evidenced",
                "detail": f"nothing in the paper's evidence backs this step's substrates and products ({unevidenced}): a Rhea record could only copy the extractor's direction"}
    gaps_before = run.chebi.gaps  # ChEBI look-ups that go unanswered from here on belong to THIS reaction's candidates
    ins, outs = _stated(run, rx.get("inputs")), _stated(run, rx.get("outputs"))
    mains_in, mains_out = [m for m in ins if m.main], [m for m in outs if m.main]
    if rx.get("spontaneous"):
        return {"outcome": "none", "reason": "spontaneous_reaction", "detail": "no enzyme: a record with the same molecules would not be tied to this step"}
    if not mains_in or not mains_out:
        return {"outcome": "none", "reason": "no_main_participant_on_a_side", "detail": "every stated participant on one side is a side molecule"}
    accs, ecs, enz_names, acc_ec, who = _enzyme_ids(run.payload, rx)
    has_ids = bool(accs or ecs)
    answered = asked = 0
    seen: Dict[str, str] = {}
    incomplete: List[str] = []  # queries of the tiers looked at whose answer is missing or cut at its limit: the candidate list is not the whole list
    tier_fits: Dict[str, List[Dict[str, Any]]] = {}
    fitted: Dict[str, bool] = {}       # Rhea id -> does it fit the step (a record found through several queries is judged once)
    by_enzyme: Dict[str, bool] = {}    # identified enzyme of the step (one whose accession / EC was asked) -> has a fitting record of its own
    reasons: Counter = Counter()
    considered: List[Dict[str, Any]] = []
    asked_queries: Set[str] = set()

    def look(tier: str, query: str, limit: Optional[int]) -> None:
        """Ask Rhea one query and judge its records; the enzyme of an accession / EC query is credited with every fitting record it returns."""
        nonlocal asked, answered
        asked += 1
        asked_queries.add(query)
        enzyme_of_query = who.get(query.split(":", 1)[1]) if tier in ("uniprot", "ec") else None
        cands = run.search(query, limit)
        if cands is None:
            incomplete.append(f"{query}: no answer")
            return
        answered += 1
        if enzyme_of_query:
            by_enzyme.setdefault(enzyme_of_query, False)
        if limit and getattr(cands, "returned", len(cands)) >= limit:
            incomplete.append(f"{query}: the answer stops at its limit of {limit} records")
        for cand in cands:
            if cand["rhea_id"] in seen:
                if enzyme_of_query and fitted.get(cand["rhea_id"]):
                    by_enzyme[enzyme_of_query] = True
                continue
            seen[cand["rhea_id"]] = tier
            fit, why = _fit(run, ins, outs, cand, strict=tier in ("chebi_pair", "text"))
            fitted[cand["rhea_id"]] = fit is not None
            if fit is not None and enzyme_of_query:
                by_enzyme[enzyme_of_query] = True
            considered.append({"rhea_id": cand["rhea_id"], "equation": cand["equation"], "via": tier, "fits": fit is not None, "why_not": why})
            if fit is not None:
                fit["tier"], fit["query"] = tier, query
                tier_fits.setdefault(tier, []).append(fit)
            else:
                reasons[why] += 1

    last_tier = None
    for tier, query, limit in _queries(mains_in, mains_out, accs, ecs, enz_names):
        if tier != last_tier and tier_fits:  # the first tier that has a fitting record decides: no further tier is asked
            break
        last_tier = tier
        look(tier, query, limit)
    if tier_fits:  # an identified enzyme without a fitting record yet (its tier was never reached, or it is past the query caps) is asked about now, with all its identifiers
        mine: Dict[str, List[Tuple[str, str]]] = {}
        for tier, ids in (("uniprot", accs), ("ec", ecs)):
            for i in ids:
                if who.get(i):
                    mine.setdefault(who[i], []).append((tier, f"{tier}:{i}"))
        for en, qs in mine.items():
            if not by_enzyme.get(en):
                for tier, q in qs[:ENZYME_QUERIES_MAX]:
                    if q not in asked_queries:
                        look(tier, q, None)
                if len(qs) > ENZYME_QUERIES_MAX:
                    incomplete.append(f"{en}: {len(qs)} identifiers, only {ENZYME_QUERIES_MAX} asked")
                if en not in by_enzyme:  # none of its queries was answered
                    by_enzyme[en] = False
    if asked and not answered:
        return {"outcome": "unavailable"}
    fits = [f for ts in tier_fits.values() for f in ts]
    lost = run.chebi.gaps - gaps_before
    if lost:  # a record that ChEBI could not be asked about may be a rival that was never judged
        incomplete.append(f"ChEBI did not answer {lost} look-up(s) while the candidates were judged")
    if incomplete:  # "exactly one fitting record" is only evidence when the list of records is the whole list AND every record was judged
        return {"outcome": "none", "reason": "candidates_incomplete", "detail": "; ".join(incomplete[:4]),
                "candidates": [{"rhea_id": f["cand"]["rhea_id"], "equation": f["cand"]["equation"], "via": f["tier"]} for f in fits[:MAX_CANDIDATES_RECORDED]]}
    cand_rec = [{"rhea_id": c["rhea_id"], "equation": c["equation"], "via": c["via"]} for c in considered if c["fits"]][:MAX_CANDIDATES_RECORDED]
    if fits and not all(by_enzyme.values()):  # another identified enzyme of the step has no record that fits it: the chemistry is one enzyme's, not the step's
        none_for = sorted(e for e, ok in by_enzyme.items() if not ok)
        return {"outcome": "none", "reason": "enzymes_disagree",
                "detail": f"{', '.join(repr(e) for e in sorted(by_enzyme) if e not in none_for) or 'no enzyme'}: a fitting Rhea record; "
                          f"{', '.join(repr(e) for e in none_for)}: none, so the step's other enzymes would be drawn with this chemistry",
                "candidates": cand_rec}
    if not fits:
        if not asked:
            why = ("no identifier for the enzyme and no ChEBI id for a main substrate and a main product" if not has_ids
                   else "no usable enzyme identifier")
            return {"outcome": "none", "reason": "no_query_possible", "detail": why}
        top = reasons.most_common(1)[0][0] if reasons else "no Rhea record found"
        return {"outcome": "none", "reason": "no_fitting_record" if considered else "no_candidate_record",
                "detail": (f"{len(considered)} Rhea record(s) looked at; none fits the stated substrate, product and enzyme; e.g. {top}"
                           if considered else "Rhea has no record for the enzyme's identifiers" if has_ids else "Rhea has no record with these molecules"),
                "candidates": [{"rhea_id": c["rhea_id"], "equation": c["equation"], "via": c["via"]} for c in considered[:MAX_CANDIDATES_RECORDED]]}
    chosen_by = "only_fitting_record"
    if len(fits) > 1:
        picked = _choose(ctx, rx, fits, cache, today, report) if len(fits) <= MODEL_CHOICES_MAX else None  # a long list is no evidence of anything
        report["multi_candidate"] = report.get("multi_candidate", 0) + 1
        if picked is None:
            return {"outcome": "none", "reason": "several_fitting_records", "detail": f"{len(fits)} Rhea records fit and none was chosen",
                    "candidates": cand_rec, "multi": True}
        fits, chosen_by = [picked], "model"
    fit = fits[0]
    key = fit["query"].split(":", 1)[1] if ":" in fit["query"] else ""
    ec = key if fit["tier"] == "ec" else (acc_ec.get(key) if fit["tier"] == "uniprot" else None)  # the EC of the enzyme that led to the record
    if fit["tier"] in ("uniprot", "ec"):
        enzyme, basis = who.get(key), "identifier"
    elif enz_names:  # enzymes are named but none has an identifier: the record is tied to the step by its molecules (and a name) only
        enzyme = next((n for n in enz_names if re.sub(r"\b(complex|reaction|enzyme)\b", " ", n, flags=re.I).strip() == fit["query"]), None)
        basis = "name_only"
    else:
        enzyme, basis = None, "none_stated"  # anchored on the one record that has the stated substrate and product: no enzyme to vouch for it
    undo = _snapshot(run, rx)
    try:
        done = _apply(run, rx, fit, fit["tier"], fit["query"], ec, chosen_by, enzyme, basis, enz_names)
    except Exception:  # whatever failed after a first write: the reaction, the compound rows and the locations are as they were
        undo()
        raise
    return {"outcome": "anchored", "rhea_id": fit["cand"]["rhea_id"], **done}


def anchoring_enabled() -> bool:
    return os.environ.get(SWITCH, "").strip().casefold() in ("1", "true", "yes", "on")


def anchor_reactions(payload: Dict[str, Any], ctx: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The stage. Changes ``payload`` in place; returns the report. Does nothing unless ``T2PW_RHEA_ANCHORING`` is on (default OFF in
    code). With nothing to ask Rhea (no fetcher, spent budget, empty cache) the payload is untouched. ``ctx["offline"]`` means what the
    seam says (no LLM call); it does not stop a fetch: a fetcher in ``ctx`` is used, the cache is always read."""
    if not anchoring_enabled():
        return {"skipped": "switch_off", "switch": SWITCH}
    ctx = ctx if isinstance(ctx, dict) else {}
    procs = payload.get("processes") if isinstance(payload.get("processes"), dict) else {}
    rxs = [r for r in procs.get("reactions") or [] if isinstance(r, dict)]
    report: Dict[str, Any] = {"reactions": len(rxs), "anchored_specific": 0, "anchored_generic": 0, "not_anchored": {}, "already_anchored": 0,
                              "unavailable": 0, "participants_added": 0, "compounds_added": 0, "compounds_reused": 0, "multi_candidate": 0,
                              "model_calls": 0, "details": []}
    if not rxs:
        report["skipped"] = "no_reactions"
        return report
    today = str(ctx.get("today") or datetime.date.today().isoformat())
    cache = ctx.get("cache") if ctx.get("cache") is not None else Cache()
    net = _Net(ctx.get("fetcher"), cache, today)
    run = _Run(payload, net, _Chebi(net))
    outcomes: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for rx in rxs:
        try:
            out = _process(run, ctx, rx, cache, today, report)
        except _NoAnswer:
            out = {"outcome": "unavailable"}
        except Exception as exc:  # noqa: BLE001 - one reaction never stops the others; an anchor is applied last so nothing is half done
            out = {"outcome": "unavailable", "error": f"{type(exc).__name__}: {str(exc)[:160]}"}
            report["errors"] = report.get("errors", 0) + 1
        outcomes.append((rx, out))
    answered = net.rhea_answers > 0
    for rx, out in outcomes:
        kind = out["outcome"]
        det = {"reaction": rx.get("name"), "outcome": kind}
        if kind == "anchored":
            report["anchored_generic" if out["generic"] else "anchored_specific"] += 1
            det.update(rhea_id=out["rhea_id"], added=out["added"])
        elif kind == "already":
            report["already_anchored"] += 1
            det["rhea_id"] = out["rhea_id"]
        elif kind == "unavailable":
            report["unavailable"] += 1
            det["error"] = out.get("error")
        else:
            report["not_anchored"][out["reason"]] = report["not_anchored"].get(out["reason"], 0) + 1
            det.update(reason=out["reason"], detail=out["detail"])
            if out.get("multi"):
                det["multi_candidate"] = True
            if answered:  # nothing is written when no Rhea lookup was answered: an offline run leaves the payload as it was
                rx["completion"] = {"source": SOURCE_NONE, "reason": out["reason"], "detail": out["detail"], "candidates": out.get("candidates", [])}
        report["details"].append(det)
    from t2pw.service import final_payload_expand as XP  # F19: lumped steps into Rhea's own steps; nothing happens (and no key is added) with its switch off
    if XP.enabled():
        report["expansion"] = XP.expand_reactions(run, today)
    report.update({k: v for k, v in run.stats.items()})
    report["participants_added"] = run.stats["participants_added"]
    report["compounds_added"], report["compounds_reused"] = run.stats["compounds_added"], run.stats["compounds_reused"]
    report["net"] = {"requests": net.requests, "cache_hits": net.hits, "unanswered": net.unanswered, "errors": net.errors, "rhea_answers": net.rhea_answers,
                     "stopped": net.stopped or None}
    if not answered:
        report["note"] = "no Rhea lookup was answered (no fetcher, spent budget or nothing cached): the payload is as it was"
    return report


# =====================================================================================================================================
# OQ-41: consolidation. The step after anchoring (and usable without it): one step stated more than once becomes one step, a lumped step
# gives way to its parts, a variant that contradicts its own enzyme's record is removed, a step stated in both directions is one
# reversible step or both are flagged, transports with the same cargo and places become one. Nothing is removed without a record:
# merged and removed rows go to ``quarantined_locked_reactions`` (reactions; the existing KI-014 shape) and to
# ``payload["final_payload_consolidation"]`` with the reason and the evidence quote.
# =====================================================================================================================================

CONSOLIDATION_NAME = "reaction_consolidation"
CONSOLIDATION_SWITCH = "T2PW_CONSOLIDATION"   # OFF in code (PLAN 9: it changes the recorded-live-payload equivalence result); 1 / true / yes / on: the kit (oqkit/oq_run.py) and the server environment must set it, neither does yet
CONSOLIDATION_FIELD = "final_payload_consolidation"
MERGED_REASON = "duplicate_locked_reaction"   # the reason ``final_payload_merge`` gives a duplicate folded into a kept row (KI-014: listed, not counted)
_REVERSIBLE_WORDS = re.compile(r"reversib|bidirection|bi-direction|both directions|both ways|interconver|inter-conver|<\s*[-=]+\s*>|<=>|⇌|⇄|↔|⇋", re.I)
# "irreversible", "non-reversible", "not reversible" contain the word and say the opposite: they are taken out before the words are looked for
_NOT_REVERSIBLE = re.compile(r"\b(?:irreversib|non[\s\-]?reversib|un[\s\-]?reversib|(?:not|never|cannot be|is no|no)\s+(?:\w+\s+)?reversib)\w*", re.I)


def _says_reversible(text: Any) -> bool:
    return bool(_REVERSIBLE_WORDS.search(_NOT_REVERSIBLE.sub(" ", str(text or ""))))


_SLASH = re.compile(r"\b([A-Za-z][A-Za-z0-9\-]*?)(\d+)\s*/\s*(\d+)\b")


def consolidation_enabled() -> bool:
    return os.environ.get(CONSOLIDATION_SWITCH, "").strip().casefold() in ("1", "true", "yes", "on")


def _toks(x: Any) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKC", str(x or "")).casefold()))


def _quotes(rx: Dict[str, Any]) -> List[str]:
    """The paper quotes a step carries: its evidence (a string, or a list of strings / {"text"}) and the quotes of steps merged into it."""
    out: List[str] = []
    ev = rx.get("evidence")
    for e in ev if isinstance(ev, list) else [ev]:
        e = e.get("text") if isinstance(e, dict) else e
        if isinstance(e, str) and e.strip():
            out.append(e.strip())
    for q in rx.get("evidence_quotes") or []:
        t = q.get("quote") if isinstance(q, dict) else q
        if isinstance(t, str) and t.strip() and t.strip() not in out:
            out.append(t.strip())
    return out


def _support(actor: Any) -> Tuple[int, float]:
    """How well the data supports an actor row: a paper-stated one (anything but ``inferred``) beats an inferred one, then confidence."""
    if not isinstance(actor, dict):
        return (1, 1.0)
    try:
        conf = float(actor.get("confidence") or 0)
    except (TypeError, ValueError):
        conf = 0.0
    return (0 if actor.get("provenance") == "inferred" else 1, conf)


def _union_actors(M: Any, rx: Dict[str, Any], fld: str, more: List[Any]) -> None:
    """Add the actors of a merged-away copy that the kept step lacks. An actor both have stays once, as the better-supported row (a paper-stated
    enzyme must not turn into an inferred one because the kept copy happened to carry the inferred row)."""
    if not more:
        return
    mine = rx.setdefault(fld, [])
    for a in more:
        k = M._actor_key(a)
        i = next((j for j, b in enumerate(mine) if M._actor_key(b) == k), None)
        if i is None:
            mine.append(copy.deepcopy(a))
        elif _support(a) > _support(mine[i]):
            old = mine[i]
            mine[i] = copy.deepcopy(a)
            if isinstance(old, dict) and isinstance(mine[i], dict):  # marks written on the kept row (alternative groups) are kept
                mine[i].update({k2: v for k2, v in old.items() if k2.startswith("alternative")})


def _flag(rx: Dict[str, Any], flag: Dict[str, Any], change: List[Any]) -> None:
    """Append ``flag`` to the step's ``flags`` once (a second run adds nothing)."""
    fl = rx.get("flags")
    if fl is None:
        fl = rx["flags"] = []
    if isinstance(fl, list) and flag not in fl:
        fl.append(flag)
        change.append(1)


def _review(rx: Dict[str, Any], text: str, change: List[Any]) -> None:
    rr = rx.get("review_reasons")
    if rr is None:
        rr = rx["review_reasons"] = []
    if isinstance(rr, list) and text not in rr:
        rr.append(text)
        change.append(1)


_IMS = ("mitochondrial intermembrane space", "intermembrane space of the mitochondria", "mitochondrial ims", "ims")  # known phrases for one place; nothing else is merged
_SPELLING = (("levulunic", "levulinic"), ("laevulinic", "levulinic"))  # known paper typos / variants of one name, read as the same word by ``same``
# Side participants: cofactors, activators and coproducts that one copy of a step states and another leaves out (PLP, Fe2+, ascorbate, fumarate on a
# hydroxylase). They are not part of what makes a step this step; they are kept as a union when the copies merge. Read on ``_nk``.
_SIDE = re.compile(r"^(?:(?P<plp>plp|pyridoxal\w*phosphate)|(?P<asc>l?ascorbic\w*|l?ascorbate)|(?P<fum>fumarate|fumaricacid)|(?P<fe2>fe2|feii|iron2)|(?P<o2>molecularoxygen|dioxygen))$")


def _side_key(name: Any) -> Optional[str]:
    """One key per side-list molecule (all its spellings), else None."""
    m = _SIDE.match(_nk(name))
    return m.lastgroup if m else None


def _canon_place(key: Any) -> Any:
    """The organelle of a place key: the known phrases for the mitochondrial intermembrane space are one place. 'mitochondrial' is never dropped."""
    if isinstance(key, tuple) and len(key) == 3 and key[0] == "c" and isinstance(key[2], str) and " ".join(key[2].casefold().split()) in _IMS:
        return (key[0], key[1], _IMS[0])
    return key


class _Places:
    """The place of a state name: the existing ``vision.locations`` registry (cell type, organelle, tissue) plus the species. A
    placeholder state (``__auto_state__``, location "cell") is the generic whole-cell place, as the registry reads it; with no states
    the name itself is the place."""

    def __init__(self, payload: Dict[str, Any]) -> None:
        from t2pw.service import final_payload_merge as M
        from t2pw.vision.locations import Registry, is_default_place

        self.M = M
        self.is_default = is_default_place
        self.states = [s for s in payload.get("biological_states") or [] if isinstance(s, dict)]
        self.row = M._resolver(self.states)[0]
        self.reg = Registry().scan(payload)
        self._memo: Dict[Any, Tuple[Any, ...]] = {}

    def key(self, state: Any) -> Tuple[Any, ...]:
        if not self.states:
            return ("name", self.M._norm(state))
        i = self.row(state)
        if i not in self._memo:
            s = self.states[i]
            pl = self.reg.place(s)  # a placeholder state ("__auto_state__", location "cell") is the generic place, as the registry read it before OQ-50
            # OQ-50 merge: the registry now says "no place" for a default location (it is not a statement of the paper); for this stage a state whose
            # only place is such a default still is the generic whole-cell place (OQ-41 item 7), so it keeps that key and not a key of its own
            self._memo[i] = ("p", self.M._norm(s.get("species")), _canon_place(pl.key) if pl else ("c", "", "") if self.is_default(s) else ("state", i))
        return self._memo[i]

    @staticmethod
    def compatible(a: Tuple[Any, ...], b: Tuple[Any, ...]) -> bool:
        """The looser reading used only to REPORT what survives because states have not merged yet: same species and organelle, and a cell
        type that is the same or missing on one side."""
        if a == b:
            return True
        if not (a[0] == b[0] == "p" and a[1] == b[1]):
            return False
        ka, kb = a[2], b[2]
        if ka[0] == kb[0] == "c" and len(ka) == len(kb) == 3:
            return (ka[2] == kb[2] or not ka[2] or not kb[2]) and (ka[1] == kb[1] or not ka[1] or not kb[1])
        return False


# Words that make a step another route than the enzyme step beside it (read on the normalised tokens, so every hyphen and dash is a space): uncatalysed
# or uncatalyzed, non-enzymatic, spontaneous, auto-oxidation, chemical oxidation or hydrolysis, no / without / independent of an enzyme, an unknown or
# unidentified enzyme, another or a second enzyme, "not ... by".
# An enzyme word: enzyme, isoform, isozyme, isoenzyme, P450, or any word ending in -ase (dehydrogenase, esterase, synthase) except the ordinary ones that do.
_ASE_ORDINARY = ("increase", "decrease", "release", "disease", "database", "purchase", "showcase", "staircase", "suitcase", "paraphrase", "decease", "grease", "crease", "cease", "please", "lease")
_ENZ = r"(?:enzymes?|isoforms?|iso\s?zymes?|iso\s?enzymes?|p450s?|lyases?|(?!(?:" + "|".join(_ASE_ORDINARY) + r")s?\b)[a-z]{3,}ases?)\b"
_SEPARATE_ROUTE = re.compile(r"spontaneous|(?:un|non)\s?catalys|(?:un|non)\s?catalyz|non\s?enzym|aut(?:o\s?)?oxid|photo\s?oxid|chemical(?:ly)?\s(?:oxid|hydrolys|conversion)|\bchemically\b|abiotic|photoly|\bby\sheat\b|acid\shydrolys"
                             r"|enzyme\s?independen|independen\w*\s(?:of|from)|\bindependent\b|(?:without|absence\sof|no|not\srequire\w*)\s(?:any\s|an\s)?enzym"
                             r"|unknown|unidentified|uncharacteri[sz]ed|unspecified|not\s(?:yet\s)?known|(?:another|a\ssecond|a\sdifferent|an\salternative)\s(?:\w+\s){0,3}" + _ENZ
                             + r"|(?:\ban?|\bany|\bone)\s(?:further|additional)\s(?:\w+\s)?" + _ENZ + r"|\b(?:further|additional)\s" + _ENZ
                             + r"|bacterial\s(?:\w+\s)?enzym|\bnot\b(?:\s\w+){0,10}\sby\b", re.I)
# Another, an additional or an unnamed agent or route ("also formed by other enzymes", "by a non-CYP route", "by an alternative pathway"). Read on the shared
# sentence and on every quote of the enzyme-less step up to 600 characters, NOT on a whole caption (a figure caption of PMC12444477 says "other enzymes in the
# pathway" and its fold is right).
_NOUN = r"routes?\b|pathways?\b|mechanisms?\b|processes\b|agents?\b|catalysts?\b"
_OTHER_AGENT = re.compile(r"\b(?:other|alternative|another|different|second)\s(?:\w+\s){0,3}(?:" + _ENZ + r"|" + _NOUN + r")|(?:\ban?|\bany|\bone)\s(?:further|additional)\s(?:\w+\s)?(?:" + _ENZ + r"|" + _NOUN + r")|\b(?:further|additional)\s(?:" + _ENZ + r"|" + _NOUN + r")|\bnon\s\w+\s(?:routes?|pathways?|mechanisms?)\b")


class _V:
    """One reaction as the stage reads it: its place, the stated participants (what a database added is left out), its mains, its
    anchor, its quotes, its enzymes."""

    def __init__(self, c: "_Consol", i: int, rx: Dict[str, Any]) -> None:
        self.i, self.rx = i, rx
        self.place = c.places.key(rx.get("biological_state"))
        comp = rx.get("completion") if isinstance(rx.get("completion"), dict) else {}
        added = {(p.get("side"), p.get("slot")) for p in comp.get("participants") or [] if isinstance(p, dict) and p.get("added")}
        self.ins = [n for k, n in enumerate(_as_list(rx.get("inputs"))) if isinstance(n, str) and n.strip() and ("input", k) not in added]
        self.outs = [n for k, n in enumerate(_as_list(rx.get("outputs"))) if isinstance(n, str) and n.strip() and ("output", k) not in added]
        self.mi = [n for n in self.ins if not c.cur(n)]
        self.mo = [n for n in self.outs if not c.cur(n)]
        # the core: mains without side participants, read only by ``compat`` (a step made only of such names keeps them)
        ci, co = [n for n in self.mi if not _side_key(n)], [n for n in self.mo if not _side_key(n)]
        self.ci, self.co = (ci, co) if ci and co else (self.mi, self.mo)
        self.side_in = {_side_key(n) for n in self.ins} - {None}
        self.side_out = {_side_key(n) for n in self.outs} - {None}
        self.anchor = (comp.get("rhea_id"), comp.get("orientation"), comp.get("source")) if comp.get("source") in (SOURCE_SPECIFIC, SOURCE_GENERIC) else None
        self.paper_only = len(comp.get("paper_only") or [])  # stated participants its record lacks (the "ADP + AMP" copy has one)
        self.quotes = _quotes(rx)
        self.enz =[c.M._actor_name(a) for a in _as_list(rx.get("enzymes"))]
        self.enz_keys = {_nk(n) for n in self.enz if n}
        d = c.M_direction(rx.get("direction"))
        # reversibility the step itself states: True ("<>" or reversible), False (reversible: false), None (nothing). Two copies of one step
        # are one step when they do not contradict each other here (final_payload_merge keys on the spelling and keeps them apart)
        self.rev: Optional[bool] = True if (rx.get("reversible") is True or d == "<>") else (False if rx.get("reversible") is False else None)
        self.bucket = (self.place, "<" if d == "<" else ">", bool(rx.get("spontaneous")), c.out_of_scope(rx), bool(rx.get("enzymes") or rx.get("modifiers")))

    @property
    def name(self) -> str:
        return str(self.rx.get("name") or "")


class _Consol:
    def __init__(self, payload: Dict[str, Any], ctx: Dict[str, Any]) -> None:
        from t2pw.pipeline.strict_quarantine import _scope_is_out_of_scope
        from t2pw.vision.drawing_model import _direction  # the one reader of direction words (drawing, SBML, this stage); it also reads "<->" and "bidirectional"
        from t2pw.service import final_payload_merge as M

        self.payload, self.ctx, self.M = payload, ctx, M
        self.M_direction, self.out_of_scope = _direction, _scope_is_out_of_scope
        today = str(ctx.get("today") or datetime.date.today().isoformat())
        cache = ctx.get("cache") if ctx.get("cache") is not None else Cache()
        net = _Net(ctx.get("fetcher"), cache, today)
        self.net = net
        self.run = _Run(payload, net, _Chebi(net))
        self.places = _Places(payload)
        self.procs = payload["processes"] if isinstance(payload.get("processes"), dict) else {}
        self.reactions: List[Any] = self.procs.get("reactions") if isinstance(self.procs.get("reactions"), list) else []
        ents = payload.get("entities") if isinstance(payload.get("entities"), dict) else {}
        self.prot = {_nk(r.get("name")): r for r in ents.get("proteins") or [] if isinstance(r, dict)}
        self.cplx = {_nk(r.get("name")): r for r in ents.get("protein_complexes") or [] if isinstance(r, dict)}
        self.paper = ctx.get("paper_text") if isinstance(ctx.get("paper_text"), str) else ""
        self.drop: Dict[int, int] = {}              # id(row) -> index in the original list
        self.alive: Set[Any] = set()                # names of the steps that stay (set when the references are rewritten)
        self.rename: Dict[str, str] = {}            # reaction name -> the name it has afterwards (a removed step: its correct copy / its parts[0])
        self.expand: Dict[str, List[str]] = {}      # a removed lumped step -> its parts, in order (a list of steps takes them in its place)
        self.merged: List[Dict[str, Any]] = []
        self.removed: List[Dict[str, Any]] = []
        self.flagged: List[Dict[str, Any]] = []
        self.enzymes: Dict[str, List[Any]] = {"dropped": [], "mismatch": [], "alternatives": [], "all_unnamed": [], "kept_as_alternative": [], "kept_unnamed": []}
        self.participants_flagged: List[Dict[str, Any]] = []
        self.quarantine: List[Dict[str, Any]] = []
        self.transports_merged: List[Dict[str, Any]] = []
        self.changes: List[Any] = []
        self.originals = copy.deepcopy(self.reactions)
        self.index = {id(r): i for i, r in enumerate(self.reactions)}
        self._cur: Dict[str, bool] = {}

    # -- molecules -----------------------------------------------------------------------------------------------------------
    def cur(self, name: str) -> Optional[str]:
        """The currency family of a stated name (ATP, water, NADH ...): decided without asking ChEBI anything."""
        k = _nk(name)
        if k in self.run._mols:
            return self.run._mols[k].cur
        row = self.run.index.get(k)
        if row:
            fam = CUR.family(name, row.get("chebi_id"), row.get("kegg_id"))
            if not fam and isinstance(row.get("raw_name"), str) and row["raw_name"].strip():
                fam = CUR.family(row["raw_name"], row.get("chebi_id"), row.get("kegg_id"))
            return fam
        return CUR.family(name)

    def same(self, a: str, b: str) -> bool:
        if _nk(a) == _nk(b) or _spell(a) == _spell(b):
            return True
        ma, mb = self.run.mol(a), self.run.mol(b)
        if ma.row is not None and ma.row is mb.row:
            return True
        ch = self.run.chebi
        return bool(same_molecule({"ids": ma.ids, "names": ma.names, "cur": ma.cur}, {"ids": mb.ids, "names": mb.names, "cur": mb.cur},
                                  family=ch.family, parents=ch.parents, skeleton=ch.skeleton))

    def same_set(self, a: List[str], b: List[str]) -> bool:
        """The two lists name the same molecules, one for one (greedy: each name takes the first unused one it is the same as)."""
        if not a or len(a) != len(b):
            return False
        if sorted(_nk(x) for x in a) == sorted(_nk(x) for x in b):
            return True
        free = list(b)
        for x in a:
            j = next((j for j, y in enumerate(free) if self.same(x, y)), None)
            if j is None:
                return False
            free.pop(j)
        return True

    def covers(self, big: List[str], small: List[str]) -> bool:
        """Every name of ``small`` is the same molecule as some name of ``big``."""
        return bool(small) and all(any(self.same(s, b) for b in big) for s in small)

    # -- enzymes -------------------------------------------------------------------------------------------------------------
    def actor_names(self, actor: Any) -> Set[str]:
        """Every spelling the payload has for an enzyme (its entity name, a complex's components, protein synonyms, gene names), as token strings."""
        name = self.M._actor_name(actor)
        names = [name]
        for row in (self.cplx.get(_nk(name)), self.prot.get(_nk(name))):
            if not row:
                continue
            names += [row.get("gene_name")] + _as_list(row.get("synonyms")) + _as_list(row.get("aliases"))
            for comp in row.get("components") or []:
                cn = comp.get("name") if isinstance(comp, dict) else comp
                names.append(cn)
                prow = self.prot.get(_nk(cn))
                if prow:
                    names += [prow.get("gene_name")] + _as_list(prow.get("synonyms")) + _as_list(prow.get("aliases"))
        out = set()
        for n in names:
            t = re.sub(r"\b(complex|protein|enzyme|subunit)\b", " ", _toks(n)).strip()
            t = " ".join(t.split())
            if len(t) >= 3:
                out.add(t)
        return out

    def named_in(self, actor: Any, quotes: List[str]) -> bool:
        # "CYP3A4/5" names CYP3A4 and CYP3A5: the shorthand is spelled out before the quote is read
        pad = [" " + _toks(q + " " + " ".join(m.group(1) + m.group(3) for m in _SLASH.finditer(q))) + " " for q in quotes]
        return any(" " + n + " " in q for n in self.actor_names(actor) for q in pad)

    def actor_ec(self, actor: Any) -> List[str]:
        return _enzyme_ids(self.payload, {"enzymes": [actor]})[1]

    # -- the reaction view ---------------------------------------------------------------------------------------------------
    def views(self) -> List[_V]:
        # a step the source router added or completed has its own source: it is no copy of a paper step (F3 B5)
        return [_V(self, self.index[id(r)], r) for r in self.reactions if isinstance(r, dict) and id(r) not in self.drop and not (r.get("source_route") or r.get("router_added"))]

    def compat(self, a: _V, b: _V, loose: bool = False) -> Optional[str]:
        """Why two steps in one bucket are one step (``"anchor"`` or ``"mains"``), else None. ``loose``: the last bucket field (has an enzyme) is
        not compared (a step with no enzyme beside the same step with one)."""
        if (a.bucket[:4] != b.bucket[:4] if loose else a.bucket != b.bucket) or (a.rev is not None and b.rev is not None and a.rev != b.rev):
            return None
        if self.side_conflict(a, b):
            return None
        if a.anchor and b.anchor:
            if a.anchor[:2] != b.anchor[:2]:
                return None
            if a.anchor[2] == SOURCE_SPECIFIC and b.anchor[2] == SOURCE_SPECIFIC:
                return "anchor"
        if (self.same_set(a.mi, b.mi) and self.same_set(a.mo, b.mo)) or (self.same_set(a.ci, b.ci) and self.same_set(a.co, b.co)):
            return "mains"
        return None

    @staticmethod
    def side_conflict(a: _V, b: _V) -> bool:
        """A side participant on opposite sides of the two steps (A + fumarate -> B against A -> B + fumarate): not copies. Present in one and absent in the other is fine."""
        return bool(a.side_in & b.side_out or a.side_out & b.side_in)

    # -- removing and recording ----------------------------------------------------------------------------------------------
    def specific_name(self, group: List[_V], mains: List[str]) -> str:
        """The most specific of the copies' names: the one naming most of the step's molecules, then an enzyme, then the longest; ties: earliest."""
        words = {_nk(m) for m in mains}
        enz = {_nk(e) for v in group for e in v.enz if e}

        def score(v: _V) -> Tuple[int, int, int]:
            n = _nk(v.name)
            return (sum(1 for w in words if w and w in n), int(any(e in n for e in enz if e)), len(n))
        best = max(group, key=score)
        return best.name or group[0].name

    def retire(self, v: _V, kept: Optional[_V], reason: str, why: str, item: int, extra: Optional[Dict[str, Any]] = None) -> None:
        """Take step ``v`` out of the list, with its record (``quarantined_locked_reactions`` and the consolidation report)."""
        self.drop[id(v.rx)] = v.i
        original = self.originals[v.i]
        into = kept.rx.get("name") if kept else None
        rec = {"reaction_name": str(original.get("name") or "<unnamed>"), "reason": reason, "action": "merged_into_reaction" if kept else "removed",
               "json_pointer": f"/processes/reactions/{v.i}", "original_reaction": original, "consolidation": {"item": item, "why": why}}
        if kept is not None:
            rec["merged_into"] = {"reaction_name": into, "locked_reaction_id": self.M._lock(kept.rx) or None,
                                  "note": f"written once as '{into}' (OQ-41 item {item})"}
        if self.M._lock(original):
            rec["locked_reaction_id"] = self.M._lock(original)
        self.quarantine.append(rec)
        ent = {"reaction": original.get("name"), "row": v.i, "lock": self.M._lock(original) or None, "item": item, "reason": reason, "why": why,
               "into": into, "biological_state": original.get("biological_state"), "quote": (v.quotes or [""])[0][:400],
               "anchor": v.anchor[0] if v.anchor else None, **(extra or {})}
        (self.merged if kept else self.removed).append(ent)
        extra = extra or {}
        if kept is not None:
            self.rename[str(original.get("name"))] = into
        else:  # a reference to a removed step goes to the step that stands for it: its correct copy, or its parts
            parts = [str(n) for n in extra.get("parts") or []]
            target = extra.get("correct_copy") or (parts[0] if parts else None)
            if target:
                self.rename[str(original.get("name"))] = str(target)
            if parts:
                self.expand[str(original.get("name"))] = parts

    # -- items 1, 2, 3, 6: one step stated more than once --------------------------------------------------------------------
    def merge_duplicates(self) -> None:
        vs = self.views()
        clusters: List[List[_V]] = []
        why: Dict[int, str] = {}
        for v in vs:
            if not (v.mi and v.mo):
                continue
            for cl in clusters:
                h = None if any(self.side_conflict(v, m) for m in cl) else next(filter(None, (self.compat(v, m) for m in cl)), None)
                if h:
                    cl.append(v)
                    why[v.i] = h
                    break
            else:
                clusters.append([v])
        for cl in clusters:
            if len(cl) > 1:
                self.merge_group(cl, why, 1 if any(why.get(v.i) == "anchor" for v in cl) else 2)

    @staticmethod
    def shared_sentences(a: _V, b: _V) -> List[str]:
        """The sentences both steps rest on, as normalised words: where one quote is contained in the other, both (a whole caption that holds the sentence of the
        other step counts only as the shorter one, which is the sentence itself)."""
        ta = [" " + t + " " for t in (_toks(q) for q in a.quotes) if t]
        tb = [" " + t + " " for t in (_toks(q) for q in b.quotes) if t]
        out: List[str] = []
        for x in ta:
            for y in tb:
                if x in y or y in x:
                    short, long_ = (x, y) if len(x) <= len(y) else (y, x)
                    if len(short.split()) < 4:  # a word or a span is no sentence: it does not make two steps rest on the same one
                        continue
                    out += [short.strip()] + ([long_.strip()] if len(long_) <= 600 else [])  # a long one is a caption or paragraph: not read as one sentence
        return out

    def other_enzyme_named(self, sentences: List[str], e: _V) -> bool:
        """Does one of the sentences name a protein of the payload that is not an enzyme of ``e`` and not name an enzyme of ``e``?"""
        allowed: Set[str] = set()
        for a in list(e.rx.get("enzymes") or []) + list(e.rx.get("modifiers") or []):
            allowed |= self.actor_names(a)
        texts = [" " + t + " " for t in sentences]
        texts = [t for t in texts if not any(" " + n + " " in t for n in allowed)]  # a sentence that names the kept enzyme too lists enzymes (LpxH, LpxI or LpxG by organism)
        for row in list(self.prot.values()) + list(self.cplx.values()):
            names = self.actor_names({"entity": row.get("name")}) - allowed
            if any(" " + n + " " in t for n in names for t in texts):
                return True
        return False

    def own_texts(self, v: _V) -> List[str]:
        """Everything the enzyme-less step says about itself, as normalised words: its name, the names of the copies merged into it, and EVERY quote it carries
        (a long one sentence by sentence)."""
        out = [_toks(v.name)] + [_toks(str(n)) for n in v.rx.get("consolidated_from") or []]
        for q in v.quotes:
            out += [_toks(x) for x in re.split(r"(?<=[.!?;])\s+", q)]
        return [t for t in out if t]

    def cofactors_differ(self, v: _V, e: _V) -> bool:
        """Both steps state cofactors on a side and they are not the same ones (NADH on one, NADPH on the other); a side one of them leaves out is no difference. Read per side: a partial list (NADPH beside NADPH and O2) counts as different and stays apart, which is the safe side; cofactors on opposite sides only (NADPH in, NAD+ out) are not compared."""
        for side in ("ins", "outs"):
            cv, ce = [n for n in getattr(v, side) if self.cur(n)], [n for n in getattr(e, side) if self.cur(n)]
            if cv and ce and not self.same_set(cv, ce):
                return True
        return False

    def fold_enzymeless(self) -> None:
        """A step with no enzyme folds into the same step that has one only when both rest on the SAME sentence of the paper (one quote contained in the
        other) and nothing says it is another route (no word guard hit, no other enzyme named, no different cofactors). Otherwise both stay and the pair is
        flagged in the stage report. When it could fold into SEVERAL steps with different enzymes it is not guessed: it stays, flagged."""
        def keep(v: _V, cands: List[_V], flag: str, why: str) -> None:
            _flag(v.rx, {"flag": flag, "candidates": [c.name for c in cands]}, self.changes)
            _review(v.rx, f"no enzyme named; the same step is written with an enzyme ({', '.join(c.name for c in cands)}); not folded: {why}", self.changes)
            self.flagged.append({"item": 2, "reaction": v.name, "other": [c.name for c in cands], "flag": flag, "why": why})

        for v in self.views():
            if not (v.mi and v.mo) or v.rx.get("enzymes") or v.rx.get("modifiers") or id(v.rx) in self.drop:
                continue
            cands = [e for e in self.views() if e is not v and (e.rx.get("enzymes") or e.rx.get("modifiers")) and self.compat(v, e, loose=True)]
            if len(cands) > 1:
                keep(v, cands, "no_enzyme_could_fold_into_several", "more than one enzyme row of the same step")
                continue
            if not cands:
                continue
            e = cands[0]
            sent = self.shared_sentences(v, e)
            if not sent:
                keep(v, cands, "enzymeless_step_other_sentence", "the two steps do not rest on the same sentence of the paper")
            elif (_SEPARATE_ROUTE.search(" | ".join(sent + self.own_texts(v))) or _OTHER_AGENT.search(" | ".join(sent + [t for t in (_toks(q) for q in v.quotes) if len(t) <= 600]))
                  or self.other_enzyme_named(sent + [t for t in (_toks(q) for q in v.quotes) if len(t) <= 600], e)):
                keep(v, cands, "enzymeless_step_may_be_another_route", "its words say it is not the enzyme's route (uncatalysed, spontaneous, unknown or another enzyme, ...)")
            elif self.cofactors_differ(v, e):
                keep(v, cands, "enzymeless_step_other_cofactors", "the two steps state different cofactors")
            else:
                self.merge_group([e, v], {v.i: "mains", e.i: "mains"}, 2, prefer=e)

    def merge_group(self, cl: List[_V], why: Dict[int, str], item: int, opposite: bool = False, prefer: Optional[_V] = None) -> _V:
        """Write the steps ``cl`` once. The kept one: anchored first, the one whose record lacks the fewest stated participants (item 6: the
        copy with the stray "AMP" must not be the one that keeps it), then a quote that backs its direction, then the most actors, then a
        locked one, then the first. ``opposite``: the other steps are written the other way round (a reversible step from two directions)."""
        kept = prefer or min(cl, key=lambda v: (not v.anchor, v.paper_only, bool(_unevidenced_direction(v.rx)), -(len(v.rx.get("enzymes") or []) + len(v.rx.get("modifiers") or [])),
                                      not self.M._lock(v.rx), v.i))
        rx = kept.rx
        _keep_paper_label(rx)
        group_names = [v.name for v in cl]
        new_name = self.specific_name(cl, kept.mi + kept.mo)
        if new_name != kept.name and not any(isinstance(o, dict) and o.get("name") == new_name and id(o) not in {id(v.rx) for v in cl} for o in self.reactions):
            self.rename[kept.name] = new_name
            rx["name"] = new_name
            self.changes.append(1)
        for v in cl:
            if v is kept:
                continue
            others = [o for o in cl if o is not v]
            self.union_participants(kept, v, others, opposite)
            for fld in ("enzymes", "modifiers"):
                _union_actors(self.M, rx, fld, v.rx.get(fld) or [])
            self.carry_stated_fields(rx, v.rx)
            self.retire(v, kept, MERGED_REASON, f"same {why.get(v.i, 'mains')} and same place as '{new_name}'", item,
                        {"into": new_name, "equal_by": why.get(v.i, "mains"), "enzymes_added": [n for n in v.enz if _nk(n) not in kept.enz_keys]})
        if rx.get("certainty") == "possible" and any(v.rx.get("certainty") != "possible" for v in cl):
            rx.pop("certainty")  # the same step stated plainly beside a possible copy: the plain one wins
        quotes: List[Dict[str, str]] = list(rx.get("evidence_quotes") or [])
        for v in cl:
            for q in v.quotes:
                if not any(isinstance(x, dict) and x.get("quote") == q for x in quotes):
                    quotes.append({"reaction": v.name, "quote": q})
        rx["evidence_quotes"] = quotes
        if not _evidence_text(rx) and quotes:
            rx["evidence"] = quotes[0]["quote"]
        rx["consolidated_from"] = list(dict.fromkeys(list(rx.get("consolidated_from") or []) + [n for n in group_names if n != new_name]))
        LIN.record(rx, LIN.LineageEntry(
            stage="normalization", origin="paper_stated", support="derived", paper_explicit="explicit",
            reason=f"{len(cl)} stated copies of one step written once (OQ-41 consolidation): " + "; ".join(group_names)[:300],
            review_required=False, sources=(LIN.LineageSource(source_id="paper", source_type="paper", locator="evidence quotes of the copies"),)))
        self.strip_own_paper_only(kept, cl)
        self.enzymes_of_merged(kept, cl)
        if not opposite and any(v.rev for v in cl):  # a copy states it reversible: the one step states it, with that copy's quote
            if not kept.rev:
                rx["reversible"], rx["direction"] = True, "<>"
            self.carry_reversible_quote(rx, cl)
        self.changes.append(1)
        return kept

    def carry_reversible_quote(self, rx: Dict[str, Any], cl: List[_V]) -> None:
        """A reversible merged step with no ``reversible_evidence`` takes the quote any copy has (its own field, else an evidence quote that says so)."""
        if rx.get("reversible") is True and not (isinstance(rx.get("reversible_evidence"), str) and rx["reversible_evidence"].strip()):
            quote = self.reversible_quote(cl)
            if quote:
                rx["reversible_evidence"] = quote

    @staticmethod
    def carry_stated_fields(rx: Dict[str, Any], other: Dict[str, Any]) -> None:
        """OQ-30 fields of a merged-away copy: a stated coefficient the kept step lacks, with the quote behind it, must not stay only in the quarantine record."""
        ss, mine = other.get("stated_stoichiometry"), rx.get("stated_stoichiometry")
        if isinstance(ss, dict) and ss:
            add = {k: v for k, v in ss.items() if not (isinstance(mine, dict) and k in mine)}
            if add:
                rx["stated_stoichiometry"] = {**(mine if isinstance(mine, dict) else {}), **add}
                ev, have = other.get("stoichiometry_evidence"), rx.get("stoichiometry_evidence")
                if isinstance(ev, str) and ev.strip() and ev != have:
                    rx["stoichiometry_evidence"] = ev if not (isinstance(have, str) and have.strip()) else have + " | " + ev

    def in_anchor(self, v: _V, name: str) -> bool:
        """Is ``name`` one of the participants of the record ``v`` is anchored to (either side)?"""
        s = self.sides_of(v)
        return bool(s) and any(self.same(name, p["name"]) or self.run.match(self.run.mol(name), p) for p in s[0] + s[1])

    def union_participants(self, kept: _V, v: _V, others: List[_V], flip: bool) -> None:
        """Add the stated participants of copy ``v`` that ``kept`` lacks (append only, so ``completion`` slots stay true). On an anchored
        step a participant the record lacks that no other copy states goes to ``flags`` instead (item 6: the "ADP + AMP" copy)."""
        rx = kept.rx
        for side, key in (("input", "inputs"), ("output", "outputs")):
            names = (v.ins if side == "input" else v.outs)
            into = key
            if flip:
                into = "outputs" if key == "inputs" else "inputs"
            have = [n for n in rx.get(into) or [] if isinstance(n, str)]
            for n in names:
                if any(self.same(n, h) for h in have):
                    continue
                co = [o for o in others if o is not kept and any(self.same(n, m) for m in o.ins + o.outs)]
                if kept.anchor and not co and not self.in_anchor(kept, n):
                    fl = {"flag": "participant_not_in_anchor", "side": "input" if into == "inputs" else "output", "name": n, "from_copy": v.name,
                          "rhea_id": kept.anchor[0], "quote": (v.quotes or [""])[0][:300]}
                    _flag(rx, fl, self.changes)
                    self.participants_flagged.append({"reaction": rx.get("name"), **{k: fl[k] for k in ("side", "name", "from_copy", "rhea_id")}})
                    continue
                rx.setdefault(into, []).append(n)
                have.append(n)

    def strip_own_paper_only(self, kept: _V, cl: List[_V]) -> None:
        """Item 6 for the KEPT copy: a participant it states that its record lacks (``completion.paper_only``) and no other merged copy states
        goes to ``flags`` like any other copy's. The outputs / inputs list loses it and the slots behind it move up, so ``completion`` stays true."""
        rx = kept.rx
        comp = rx.get("completion") if isinstance(rx.get("completion"), dict) else None
        if not (kept.anchor and comp and len(cl) > 1):
            return
        for po in list(comp.get("paper_only") or []):
            side = po.get("side")
            lst = rx.get("inputs" if side == "input" else "outputs")
            k = po.get("slot")
            if not (isinstance(lst, list) and isinstance(k, int) and 0 <= k < len(lst) and isinstance(lst[k], str)):
                continue
            n = lst[k]
            if any(self.same(n, m) for o in cl if o is not kept for m in o.ins + o.outs):
                continue
            del lst[k]
            for e in list(comp.get("participants") or []) + list(comp.get("paper_only") or []):
                if isinstance(e, dict) and e.get("side") == side and isinstance(e.get("slot"), int) and e["slot"] > k:
                    e["slot"] -= 1
            comp["paper_only"].remove(po)
            fl = {"flag": "participant_not_in_anchor", "side": side, "name": n, "from_copy": kept.name, "rhea_id": kept.anchor[0], "quote": (kept.quotes or [""])[0][:300]}
            _flag(rx, fl, self.changes)
            self.participants_flagged.append({"reaction": rx.get("name"), **{k2: fl[k2] for k2 in ("side", "name", "from_copy", "rhea_id")}})

    def enzymes_of_merged(self, kept: _V, cl: List[_V]) -> None:
        """Item 3. On a merged step: an enzyme stays only if one copy's own quote names it; enzymes of one class (the same EC to the third level,
        or none) are marked as alternatives; an enzyme whose EC differs from the anchor's goes to ``flags``."""
        rx = kept.rx
        quotes = [q for v in cl for q in v.quotes]
        acts = [a for a in rx.get("enzymes") or [] if self.M._actor_name(a)]
        if not acts:
            return
        named = [a for a in acts if self.named_in(a, quotes)]
        if not named:
            self.enzymes["all_unnamed"].append({"reaction": rx.get("name"), "enzymes": [self.M._actor_name(a) for a in acts]})
            _flag(rx, {"flag": "enzymes_not_named_in_evidence", "enzymes": [self.M._actor_name(a) for a in acts]}, self.changes)
            named = acts
        comp = rx.get("completion") if isinstance(rx.get("completion"), dict) else {}
        anchor_ec = str(comp.get("ec") or "")
        ec_of = {id(a): self.actor_ec(a) for a in acts}
        differs = lambda a: bool(anchor_ec and ec_of[id(a)] and not any(e.split(".")[:3] == anchor_ec.split(".")[:3] for e in ec_of[id(a)]))  # noqa: E731
        wrong = [a for a in acts if differs(a)]  # named or not: an enzyme whose EC differs from the record's is no catalyst of this step (CPS1 on OTC)
        if len(wrong) == len(acts):  # every enzyme differs from the record: the record, not the enzymes, is in doubt; nothing is moved
            wrong = []
        for a in wrong:
            # the whole actor row goes with the flag: taking it off the step must not lose its evidence, role or confidence
            _flag(rx, {"flag": "enzyme_mismatch", "enzyme": self.M._actor_name(a), "enzyme_ec": ec_of[id(a)][0], "anchor_ec": anchor_ec,
                       "rhea_id": comp.get("rhea_id"), "actor": copy.deepcopy(a)}, self.changes)
            self.enzymes["mismatch"].append({"reaction": rx.get("name"), "enzyme": self.M._actor_name(a), "enzyme_ec": ec_of[id(a)][0], "anchor_ec": anchor_ec})
        named_ok = [a for a in named if a not in wrong]
        out = named_ok + [a for a in acts if a not in named and a not in wrong]
        # Product-owner ruling (ARG2 on the arginase step): an enzyme no copy's quote names STAYS on the step with its own evidence and
        # provenance and the flag. It is marked an ALTERNATIVE only when it is of the same EC class (to the third level) as an enzyme that is named:
        # a required co-catalyst (CPR beside CYP71AV1) is not "or" of anything, and neither is an enzyme of unknown or another class.
        klass = lambda e: ".".join(e[0].split(".")[:3]) if e else ""  # noqa: E731
        kept_cls = {klass(self.actor_ec(a)) for a in named_ok} - {""}
        for a in acts:
            if a in named or a in wrong:
                continue
            ecs = self.actor_ec(a)
            same = bool(ecs) and klass(ecs) in kept_cls and isinstance(a, dict)
            # "or" only of the named enzymes of ITS OWN class: a required co-catalyst of another class (CPR beside CYP71AV1) is no partner of the "or"
            alt_names = [self.M._actor_name(n) for n in named_ok if ecs and klass(self.actor_ec(n)) == klass(ecs)]
            _flag(rx, {"flag": "enzyme_not_named_in_evidence", "enzyme": self.M._actor_name(a), "kept_as": "alternative" if same else "enzyme",
                       "basis": "same_ec_class" if same else "ec_not_the_same_class_or_not_known"}, self.changes)
            if same:
                self.mark_alternative(rx, a, alternative=True, alternative_basis="same_ec_class", alternative_to=alt_names)
            self.enzymes["kept_as_alternative" if same else "kept_unnamed"].append(
                {"reaction": rx.get("name"), "enzyme": self.M._actor_name(a), "alternative_to": alt_names if same else [],
                 "evidence": a.get("evidence") if isinstance(a, dict) else None, "provenance": a.get("provenance") if isinstance(a, dict) else None})
        gone = {self.M._actor_key(a) for a in acts} - {self.M._actor_key(a) for a in out}
        rx["enzymes"] = [a for a in rx.get("enzymes") or [] if self.M._actor_key(a) not in gone]
        if rx.get("modifiers") is not None:
            rx["modifiers"] = [a for a in rx.get("modifiers") or [] if self.M._actor_key(a) not in gone]
        groups: Dict[str, List[Any]] = {}
        for a in out:
            ecs = self.actor_ec(a)
            groups.setdefault(".".join(ecs[0].split(".")[:3]) if ecs else "", []).append(a)
        # Enzymes with no EC are "or" only when a quote says "or" between them; a bare slash ("CYP71AV1/CPR system") and a co-catalyst are not.
        # Enzymes of one KNOWN class (same EC to the third level) are alternatives, as the brief says.
        if "" in groups:
            g0 = [a for a in groups[""] if a in named_ok]
            groups[""] = g0 if len(g0) > 1 and self.joined_by_or(g0, quotes) else []
        alts = [[self.M._actor_name(a) for a in g] for g in groups.values() if len(g) > 1]
        if alts:
            rx["enzyme_alternatives"] = alts
            for i, (cls, g) in enumerate((c, g) for c, g in groups.items() if len(g) > 1):
                for a in g:
                    if isinstance(a, dict):
                        others = [self.M._actor_name(o) for o in g if o is not a]
                        self.mark_alternative(rx, a, alternative_group=i, alternative_to=a.get("alternative_to") or others,
                                              alternative_basis=a.get("alternative_basis") or ("same_ec_class" if cls else "quote_says_or"))
            self.enzymes["alternatives"].append({"reaction": rx.get("name"), "groups": alts})

    def mark_alternative(self, rx: Dict[str, Any], actor: Dict[str, Any], **marks: Any) -> None:
        """Put the marks on the actor row and on its copy in ``modifiers`` (the same enzyme is written in both lists)."""
        actor.update(marks)
        for m in rx.get("modifiers") or []:
            if isinstance(m, dict) and m is not actor and self.M._actor_key(m) == self.M._actor_key(actor):
                m.update(marks)

    def joined_by_or(self, group: List[Any], quotes: List[str]) -> bool:
        """Does a quote join EVERY enzyme of ``group`` to another of it with "or" or "and/or"? (A bare slash is not an "or".)"""
        texts = [" " + _toks(re.sub(r"\band/or\b", " or ", q)) + " " for q in quotes]
        names = [self.actor_names(a) for a in group]
        def pair(i: int, j: int) -> bool:
            return any(f" {x} or {y} " in t or f" {y} or {x} " in t for t in texts for x in names[i] for y in names[j])
        return all(any(pair(i, j) for j in range(len(group)) if j != i) for i in range(len(group)))

    # -- item 8: a step stated in both directions ----------------------------------------------------------------------------
    def states_reversible(self, a: _V, b: _V) -> Optional[Tuple[str, Optional[str]]]:
        """(basis, the verbatim quote that states it or None) when the paper says the step is reversible. A direction field alone is a basis
        with no quote of its own: it carries a ``reversible_evidence`` the copy already has, else None (OQ-70 then labels it inferred)."""
        field = None  # a direction field alone: used only when no quote and no paper sentence says it (the search must not stop at a bare flag)
        for v in (a, b):
            if self.M_direction(v.rx.get("direction")) == "<>" or v.rx.get("reversible") is True:
                ev = v.rx.get("reversible_evidence")
                if isinstance(ev, str) and ev.strip():
                    return "the step's own direction field", ev
                field = field or ("the step's own direction field", None)
            for q in v.quotes:
                if _says_reversible(q):
                    return "evidence quote: " + q[:160], q
        if self.paper:
            for sent in re.split(r"(?<=[.!?])\s+|\n+", self.paper):
                if _says_reversible(sent):
                    t = " " + _toks(sent) + " "
                    ina = any(" " + _toks(m) + " " in t for m in a.mi)
                    outa = any(" " + _toks(m) + " " in t for m in a.mo)
                    if ina and outa:
                        return "paper sentence: " + sent.strip()[:160], sent.strip()
        return field

    @staticmethod
    def reversible_quote(vs: List[_V]) -> Optional[str]:
        """The quote one of the copies states a reversible step with: its own ``reversible_evidence``, else an evidence quote that says so."""
        for v in vs:
            ev = v.rx.get("reversible_evidence")
            if isinstance(ev, str) and ev.strip():
                return ev
        return next((q for v in vs for q in v.quotes if _says_reversible(q)), None)

    def opposite_directions(self) -> None:
        vs = [v for v in self.views() if v.mi and v.mo]
        used: Set[int] = set()
        for k, a in enumerate(vs):
            for b in vs[k + 1:]:
                if a.i in used or b.i in used or a.bucket != b.bucket or (a.anchor and b.anchor and a.anchor[0] == b.anchor[0] and a.anchor[1] == b.anchor[1]):
                    continue
                if not (self.same_set(a.mi, b.mo) and self.same_set(a.mo, b.mi)):
                    continue
                if not (a.enz_keys & b.enz_keys or not a.enz_keys or not b.enz_keys):
                    continue
                used |= {a.i, b.i}
                self.resolve_pair(a, b)

    def resolve_pair(self, a: _V, b: _V) -> None:
        found = self.states_reversible(a, b)
        proof, quote = found if found else (None, None)
        quote = quote or (self.reversible_quote([a, b]) if found else None)  # a direction field alone has no quote of its own: a copy's evidence field or quote may
        if found and quote:  # a bare flag with no quote anywhere is no statement of the paper: both stated directions stay (item 8), flagged below
            kept = self.merge_group([a, b], {a.i: "opposite", b.i: "opposite"}, 8, opposite=True)
            kept.rx["direction"], kept.rx["reversible"] = "<>", True
            kept.rx["reversible_basis"] = proof  # kept for the report readers; ``reversible_evidence`` is what OQ-70 reads (the verbatim quote)
            self.merged[-1]["reversible_basis"] = proof
            if quote:
                kept.rx["reversible_evidence"] = self.merged[-1]["reversible_evidence"] = quote
            return
        for v, o in ((a, b), (b, a)):  # both stay (the brief): a direction whose own quote does not back it is said so in the flag, for the reviewer
            nq = _unevidenced_direction(v.rx)
            _flag(v.rx, {"flag": "stated_in_both_directions", "other": o.name, **({"no_quote_backs_this_direction": nq} if nq else {})}, self.changes)
            _review(v.rx, f"stated_in_both_directions: also written the other way as '{o.name}'; the paper does not say it is reversible; both kept", self.changes)
        self.flagged.append({"item": 8, "reaction": a.name, "other": b.name, "flag": "stated_in_both_directions"})

    # -- item 4: a lumped step and its parts ---------------------------------------------------------------------------------
    def lumped(self) -> None:
        vs = [v for v in self.views() if v.mi and v.mo]
        for L in vs:
            if id(L.rx) in self.drop or not L.enz_keys:
                continue
            for P in vs:
                if P is L or id(P.rx) in self.drop or not self.places.compatible(P.place, L.place):
                    continue
                if not self.covers(P.mi, L.mi):
                    continue
                for Q in vs:
                    if Q is L or Q is P or id(Q.rx) in self.drop or not self.places.compatible(Q.place, L.place) or Q.place != P.place:
                        continue
                    if not self.covers(Q.mo, L.mo):
                        continue
                    mid = [x for x in P.mo if any(self.same(x, y) for y in Q.mi) and not any(self.same(x, z) for z in L.mi + L.mo)]
                    if not mid or any(self.same(x, y) for x in Q.mo for y in P.mi):  # a chain, not a cycle (arginine -> citrulline -> arginine + fumarate is no lump of arginine -> fumarate)
                        continue
                    if P.place != L.place:
                        _flag(L.rx, {"flag": "lumped_step_parts_in_other_state", "parts": [P.name, Q.name], "places": [list(map(str, P.place)), list(map(str, L.place))]}, self.changes)
                        _review(L.rx, f"lumped_step: its parts '{P.name}' and '{Q.name}' are in another biological state (not merged); kept", self.changes)
                        self.flagged.append({"item": 4, "reaction": L.name, "parts": [P.name, Q.name], "flag": "lumped_step_parts_in_other_state"})
                        break
                    names_p = {n for a in (P.rx.get("enzymes") or []) for n in self.actor_names(a)}
                    names_q = {n for a in (Q.rx.get("enzymes") or []) for n in self.actor_names(a)}
                    among = all(self.actor_names(a) & (names_p | names_q) for a in L.rx.get("enzymes") or [])
                    if not among:
                        _flag(L.rx, {"flag": "lumped_step_enzymes_not_in_parts", "parts": [P.name, Q.name]}, self.changes)
                        _review(L.rx, f"lumped_step: looks like '{P.name}' + '{Q.name}' but its enzymes are not theirs; kept", self.changes)
                        self.flagged.append({"item": 4, "reaction": L.name, "parts": [P.name, Q.name], "flag": "lumped_step_enzymes_not_in_parts"})
                        break
                    self.retire(L, None, "consolidated_lumped_step", f"replaced by its parts '{P.name}' and '{Q.name}' (same state, through {mid[0]!r}; its enzymes are theirs)", 4,
                                {"parts": [P.name, Q.name], "through": mid})
                    break
                if id(L.rx) in self.drop:
                    break

    # -- item 5: a variant that contradicts its enzyme's reaction ------------------------------------------------------------
    def sides_of(self, Y: _V) -> Optional[Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]]:
        """The two sides of the record a step is anchored to (from its ``completion``), as the stage's participant dicts."""
        comp = Y.rx.get("completion") if isinstance(Y.rx.get("completion"), dict) else {}
        if not Y.anchor:
            return None
        left, right = [], []
        for p in comp.get("participants") or []:
            if not isinstance(p, dict) or not p.get("name"):
                continue
            cid = _digits(p.get("chebi_id"))
            part = self.run.part({"name": p["name"], "molid": f"chebi:{cid}" if cid else str(p.get("rhea_component") or ""), "location": None})
            (left if p.get("side") == "input" else right).append(part)
        return left, right, str(comp.get("rhea_id"))

    def contradicts(self, X: _V, left: List[Dict[str, Any]], right: List[Dict[str, Any]]) -> bool:
        """X's substrate and product (mains) are all on ONE side of the record: the record says they are not related as X says."""
        mains = X.mi + X.mo
        if not (X.mi and X.mo):
            return False
        for side in (left, right):
            if side and all(any(self.run.match(self.run.mol(m), p) for p in side) for m in mains):
                return True
        return False

    def shares_enzyme(self, X: _V, Y: _V) -> bool:
        return bool(X.enz_keys & Y.enz_keys) or any(self.actor_names(a) & self.actor_names(b) for a in X.rx.get("enzymes") or [] for b in Y.rx.get("enzymes") or [])

    def contradicting(self) -> None:
        """Item 5. An unanchored step X whose substrate and product sit on ONE side of the equation its own enzyme anchors (another step Y, same
        state) is a variant of that reaction written wrong: removed, with Y named. Y only in a state that has not merged yet, or no Y at all:
        X stays, flagged. The anchored record is Y's ``completion``; with anchoring on, the enzyme's own Rhea records (5b) are read too."""
        vs = [v for v in self.views() if v.mi and v.mo]
        for X in vs:
            if X.anchor or not X.enz_keys or id(X.rx) in self.drop:
                continue
            hit = None  # (Y or None, record id, basis, Y is in X's own place)
            for Y in vs:
                if Y is X or id(Y.rx) in self.drop or not self.places.compatible(Y.place, X.place) or not self.shares_enzyme(X, Y):
                    continue
                s = self.sides_of(Y)
                if s and self.contradicts(X, s[0], s[1]):
                    hit = (Y, s[2], "anchor", Y.place == X.place)
                    if hit[3]:
                        break
            if hit is None and anchoring_enabled():
                hit = self.by_enzyme_record(X, vs)
            if hit is None:
                continue
            Y, rec, basis, same = hit
            if Y is not None and same:
                self.retire(X, None, "contradicts_enzyme_anchor",
                            f"its enzyme's reaction is '{Y.name}' ({rec}, {basis}): this step's substrate and product are on the same side of that equation", 5,
                            {"correct_copy": Y.name, "rhea_id": rec, "basis": basis})
                continue
            flag = "contradicts_enzyme_anchor_other_state" if Y is not None else "contradicts_enzyme_record"
            _flag(X.rx, {"flag": flag, "rhea_id": rec, "basis": basis, **({"correct_copy": Y.name} if Y is not None else {})}, self.changes)
            _review(X.rx, f"{flag}: its enzyme's reaction ({rec}) has this step's substrate and product on one side; "
                    + (f"the correct copy '{Y.name}' is in a state that has not merged with this one" if Y is not None else "no correct copy found") + "; kept", self.changes)
            self.flagged.append({"item": 5, "reaction": X.name, "flag": flag, "rhea_id": rec, "basis": basis, **({"correct_copy": Y.name} if Y is not None else {})})

    def by_enzyme_record(self, X: _V, vs: List[_V]) -> Optional[Tuple[Optional[_V], str, str, bool]]:
        """5b: X's enzyme has a Rhea record (asked as the anchoring asks it: from the cache, or the fetcher) with X's substrate and product on one
        side. A step Y with that enzyme that fits the record, or states X's substrate and product on one side itself, is the correct copy (its own anchor may be missing: a step no quote backs)."""
        for a in X.rx.get("enzymes") or []:
            for acc in _enzyme_ids(self.payload, {"enzymes": [a]})[0][:2]:
                for cand in self.run.search(f"uniprot:{acc}") or []:
                    if cand.get("status") != "approved" or cand.get("transport") or cand.get("left") is None or cand.get("right") is None:
                        continue
                    left, right = [self.run.part(p) for p in cand["left"]], [self.run.part(p) for p in cand["right"]]
                    if not self.contradicts(X, left, right):
                        continue
                    best = None
                    for Y in vs:
                        if Y is X or id(Y.rx) in self.drop or not self.places.compatible(Y.place, X.place) or not (self.actor_names(a) & {n for b in Y.rx.get("enzymes") or [] for n in self.actor_names(b)}):
                            continue
                        fit, _ = _fit(self.run, [self.run.mol(n) for n in Y.ins], [self.run.mol(n) for n in Y.outs], cand)
                        # Y fits the record, or Y itself states X's substrate and product on one side as the record does (a substrate
                        # ChEBI cannot place on the record, as the urea run's "argininosuccinic acid", must not hide the correct copy)
                        agrees = fit is not None or self.covers(Y.outs, X.mi + X.mo) or self.covers(Y.ins, X.mi + X.mo)
                        if agrees and (best is None or Y.place == X.place):
                            best = (Y, cand["rhea_id"], "enzyme_record", Y.place == X.place)
                    return best or (None, cand["rhea_id"], "enzyme_record", False)
        return None

    # -- item 7: transports --------------------------------------------------------------------------------------------------
    def transports(self) -> None:
        ts = self.procs.get("transports")
        if not isinstance(ts, list):
            return
        groups: List[List[Tuple[int, Dict[str, Any]]]] = []
        for i, t in enumerate(ts):
            if not isinstance(t, dict) or not isinstance(t.get("cargo"), str) or not t["cargo"].strip():
                continue
            key = (self.places.key(t.get("from_biological_state")), self.places.key(t.get("to_biological_state")))
            for g in groups:
                g0 = g[0][1]
                if key == (self.places.key(g0.get("from_biological_state")), self.places.key(g0.get("to_biological_state"))) and self.same(t["cargo"], g0["cargo"]):
                    g.append((i, t))
                    break
            else:
                groups.append([(i, t)])
        gone: Set[int] = set()
        originals = copy.deepcopy(ts)
        for g in groups:
            if len(g) < 2:
                continue
            kept_i, kept = min(g, key=lambda x: (-len(x[1].get("transporters") or []), x[0]))
            _keep_paper_label(kept)
            words = [kept["cargo"]]
            same_states = lambda x: (x[1].get("from_biological_state"), x[1].get("to_biological_state")) == (kept.get("from_biological_state"), kept.get("to_biological_state"))
            best = max(g, key=lambda x: (same_states(x), sum(1 for w in words if _nk(w) in _nk(x[1].get("name"))), len(_nk(x[1].get("name"))), -x[0]))  # a name that tells the kept row's own states
            new_name = best[1].get("name") or kept.get("name")
            quotes = list(kept.get("evidence_quotes") or [])
            for i, t in g:
                for q in _quotes(t):
                    if not any(x.get("quote") == q for x in quotes):
                        quotes.append({"transport": t.get("name"), "quote": q})
            for i, t in g:
                if t is kept:
                    continue
                _union_actors(self.M, kept, "transporters", t.get("transporters") or [])  # the better-supported row of a transporter both copies state
                ew = kept.setdefault("elements_with_states", [])
                seen = {(_nk(e.get("element")), e.get("side"), _nk(e.get("biological_state"))) for e in ew if isinstance(e, dict)}
                for e in t.get("elements_with_states") or []:
                    if isinstance(e, dict) and (_nk(e.get("element")), e.get("side"), _nk(e.get("biological_state"))) not in seen:
                        ew.append(copy.deepcopy(e))
                gone.add(id(t))
                self.rename[str(t.get("name"))] = new_name
                self.transports_merged.append({"transport": t.get("name"), "row": i, "into": new_name, "cargo": t["cargo"], "from": t.get("from_biological_state"),
                                      "to": t.get("to_biological_state"), "reason": "same cargo, from-place and to-place", "quote": (_quotes(t) or [""])[0][:400],
                                      "original": originals[i]})
            if new_name != kept.get("name"):
                self.rename[str(kept.get("name"))] = new_name
                kept["name"] = new_name
            kept["evidence_quotes"] = quotes
            kept["consolidated_from"] = list(dict.fromkeys(list(kept.get("consolidated_from") or []) + [str(t.get("name")) for _, t in g if t is not kept]))
            LIN.record(kept, LIN.LineageEntry(
                stage="normalization", origin="paper_stated", support="derived", paper_explicit="explicit",
                reason=f"{len(g)} stated copies of one transport written once (OQ-41 consolidation)", review_required=False,
                sources=(LIN.LineageSource(source_id="paper", source_type="paper", locator="evidence quotes of the copies"),)))
            self.changes.append(1)
        if gone:
            self.procs["transports"] = [t for t in ts if id(t) not in gone]

    # -- references ----------------------------------------------------------------------------------------------------------
    def final_name(self, n: Any) -> Any:
        """The name a reference ends up with. A name a surviving step still carries is left alone (a name two steps share is not ours to move)."""
        seen = set()
        while isinstance(n, str) and n in self.rename and n not in seen and n not in self.alive:
            seen.add(n)
            n = self.rename[n]
        return n

    def rewrite_references(self) -> None:
        """Every reference to a row that is gone or renamed points at the row it became (the ``merge_states_and_duplicates`` pattern); a
        removed step's references go to its correct copy or (a lumped step) its parts."""
        p = self.payload
        self.alive = {r.get("name") for r in self.reactions if isinstance(r, dict) and id(r) not in self.drop}
        order = p.get("reaction_order")
        if isinstance(order, list):
            flat: List[Any] = []
            for x in order:
                if isinstance(x, str) and x in self.expand and x not in self.alive:
                    flat.extend(self.final_name(n) for n in self.expand[x])
                else:
                    flat.append(self.final_name(x) if isinstance(x, str) else x)
            new = list(dict.fromkeys(flat))
            if new != order:
                p["reaction_order"] = new
        for r in self.reactions:
            if isinstance(r, dict) and id(r) not in self.drop:
                for c in r.get("evidence_checks") or []:
                    via = c.get("via") if isinstance(c, dict) else None
                    if isinstance(via, str):
                        c["via"] = self.final_name(via)
                    elif isinstance(via, list):  # the producer (step_skips_intermediate) writes a list of step names
                        c["via"] = [self.final_name(x) if isinstance(x, str) else x for x in via]
        for q in p.get("quarantined_locked_reactions") or []:
            mi = q.get("merged_into") if isinstance(q, dict) else None
            if isinstance(mi, dict) and isinstance(mi.get("reaction_name"), str):
                mi["reaction_name"] = self.final_name(mi["reaction_name"])
        for key, field in (("withheld_reaction_actors", "reaction"), ("quarantined_proteins", "process")):
            for e in p.get(key) or []:
                if isinstance(e, dict) and isinstance(e.get(field), str):
                    e[field] = self.final_name(e[field])
        comp = p.get("final_payload_compartments")
        if isinstance(comp, dict) and isinstance(comp.get("reactions"), list):
            seen: Set[Any] = set()
            out = []
            for e in comp["reactions"]:
                if isinstance(e, dict) and isinstance(e.get("reaction"), str):
                    e["reaction"] = self.final_name(e["reaction"])
                    if e["reaction"] in seen:
                        continue
                    seen.add(e["reaction"])
                out.append(e)
            comp["reactions"] = out
        mg = p.get("final_payload_merge")
        if isinstance(mg, dict):
            for e in mg.get("reactions") or []:
                if isinstance(e, dict) and isinstance(e.get("into"), str):
                    e["into"] = self.final_name(e["into"])
            for key in ("deferred", "flagged"):  # the merge's notes on a step it left alone name that step as it is written now
                for e in mg.get(key) or []:
                    if isinstance(e, dict) and isinstance(e.get("reaction"), str):
                        e["reaction"] = self.final_name(e["reaction"])

    # -- what survives because states have not merged ------------------------------------------------------------------------
    def pending(self) -> List[Dict[str, Any]]:
        vs = [v for v in self.views() if v.mi and v.mo]
        out = []
        for k, a in enumerate(vs):
            for b in vs[k + 1:]:
                if a.place != b.place and self.places.compatible(a.place, b.place):
                    shadow = copy.copy(b)
                    shadow.bucket = (a.place,) + b.bucket[1:]
                    if a.bucket == shadow.bucket and self.compat(a, shadow):
                        out.append({"a": a.name, "b": b.name, "state_a": a.rx.get("biological_state"), "state_b": b.rx.get("biological_state"),
                                    "why": "same step; the two states are one place only once the state merge (OQ-50) has run"})
        ts = [t for t in self.procs.get("transports") or [] if isinstance(t, dict) and isinstance(t.get("cargo"), str) and t["cargo"].strip()]
        for k, a in enumerate(ts):
            ka = (self.places.key(a.get("from_biological_state")), self.places.key(a.get("to_biological_state")))
            for b in ts[k + 1:]:
                kb = (self.places.key(b.get("from_biological_state")), self.places.key(b.get("to_biological_state")))
                if ka != kb and all(self.places.compatible(x, y) for x, y in zip(ka, kb)) and self.same(a["cargo"], b["cargo"]):
                    out.append({"a": a.get("name"), "b": b.get("name"), "state_a": f"{a.get('from_biological_state')} -> {a.get('to_biological_state')}",
                                "state_b": f"{b.get('from_biological_state')} -> {b.get('to_biological_state')}", "kind": "transport",
                                "why": "same cargo and places; the states are one place only once the state merge (OQ-50) has run"})
        return out

    # -- the stage -----------------------------------------------------------------------------------------------------------
    def go(self) -> Dict[str, Any]:
        self.merge_duplicates()
        self.fold_enzymeless()
        self.opposite_directions()
        self.lumped()
        self.contradicting()
        self.transports()
        if self.drop:
            self.procs["reactions"] = [r for r in self.reactions if id(r) not in self.drop]
            self.changes.append(1)
        self.rewrite_references()
        if self.quarantine:
            ql = self.payload.setdefault("quarantined_locked_reactions", [])
            if isinstance(ql, list):
                ql.extend(self.quarantine)
        return {}


def consolidate_reactions(payload: Dict[str, Any], ctx: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The stage. Changes ``payload`` in place; returns the report. Never raises: a failure restores the payload. Idempotent: a payload
    it has consolidated is returned unchanged (and without a record). OFF in code: it does nothing unless ``T2PW_CONSOLIDATION`` is 1 / true /
    yes / on (the kit and the server environment must set it, neither does yet; PLAN 9, section 3 of the OQ-41 RESULT)."""
    if not consolidation_enabled():
        return {"skipped": "switch_off", "switch": CONSOLIDATION_SWITCH}
    ctx = ctx if isinstance(ctx, dict) else {}
    procs = payload.get("processes") if isinstance(payload, dict) and isinstance(payload.get("processes"), dict) else {}
    if not (procs.get("reactions") or procs.get("transports")):
        return {"skipped": "no_reactions"}
    snapshot = copy.deepcopy(payload)
    try:
        report: Dict[str, Any] = {"reactions_before": len(procs.get("reactions") or []), "transports_before": len(procs.get("transports") or []),
                                  "merged": [], "removed": [], "flagged": [], "participants_flagged": [], "transports_merged": [],
                                  "enzymes": {"dropped": [], "mismatch": [], "alternatives": [], "all_unnamed": [], "kept_as_alternative": [], "kept_unnamed": []}, "rounds": 0}
        changed = False
        for _ in range(3):  # a merged step has other enzymes now: the anchoring looks at it again, and what it finds may merge with another step
            c = _Consol(payload, ctx)
            c.go()
            report["rounds"] += 1
            for k in ("merged", "removed", "flagged", "participants_flagged", "transports_merged"):
                report[k].extend(x for x in getattr(c, k) if x not in report[k])
            for k, v in c.enzymes.items():
                report["enzymes"][k].extend(x for x in v if x not in report["enzymes"][k])
            report["pending_state_merge"] = c.pending()
            report["net"] = {"requests": c.net.requests, "cache_hits": c.net.hits, "unanswered": c.net.unanswered, "rhea_answers": c.net.rhea_answers}
            if not c.changes:
                break
            changed = True
            if not anchoring_enabled():
                break
            rr = anchor_reactions(payload, ctx)
            report.setdefault("anchoring_rounds", []).append({k: rr[k] for k in ("anchored_specific", "anchored_generic", "already_anchored", "participants_added", "compounds_added", "compounds_reused") if k in rr})
        report["reactions_after"], report["transports_after"] = len(procs.get("reactions") or []), len(procs.get("transports") or [])
        if changed:
            rec = payload.get(CONSOLIDATION_FIELD) if isinstance(payload.get(CONSOLIDATION_FIELD), dict) else {"schema": 1, "merged": [], "removed": [], "flagged": [],
                                                                                                                    "enzymes": {}, "participants_flagged": [], "transports_merged": []}
            for k in ("merged", "removed", "flagged", "participants_flagged", "transports_merged"):
                rec.setdefault(k, []).extend(copy.deepcopy(x) for x in report[k] if x not in rec.get(k, []))
            for k, v in report["enzymes"].items():
                rec.setdefault("enzymes", {}).setdefault(k, []).extend(copy.deepcopy(x) for x in v if x not in rec["enzymes"].get(k, []))
            rec["counts"] = {"reactions_after": report["reactions_after"], "transports_after": report["transports_after"]}
            payload[CONSOLIDATION_FIELD] = rec
        return report
    except Exception as exc:  # noqa: BLE001 - fail open: the payload is as it was
        payload.clear()
        payload.update(snapshot)
        return {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
