"""Source and id counter (task F2, criteria A2 and A3). READ-ONLY over a finished run folder.

    python -m t2pw.vision.checks.source_count <run_folder> [--out DIR] [--runs-file TSV] [--paper-text slug=path ...]
                                                  [--texts DIR] [--styles auto,bands,cell,spine] [--label NAME]

``<run_folder>`` holds one sub folder per pathway (the OQ kit layout): ``final_payload.json``, ``served.sbml``, ``<style>.svg``.
Writes ``<label>.json`` and ``<label>.md`` to ``--out`` (default: ``source_count/`` beside the run folder; never inside it).
Exit code 0 whenever it ran.

What is counted. An ELEMENT is a species (one per molecule name), a reaction (a reaction or a transport) or a compartment that the
SBML or the drawing shows. It is SOURCED only when something real stands behind it on the payload row:
  (a) a database record: a known database name plus a well-formed id (CHEBI, UniProt, Rhea, PathBank ...), tier 2 (local PathBank
      data) or 3 (online curated: UniProt API, Rhea);
  (b) a paper quote that is found in its source text (tier 1: the user's text, V8's matcher; tier 4: another paper, needs its text
      in ``--texts``). A quote under 20 characters is NOT accepted (it is found in any text); the number of elements that only a
      short quote would save is reported apart. A quote that belongs to a step counts for a molecule only if it names the molecule;
  (c) a named rule (lineage source type ``rule``/``named_rule`` with a name), tier 5. The written rule list does not exist yet.
A step merged by OQ-41 also counts the quotes of its copies (``evidence_quotes``); a regulation link's quote counts for the regulator and the target it names
(``entity_1`` / ``entity_2``). A quote about a "cell line" or "cell culture" is no source for the place "cell". Links are no elements: the number of links without a
verified quote is reported beside A2. A provenance label (paper / db / inferred / default) alone is never a source. An element the SBML or drawing shows that has no
payload row is UNSOURCED (a molecule named only inside a process is "undeclared"; the count says whether a step quote names it).

Small molecule = payload ``compounds`` row (needs ChEBI); protein = ``proteins`` row (needs UniProt); a protein complex needs a
UniProt id for every component. "Visibly flagged": see ``_svg_flagged`` and ``_sbml_flagged`` (drawings from before F5 carry no such
marker; the finding is then in ``findings``)."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from t2pw.pipeline.name_keys import reference_key as _rk
from t2pw.vision.checks import faithfulness as FA
from t2pw.service import paper_names as PN
from t2pw.vision.checks import output_checks as OC
from t2pw.vision.extend import literature as LIT

SC = OC.SC
MIN_QUOTE = LIT.MIN_QUOTE
STYLES = ("auto", "bands", "cell", "spine")
MOLECULE_SECTIONS = {"compounds": "compound", "proteins": "protein", "protein_complexes": "protein_complex", "nucleic_acids": "nucleic_acid"}
COMPARTMENT_SECTIONS = ("subcellular_locations", "tissues", "cell_types")
PLACEHOLDER = {"", "unknown", "none", "null", "n/a", "na", "0", "unresolved"}

_UNIPROT = r"(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?:-\d+)?"
DB_ID = {  # database name -> well-formed id (upper-cased). A db name not in this table is not a source.
    "chebi": r"(?:CHEBI:)?\d+", "kegg": r"[CDGKMR]\d{5}", "hmdb": r"HMDB\d{5,10}", "pubchem": r"\d+", "drugbank": r"DB\d{5}",
    "cas": r"\d{2,7}-\d{2}-\d", "chemspider": r"\d+", "biocyc": r"[A-Z0-9][A-Z0-9_+\-.,'*]*", "uniprot": _UNIPROT, "rhea": r"(?:RHEA:)?\d+",
    "pathbank_compound": r"\d+", "pathbank_protein": r"\d+", "pathbank_complex": r"\d+", "pathbank_protein_complex": r"\d+",
    "go": r"GO:\d{7}", "reactome": r"R-[A-Z]{3}-\d+",
}
DB_ALIAS = {"pathbank_compound_id": "pathbank_compound", "pathbank_protein_id": "pathbank_protein", "pathbank_complex_id": "pathbank_complex",
            "pathbank_protein_complex_id": "pathbank_protein_complex", "kegg.compound": "kegg", "pubchem.compound": "pubchem",
            "chebi_id": "chebi", "kegg_id": "kegg", "hmdb_id": "hmdb", "pubchem_cid": "pubchem", "drugbank_id": "drugbank", "uniprot_id": "uniprot"}
RULE_NAMES: frozenset = frozenset()  # the written rule list (F3) does not exist yet; tier 5 fires only for a name in it (casefolded). Fill when F3 lands.
ONLINE_DB = ("rhea",)  # tier 3 whatever the locator; uniprot is tier 3 only when it came through the API (see _db_tier)
NO_ID_FLAG = re.compile(r"\b(no|without|missing|lacks?|unmapped|unresolved|not (?:found|mapped|resolved))\b.{0,40}"
                        r"\b(ids?|identifiers?|chebi|uniprot|database (?:record|id))\b|\b(?:unmapped|no[- ]?id|ungrounded)\b", re.I)
NOT_STATED = "not_stated"                  # OQ-50 place basis (locations.NOT_STATED); payload "basis"/"place_basis", SBML t2pw:placeBasis
NOT_STATED_NAME = "location not stated"   # the one name of a place that is not stated, in the drawing and the SBML (locations.NOT_STATED_NAME)
SVG_FLAG_CLASS = {"noid", "no-id", "no_id", "unmapped", "unsourced", "ungrounded", "unverified", "flagged", "noident"}
SVG_FLAG_ATTR = {"data-noid", "data-no-id", "data-unmapped", "data-unsourced", "data-flag", "data-flagged"}


# ------------------------------------------------------------------------------------------------------------ helpers
def _l(v: Any) -> list:
    return v if isinstance(v, list) else []


def _d(v: Any) -> dict:
    return v if isinstance(v, dict) else {}


def _c(v: Any) -> str:
    return re.sub(r"\s+", " ", str(v or "").strip())


def _short(s: Any, n: int = 160) -> str:
    s = _c(s)
    return s if len(s) <= n else s[: n - 1] + "…"


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _norm_id(db: str, value: Any) -> str:
    return str(value).strip().upper() if value is not None else ""


def _valid(db: str, value: Any) -> Optional[str]:
    """The upper-cased id when ``db`` is a known database and the id is well formed, else None."""
    db = DB_ALIAS.get(str(db).lower(), str(db).lower())
    v = _norm_id(db, value)
    if v.lower() in PLACEHOLDER or db not in DB_ID or re.fullmatch(r"(?:[A-Z]+:)?0+", v):  # "CHEBI:0", "00", "RHEA:0" are no id (as F5 reads them)
        return None
    return v if re.fullmatch(DB_ID[db], v) else None


# ------------------------------------------------------------------------------------------------------- paper text, quotes
class PaperText:
    """The run's source text: the file when found, else the payload's own ``source_text_index`` (tokens only, no punctuation)."""

    def __init__(self, raw: Optional[str], label: str, index: Optional[str] = None):
        self.raw, self.label, self.index = raw, label, index
        self.fold = FA.fold_text(raw) if raw else ""


def _tokens(s: Any) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", FA.fold_text(s)))


def quote_status(quote: Any, text: Optional[PaperText]) -> str:
    """ADAPTER over the existing matchers (V8 ``literature.quote_in``, ``faithfulness.quote_in``); F1's shared matcher replaces this body.
    Returns verbatim | fragments | short (found, but under MIN_QUOTE characters) | no | none (no quote / no text)."""
    if not isinstance(quote, str) or not quote.strip() or text is None:
        return "none"
    long_enough = len(LIT.normalise(quote)) >= MIN_QUOTE
    if text.raw:
        if long_enough and LIT.quote_in(quote, text.raw):
            return "verbatim"
        r = FA.quote_in(quote, text.fold, fn=FA.fold_text)
        if r == "verbatim":
            return "verbatim" if long_enough else "short"
        return r if r == "fragments" and long_enough else "no"
    if text.index:
        q = _tokens(quote)
        if q and (" " + q + " ") in (" " + text.index + " "):
            return "verbatim" if len(q) >= MIN_QUOTE else "short"
    return "no"


class GateIndex:
    """F1's quote-gate record (``payload["quote_gate"]``): the quotes it dropped (never a source) and left unchecked (not verified).
    A quote is matched by its whitespace-collapsed text, else by F1's ``quote_hash`` (sha256 of the stripped quote, first 16 hex).
    A payload without the key gives an empty index and changes nothing."""

    def __init__(self, payload: dict):
        self.text: Dict[str, str] = {}
        self.hash: Dict[str, str] = {}
        recs = [r for r in _l(payload.get("quote_gate")) if isinstance(r, dict) and r.get("action") in ("dropped", "not_checked")]
        for r in sorted(recs, key=lambda r: r["action"] != "not_checked"):  # a "dropped" record wins over a "not_checked" one
            if _c(r.get("quote")):
                self.text[_c(r["quote"])] = r["action"]
            if r.get("quote_hash"):
                self.hash[str(r["quote_hash"])] = r["action"]
        self.summary = _d(payload.get("quote_gate_summary"))
        self.n = {a: sum(1 for r in recs if r["action"] == a) for a in ("dropped", "not_checked")}

    def action(self, quote: Any) -> Optional[str]:
        q = _c(quote)
        if not q:
            return None
        return self.text.get(q) or self.hash.get(hashlib.sha256(q.encode("utf-8")).hexdigest()[:16])


def _basis_not_stated(row: Any) -> bool:
    return isinstance(row, dict) and any(str(row.get(k) or "").strip().casefold() == NOT_STATED for k in ("basis", "place_basis"))


def _merged_quotes(row: dict) -> List[str]:
    """OQ-41 keeps the quote of every copy it merged in ``evidence_quotes`` ([{"reaction" or "transport": name, "quote": text}])."""
    return [q["quote"] for q in _l(row.get("evidence_quotes")) if isinstance(q, dict) and isinstance(q.get("quote"), str) and q["quote"].strip()]


CULTURE = re.compile(r"\bcells?[- ](?:lines?|cultures?)\b")   # an experiment, not a place


def _is_place_cell(name: str) -> bool:
    return FA.fold_text(name) in ("cell", "cells")


def _says_cell_as_place(quote: str) -> bool:
    """The quote says the word "cell" outside "cell line" / "cell culture"."""
    return re.search(r"\bcells?\b", CULTURE.sub(" ", FA.fold_text(quote))) is not None


class MainNames(list):
    """The names a STEP quote must carry (a main input / output / the cargo, with the row's synonyms and the paper's own abbreviations)."""


ENZYME_AFTER = re.compile(r"\s+[a-z0-9\-]*(?:ase|ases|transporter|transporters|permease|carrier|exporter|importer|channel)(?![0-9a-z])")


def _name_hits(quote: str, n: str) -> List[Tuple[str, int]]:
    """(folded-or-lower text, end) of every whole-word occurrence of the name in the quote. A name of three characters or less is compared
    WITH its case ("NO" is nitric oxide, never the word "no"); longer names are folded."""
    n = n.strip() if isinstance(n, str) else ""
    if not n:
        return []
    if len(n) <= 3:
        low = quote.lower()
        return [(low, m.end()) for m in re.finditer(r"(?<![0-9A-Za-z])%s(?![0-9A-Za-z])" % re.escape(n), quote)]
    f, qn = FA.fold_text(n), FA.fold_text(quote)
    return [(qn, m.end()) for m in re.finditer(r"(?<![0-9a-z])%s(?![0-9a-z])" % re.escape(f), qn)] if f else []


def _mentions(quote: str, names: List[str]) -> bool:
    if isinstance(names, MainNames):  # "DAPA aminotransferase", "KAPA synthase" is the enzyme's name, not the molecule
        return any(not ENZYME_AFTER.match(t, e) for n in names for t, e in _name_hits(quote, n))
    return any(_name_hits(quote, n) for n in names if _c(n))


def _enzyme_only(quote: str, names: List[str]) -> bool:
    """A main name IS in the quote, but only as the start of an enzyme's name ("DAPA aminotransferase")."""
    hits = [ENZYME_AFTER.match(t, e) is not None for n in names for t, e in _name_hits(quote, n)]
    return bool(hits) and all(hits)


# ------------------------------------------------------------------------------------------------------------- payload index
class PayloadIndex:
    def __init__(self, payload: dict):
        ents = _d(payload.get("entities"))
        self.molecules: List[dict] = []   # {kind, section, idx, row, keys}
        self.compartments: List[dict] = []
        for sec, kind in MOLECULE_SECTIONS.items():
            for i, r in enumerate(_l(ents.get(sec))):
                if isinstance(r, dict) and _c(r.get("name")):
                    self.molecules.append({"kind": kind, "section": sec, "idx": i, "row": r, "keys": self._keys(r)})
        for sec in COMPARTMENT_SECTIONS:
            for i, r in enumerate(_l(ents.get(sec))):
                if isinstance(r, dict) and _c(r.get("name")):
                    self.compartments.append({"kind": "compartment", "section": sec, "idx": i, "row": r, "keys": self._keys(r)})
        self.reactions = [r for r in _l(_d(payload.get("processes")).get("reactions")) if isinstance(r, dict)]
        self.transports = [r for r in _l(_d(payload.get("processes")).get("transports")) if isinstance(r, dict)]
        self.states = [r for r in _l(payload.get("biological_states")) if isinstance(r, dict)]
        self.element_locations = _d(payload.get("element_locations"))
        self.step_quotes = self._step_quotes(payload)

    @staticmethod
    def _keys(row: dict) -> set:
        return {k for k in (_rk(n) for n in OC._alias_names(row)) if k}

    def carried_keys(self, row: dict) -> set:
        return {k for k in (_rk(n) for n in OC._carried_names(row)) if k}

    def find(self, pool: List[dict], name: str, prefer: Optional[str] = None) -> List[dict]:
        k = _rk(name)
        hit = [m for m in pool if k and k in m["keys"]]
        if not hit:
            hit = [m for m in pool if k and k in self.carried_keys(m["row"])]
        if prefer and any(m["kind"] == prefer for m in hit):
            hit = [m for m in hit if m["kind"] == prefer]
        return hit

    def _step_quotes(self, payload: dict) -> List[Tuple[str, str, List[str]]]:
        """(via, quote, names the step mentions): every step quote with the names of its participants."""
        out = []
        for plist, tag in (("reactions", "reaction"), ("transports", "transport"), ("interactions", "interaction")):
            for i, p in enumerate(_l(_d(payload.get("processes")).get(plist))):
                if not isinstance(p, dict):
                    continue
                names = [x for f in ("inputs", "outputs") for x in _l(p.get(f)) if isinstance(x, str)] + [p.get("cargo")]
                names += [e.get("element") for e in _l(p.get("elements_with_states")) if isinstance(e, dict)]
                names += [p.get("entity_1"), p.get("entity_2")]  # a link (regulation) has a regulator and a target, not inputs and outputs
                names = [n for n in names if isinstance(n, str)]
                via = "%s %d (%s)" % (tag, i + 1, _short(p.get("name"), 40))
                if isinstance(p.get("evidence"), str) and p["evidence"].strip():
                    out.append((via, _c(p.get("evidence")), names))
                for q in _merged_quotes(p):  # OQ-41: the quotes of the steps merged into this one
                    if _c(q) != _c(p.get("evidence")):
                        out.append((via + " merged copy", _c(q), names))
                for f in ("enzymes", "modifiers", "transporters"):
                    for a in _l(p.get(f)):
                        if isinstance(a, dict) and isinstance(a.get("evidence"), str) and a["evidence"].strip():
                            nm = a.get("entity") or a.get("protein") or a.get("name")
                            out.append((via + " " + f[:-1], _c(a["evidence"]), [nm] if isinstance(nm, str) else []))
        return out


# --------------------------------------------------------------------------------------------------------------- sourcing
def _lineage(row: dict) -> List[dict]:
    return [e for e in _l(row.get("provenance_lineage")) if isinstance(e, dict)]


def _db_tier(db: str, row: dict, locator: str = "") -> int:
    if db in ONLINE_DB:
        return 3
    mm = _d(row.get("mapping_meta"))
    if db == "uniprot" and ("api" in str(locator).lower() or str(mm.get("source")) == "api" or str(mm.get("provider")).lower() == "uniprot"):
        return 3
    return 2


def _guarded_ids(row: dict) -> set:
    """``vision.payload.grounded_ids``: the ids the PWML writer's compound guard does not refuse. Fail closed: unreadable -> none."""
    from t2pw.vision.payload import grounded_ids
    try:
        return grounded_ids(row)
    except Exception:  # noqa: BLE001
        return set()


def _guard_allows(allowed: set, key: str, value: Any) -> bool:
    v = str(value).strip().lower()
    for ns in {DB_ALIAS.get(key, key).lower(), (key[:-3] if key.endswith("_id") else key).lower()}:
        if (ns, v[len(ns) + 1:] if v.startswith(ns + ":") else v) in allowed:
            return True
    return False


def db_sources(row: dict, kind: str) -> List[dict]:
    """Well-formed database ids on the row (row fields, ``mapped_ids``, lineage sources, Rhea completion; complex: its components)."""
    found: Dict[Tuple[str, str], dict] = {}

    rej = set()  # ids the mapper rejected but may have left on the row: never "verified"
    for k, v in _d(_d(row.get("mapping_meta")).get("rejected_mapped_ids")).items():
        for x in v if isinstance(v, list) else [v]:
            r = _valid(k, x)
            if r:
                rej.add((DB_ALIAS.get(str(k).lower(), str(k).lower()), re.sub(r"^[A-Z]+:", "", r)))

    def add(db, value, tier, verified, via):
        v = _valid(db, value)
        if v:
            d = DB_ALIAS.get(str(db).lower(), str(db).lower())
            if (d, re.sub(r"^[A-Z]+:", "", v)) in rej:
                verified = False
            found.setdefault((d, v), {"type": "db", "db": d, "id": v, "tier": tier, "verified": verified, "via": via})

    unverified = str(row.get("db_status") or "").endswith("unverified")
    mi = _d(row.get("mapped_ids"))
    molecule = kind != "reaction"
    allowed = _guarded_ids(row) if kind == "compound" else None  # the repo's compound id guard (VIS-20/21): a refused id is not on the row
    for k, v in list(row.items()) + list(mi.items()):
        if k in DB_ID or k in DB_ALIAS:
            if allowed is not None and not _guard_allows(allowed, k, v):
                continue
            add(k, v, _db_tier(DB_ALIAS.get(k, k), row), not unverified, "row field " + k)
    on_row = {(d, re.sub(r"^[A-Z]+:", "", i)) for (d, i) in found}
    for e in _lineage(row):
        if e.get("origin") not in ("database_grounded", "rule", "named_rule"):
            continue
        for s in _l(e.get("sources")):
            if isinstance(s, dict):
                t = str(s.get("source_type") or "").lower()
                if t in ("rule", "named_rule"):
                    if _c(s.get("source_id")).casefold() in RULE_NAMES:
                        found[("rule", _c(s["source_id"]))] = {"type": "rule", "rule": _c(s["source_id"]), "tier": 5, "verified": True, "via": "lineage"}
                elif molecule:  # a lineage id counts for a molecule only when the row itself carries it (a rejected id stays in lineage)
                    d, i = DB_ALIAS.get(t, t), _valid(t, s.get("source_id"))
                    if i and (d, re.sub(r"^[A-Z]+:", "", i)) in on_row:
                        add(t, s.get("source_id"), _db_tier(d, row, s.get("locator")), e.get("support") == "direct", "lineage " + str(e.get("stage")))
                else:
                    add(t, s.get("source_id"), _db_tier(DB_ALIAS.get(t, t), row, s.get("locator")), e.get("support") == "direct", "lineage " + str(e.get("stage")))
    comp = _d(row.get("completion"))
    if comp.get("rhea_id"):
        add("rhea", comp["rhea_id"], 3, True, "completion")
    if kind == "protein_complex" and not found:  # a complex is grounded when every component is
        comps = [c for c in _l(row.get("components")) if isinstance(c, dict)]
        ups = [_valid("uniprot", _d(c.get("mapped_ids")).get("uniprot") or c.get("uniprot")) for c in comps]
        if comps and all(ups):
            for u in ups:
                found.setdefault(("uniprot", u), {"type": "db", "db": "uniprot", "id": u, "tier": 2, "verified": True, "via": "every component"})
    return list(found.values())


def has_id(rows: List[dict], kind: str) -> Dict[str, Any]:
    """{"chebi": bool, "uniprot": bool, "any": bool} over the (merged) rows of one molecule."""
    chebi = uni = anyid = False
    ver = {"chebi": False, "uniprot": False, "any": False}
    for r in rows:
        srcs = db_sources(r, kind)
        anyid = anyid or any(s["type"] == "db" for s in srcs)
        chebi = chebi or any(s.get("db") == "chebi" for s in srcs)
        ver["any"] = ver["any"] or any(s["type"] == "db" and s["verified"] for s in srcs)
        ver["chebi"] = ver["chebi"] or any(s.get("db") == "chebi" and s["verified"] for s in srcs)
        ver["uniprot"] = ver["uniprot"] or any(s.get("db") == "uniprot" and s["verified"] for s in srcs)
        if kind == "protein_complex":
            comps = [c for c in _l(r.get("components")) if isinstance(c, dict)]
            uni = uni or bool(comps and all(_valid("uniprot", _d(c.get("mapped_ids")).get("uniprot") or c.get("uniprot")) for c in comps))
        else:
            uni = uni or any(s.get("db") == "uniprot" for s in srcs)
    return {"chebi": chebi, "uniprot": uni, "any": anyid, "verified": ver}


def _paper_label(text: Optional[PaperText], pathway: dict) -> str:
    pm = _d(pathway.get("pmid")).get("value")
    return ("%s%s" % (text.label if text else "no source text", "; PMID " + str(pm) if pm else "")).strip()


def quote_sources(quotes: List[Tuple[str, str, Optional[List[str]]]], text: Optional[PaperText], label: str, other: Dict[str, str],
                  rows: List[dict], gate: Optional[GateIndex] = None, info: Optional[dict] = None) -> Tuple[List[dict], bool, int]:
    """(sources from verified quotes, a short quote would have counted, quotes tried). ``quotes`` = (via, quote, names-or-None):
    names given -> the quote must name the element. ``gate`` (F1 record): a dropped quote is never a source, a not-checked quote is
    not a source either; ``info`` (a dict) gets ``dropped`` / ``not_checked`` set True when one was met."""
    out, short = [], False
    info = info if info is not None else {}
    for via, q, names in quotes:
        if names is not None and not _mentions(q, names):
            continue
        act = gate.action(q) if gate else None
        if act:
            info[act] = True
            continue
        st = quote_status(q, text)
        if st in ("verbatim", "fragments"):
            out.append({"type": "quote", "via": via, "quote": _short(q), "match": st, "source": label, "tier": 1, "verified": True})
        elif st == "short":
            short = True
    for r in rows:  # tier 4: a quote from another paper, checked in that paper's own text
        for e in _lineage(r):
            if e.get("origin") != "rag_literature":
                continue
            for s in _l(e.get("sources")):
                sid = str(_d(s).get("source_id") or "").strip()
                body = other.get(sid) or other.get(re.sub(r"\D", "", sid))
                quote = _c(r.get("evidence")) if isinstance(r.get("evidence"), str) else ""
                if body and quote and not (gate and gate.action(quote) == "dropped") and LIT.quote_in(quote, body):
                    out.append({"type": "quote", "via": "other paper " + sid, "quote": _short(quote), "match": "verbatim", "source": sid, "tier": 4, "verified": True})
    return out, short, len(quotes)


# -------------------------------------------------------------------------------------------------------- SBML and SVG reading
def read_sbml(text: str) -> Dict[str, Any]:
    """OC.sbml_facts plus, per species id, the t2pw ids, the notes text and the t2pw tags (for the flag test)."""
    facts = OC.sbml_facts(text)
    root = ET.fromstring(text.encode("utf-8"))
    extra: Dict[str, dict] = {}
    for el in root.iter():
        if _local(el.tag) in ("species", "reaction", "compartment") and el.get("id"):
            ids, tags, notes, pb = [], [], "", []
            for sub in el.iter():
                ln = _local(sub.tag)
                if ln == "placeBasis":
                    pb.append(str(sub.get("basis") or "").strip().casefold())
                if ln == "id" and sub.get("db"):
                    ids.append((sub.get("db"), sub.get("id")))
                elif ln == "notes":
                    notes = " ".join(t.strip() for t in sub.itertext() if t.strip())
                elif sub.tag.startswith("{urn:t2pw") and ln not in ("info", "id", "entity", "synonym", "geneName", "stoichiometry"):
                    tags.append(ln + " " + " ".join(sub.attrib.values()) + " " + (sub.text or ""))
            extra[el.get("id")] = {"ids": ids, "notes": notes, "tags": tags, "place_basis": pb, "xml": ET.tostring(el, encoding="unicode")}
    facts["extra"] = extra
    return facts


def _sbml_flagged(ex: dict) -> bool:
    """A species is flagged in the SBML when its notes or t2pw tags say it has no identifier (see NO_ID_FLAG), or a t2pw:id says unmapped."""
    return bool(NO_ID_FLAG.search(ex.get("notes", "")) or any(NO_ID_FLAG.search(t) for t in ex.get("tags", [])))


def _title(g) -> str:
    return "".join(t.text or "" for t in g if t.tag == SC.NS + "title")


FOLD_NOTE = re.compile(r"\s+(?:\((?:\d+ rows? in data share this name|same compound as |same protein as |database name: |name not in the entity list)|- known place: )")  # drawing_model fold notes on line 1


def _node_name(title: str, classes: Tuple[str, ...] = ()) -> Tuple[str, str]:
    """(name, kind) of a node title. OQ-60 titles run over several lines (``ADH1\\ndatabase name: ...``): the name is the first line only,
    without the fold notes the drawing model writes after it; ``[kind]`` is read from the end of the title (or line 1)."""
    t = title.strip()
    first = t.split("\n", 1)[0].strip()
    m = re.search(r"\[([^\]]*)\]\s*$", t) or re.search(r"\[([^\]]*)\]\s*$", first)
    kind = m.group(1).strip() if m else ""  # ponytail: no node-class fallback; the node's data-ent gives the type
    first = re.sub(r"\s*\[[^\]]*\]\s*$", "", first)
    return FOLD_NOTE.split(first)[0].strip(), kind


def _svg_flagged(g) -> bool:
    """A drawn node is flagged when the renderer gives it a flag class or attribute, a badge/title/text naming a missing id."""
    classes = set((g.get("class") or "").split())
    for el in g.iter():
        classes |= set((el.get("class") or "").split()) if el is not g else set()
    if classes & SVG_FLAG_CLASS or any(a in g.attrib for a in SVG_FLAG_ATTR):
        return True
    badge = " ".join(t for el in g.iter() if "badge" in (el.get("class") or "") for t in el.itertext())
    return bool(NO_ID_FLAG.search(badge) or NO_ID_FLAG.search(re.sub(r"\[[^\]]*\]", "", _title(g))))


def read_svg(svg: str) -> Optional[dict]:
    root, view = OC._svg_views(svg)
    if view is None:
        return None
    jn, _edges, nodes = SC.scan(view)
    drawn_nodes = []
    for n in nodes:
        name, kind = _node_name(_title(n), tuple((n.get("class") or "").split()))
        classes = (n.get("class") or "").split()
        raw = _title(n).strip().split("\n", 1)[0].strip()   # line 1 as drawn: the name, its fold notes, maybe a [kind]
        drawn_nodes.append({"name": name, "kind": kind, "class": classes, "flagged": _svg_flagged(n), "comp": n.get("data-comp") or "",
                            "raw": raw, "bare": re.sub(r"\s*\[[^\]]*\]\s*$", "", raw), "ent": (n.get("data-ent") or "").split(":")[0]})
    steps = []
    for els in jn.values():
        g = els[0]
        steps.append({"name": _title(g).split("\n")[0].split(" | ")[0].strip(), "keys": (g.get("data-k") or "").split()})
    comps = {n["comp"] for n in drawn_nodes if n["comp"]}
    for g in view.iter():
        if g.tag == SC.NS + "g" and "band" in (g.get("class") or "").split() and g.get("data-role") != "iface" and g.get("data-comp"):
            comps.add(g.get("data-comp"))
    return {"nodes": drawn_nodes, "steps": steps, "compartments": sorted(comps)}


# --------------------------------------------------------------------------------------------------------------- the count
SBML_KIND = {"compound": "compound", "protein": "protein", "complex": "protein_complex", "protein_complex": "protein_complex",
             "nucleic_acid": "nucleic_acid", "undeclared": "undeclared"}


def count_pathway(slug: str, payload: dict, sbml_text: Optional[str], svgs: Dict[str, str], text: Optional[PaperText],
                  other_texts: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    pi = PayloadIndex(payload)
    gate = GateIndex(payload)
    other = other_texts or {}
    label = _paper_label(text, _d(payload.get("final_payload_pathway")))
    els: Dict[Tuple[str, str], dict] = {}
    findings: List[str] = []

    def element(kind: str, ident: str, name: str, **kw) -> dict:
        e = els.setdefault((kind, ident), {"kind": kind, "ident": ident, "name": name, "seen_in": [], "rows": [], "flags": {}, **kw})
        return e

    def see(e, where, flagged=None):
        if where not in e["seen_in"]:
            e["seen_in"].append(where)
        if flagged is not None:
            e["flags"][where] = e["flags"].get(where, True) and flagged  # a name drawn twice is flagged only if every node is

    def species_for(name: str, kind_hint: Optional[str]):
        hit = pi.find(pi.molecules, name, SBML_KIND.get(kind_hint or ""))
        if hit:
            h = hit[0]
            e = element("species", "%s/%d" % (h["section"], h["idx"]), h["row"].get("name") or name, subkind=h["kind"])
            e["rows"] = [m["row"] for m in hit if m["kind"] == h["kind"]]
            return e
        return element("species", "undeclared:" + _rk(name), name, subkind="undeclared")

    def compartment_for(name: str):
        hit = pi.find(pi.compartments, name)
        if hit:
            h = hit[0]
            e = element("compartment", "%s/%d" % (h["section"], h["idx"]), h["row"].get("name") or name, subkind=h["section"])
            e["rows"] = [h["row"]]
            return e
        # a compartment that is only a biological state's place or tissue (state rows carry quote and aliases)
        return element("compartment", "undeclared:" + _rk(name), name, subkind="undeclared")

    def step_for(kind: str, idx: Optional[int], name: str):
        pool = pi.reactions if kind == "reaction" else pi.transports
        tag = kind
        if idx is not None and 0 <= idx < len(pool) and (not name or _rk(pool[idx].get("name")) == _rk(name)):
            use = idx
        else:
            cands = [i for i, p in enumerate(pool) if _rk(p.get("name")) == _rk(name)]
            use = cands[0] if cands else None
            if idx is not None and use is not None and use != idx:
                findings.append("%s %s: index %s names a different step than %r; matched by name to #%d" % (tag, slug, idx + 1, name, use + 1))
        if use is None:
            return element("reaction", "undeclared:%s:%s" % (tag, _rk(name)), name, subkind=tag + " (not in payload)")
        e = element("reaction", "%s/%d" % (tag, use), pool[use].get("name") or name, subkind=tag)
        e["rows"] = [pool[use]]
        return e

    abbr_cache: Dict[str, Any] = {}

    def main_names(step: dict) -> MainNames:
        """Main participants of a reaction / transport: inputs, outputs, cargo (currency molecules left out) with recorded synonyms and the
        paper's own abbreviations (``paper_names``). ponytail: when only currency molecules are listed they stay."""
        if "ab" not in abbr_cache:
            ents = [type("E", (), {"key": "%s/%d" % (m["section"], m["idx"]), "aliases": [a for a in OC._alias_names(m["row"]) if _c(a)]}) for m in pi.molecules]
            abbr_cache["ab"] = PN.paper_abbreviations(text.raw, ents)[0] if text is not None and text.raw else {}
        raw = [x for f in ("inputs", "outputs") for x in _l(step.get(f)) if isinstance(x, str)] + ([step["cargo"]] if isinstance(step.get("cargo"), str) else [])
        keep = [x for x in raw if PN.norm(x) not in PN.COFACTORS] or raw
        out, keys = [], set()
        for x in keep:
            out.append(x)
            for m in pi.find(pi.molecules, x):
                out += OC._alias_names(m["row"])
                keys.add("%s/%d" % (m["section"], m["idx"]))
        out += [a for a, k in abbr_cache["ab"].items() if k in keys]
        return MainNames(n for n in out if isinstance(n, str) and _c(n))

    def drawn_name(n: dict) -> str:
        """The payload name a drawn node stands for. Not by the wording of the notes after it: the whole first line is looked up first, then
        the line without a trailing [kind]; only then each cut at " (" from the right (a name that ends in its own "(...)" must win over
        a shorter name of another row: "Kdo-lipid A (LpxL product)" is not "Kdo-lipid A"); if no row matches the fold notes are stripped.
        ponytail: a name not in the payload whose text before " (" is a known name counts as that name ("NAD (form x)" -> NAD)."""
        cuts = [b[:m.start()].rstrip() for b in (n["raw"], n["bare"]) for m in reversed(list(re.finditer(r" \(", b)))]
        for c in [n["name"], n["raw"], n["bare"]] + cuts:
            if c and (pi.find(pi.molecules, c) or pi.find(pi.compartments, c)):
                return c
        return n["name"]

    # ---- SBML
    facts = read_sbml(sbml_text) if sbml_text else None
    if facts:
        sp_seen = set()
        for sid, s in sorted(facts["species"].items()):
            e = species_for(s["name"], s["kind"])
            ex = facts["extra"].get(sid, {})
            see(e, "sbml:" + sid, _sbml_flagged(ex))
            e.setdefault("sbml_ids", []).extend(ex.get("ids", []))
            sp_seen.add(sid)
        for r in facts["reactions"]:
            e = step_for(r["kind"], r["idx"], r["name"])
            see(e, "sbml:" + r["id"])
            e.setdefault("sbml_xml", []).append(facts["extra"].get(r["id"], {}).get("xml", ""))
            e.setdefault("place_basis", []).extend(facts["extra"].get(r["id"], {}).get("place_basis", []))
        for cid, cname in facts["compartments"].items():
            e = compartment_for(cname)
            see(e, "sbml:" + cid)
    # ---- drawing (every style that exists)
    bad_svgs: List[str] = []
    for style, svg in svgs.items():
        try:
            d = read_svg(svg)
        except Exception:  # noqa: BLE001  a cut-off SVG
            d = None
        if d is None:
            findings.append("%s: %s.svg has no readable view" % (slug, style))
            bad_svgs.append(style)
            continue
        if not d["nodes"]:
            findings.append("%s: %s.svg draws no node" % (slug, style))
            bad_svgs.append(style)
        for n in d["nodes"]:
            # the node's own type (data-ent) is the hint: a drawn complex is the complex row, not a protein of the same alias
            kind_hint = n["ent"] if n["ent"] in SBML_KIND else {"complex": "complex", "protein complex": "complex"}.get(n["kind"], n["kind"])
            dn = drawn_name(n)
            if not pi.find(pi.molecules, dn):  # a drawn name with no payload row: a new note wording shows up here instead of as a second molecule
                findings.append("%s: the drawing shows %r, which has no payload row (a new note after the name?)" % (slug, dn))
            see(species_for(dn, kind_hint), "svg:" + style, n["flagged"])
        for st in d["steps"]:
            for k in st["keys"]:
                m = re.fullmatch(r"(rxn|tr)_(\d+)", k)
                if m:
                    see(step_for("reaction" if m.group(1) == "rxn" else "transport", int(m.group(2)) - 1, st["name"] if len(st["keys"]) == 1 else ""), "svg:" + style)
        for cname in d["compartments"]:
            see(compartment_for(cname), "svg:" + style)

    # ---- sources per element
    out_elements = []
    for (kind, ident), e in sorted(els.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        rows = e["rows"]
        sources: List[dict] = []
        quotes: List[Tuple[str, str, Optional[List[str]]]] = []
        names = [e["name"]] + [n for r in rows for n in OC._alias_names(r)]
        in_payload = bool(rows)
        step_only = False
        if kind == "species":
            for r in rows:
                sources += db_sources(r, e["subkind"])
                if isinstance(r.get("evidence"), str):
                    quotes.append(("own evidence", r["evidence"], None))
            keys = {_rk(n) for n in names}
            for loc_rows in _l(_d(pi.element_locations).get("compound_locations")) + _l(_d(pi.element_locations).get("protein_locations")):
                if isinstance(loc_rows, dict) and _rk(loc_rows.get("compound") or loc_rows.get("protein") or loc_rows.get("name")) in keys and isinstance(loc_rows.get("evidence"), str):
                    quotes.append(("location evidence", loc_rows["evidence"], names))
            step_q = [(via, q, names) for via, q, who in pi.step_quotes if any(_rk(w) in keys for w in who)]
            if in_payload:
                quotes += step_q
            else:
                step_only = bool(quote_sources(step_q, text, label, other, [], gate)[0])
        elif kind == "reaction":
            r = rows[0] if rows else {}
            sources += db_sources(r, "reaction") if r else []
            mn = main_names(r) if r else None  # a step quote must name a main participant, not only the enzyme (review 5, ruled for every step)
            if isinstance(r.get("evidence"), str):
                quotes.append(("own evidence", r["evidence"], mn))
            quotes += [("merged copy", q, mn) for q in _merged_quotes(r) if _c(q) != _c(r.get("evidence"))]  # OQ-41
            enz_quotes = [(v, q, None) for v, q, _n in quotes]
            enz_names = mn
        else:  # compartment
            keys = {_rk(n) for n in names}
            for r in rows:
                sources += db_sources(r, "compartment")
                if isinstance(r.get("evidence"), str):
                    quotes.append(("own evidence", r["evidence"], None))
            for s in pi.states:
                if keys & {_rk(s.get(f)) for f in ("subcellular_location", "tissue", "cell_type", "name")} and isinstance(s.get("evidence"), str):
                    quotes.append(("state evidence: " + _c(s.get("name")), s["evidence"], names))
            if _is_place_cell(e["name"]):  # "A. annua cell line was established" says nothing about the place "cell"
                quotes = [q for q in quotes if _says_cell_as_place(q[1])]
        ginfo: Dict[str, bool] = {}
        enzyme_only = no_known = False
        if in_payload:
            qs, short, n_q = quote_sources(quotes, text, label, other, rows, gate, ginfo)
            sources += qs
            if kind == "reaction" and not sources and enz_quotes:
                seen_q = [q for v, q, _n in enz_quotes if quote_sources([(v, q, None)], text, label, other, [], gate)[0]]  # verified, but not for this step
                enzyme_only = any(_enzyme_only(q, enz_names) for q in seen_q)
                no_known = bool(seen_q) and not enzyme_only
        else:
            short = False
        # OQ-50: a compartment named "location not stated", or a row whose basis is not_stated, is an open gap, never a source (tier 6)
        not_stated = (kind == "compartment" and _rk(e["name"]) == _rk(NOT_STATED_NAME)) or (kind != "reaction" and any(_basis_not_stated(r) for r in rows))
        # F1: a row the quote gate marked unsourced is unsourced, with the gate's reason, whatever else the counter would have found
        gate_rows = [r for r in rows if r.get("unsourced") is True]
        db_found = [s for s in sources if s["type"] == "db"]  # ids stay visible to the SBML id test whatever the verdict
        if not_stated or gate_rows:
            sources = []
        sourced = bool(sources) and in_payload
        tier = min((s["tier"] for s in sources), default=6) if sourced else 6
        not_verified = in_payload and not sourced and not not_stated and not gate_rows and bool(ginfo.get("not_checked"))
        if not_stated:
            reason = "not_stated: visible open gap"
        elif gate_rows:
            reason = _c(gate_rows[0].get("unsourced_reason")) or "unsourced (marked by the quote gate)"
        elif not in_payload:
            reason = "not in payload (seen in %s)" % ", ".join(e["seen_in"])
        elif not_verified:
            reason = "not verified: the quote was not checked (it cites another paper whose text is not in the run)"
        elif not sourced and enzyme_only:
            reason = "quote names only the enzyme (a verified quote whose only main name is the start of an enzyme's name)"
        elif not sourced and no_known:
            reason = "quote names no known participant (a verified quote with no main input, output or cargo under a recorded name or one of the paper's own abbreviations)"
        elif not sourced:
            reason = "no database id, no verified quote" + (" (only a quote under %d characters)" % MIN_QUOTE if short else "")
        else:
            reason = ""
        rec = {"kind": kind, "subkind": e.get("subkind"), "name": e["name"], "payload_row": ident if in_payload else None, "seen_in": sorted(e["seen_in"]),
               "sourced": sourced, "tier": tier, "sources": sources[:6], "n_sources": len(sources), "reason": reason}
        if not_stated:
            rec["not_stated"] = True
        if gate_rows:
            rec["unsourced_by_gate"] = True
        if not_verified:
            rec["not_verified"] = True
        if ginfo.get("dropped"):
            rec["dropped_quote_ignored"] = True
        if kind == "reaction" and (any(_basis_not_stated(r) for r in rows) or NOT_STATED in e.get("place_basis", [])):
            rec["place_not_stated"] = True  # the step's own source is judged as usual; its place is the gap (reported apart)
        if not sourced and short:
            rec["only_short_quote"] = True
        if enzyme_only and not sourced and not gate_rows and not not_stated:
            rec["quote_names_only_enzyme"] = True
        if no_known and not sourced and not gate_rows and not not_stated:
            rec["quote_names_no_known_participant"] = True
        if not in_payload and step_only:
            rec["named_in_step_quote"] = True
        if sourced and all(s["type"] == "db" and not s.get("verified", True) for s in sources):
            rec["only_unverified_db"] = True
        if kind == "species":  # id test
            ids = has_id(rows, e["subkind"]) if rows else {"chebi": False, "uniprot": False, "any": False, "verified": {}}
            need = {"compound": "chebi", "protein": "uniprot", "protein_complex": "uniprot", "nucleic_acid": "any", "undeclared": "any"}[e["subkind"]]
            rec["id_needed"] = {"chebi": "ChEBI", "uniprot": "UniProt", "any": "any database id"}[need]
            rec["has_needed_id"] = bool(ids[need])
            rec["needed_id_only_unverified"] = bool(ids[need]) and not ids["verified"].get(need) and e["subkind"] != "protein_complex"
            carried = {(db, i.upper()) for db, i in e.get("sbml_ids", [])}
            ids_db = [x for x in db_found if x["db"] in ("chebi", "uniprot")]
            if ids_db and facts is not None and any(w.startswith("sbml:") for w in e["seen_in"]):
                rec["id_in_sbml"] = any((x["db"], x["id"]) in carried or (x["db"], "CHEBI:" + x["id"]) in carried for x in ids_db)
            sf = {w: v for w, v in e["flags"].items()}
            drawn = [v for w, v in sf.items() if w.startswith("svg:")]
            rec["flagged_drawing"] = (all(drawn) if drawn else None)
            rec["flagged_sbml"] = (all(v for w, v in sf.items() if w.startswith("sbml:")) if any(w.startswith("sbml:") for w in sf) else None)
        if kind == "reaction":
            rhea = [s for s in db_found if s.get("db") == "rhea"]
            if rhea and facts is not None:
                rec["rhea_in_sbml"] = any(rhea[0]["id"].replace("RHEA:", "") in x for x in e.get("sbml_xml", []))
        out_elements.append(rec)

    # ---- links (regulation): drawn and written in the SBML but not elements of A2; their own number: how many have no verified quote
    link_rows = [p for p in _l(_d(payload.get("processes")).get("interactions")) if isinstance(p, dict)]
    links_bare = []
    for p in link_rows:
        lq = [("own evidence", q, None) for q in ([p["evidence"]] if isinstance(p.get("evidence"), str) else []) + _merged_quotes(p)]
        if not quote_sources(lq, text, label, other, [], gate)[0]:
            links_bare.append(_c(p.get("name")) or "%s -> %s" % (_c(p.get("entity_1")), _c(p.get("entity_2"))))
    # ---- totals for this pathway
    def unsrc(x):  # unsourced and neither a labelled gap (not_stated) nor an unchecked quote (not_verified): the A2 count
        return not x["sourced"] and not x.get("not_stated") and not x.get("not_verified")

    by_kind: Dict[str, Dict[str, int]] = {}
    for k in ("species", "reaction", "compartment"):
        es = [x for x in out_elements if x["kind"] == k]
        by_kind[k] = {"total": len(es), "sourced": sum(x["sourced"] for x in es), "unsourced": sum(unsrc(x) for x in es),
                      "not_verified": sum(bool(x.get("not_verified")) for x in es), "not_stated": sum(bool(x.get("not_stated")) for x in es)}
    by_tier = Counter(str(x["tier"]) for x in out_elements)
    tier_by_kind = {k: dict(Counter(str(x["tier"]) for x in out_elements if x["kind"] == k)) for k in by_kind}
    noid = [x for x in out_elements if x["kind"] == "species" and not x["has_needed_id"]]
    no_uniprot = [x["name"] for x in noid if x["subkind"] in ("protein", "protein_complex")]
    no_chebi = [x["name"] for x in noid if x["subkind"] == "compound"]
    other_noid = [x["name"] for x in noid if x["subkind"] in ("nucleic_acid", "undeclared")]
    fd = Counter("flagged" if x["flagged_drawing"] else "not_drawn" if x["flagged_drawing"] is None else "unflagged" for x in noid)
    fs = Counter("flagged" if x["flagged_sbml"] else "not_in_sbml" if x["flagged_sbml"] is None else "unflagged" for x in noid)
    return {
        "paper_text": label, "elements_by_kind": by_kind, "elements_by_tier": dict(sorted(by_tier.items())), "tier_by_kind": tier_by_kind,
        "unsourced": [{"kind": x["kind"], "name": x["name"], "seen_in": x["seen_in"], "reason": x["reason"]} for x in out_elements if unsrc(x)],
        "unsourced_count": sum(unsrc(x) for x in out_elements),
        "unsourced_not_in_payload": sum(unsrc(x) and x["payload_row"] is None for x in out_elements),
        "unsourced_if_short_quotes_counted": sum(unsrc(x) and not x.get("only_short_quote") for x in out_elements),
        "not_verified_count": sum(bool(x.get("not_verified")) for x in out_elements),
        "not_verified": [{"kind": x["kind"], "name": x["name"], "reason": x["reason"]} for x in out_elements if x.get("not_verified")],
        "not_stated_count": sum(bool(x.get("not_stated")) for x in out_elements),
        "not_stated": [{"kind": x["kind"], "name": x["name"], "seen_in": x["seen_in"], "reason": x["reason"]} for x in out_elements if x.get("not_stated")],
        "steps_place_not_stated": sum(bool(x.get("place_not_stated")) for x in out_elements),
        "unsourced_by_gate": sum(bool(x.get("unsourced_by_gate")) for x in out_elements),
        "quote_names_only_enzyme": sum(bool(x.get("quote_names_only_enzyme")) and unsrc(x) for x in out_elements),
        "quote_names_only_enzyme_names": [x["name"] for x in out_elements if x.get("quote_names_only_enzyme") and unsrc(x)],
        "quote_names_no_known_participant": sum(bool(x.get("quote_names_no_known_participant")) and unsrc(x) for x in out_elements),
        "quote_names_no_known_participant_names": [x["name"] for x in out_elements if x.get("quote_names_no_known_participant") and unsrc(x)],
        "links_total": len(link_rows), "links_without_verified_quote": len(links_bare), "links_without_verified_quote_names": links_bare,
        "quote_gate": {"present": "quote_gate" in payload or "quote_gate_summary" in payload, "dropped": gate.n["dropped"], "not_checked": gate.n["not_checked"],
                       "checked": gate.summary.get("checked")},
        "undeclared_named_in_step_quote": sum(bool(x.get("named_in_step_quote")) for x in out_elements),
        "sourced_only_by_unverified_db": sum(bool(x.get("only_unverified_db")) for x in out_elements),
        "needed_id_only_unverified": sum(bool(x.get("needed_id_only_unverified")) for x in out_elements),
        "chebi_uniprot_species_in_sbml": sum("id_in_sbml" in x for x in out_elements), "chebi_uniprot_id_written_in_sbml": sum(bool(x.get("id_in_sbml")) for x in out_elements),
        "proteins_no_uniprot": no_uniprot, "molecules_no_chebi": no_chebi, "other_no_id": other_noid,
        "no_id_items": len(noid), "no_id_flagged_drawing": dict(fd), "no_id_flagged_sbml": dict(fs),
        "no_id_detail": [{"name": x["name"], "kind": x["subkind"], "needs": x["id_needed"], "flagged_drawing": x["flagged_drawing"], "flagged_sbml": x["flagged_sbml"]} for x in noid],
        "rhea_sourced_reactions": sum(1 for x in out_elements if "rhea_in_sbml" in x), "rhea_in_sbml": sum(bool(x.get("rhea_in_sbml")) for x in out_elements),
        "findings": sorted(set(findings)), "elements": out_elements, "unreadable_drawings": bad_svgs,
    }


# ------------------------------------------------------------------------------------------------------------- run folder
def _read_runs_file(p: Optional[str]) -> Dict[str, str]:
    out = {}
    if p and Path(p).is_file():
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if "\t" in line:
                a, b = line.split("\t", 1)
                out[a.strip()] = b.strip()
    return out


def _paper(slug: str, payload: dict, explicit: Dict[str, str], runs: Dict[str, str]) -> Optional[PaperText]:
    p = explicit.get(slug)
    if p and Path(p).is_file():
        return PaperText(Path(p).read_text(encoding="utf-8", errors="replace"), "user's text " + Path(p).name)
    if slug in runs:
        raw, path = FA.find_paper_text(runs[slug])
        if raw:
            return PaperText(raw, "user's text " + Path(path).name)
    idx = _d(payload.get("source_text_index")).get("normalized")
    return PaperText(None, "user's text (payload source_text_index, tokens only)", " ".join(re.findall(r"[a-z0-9]+", str(idx).casefold()))) if idx else None


def run_folder(folder: Path, explicit: Dict[str, str], runs: Dict[str, str], texts_dir: Optional[Path], styles: Tuple[str, ...]) -> Dict[str, Any]:
    other = {}
    if texts_dir and texts_dir.is_dir():
        other = {p.stem: p.read_text(encoding="utf-8", errors="replace") for p in texts_dir.glob("*.txt")}
    out: Dict[str, Any] = {}
    # EVERY sub folder is a pathway (a failed one holds only error.txt): one missing output makes it incomplete, and an incomplete pathway
    # is listed and fails A2 and A3 (nothing was counted, so nothing can be passed)
    for d in sorted(p for p in folder.iterdir() if p.is_dir() and not p.name.startswith(".") and p.name != "source_count"):
        err = d / "error.txt"
        err_line = ""
        if err.is_file():
            lines = [x.strip() for x in err.read_text(encoding="utf-8", errors="replace").splitlines() if x.strip()]
            err_line = _short(lines[-1], 200) if lines else "error.txt is empty"
        payload = None
        if (d / "final_payload.json").is_file():
            try:
                payload = json.loads((d / "final_payload.json").read_text(encoding="utf-8"))
            except ValueError as ex:
                err_line = err_line or "final_payload.json unreadable: %s" % ex
        sb = d / "served.sbml"
        svgs = {s: (d / (s + ".svg")).read_text(encoding="utf-8") for s in styles if (d / (s + ".svg")).is_file()}
        missing = (["final_payload.json"] if not isinstance(payload, dict) else []) + (["served.sbml"] if not sb.is_file() else []) + (["svg"] if not svgs else [])
        if not isinstance(payload, dict):
            out[d.name] = {"incomplete": True, "missing": missing, "error": err_line}
            continue
        sbml_text = sb.read_text(encoding="utf-8", errors="replace") if sb.is_file() else None
        if sbml_text is not None:
            try:
                ok = bool(read_sbml(sbml_text)["species"])
            except Exception:  # noqa: BLE001  empty, cut off, no model
                ok = False
            if not ok:  # an SBML that is empty, does not parse or holds no species proves nothing
                sbml_text, missing = None, missing + ["served.sbml (empty, unreadable or without species)"]
        out[d.name] = count_pathway(d.name, payload, sbml_text, svgs, _paper(d.name, payload, explicit, runs), other)
        out[d.name]["missing"] = missing + ["unreadable %s.svg" % s for s in out[d.name]["unreadable_drawings"]]
        out[d.name]["error"] = err_line
    return out


def summarise(pathways: Dict[str, Any], run_label: str) -> Dict[str, Any]:
    tot = Counter()
    tiers = Counter()
    incomplete = {n: p for n, p in pathways.items() if p.get("incomplete") or p.get("missing")}
    tot["incomplete_pathways"] = len(incomplete)
    for k in ("elements", "unsourced", "links_total", "links_without_verified_quote", "unsourced_not_in_payload", "unsourced_if_short_quotes_counted", "not_verified_count", "not_stated_count",
              "sourced_only_by_unverified_db", "needed_id_only_unverified", "rhea_sourced_reactions", "rhea_in_sbml", "chebi_uniprot_species_in_sbml",
              "chebi_uniprot_id_written_in_sbml", "proteins_no_uniprot", "molecules_no_chebi", "other_no_id", "no_id_items"):
        tot[k] += 0  # present even when nothing was counted
    for p in (q for q in pathways.values() if not q.get("incomplete")):
        tot["elements"] += sum(v["total"] for v in p["elements_by_kind"].values())
        tot["unsourced"] += p["unsourced_count"]
        tot["unsourced_not_in_payload"] += p["unsourced_not_in_payload"]
        tot["links_total"] += p["links_total"]
        tot["links_without_verified_quote"] += p["links_without_verified_quote"]
        for k in ("not_verified_count", "not_stated_count", "steps_place_not_stated", "unsourced_by_gate"):
            tot[k] += p[k]
        tot["quote_gate_dropped"] += p["quote_gate"]["dropped"]
        tot["quote_gate_not_checked"] += p["quote_gate"]["not_checked"]
        tot["unsourced_if_short_quotes_counted"] += p["unsourced_if_short_quotes_counted"]
        tot["sourced_only_by_unverified_db"] += p["sourced_only_by_unverified_db"]
        tot["needed_id_only_unverified"] += p["needed_id_only_unverified"]
        tot["rhea_sourced_reactions"] += p["rhea_sourced_reactions"]
        tot["rhea_in_sbml"] += p["rhea_in_sbml"]
        tot["chebi_uniprot_species_in_sbml"] += p["chebi_uniprot_species_in_sbml"]
        tot["chebi_uniprot_id_written_in_sbml"] += p["chebi_uniprot_id_written_in_sbml"]
        tot["proteins_no_uniprot"] += len(p["proteins_no_uniprot"])
        tot["molecules_no_chebi"] += len(p["molecules_no_chebi"])
        tot["other_no_id"] += len(p["other_no_id"])
        tot["no_id_items"] += p["no_id_items"]
        for k, v in p["no_id_flagged_drawing"].items():
            tot["drawing_" + k] += v
        for k, v in p["no_id_flagged_sbml"].items():
            tot["sbml_" + k] += v
        tiers.update(p["elements_by_tier"])
    complete = not incomplete and tot["elements"] > 0   # nothing counted, or an output missing: nothing is proven, so no pass
    drawing_ok = tot["drawing_unflagged"] == 0 and complete
    sbml_ok = tot["sbml_unflagged"] == 0 and complete
    incomplete_list = [{"pathway": n, "missing": p.get("missing"), "error": p.get("error", "")} for n, p in incomplete.items()]
    return {"run": run_label, "incomplete": incomplete_list, "totals": {**dict(tot), "elements_by_tier": dict(sorted(tiers.items()))},
            "criteria": {"A2": {"rule": "unsourced elements == 0 (not_verified and not_stated are reported apart: an unchecked quote and a labelled gap)",
                                "unsourced": tot["unsourced"], "not_verified": tot["not_verified_count"], "not_stated": tot["not_stated_count"],
                                "incomplete_pathways": tot["incomplete_pathways"], "pass": tot["unsourced"] == 0 and complete,
                                "links_without_verified_quote": tot["links_without_verified_quote"], "links_total": tot["links_total"]},  # beside A2, not in it
                         "A3": {"rule": "every no-id item flagged in the drawing and in the SBML (where it is shown)", "no_id_items": tot["no_id_items"],
                                "unflagged_in_drawing": tot["drawing_unflagged"], "unflagged_in_sbml": tot["sbml_unflagged"],
                                "incomplete_pathways": tot["incomplete_pathways"], "pass_drawing": drawing_ok, "pass_sbml": sbml_ok, "pass": drawing_ok and sbml_ok}}}


def markdown(report: Dict[str, Any]) -> str:
    P, T = report["pathways"], report["totals"]
    L = ["# Source and id count: %s" % report["run"], "", "Read-only count over the finished outputs (payload, SBML, drawing). A2 pass: %s. A3 pass: %s (drawing %s, SBML %s)." % (
        report["criteria"]["A2"]["pass"], report["criteria"]["A3"]["pass"], report["criteria"]["A3"]["pass_drawing"], report["criteria"]["A3"]["pass_sbml"]), "",
        "| pathway | elements | unsourced | (if short quotes counted) | not in payload | no UniProt | no ChEBI | other no id | no-id flagged in drawing | no-id flagged in SBML | tier mix | not verified | not_stated |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def mix(m): return ", ".join("t%s %d" % (k, v) for k, v in sorted(m.items()))
    if report.get("incomplete"):
        L[2:2] = ["**INCOMPLETE: %d pathway(s) could not be counted in full; A2 and A3 fail.**" % len(report["incomplete"]), ""] + [
            "- `%s`: missing %s%s" % (i["pathway"], ", ".join(i["missing"] or []), ("; " + i["error"]) if i.get("error") else "") for i in report["incomplete"]] + [""]
    elif not T.get("elements"):
        L[2:2] = ["**NOTHING COUNTED: 0 elements, no pathway folder in the run; A2 and A3 fail.**", ""]
    P = {n: p for n, p in P.items() if not p.get("incomplete")}
    for n, p in P.items():
        L.append("| %s | %d | %d | %d | %d | %d | %d | %d | %s | %s | %s | %d | %d |" % (
            n, sum(v["total"] for v in p["elements_by_kind"].values()), p["unsourced_count"], p["unsourced_if_short_quotes_counted"], p["unsourced_not_in_payload"],
            len(p["proteins_no_uniprot"]), len(p["molecules_no_chebi"]), len(p["other_no_id"]),
            ", ".join("%s %d" % kv for kv in sorted(p["no_id_flagged_drawing"].items())) or "-", ", ".join("%s %d" % kv for kv in sorted(p["no_id_flagged_sbml"].items())) or "-",
            mix(p["elements_by_tier"]), p["not_verified_count"], p["not_stated_count"]))
    L.append("| **total** | %d | %d | %d | %d | %d | %d | %d | %s | %s | %s | %d | %d |" % (
        T["elements"], T["unsourced"], T["unsourced_if_short_quotes_counted"], T["unsourced_not_in_payload"], T["proteins_no_uniprot"], T["molecules_no_chebi"], T["other_no_id"],
        "flagged %d, unflagged %d, not drawn %d" % (T.get("drawing_flagged", 0), T.get("drawing_unflagged", 0), T.get("drawing_not_drawn", 0)),
        "flagged %d, unflagged %d, not in SBML %d" % (T.get("sbml_flagged", 0), T.get("sbml_unflagged", 0), T.get("sbml_not_in_sbml", 0)), mix(T["elements_by_tier"]),
        T.get("not_verified_count", 0), T.get("not_stated_count", 0)))
    L += ["", "Links (regulation) without a verified quote: %d of %d (beside A2, not counted in it)." % (T["links_without_verified_quote"], T["links_total"]),
          "", "Info: elements sourced only by an id the pipeline marks unverified: %d; molecules whose ChEBI/UniProt id is unverified: %d; "
          "Rhea records in the payload: %d, written in the SBML: %d; ChEBI/UniProt ids of species in the SBML: %d, written there: %d." % (
              T["sourced_only_by_unverified_db"], T["needed_id_only_unverified"], T["rhea_sourced_reactions"], T["rhea_in_sbml"],
              T["chebi_uniprot_species_in_sbml"], T["chebi_uniprot_id_written_in_sbml"]),
          "", "Tier 6 = nothing found (unsourced). Tier 1 = quote of the user's text, 2 = local PathBank data, 3 = online curated (UniProt API, Rhea), 4 = other paper, 5 = named rule.", ""]
    for n, p in P.items():
        L += ["## %s" % n, "", "paper text: %s" % p["paper_text"], "",
              "| kind | total | sourced | unsourced | by tier |", "|---|---|---|---|---|"]
        for k, v in p["elements_by_kind"].items():
            L.append("| %s | %d | %d | %d | %s |" % (k, v["total"], v["sourced"], v["unsourced"], mix(p["tier_by_kind"][k])))
        L += ["", "Unsourced (%d):" % p["unsourced_count"], ""] + ["- %s `%s`: %s" % (u["kind"], u["name"], u["reason"]) for u in p["unsourced"]]
        if p["links_without_verified_quote"]:
            L += ["", "Links without a verified quote (%d of %d; beside A2): %s" % (p["links_without_verified_quote"], p["links_total"], "; ".join(p["links_without_verified_quote_names"]))]
        if p["not_verified"] or p["not_stated"] or p["quote_gate"]["present"]:
            L += ["", "Quote gate (F1): dropped %d, not checked %d; unsourced by the gate %d. Not verified (%d), not_stated: visible open gap (%d), steps whose place is not stated: %d." % (
                p["quote_gate"]["dropped"], p["quote_gate"]["not_checked"], p["unsourced_by_gate"], p["not_verified_count"], p["not_stated_count"], p["steps_place_not_stated"]), ""]
            L += ["- not verified %s `%s`: %s" % (u["kind"], u["name"], u["reason"]) for u in p["not_verified"]]
            L += ["- not_stated %s `%s`: %s" % (u["kind"], u["name"], u["reason"]) for u in p["not_stated"]]
        L += ["", "No UniProt: %s" % (", ".join(p["proteins_no_uniprot"]) or "none"), "", "No ChEBI: %s" % (", ".join(p["molecules_no_chebi"]) or "none"), "",
              "Other no-id (undeclared / nucleic acid): %s" % (", ".join(p["other_no_id"]) or "none"), "",
              "No-id items flagged: drawing %s; SBML %s. Reactions with a Rhea record: %d, Rhea id written in the SBML: %d." % (
                  p["no_id_flagged_drawing"] or "-", p["no_id_flagged_sbml"] or "-", p["rhea_sourced_reactions"], p["rhea_in_sbml"]), ""]
        if p["findings"]:
            L += ["Notes:"] + ["- " + f for f in p["findings"]] + [""]
    return "\n".join(L) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_folder")
    ap.add_argument("--out", help="output folder (default: source_count/ beside the run folder)")
    ap.add_argument("--runs-file", help="TSV slug<TAB>run_dir; the paper text is the run's 01_source_text.txt")
    ap.add_argument("--paper-text", action="append", default=[], help="slug=path of a paper text")
    ap.add_argument("--texts", help="folder of <pmid>.txt: other papers' texts (tier 4 quotes)")
    ap.add_argument("--styles", default=",".join(STYLES))
    ap.add_argument("--label", help="name of the output files (default: the run folder name)")
    a = ap.parse_args(argv)
    folder = Path(a.run_folder).resolve()
    out_dir = Path(a.out).resolve() if a.out else folder.parent / "source_count"
    if folder == out_dir or folder in out_dir.parents:
        print("refusing to write inside the input folder; using %s" % (folder.parent / "source_count"), file=sys.stderr)
        out_dir = folder.parent / "source_count"
    explicit = dict(x.split("=", 1) for x in a.paper_text if "=" in x)
    pathways = run_folder(folder, explicit, _read_runs_file(a.runs_file), Path(a.texts) if a.texts else None, tuple(s for s in a.styles.split(",") if s))
    report = {**summarise(pathways, a.label or folder.name), "pathways": pathways}
    t = report["totals"]
    report["findings"] = []
    if t.get("no_id_items") and not t.get("drawing_flagged"):
        report["findings"].append("No no-id item is flagged in any drawing: the renderer (vision/diagram/render.py) emits no marker (flag class, attribute or badge) for an item without a database id. F-work.")
    if t.get("no_id_items") and not t.get("sbml_flagged"):
        report["findings"].append("No no-id item is flagged in the SBML: a species notes line says only 'provenance of the name', and no t2pw tag marks a missing id. F-work.")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / ((a.label or folder.name) + ".json")).write_text(json.dumps(report, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    (out_dir / ((a.label or folder.name) + ".md")).write_text(markdown(report), encoding="utf-8")
    print("wrote %s and .md" % (out_dir / ((a.label or folder.name) + ".json")))
    print(json.dumps({"criteria": report["criteria"], "totals": report["totals"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
