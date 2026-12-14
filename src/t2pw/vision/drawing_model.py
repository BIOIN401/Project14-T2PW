"""The drawing model, built straight from the quarantine-kept payload (VIS-37 phase 1a), and the ONE resolved model the drawing and
the SBML share (OQ-50).

``from_payload(kept, pathway_name)`` returns ``(dm, report)``. ``dm`` has the shape ``diagram.render.build`` reads from a PWML
IR (entities keyed ``cmp_N/prot_N/pc_N`` in payload order, states, locations, reactions, transports, interactions, the
pathway name), but needs no database id, no pathway id and no PWML export: a payload the PWML exporter refuses still draws.

``resolve_model(kept)`` is what both outputs read (OQ-50, PLAN design B). It decides, once:

* **identity** (``Ents``): which payload rows are one entity (same ``_norm`` name; a shared, non-conflicting ChEBI / KEGG / HMDB id;
  an exact synonym; never across kinds, never over conflicting ids: VIS-37, VIS-44), which name every reference resolves to, and the
  ONE display name of each entity (the paper's own: ``raw_name`` when the row has one, else the extraction name; for merged rows the
  spelling the mapped record confirms wins over a typo; a protein the paper names by its gene symbol shows it). The database's name
  stays on ``rec["db_name"]``;
* **place** (``Resolved``): the place of every step and of each participant, with a basis (``locations.BASES``). A reaction happens in
  one place, so its participants, enzymes and regulators are all in it. A step's place is, in order, its stated state (``stated``;
  ``estimated`` when the pipeline filled it in), the one place all its participants are otherwise known to be in (``shared``),
  ``pathway_context.default_biological_state`` (``pathway``), else the step's place is not stated (``not_stated``). There is no
  "first state in the list" and no second rule in the SBML. A defaulted location is not a statement (``locations.is_default_place``).

Same-name rows fold: the first row of a ``pwml.ir._norm`` group survives, as in the IR, and each later row folds into it.
Every fold is listed in ``report["merged_named_rows"]`` and in ``dup_rows`` on the survivor, and the node says so. Folded rows
that carry different non-empty ids are named as such, never folded silently.

Interface for the later tasks (OQ-60, OQ-61, OQ-70, OQ-42): ``Resolved.reactions[i]`` / ``.transports[i]`` / ``.interactions[i]`` give
a ``StepPlace(place, basis, state, why)``; the drawing model carries the same as ``place_basis`` / ``place_why`` on each reaction,
on each transport element side and transporter, and on each interaction end; the SBML writes ``t2pw:placeBasis``.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from t2pw.pwml.ir import _norm  # the reference key the quarantine and the IR use
from t2pw.vision import locations as L
from t2pw.vision.currency import is_currency
from t2pw.vision.diagram.render import KIND as DRAWN_TYPES  # the entity types the renderer draws (its own table, not a copy)

# (payload bucket, entity_type, key prefix): the IR's entity order, which is also its tie-break for an unqualified name
KINDS = (("compounds", "compound", "cmp"), ("proteins", "protein", "prot"), ("nucleic_acids", "nucleic_acid", "na"),
         ("element_collections", "element_collection", "ec"), ("protein_complexes", "protein_complex", "pc"))
_ORDER = {"reaction_member": ["compound", "nucleic_acid", "element_collection", "protein_complex", "protein"],
          "enzyme": ["protein_complex", "protein"], "transporter": ["protein_complex", "protein"],
          "interaction": ["protein", "protein_complex", "compound", "nucleic_acid", "element_collection"]}
CATALYSTS = ("protein", "protein_complex", "nucleic_acid")  # what a step's catalyst can be (a ribozyme is one; a compound is not drawn as one)
_ID_KEYS = ("db_id", "pathwhiz_id", "pathbank_compound_id", "pathbank_protein_id", "pathbank_complex_id", "chebi_id", "kegg_id")
DIFFERENT_IDS = "rows with different ids drawn as one node"
# Ruling 15 (PO): a step with no stated place MAY take the place of its enzyme, shown as "inferred". Wired only for the steps the biology
# review allows (normalised step names); every other step stays "location not stated".
ENZYME_PLACE_STEPS: frozenset = frozenset()
_ESTIMATE_SOURCES = frozenset({"neighbour_estimate", "llm_estimate", "estimated", "organism_default"})  # final_payload_compartments / merge: filled in, not stated


def _c(v: Any) -> str:
    return re.sub(r"\s+", " ", str(v or "").strip())


def _list(v: Any) -> list:
    return v if isinstance(v, list) else []


def _ids(row: dict) -> Dict[str, str]:
    out = {"mapped:" + str(k): str(v) for k, v in (row.get("mapped_ids") or {}).items()
           if isinstance(row.get("mapped_ids"), dict) and v not in (None, "", "Unknown")}
    out.update({k: str(row[k]) for k in _ID_KEYS if row.get(k) not in (None, "")})
    return out


def _primary(row: dict) -> Dict[str, str]:
    """The primary identifiers a row states (ChEBI, KEGG, HMDB), upper-cased and without a ``CHEBI:`` prefix; the basis of the id merge."""
    mi = row.get("mapped_ids") if isinstance(row.get("mapped_ids"), dict) else {}
    out = {}
    for k in ("chebi", "kegg", "hmdb"):
        v = row.get(k + "_id")
        v = mi.get(k) if v in (None, "") else v
        if v not in (None, "", "Unknown"):
            t = re.sub(r"^CHEBI:", "", str(v).strip().upper())
            out[k] = re.sub(r"^HMDB", "HMDB", t) if k != "hmdb" else _hmdb(t)
    return out


def _hmdb(t: str) -> str:
    """An HMDB id with and without its prefix is one id (``HMDB0000123`` and ``0000123``; the older five-digit form is the same number)."""
    m = re.fullmatch(r"(?:HMDB)?0*(\d+)", t)
    return "HMDB%07d" % int(m.group(1)) if m else t


def _numbered_apart(a: str, b: str) -> bool:
    """F24: two names that are the same word(s) with different numbers ("GA 1", "GA 4") are two numbered compounds, whatever id a
    cross-reference gives both; a shared id never makes them one."""
    a, b = (unicodedata.normalize("NFKC", x) for x in (a, b))  # GA\u2081 is GA1
    na, nb = (re.findall(r"\d+", x) for x in (a, b))
    stem = lambda x: re.sub(r"[\W\d_]+", "", x.casefold())  # noqa: E731
    return na != nb and stem(a) == stem(b)


def _conflict(a: Dict[str, str], b: Dict[str, str]) -> bool:
    return any(k in b and b[k] != v for k, v in a.items())


def _direction(v: Any) -> str:
    t = _c(v).casefold()
    return "<" if t in ("<", "left", "reverse") else "<>" if t in ("<>", "<=>", "<->", "both", "reversible", "bidirectional") else ">"


def drawn_direction(direction: Any, reversible: Any, evidence: Any = None) -> str:
    """The direction a step is drawn with (OQ-60): ``reversible: true`` (OQ-30) is two-way only beside its quote (``reversible_evidence``;
    never invent); ``reversible: false`` beats a "both" direction. One reading for the drawing model and the SBML export (OQ-72)."""
    d = _direction(direction)
    return "<>" if reversible is True and str(evidence or "").strip() else ">" if reversible is False and d == "<>" else d


def direction_stated(direction: Any, reversible: Any, evidence: Any = None) -> bool:
    """True when the step is drawn two-way AND its quote (``reversible_evidence``) is there: the one test the drawing's legend and tooltip and the
    SBML's ``t2pw:directionStated`` share (OQ-72). A two-way step without a quote is drawn two-way and never claims the paper."""
    return drawn_direction(direction, reversible, evidence) == "<>" and bool(str(evidence or "").strip())


def _participants(v: Any) -> List[str]:
    return [n for _, n in _slotted(v)]


def _slotted(v: Any) -> List[Tuple[int, str]]:
    """(position in the payload list, name) of every participant that has a name. The position is what ``completion`` calls a ``slot``."""
    out = []
    for i, it in enumerate(_list(v)):
        n = _c(it if isinstance(it, str) else next((it.get(k) for k in (
            "name", "compound", "protein", "protein_complex", "element", "entity") if isinstance(it, dict) and it.get(k)), ""))
        if n:
            out.append((i, n))
    return out


# OQ-60. A label a reader must be able to tell from "the paper states it": the RULES provenance labels. A row with any other value
# (the Stage-1 word "extracted", "paper", or nothing) is a stated one. Read from the actor row (an enzyme, a transporter) and a transport row.
_MARKED = {"inferred": "inferred", "default": "default", "db": "db", "database": "db", "database_grounded": "db"}


def _prov(it: Any) -> str:
    return _MARKED.get(_c(it.get("provenance")).casefold(), "") if isinstance(it, dict) else ""


def _number(v: Any) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x > 0 and x == x and x != float("inf") else None


def _coef(x: float) -> Any:
    return int(x) if x == int(x) else x


def _hover(row: dict, etype: str) -> Dict[str, Any]:
    """What the hover text of an enzyme says besides its label: the EC numbers, the gene symbol and the database's own name when
    they differ from the label, and for a complex of one protein, that protein (``single``)."""
    if etype not in ("protein", "protein_complex"):
        return {}
    out: Dict[str, Any] = {}
    ec = [_c(x) for x in (_list(row.get("ec_numbers")) or [row.get("ec_number")]) if _c(x)]
    if ec:
        out["ec"] = list(dict.fromkeys(ec))
    name = _c(row.get("name"))
    gene = _c(row.get("gene_name"))
    if gene and gene.casefold() != name.casefold():
        out["gene"] = gene
    enr = row.get("enrichment") if isinstance(row.get("enrichment"), dict) else {}
    uni = (enr.get("protein") or {}).get("uniprot") if isinstance(enr.get("protein"), dict) else None
    dbn = _c(uni.get("recommended_name")) if isinstance(uni, dict) else ""
    if dbn and dbn.casefold() != name.casefold():
        out["db_name"] = dbn
    comps = _list(row.get("components")) if etype == "protein_complex" else []
    if len(comps) == 1 and isinstance(comps[0], dict) and _number(comps[0].get("stoichiometry", 1)) in (None, 1):
        out["single"] = _c(comps[0].get("name")) or True
    return out


def _mismatch(r: dict, report: dict, ridx: int, flag: dict, name: str, ref: dict) -> None:
    """OQ-41: an enzyme whose EC does not fit the step's database record (flag ``enzyme_mismatch``: ``enzyme``, ``enzyme_ec``, ``anchor_ec``)
    is not a catalyst of the step. It is not drawn as one; the step says so in its hover text, and the report names it. ``ref`` is the
    enzyme's entity reference when its name resolves to a protein, else empty."""
    r.setdefault("enzyme_mismatch", []).append(dict(ref, name=name, ec=_c(flag.get("enzyme_ec")),anchor_ec=_c(flag.get("anchor_ec"))))
    report["enzymes_not_drawn"].append({"reaction": r["name"], "reaction_payload_index": ridx, "name": name, "reason": "enzyme_mismatch"})


def _actor(it: Any) -> Tuple[str, str, str]:
    """(name, entity type hint, role) of an enzyme or transporter row."""
    if isinstance(it, str):
        return _c(it), "", ""
    if not isinstance(it, dict):
        return "", "", ""
    role = _c(it.get("role")).lower()
    for f, hint in (("protein_complex", "protein_complex"), ("protein-complex", "protein_complex"), ("protein", "protein"),
                    ("entity", _c(it.get("entity_type")).lower()), ("name", _c(it.get("entity_type")).lower())):
        if _c(it.get(f)):
            return _c(it.get(f)), hint, role
    return "", "", role


def split_actors(raw: dict) -> Tuple[List[Tuple[str, str, Any]], List[Tuple[str, str, str, Any]]]:
    """A reaction's actors as the drawing reads them (OQ-13): ``([(name, hint, actor)] catalysts, [(name, hint, role, actor)] regulators)``.
    A modifier that is not a catalyst (role not catalyst / enzyme; a bare modifier has role "modifier") is a regulator of the step."""
    enz, reg = [], []
    for actor, is_mod in [(a, False) for a in _list(raw.get("enzymes"))] + [(m, True) for m in _list(raw.get("modifiers"))]:
        name, hint, role = _actor(actor)
        if role not in ("catalyst", "enzyme") and (is_mod or role != ""):
            reg.append((name, hint, role or "modifier", actor))
        else:
            enz.append((name, hint, actor))
    return enz, reg


# ===================================================================================================================
# identity
# ===================================================================================================================

def _participant_notes(raw: dict, kept: dict, resolve: Any, report: dict, rname: str, ridx: int) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """OQ-60. {(side, slot): {coef, coef_src, added}} for the participants of one reaction row, by position in ``inputs`` / ``outputs``.

    * ``completion.participants`` (OQ-40): the coefficient the database record has, and ``added`` (accession, ChEBI id) for a molecule the paper
      did not state. A participant is joined through its slot, and only while ``current_name`` still finds that molecule at the slot (a stage
      that reordered the list leaves it out, never another molecule's number). A class placeholder is never a participant.
    * ``stated_stoichiometry`` (OQ-30): name -> number the paper stated; it wins over the record's coefficient. A name that is no participant
      of the step is listed in ``report["stoichiometry_not_drawn"]``.
    A coefficient of 1 is not a note."""
    notes: Dict[Tuple[str, int], Dict[str, Any]] = {}
    comp = raw.get("completion") if isinstance(raw.get("completion"), dict) else None
    if comp and comp.get("source") in ("rhea", "rhea_generic"):
        from t2pw.service.final_payload_reactions import current_name
        for p in _list(comp.get("participants")):
            if not isinstance(p, dict) or p.get("side") not in ("input", "output") or not isinstance(p.get("slot"), int) or p.get("placeholder"):
                continue
            if current_name(kept, raw, p) is None:
                continue
            d: Dict[str, Any] = {}
            c = _number(p.get("coefficient"))
            if c is not None and c != 1:
                d["coef"], d["coef_src"] = _coef(c), "rhea"
            if p.get("added"):
                d["added"] = {"source": "rhea", "accession": _c(comp.get("rhea_id")), "chebi_id": _c(p.get("chebi_id")), "name": _c(p.get("name"))}
            if d:
                notes[(p["side"], p["slot"])] = d
    ss = raw.get("stated_stoichiometry")
    if isinstance(ss, dict) and ss:
        slots = [(side, slot, resolve(n, "reaction_member", make=False)) for side, f in (("input", "inputs"), ("output", "outputs"))
                 for slot, n in _slotted(raw.get(f))]
        for name, v in ss.items():
            e, c = resolve(name, "reaction_member", make=False), _number(v)
            hit = [(s, i) for s, i, x in slots if e is not None and x is e]
            if c is None or not hit:
                report["stoichiometry_not_drawn"].append({"reaction": rname, "reaction_payload_index": ridx, "name": _c(name), "value": v,
                                                          "reason": "not a number above zero" if c is None else "no participant of the step has this name"})
                continue
            for s, i in hit:
                d = {k: x for k, x in notes.get((s, i), {}).items() if k not in ("coef", "coef_src")}
                if c != 1:
                    d["coef"], d["coef_src"] = _coef(c), "paper"
                notes[(s, i)] = d
    return notes


def _carried(row: dict) -> List[str]:
    """Names the row's mapped database record confirms: its own name, its synonyms and short / common / gene names, the enrichment names."""
    out = [row.get("name"), row.get("short_name"), row.get("common_name"), row.get("gene_name"), *_list(row.get("synonyms"))]
    enr = row.get("enrichment") if isinstance(row.get("enrichment"), dict) else {}
    comp = enr.get("compound") if isinstance(enr.get("compound"), dict) else {}
    out += [comp.get("primary_name"), *_list(comp.get("synonyms"))]
    uni = enr.get("protein", {}).get("uniprot") if isinstance(enr.get("protein"), dict) else None
    if isinstance(uni, dict):
        out += [uni.get("recommended_name"), *_list(uni.get("alternative_names")), *_list(uni.get("gene_names"))]
    return [x for x in out if isinstance(x, str) and x.strip()]


def one_protein(row: dict) -> str:
    """The protein a complex row is a wrapper for: its one component's name, when the row has exactly one component, that component states
    stoichiometry 1 and is named (not the PathBank "Unknown" placeholder). "" for anything else (a subunit written as a bare string, a
    complex of several): that complex keeps its own name."""
    comps = row.get("components") if isinstance(row.get("components"), list) else []
    if len(comps) != 1 or not isinstance(comps[0], dict):
        return ""
    st, n = comps[0].get("stoichiometry"), _c(comps[0].get("name"))
    return n if n and n.casefold() != "unknown" and st == 1 and not isinstance(st, bool) else ""


def _primary_names(row: dict) -> List[str]:
    """The names a row's mapped record gives the entity itself: the compound's primary name, UniProt's recommended name."""
    enr = row.get("enrichment") if isinstance(row.get("enrichment"), dict) else {}
    comp = enr.get("compound") if isinstance(enr.get("compound"), dict) else {}
    uni = enr.get("protein", {}).get("uniprot") if isinstance(enr.get("protein"), dict) else None
    out = [comp.get("primary_name"), uni.get("recommended_name") if isinstance(uni, dict) else None]
    return [x for x in out if isinstance(x, str) and x.strip()]


def _display_name(rows: List[dict]) -> Tuple[str, str]:
    """(display name, database name) of one entity (OQ-50 rule 2). The paper's own name is ``raw_name`` when the row has one, else the
    extraction name. When rows merged, a spelling the mapped records confirm as a name or synonym wins over one they do not (a typo). A
    complex that wraps one protein (``one_protein``) is that protein: it shows the component's name (the paper names the protein, not the database's
    complex). The database name (the first row's ``name``) is returned beside it for the hover text and the SBML annotation."""
    first = rows[0]
    db_name = _c(first.get("name"))
    cands = []
    for r in rows:
        own = _c(r.get("raw_name")) or _c(r.get("name"))
        if not _c(r.get("raw_name")):
            own = one_protein(r) or own
        if own and own not in cands:
            cands.append(own)
    if not cands:
        return db_name, db_name
    if len(cands) > 1:
        # the name the mapped record itself calls the entity (its primary name) beats a row's own spelling: a typo in a row's name is not
        # confirmed by that row (OQ-50 S7). Without such a name the rows' own names and synonyms decide, as before.
        primary = {re.sub(r"\s+", " ", x).casefold() for r in rows for x in _primary_names(r)}
        cands = [x for x in cands if x.casefold() in primary] + [x for x in cands if x.casefold() not in primary] if any(
            x.casefold() in primary for x in cands) else cands
        confirmed = {re.sub(r"\s+", " ", x).casefold() for r in rows for x in _carried(r)}
        cands = [x for x in cands if x.casefold() in confirmed] + [x for x in cands if x.casefold() not in confirmed]
    return cands[0], db_name


class Ents:
    """Which rows of the entity buckets are one entity, and what each reference resolves to. Pure over ``entities`` (not mutated)."""

    def __init__(self, entities: Dict[str, Any]) -> None:
        self.recs: Dict[str, List[dict]] = {b: [] for b, _, _ in KINDS}
        self.by_name: Dict[str, List[dict]] = {}   # _norm(name) -> records (name match)
        self.by_alias: Dict[str, List[dict]] = {}  # _norm(alias) -> records (alias match, used only when no name matches)
        self.by_key: Dict[str, dict] = {}
        self.members: Dict[str, List[dict]] = {}   # record key -> every row folded into it (the first row first)
        self.pointers: Dict[str, List[str]] = {}   # record key -> the payload pointer of each of those rows ("/entities/compounds/3")
        self.report: Dict[str, list] = {"merged_named_rows": [], "unresolved_names": [], "merged_by_id": [], "merged_by_synonym": []}
        self._build(entities if isinstance(entities, dict) else {})
        self._fold_wrappers()
        self._display()

    # -- building ---------------------------------------------------------------------------------------------------
    def _add_aliases(self, rec: dict, row: dict) -> None:
        for al in [row.get("raw_name"), row.get("short_name"), row.get("common_name"), *_list(row.get("synonyms"))]:
            if _norm(al) and rec not in self.by_alias.setdefault(_norm(al), []):
                self.by_alias[_norm(al)].append(rec)

    def _absorb(self, keep: dict, m: dict) -> None:
        """Row ``m`` is drawn as ``keep``: out of the entity list, and every name and synonym of it resolves to ``keep`` now."""
        next(lst for lst in self.recs.values() if m in lst).remove(m)
        self.by_key.pop(m["key"], None)
        self.members[keep["key"]] += self.members.pop(m["key"], [])
        self.pointers[keep["key"]] += self.pointers.pop(m["key"], [])
        for d in (self.by_name, self.by_alias):
            for lst in d.values():
                lst[:] = [keep if x is m else x for x in lst]
                lst[:] = [x for i, x in enumerate(lst) if all(x is not y for y in lst[:i])]

    def _build(self, entities: Dict[str, Any]) -> None:
        rep = self.report
        # --- one record per _norm group, first row wins, later rows fold into it ---------------------------------------
        for bucket, etype, prefix in KINDS:
            seen: Dict[str, dict] = {}
            for idx, row in enumerate(_list(entities.get(bucket))):
                name = _c(row.get("name")) if isinstance(row, dict) else ""
                if not name:
                    continue
                n, ptr = _norm(name), "/entities/%s/%d" % (bucket, idx)
                if n in seen:
                    rec = seen[n]
                    a, b = rec["_ids"], _ids(row)
                    diff = _conflict(a, b) or _conflict(b, a)
                    rec["dup_rows"].append({"pointer": ptr, "ids": b, "different_ids": diff})
                    rec["_diff"] = rec["_diff"] or diff
                    self.members[rec["key"]].append(row)
                    self.pointers[rec["key"]].append(ptr)
                    self._add_aliases(rec, row)  # a name only the folded row's synonym carries still resolves to the survivor
                    rec["_syn"] |= {_norm(s) for s in _list(row.get("synonyms"))}
                    continue
                rec = {"key": "%s_%d" % (prefix, len(self.recs[bucket]) + 1), "name": name, "entity_type": etype,
                       "class": row.get("class") or row.get("type") or "", "pointer": ptr, "dup_rows": [], "_ids": _ids(row), "_diff": False,
                       "_prim": _primary(row), "_syn": set()}
                for k in ("mapped_ids", "chebi_id", "kegg_id", "no_database_id"):  # no_database_id (OQ-20): the output model says this protein has none
                    if row.get(k):
                        rec[k] = row[k]
                info = _hover(row, etype)
                if info:
                    rec["info"] = info
                if info.get("single"):
                    rec["single_protein"] = True  # a complex of exactly one protein is drawn as that protein (OQ-60)
                rec["_syn"] = {_norm(s) for s in _list(row.get("synonyms"))} - {""}  # the row's OWN synonym list (not raw_name or short_name)
                seen[n] = rec
                self.recs[bucket].append(rec)
                self.by_key[rec["key"]] = rec
                self.members[rec["key"]] = [row]
                self.pointers[rec["key"]] = [ptr]
                self.by_name.setdefault(n, []).append(rec)
                self._add_aliases(rec, row)
        for rec in self.by_key.values():
            if rec["dup_rows"]:
                k = 1 + len(rec["dup_rows"])
                note = "%d rows in data share this name" % k + ("; " + DIFFERENT_IDS if rec["_diff"] else "")
                rec["fold_note"] = note
                rep["merged_named_rows"].append({
                    "name": rec["name"], "entity_type": rec["entity_type"], "kept": rec["pointer"], "key": rec["key"],
                    "folded": [d["pointer"] for d in rec["dup_rows"]], "different_ids": rec["_diff"], "note": note,
                    "ids": [rec["_ids"]] + [d["ids"] for d in rec["dup_rows"]]})

        # Compounds written twice under different names that carry the SAME database id are one molecule: one node (the first row's name
        # on it, the other names in its note and as synonyms). Never by name, never across kinds, never when ids conflict: a ChEBI, KEGG or
        # HMDB id that both rows carry with different values keeps them apart even if another id is shared. A compound is drawn once per
        # location anyway, so rows in different locations never share a node.
        groups: List[List[dict]] = []
        for rec in self.recs["compounds"]:
            p = rec["_prim"]
            home = next((g for g in groups if p and any(set(p.items()) & set(m["_prim"].items()) for m in g)
                         and not any(k in m["_prim"] and m["_prim"][k] != v for m in g for k, v in p.items())
                         and not any(_numbered_apart(rec["name"], m["name"]) for m in g)), None)
            if home is None:
                groups.append([rec])
            else:
                home.append(rec)
        for g in groups:
            keep = g[0]
            for m in g[1:]:
                shared = {k: v for k, v in m["_prim"].items() if keep["_prim"].get(k) == v}
                self._absorb(keep, m)
                keep.setdefault("id_merged", []).append({"name": m["name"], "pointer": m["pointer"], "shared_ids": shared})
                rep["merged_by_id"].append({"kept": keep["name"], "kept_pointer": keep["pointer"], "merged": m["name"],
                                            "merged_pointer": m["pointer"], "shared_ids": shared})
            if len(g) > 1:
                common = sorted(kv for kv in keep["_prim"].items() if all(m["_prim"].get(kv[0]) == kv[1] for m in g[1:]))
                note = "same compound as %s (shared %s); drawn as one node" % (", ".join(m["name"] for m in g[1:]), ", ".join("%s %s" % kv for kv in common) or "ids")
                keep["fold_note"] = (keep["fold_note"] + "; " if keep.get("fold_note") else "") + note
                for m in g[1:]:
                    for k, v in m["_prim"].items():
                        keep["_prim"].setdefault(k, v)  # the group's ids, for the synonym merge below

        # VIS-44: a compound row whose OWN synonym list names another compound row's name is that molecule written twice. One node, when the
        # ChEBI, KEGG and HMDB ids do not conflict (a type both rows carry with different values keeps them apart). Other id differences
        # (PathBank compound id, PubChem ...) do not, and the note names them. Pairs only, in payload order: a row takes part in at most one
        # synonym merge, so a third row that lists both names does not chain them into one (ponytail: pairs, groups if the data needs them).
        # Compounds only, like the id merge; a complex and a protein never meet. Rows are drawn once per location, so a pair that sits in
        # different locations is still two nodes.
        used: set = set()
        for i, a in enumerate(list(self.recs["compounds"])):
            for b in list(self.recs["compounds"])[i + 1:]:
                if id(a) in used or id(b) in used or _conflict(a["_prim"], b["_prim"]) or _conflict(b["_prim"], a["_prim"]):
                    continue
                if not (_norm(b["name"]) in a["_syn"] or _norm(a["name"]) in b["_syn"]):
                    continue
                lister, listed = (a, b) if _norm(b["name"]) in a["_syn"] else (b, a)
                diff = {k: [a["_ids"][k], b["_ids"][k]] for k in sorted(a["_ids"]) if k in b["_ids"] and a["_ids"][k] != b["_ids"][k]
                        and re.split(r"[:_]", k)[-1 if k.startswith("mapped:") else 0] not in ("chebi", "kegg", "hmdb")}  # the primary ids agree already
                self._absorb(a, b)
                used.update((id(a), id(b)))
                note = "same compound as %s (%s lists it as a synonym)%s; drawn as one node" % (
                    b["name"], lister["name"], "; ids differ: " + ", ".join("%s %s vs %s" % (k, *v) for k, v in diff.items()) if diff else "")
                a["fold_note"] = (a["fold_note"] + "; " if a.get("fold_note") else "") + note
                a.setdefault("synonym_merged", []).append({"name": b["name"], "pointer": b["pointer"], "listed_by": lister["name"], "id_differences": diff})
                rep["merged_by_synonym"].append({"kept": a["name"], "kept_pointer": a["pointer"], "merged": b["name"], "merged_pointer": b["pointer"],
                                                 "listed_by": lister["name"], "listed_name": listed["name"], "id_differences": diff, "note": note})
                break

    def _fold_wrappers(self) -> None:
        """OQ-50 B2: a complex that only wraps one protein (``one_protein``) and the entity row of that protein are one entity: one node, one
        species. By the component's exact name; never when both rows state different UniProt ids. The protein is kept, the complex folds in."""
        def uni(row: dict) -> str:
            mi = row.get("mapped_ids") if isinstance(row.get("mapped_ids"), dict) else {}
            v = _c(row.get("uniprot") or mi.get("uniprot")).upper()
            return "" if v in ("", "UNKNOWN") else v

        for cx in list(self.recs["protein_complexes"]):
            row = self.members[cx["key"]][0]
            comp = (row.get("components") or [{}])[0] if one_protein(row) else {}
            pr = next((c for c in self.by_name.get(_norm(one_protein(row)), []) if c["entity_type"] == "protein"), None) if comp else None
            a, b = uni(comp), uni(self.members[pr["key"]][0]) if pr is not None else ""
            if pr is None or (a and b and a != b):
                continue
            self._absorb(pr, cx)
            pr.setdefault("wrapper_merged", []).append({"name": cx["name"], "pointer": cx["pointer"]})
            pr["fold_note"] = (pr["fold_note"] + "; " if pr.get("fold_note") else "") + "same protein as the complex %s (its one component); drawn as one node" % cx["name"]
            self.report.setdefault("merged_wrapper", []).append({"kept": pr["name"], "kept_pointer": pr["pointer"], "merged": cx["name"], "merged_pointer": cx["pointer"]})

    def _display(self) -> None:
        for rec in self.by_key.values():
            shown, db = _display_name(self.members.get(rec["key"]) or [{"name": rec["name"]}])
            rec["row_name"] = rec["name"]  # the first row's own name: what a step may call it, and what the SBML database layer is filed under
            if shown and shown != rec["name"]:
                rec["name"], rec["db_name"] = shown, db
        # two entities of one kind the paper's names cannot tell apart (same raw_name, different ids: they are NOT one entity) would be two
        # nodes with one label: those show their own row names instead (OQ-50 S8)
        clash: Dict[tuple, List[dict]] = {}
        for rec in self.by_key.values():
            clash.setdefault((rec["entity_type"], rec["name"].casefold()), []).append(rec)
        for recs in clash.values():
            if len(recs) > 1:
                for rec in recs:
                    if rec["row_name"] != rec["name"]:
                        rec["name"], rec["db_name"] = rec["row_name"], None
                        self.report.setdefault("same_name_kept_apart", []).append({"name": rec["row_name"], "key": rec["key"]})
        for rec in self.by_key.values():
            if rec["name"] != rec["row_name"] and rec not in self.by_alias.setdefault(_norm(rec["name"]), []):  # the name SHOWN resolves to it too
                self.by_alias[_norm(rec["name"])].append(rec)

    # -- reading ----------------------------------------------------------------------------------------------------
    def resolve(self, name: Any, role: str, hint: str = "", *, make: bool = True) -> Optional[dict]:
        """Name first, then alias; a hint or the role's type order picks among several. A name nothing carries becomes a
        compound drawn under its written name (listed in the report) when ``make``: a step is not dropped for a typo."""
        n = _norm(name)
        if not n:
            return None
        cands = self.by_name.get(n) or self.by_alias.get(n) or []
        if not cands:
            if not make:
                return None
            rec = {"key": "cmp_%d" % (len(self.recs["compounds"]) + 1), "name": _c(name), "row_name": _c(name), "entity_type": "compound",
                   "class": "", "pointer": "", "dup_rows": [], "_ids": {}, "_diff": False, "fold_note": "name not in the entity list"}
            self.recs["compounds"].append(rec)
            self.by_key[rec["key"]] = rec
            self.by_name[n] = [rec]
            self.report["unresolved_names"].append({"name": _c(name), "role": role, "key": rec["key"]})
            return rec
        for want in ([hint] if hint else []) + _ORDER.get(role, []):
            for c in cands:
                if c["entity_type"] == want:
                    return c
        return cands[0]

    def finish(self) -> None:
        """The private id bookkeeping stays out of the model."""
        for rec in self.by_key.values():
            for k in ("_ids", "_diff", "_prim", "_syn"):
                rec.pop(k, None)


# ===================================================================================================================
# place
# ===================================================================================================================

@dataclass
class StepPlace:
    """The place of one step (or of one side of a transport, or of one end of an interaction) and how it was decided."""
    place: Optional[L.Place]
    basis: str                      # one of locations.BASES
    state: Optional[int] = None     # index in ``Resolved.states`` of the state that carries the place (None: no state names it)
    why: str = ""

    @property
    def name(self) -> str:
        return self.place.name if self.place else L.NOT_STATED_NAME

    @property
    def key(self) -> tuple:
        return self.place.key if self.place else ("ns",)


def _gap_made(row: Any) -> str:
    """"default" for a row the gap resolver wrote with no evidence (stage gap_resolution, origin inferred, and its own uncertainty text says the
    compartment is that stage's default); "db" for another row or state of that stage (database grounded or a state it synthesised); else ""."""
    for ln in _list(row.get("provenance_lineage") if isinstance(row, dict) else None):
        if isinstance(ln, dict) and ln.get("stage") == "gap_resolution":
            if _c(ln.get("support")) == "unsupported":
                return "default"
            return "db"
    return ""


def _not_stated(why: str) -> StepPlace:
    return StepPlace(None, L.NOT_STATED, None, why)


class Resolved:
    """Identity and place of one payload, decided once (OQ-50). ``kept`` is not mutated."""

    def __init__(self, kept: Dict[str, Any]) -> None:
        self.kept = kept
        ents = kept.get("entities") if isinstance(kept.get("entities"), dict) else {}
        self.procs = kept.get("processes") if isinstance(kept.get("processes"), dict) else {}
        self.ents = Ents(ents)
        self.reg = L.Registry().scan(kept)
        self.report: Dict[str, Any] = {"states_defaulted": [], "withheld_transports": [], "withheld_transporters": [], "modifiers_not_drawn": [],
                                       "transport_states_unknown": [], "interactions_skipped": [], "actors_not_proteins": [], "step_places": [], "pathway_place": None}
        self._states()
        self._known_places()
        self.reactions: List[Optional[StepPlace]] = []
        self.transports: List[Optional[dict]] = []
        self.interactions: List[Optional[dict]] = []
        self.drawn: Dict[str, Dict[tuple, StepPlace]] = {}  # entity key -> place key -> where it is drawn (steps first, then links)
        self._pathway()
        self._pending: List[Tuple[dict, StepPlace]] = []  # transport sides and transporters: known before the steps are placed, drawn after
        self._transports()  # first: a transport's two sides are places its cargo is known to be in (rule 3, step 2)
        self._reactions()
        for rec, sp in self._pending:
            self._draw(rec, sp)
        self._interactions()
        self._canon()
        self._place_notes()
        self.ents.finish()

    # -- states -----------------------------------------------------------------------------------------------------
    def _states(self) -> None:
        reg = self.reg
        self.states: List[dict] = [s for s in _list(self.kept.get("biological_states")) if isinstance(s, dict)]
        self.place: List[Optional[L.Place]] = [reg.place(s) for s in self.states]
        self.from_name: List[bool] = [False] * len(self.states)
        # A state that states no place of its own (nothing but its name, or only a default) is the place its name says when its name,
        # without " state", is one listed place or one other state's name, tissue, cell type or location (OQ-50 rule 4, read side: the
        # payload stage merges these rows, this keeps a saved run that never ran the stage in agreement with it).
        ents = self.kept.get("entities") if isinstance(self.kept.get("entities"), dict) else {}
        listed: Dict[str, L.Place] = {}
        for bucket, f in (("subcellular_locations", "subcellular_location"), ("tissues", "tissue")):
            for row in _list(ents.get(bucket)):
                nm = _c(row.get("name")) if isinstance(row, dict) else ""
                pl = reg.place({f: nm}) if nm and L.fold(nm) not in L.GENERIC else None  # "cell" names no place of its own
                if pl is not None:
                    listed.setdefault(L.fold(nm), pl)
        first = list(self.place)
        self.from_other: List[bool] = [False] * len(self.states)  # the place was copied from another state: inferred, not stated
        for i, s in enumerate(self.states):
            if first[i] is not None:
                continue
            n = L.fold(re.sub(r"(?i)[\s_]*state$", "", _c(s.get("name"))))
            if not n or L.fold(n) in L.GENERIC or _c(s.get("name")).startswith("__auto"):
                continue
            cands: Dict[tuple, L.Place] = {}
            others: set = set()
            if n in listed:
                cands[listed[n].key] = listed[n]
            for j, o in enumerate(self.states):
                if j == i or first[j] is None:
                    continue
                tis, ct, loc = L.fold(o.get("tissue")), L.fold(o.get("cell_type")), L.fold(L.stated_sub_text(o))
                loc = "" if loc in L.GENERIC else loc
                # the name must name the WHOLE place of the other state: its tissue "liver" is not its hepatocyte (OQ-50 S1: never a finer place)
                if n == L.fold(re.sub(r"(?i)[\s_]*state$", "", _c(o.get("name")))) or (n == tis and not ct and not loc) or (
                        n == ct and not loc) or (n == loc and not ct and not tis):
                    cands[first[j].key] = first[j]
                    others.add(first[j].key)
            if len(cands) == 1:
                self.place[i], self.from_name[i] = next(iter(cands.values())), True
                self.from_other[i] = bool(others)
            elif not cands and not L.is_default_place(s) and not any(_c(s.get(k)) for k in ("tissue", "cell_type")):
                pl = reg.place({"subcellular_location": re.sub(r"(?i)[\s_]*state$", "", _c(s.get("name")))})  # the name is the only statement
                if pl is not None:
                    self.place[i], self.from_name[i] = pl, True
        # lookup tables, as the drawing always read them: by name (the first of identically placed rows; a later row with another place
        # replaces it, as the IR's resolver does), by alias, by the location text a state states
        self.by_name: Dict[str, int] = {}
        self.by_alias: Dict[str, int] = {}
        self.same_name: Dict[str, List[int]] = {}  # every state of one name: an element placed "in S" is in each place an S carries
        self.by_loc: Dict[str, set] = {}
        for i, s in enumerate(self.states):
            n = _norm(_c(s.get("name")) or "State %d" % (i + 1))
            self.same_name.setdefault(n, []).append(i)
            earlier = self.by_name.get(n)
            if not (earlier is not None and self._pk(earlier) == self._pk(i)):
                self.by_name[n] = i
                if _norm(L.stated_sub_text(s)):
                    self.by_loc.setdefault(_norm(L.stated_sub_text(s)), set()).add(i)
            for al in _list(s.get("aliases")):
                self.by_alias.setdefault(_norm(al), i)

    def _canon(self) -> None:
        """OQ-50 B5: spellings of ONE place are one place, decided here once, for the drawing and the SBML alike (VIS-30 rule 4: the renderer's
        own tables, ``SYNONYM_FAMILY`` / order-free ``name_tokens`` via ``display_family``; a cell type's organelle merges only with that cell
        type's; the two sides of a transport are never one place). Only places something is in take part. The first spelling in step order is
        the place; every place of the model (steps, participants, links, known places, the states) is re-pointed to it. ``place_also`` lists
        the other spellings of each place by the key of its name; ``alias_key`` maps the name key of every spelling to that of its place."""
        from t2pw.vision.diagram.render import display_family
        lk = lambda n: re.sub(r"\s+", " ", str(n)).strip().casefold()  # noqa: E731
        plans = [p for p in self.transports if p and not p["withheld"]]
        sps = [sp for sp in self.reactions if sp is not None]
        for p in plans:
            sps += [x for el in p["elements"] for x in (el["from"], el["to"])] + [x["place"] for x in p["transporters"]]
        sps += [x for it in self.interactions if it for x in (it["left_place"], it["right_place"])]
        names: Dict[str, L.Place] = {}
        for sp in sps:
            if sp.place is not None:
                names.setdefault(lk(sp.place.name), sp.place)
        moves = {frozenset((lk(el["from"].place.name), lk(el["to"].place.name))) for p in plans for el in p["elements"] if el["from"].place and el["to"].place}
        groups: Dict[Any, List[str]] = {}
        for k, pl in names.items():
            sub_of_ct = pl.level == "sub" and bool(pl.cell_type)
            fam = display_family(pl.sub if sub_of_ct else pl.name, None)
            gk: Any = fam if fam[1] else ("raw", k)  # no a-z0-9 token (non-ASCII name): never merged
            if sub_of_ct and fam[1]:
                gk = (lk(pl.cell_type), fam)
            if any(frozenset((x, k)) in moves for x in groups.get(gk, ())):
                gk = ("apart", k)
            groups.setdefault(gk, []).append(k)
        canon: Dict[tuple, L.Place] = {}
        self.place_also: Dict[str, List[str]] = {}
        self.alias_key: Dict[str, str] = {}
        for ks in groups.values():
            self.place_also[ks[0]] = [names[x].name for x in ks[1:]]
            for x in ks:
                canon[names[x].key] = names[ks[0]]
                self.alias_key[x] = ks[0]
        if not any(self.place_also.values()):
            return
        fix = lambda pl: canon.get(pl.key, pl) if pl is not None else None  # noqa: E731
        seen: set = set()
        for sp in sps + ([self.pathway_place] if self.pathway_place else []):
            if id(sp) not in seen:
                seen.add(id(sp))
                sp.place = fix(sp.place)
        self.place = [fix(pl) for pl in self.place]
        nk = lambda pk: canon[pk].key if pk in canon else pk  # noqa: E731
        self.known = {k: {nk(pk): fix(pl) for pk, pl in d.items()} for k, d in self.known.items()}
        self.firm = {(k, nk(pk)) for k, pk in self.firm}
        self.soft = {(k, nk(pk)): v for (k, pk), v in self.soft.items()}
        self.drawn = {k: {nk(pk): sp for pk, sp in d.items()} for k, d in self.drawn.items()}

    def _place_notes(self) -> None:
        """OQ-50 rounds 6-7: a place an entity is known in that it is not drawn in is not lost: ``rec["place_note"]`` ("cytosol (from database)", or
        just "liver" when the paper states it), the one string both the drawing's tooltip and the SBML annotation write."""
        for rec in self.ents.by_key.values():
            k = rec["key"]
            notes = sorted((pl.name if (k, pk) in self.firm else "%s (%s)" % (pl.name, self.soft.get((k, pk), "inferred")))
                           for pk, pl in self.known.get(k, {}).items() if pk not in self.drawn.get(k, {}) and ((k, pk) in self.firm or (k, pk) in self.soft))
            if notes:
                rec["place_note"] = "; ".join(notes)

    def _pk(self, i: int) -> Optional[tuple]:
        return self.place[i].key if self.place[i] is not None else None

    def lookup(self, value: Any) -> Tuple[Optional[int], str]:
        """(state index, "ok") for a reference that names a state: by name, by alias, then the one state at a location of that name, then
        "<name> state". ``(None, "empty")`` for nothing stated, ``(None, "none")`` for a name nothing carries."""
        n = _norm(value)
        if not n:
            return None, "empty"
        i = self.by_name.get(n)
        i = self.by_alias.get(n) if i is None else i
        if i is not None:
            return i, "ok"
        cand = set(self.by_loc.get(n, set()))
        k = _norm("%s state" % _c(value))
        if k in self.by_name:
            cand.add(self.by_name[k])
        if cand and len({self._pk(j) for j in cand}) == 1:
            return min(cand), "ok"
        return None, "none"

    def state_place(self, value: Any) -> Tuple[Optional[StepPlace], str]:
        """The place a state reference names: ``(StepPlace stated, "ok")``, or ``(None, "empty" | "none" | "no_place")`` ("no_place": the
        state exists and carries no place of its own, e.g. only a defaulted "cell")."""
        i, st = self.lookup(value)
        if i is None:
            return None, st
        if self.place[i] is None:
            return None, "no_place"
        if self.from_other[i]:
            return StepPlace(self.place[i], L.INFERRED, i, "biological state %s, which states no place; the place of the state its name points to" % _c(self.states[i].get("name"))), "ok"
        if _gap_made(self.states[i]):
            return StepPlace(self.place[i], L.INFERRED, i, "biological state %s, which the gap resolver made (from a database or by default); the paper does not state it" % _c(self.states[i].get("name"))), "ok"
        return StepPlace(self.place[i], L.STATED, i, "biological state %s" % _c(self.states[i].get("name"))), "ok"

    def label(self, sp: StepPlace, source: Any, holder: Any, field: str) -> StepPlace:
        """A stated place that the pipeline filled in (``compartment_source``) or that came through an inferred state merge
        (``state_merges`` on the row, written by ``resolve_states``) is inferred, never stated (OQ-50 B4)."""
        if sp.basis != L.STATED:
            return sp
        if _c(source) in _ESTIMATE_SOURCES:
            return StepPlace(sp.place, L.INFERRED, sp.state, "%s; the pipeline filled it in (%s)" % (sp.why, _c(source)))
        mg = next((m for m in _list(holder.get("state_merges") if isinstance(holder, dict) else None) if isinstance(m, dict) and m.get("field") == field), None)
        if mg is not None:
            return StepPlace(sp.place, L.INFERRED, sp.state, "%s; the row named %r and resolve_states merged that state into this one (%s merge, inferred)" % (
                sp.why, _c(mg.get("from")), _c(mg.get("rule"))))
        return sp

    def key_of_place(self, pk: tuple) -> Optional[int]:
        """Index of the first state that carries the place with key ``pk``."""
        return next((i for i in range(len(self.states)) if self._pk(i) == pk), None)

    # -- where entities are known to be -----------------------------------------------------------------------------
    def _known_places(self) -> None:
        self.known: Dict[str, Dict[tuple, L.Place]] = {}
        self.firm: set = set()  # (entity key, place key) the paper states, as against one a pipeline estimate or an inferred merge gave
        self.soft: Dict[tuple, str] = {}  # (entity key, place key) known but not stated -> where it came from ("from database" / "inferred")
        for bucket, rows in (self.kept.get("element_locations") if isinstance(self.kept.get("element_locations"), dict) else {}).items():
            for row in _list(rows):
                if not isinstance(row, dict):
                    continue
                key = next((k for k in ("compound", "protein", "protein_complex", "nucleic_acid", "element_collection", "entity") if _c(row.get(k))), None)
                if key is None:
                    continue
                gap = _gap_made(row)
                if gap == "default":
                    continue  # the gap resolver's own default: no location evidence was retrieved, so it is no evidence (brief, part C)
                sp, _ = self.state_place(row.get("biological_state"))
                rec = self.ents.resolve(row[key], "interaction", key if key != "entity" else "", make=False)
                if sp is not None and rec is not None:
                    sp = self.label(sp, row.get("compartment_source"), row, "biological_state")
                    if gap and sp.basis == L.STATED:  # taken from a database: known there, not stated by the paper
                        sp = StepPlace(sp.place, L.INFERRED, sp.state, "%s; the gap resolver took it from a database" % sp.why)
                    self.known.setdefault(rec["key"], {}).setdefault(sp.place.key, sp.place)
                    if sp.basis == L.STATED:
                        self.firm.add((rec["key"], sp.place.key))
                    else:
                        self.soft.setdefault((rec["key"], sp.place.key), "from database" if gap else "inferred")
                    for j in self.same_name.get(_norm(row.get("biological_state")), []):
                        if self.place[j] is not None:
                            self.known[rec["key"]].setdefault(self.place[j].key, self.place[j])
        # a one-component complex is known where its one protein is known (the paper locates the protein CES2; a step names the complex
        # "Cocaine esterase" whose one component is CES2). A place lookup only: identity still never crosses kinds.
        for cx in self.ents.recs.get("protein_complexes", []):
            rows = self.ents.members.get(cx["key"], [])
            cn = one_protein(rows[0]) if rows else ""
            pr = self.ents.resolve(cn, "interaction", "protein", make=False) if cn else None
            if pr is not None and pr["entity_type"] == "protein":
                for pk, pl in self.known.get(pr["key"], {}).items():
                    self.known.setdefault(cx["key"], {}).setdefault(pk, pl)
                    if (pr["key"], pk) in self.firm:
                        self.firm.add((cx["key"], pk))
                    elif (pr["key"], pk) in self.soft:
                        self.soft.setdefault((cx["key"], pk), self.soft[(pr["key"], pk)])

    def _know(self, rec: dict, sp: StepPlace) -> None:
        if sp.place is not None:
            self.known.setdefault(rec["key"], {}).setdefault(sp.place.key, sp.place)
            if sp.basis == L.STATED:
                self.firm.add((rec["key"], sp.place.key))

    def _draw(self, rec: dict, sp: StepPlace) -> None:
        self.drawn.setdefault(rec["key"], {}).setdefault(sp.key, sp)

    def _pathway(self) -> None:
        pc = self.kept.get("pathway_context") if isinstance(self.kept.get("pathway_context"), dict) else {}
        d = pc.get("default_biological_state")
        name = d.get("name") if isinstance(d, dict) else d if isinstance(d, str) else ""
        self.pathway_place: Optional[StepPlace] = None
        if not _c(name):
            return
        sp, st = self.state_place(name)
        if sp is None:
            self.report["pathway_place"] = {"name": _c(name), "resolved": False, "why": "the state %s" % (
                "has no place" if st == "no_place" else "is not in the list of states")}
            return
        quote = _c(d.get("evidence")) if isinstance(d, dict) else ""
        self.pathway_place = StepPlace(sp.place, L.PATHWAY, sp.state, "the pathway's default biological state %s%s" % (
            _c(name), (': "%s"' % quote) if quote else ""))
        self.report["pathway_place"] = {"name": _c(name), "resolved": True, "place": sp.place.name}

    # -- the actors a step keeps (the one rule: the drawing and the SBML both ask here) --------------------------------------
    def enzyme(self, name: Any, hint: str = "") -> Optional[dict]:
        """The protein or complex an enzyme name of a step stands for; None for a name that is not one (a compound is no catalyst)."""
        e = self.ents.resolve(name, "enzyme", hint) if _c(name) else None
        return e if e is not None and e["entity_type"] in CATALYSTS else None

    def regulator(self, name: Any, hint: str = "") -> Optional[dict]:
        """The entity a regulator of a step stands for; None for a name no entity carries or a type the drawing does not draw."""
        e = self.ents.resolve(name, "interaction", hint, make=False) if _c(name) else None
        return e if e is not None and e["entity_type"] in DRAWN_TYPES else None

    # -- the chain ---------------------------------------------------------------------------------------------------
    def _chain(self, value: Any, source: Any, members: List[dict], what: str, holder: Any = None,
               enzymes: Optional[List[dict]] = None, step: Any = "") -> StepPlace:
        """stated (or inferred) > shared > pathway > not stated, for a step that names ``value`` as its state."""
        sp, st = self.state_place(value)
        if sp is not None:
            return self.label(sp, source, holder, "biological_state")
        skipped = {"none": "names the state %r, which is not in the list of states" % _c(value),
                   "no_place": "names the state %r, which carries no place the paper states" % _c(value)}.get(st, "")
        if st == "none":
            self.report["states_defaulted"].append(_c(value))
        added = lambda r: any(isinstance(m, dict) and m.get("db_added") for m in self.ents.members.get(r["key"], []))  # noqa: E731
        # a participant a database added (D-OQ1) has no place of its own to find: it takes its step's place and never vetoes the others'
        parts = [r for r in members if not added(r) and not (r["entity_type"] == "compound" and is_currency(
            r.get("name"), r.get("chebi_id") or (r.get("mapped_ids") or {}).get("chebi"), r.get("kegg_id") or (r.get("mapped_ids") or {}).get("kegg")))]
        if parts and all(self.known.get(r["key"]) for r in parts):
            common = set.intersection(*[set(self.known[r["key"]]) for r in parts])
            if len(common) == 1:
                pk = next(iter(common))
                pl = next(p for r in parts for k, p in self.known[r["key"]].items() if k == pk)
                firm = all((r["key"], pk) in self.firm for r in parts)
                return StepPlace(pl, L.SHARED if firm else L.INFERRED, self.key_of_place(pk), "the one place all its participants are otherwise known to be in%s%s" % (
                    "" if firm else " (some of that evidence is a pipeline estimate or an inferred merge, not stated)", "; " + skipped if skipped else ""))
        if self.pathway_place is not None:
            return StepPlace(self.pathway_place.place, L.PATHWAY, self.pathway_place.state, self.pathway_place.why + ("; the step " + skipped if skipped else ""))
        if enzymes and _norm(step) in ENZYME_PLACE_STEPS:
            eps = {pk: pl for e in enzymes for pk, pl in self.known.get(e["key"], {}).items()}
            if len(eps) == 1:
                pk, pl = next(iter(eps.items()))
                return StepPlace(pl, L.INFERRED, self.key_of_place(pk), "the place of its enzyme %s; the paper states none for the step" % ", ".join(e["name"] for e in enzymes))
        return _not_stated("%s names no place the paper states and no place is shared by its participants%s" % (what, "; it " + skipped if skipped else ""))

    # -- reactions ---------------------------------------------------------------------------------------------------
    def _reactions(self) -> None:
        E = self.ents
        for ridx, raw in enumerate(_list(self.procs.get("reactions"))):
            if not isinstance(raw, dict):
                self.reactions.append(None)
                continue
            members = []
            for f in ("inputs", "outputs"):
                members += [e for e in (E.resolve(n, "reaction_member") for n in _participants(raw.get(f))) if e]
            enz, reg = split_actors(raw)
            enzymes, regs = [], []
            for name, hint, actor in enz:
                e = self.enzyme(name, hint)
                if e is not None:
                    enzymes.append(e)
                elif name and (e := E.resolve(name, "enzyme", hint)):
                    self.report["actors_not_proteins"].append({"role": "enzyme", "name": e["name"], "entity_type": e["entity_type"], "reaction_payload_index": ridx})
            for name, hint, role, actor in reg:
                e = self.regulator(name, hint)
                if e is None:
                    e = E.resolve(name, "interaction", hint, make=False) if name else None
                    self.report["modifiers_not_drawn"].append({"reaction": _c(raw.get("name")) or "Reaction %d" % (len(self.reactions) + 1),
                                                               "reaction_payload_index": ridx, "name": name, "role": role,
                                                               "reason": ("no entity of that name in the entity list" if name else "no name") if e is None
                                                               else "entity type %s is not drawn" % e["entity_type"]})
                else:
                    regs.append(e)
            sp = self._chain(raw.get("biological_state"), raw.get("compartment_source"), members + enzymes, "the step", raw, enzymes, raw.get("name"))
            self.reactions.append(sp)
            for e in members + enzymes + regs:
                self._draw(e, sp)
            self.report["step_places"].append({"kind": "reaction", "index": ridx, "place": sp.name, "basis": sp.basis, "why": sp.why})

    # -- transports --------------------------------------------------------------------------------------------------
    def _side(self, value: Any, source: Any, holder: Any = None, field: str = "biological_state", note: Optional[dict] = None) -> StepPlace:
        """One side of a transport: the place its state names; nothing stated is "not stated" (never a default state). A name that
        resolves to no state at all is "not stated" too and is listed in the report (``transport_states_unknown``, F25: the PWML needs a
        state there and withholds the transport; the drawing and the SBML keep it rather than lose a step the paper states)."""
        sp, st = self.state_place(value)
        if sp is not None:
            return self.label(sp, source, holder, field)
        if st == "none":
            self.report["transport_states_unknown"].append({**(note or {}), "field": field, "biological_state": _c(value)})
            return _not_stated("%r is not a stated place: no state of that name in the payload" % _c(value))
        return _not_stated("the side names %s" % ("a state with no place the paper states" if st == "no_place" else "no state"))

    @staticmethod
    def _src(raw: dict, fields: tuple) -> Any:
        """The ``compartment_source`` of a transport that applies to the side(s) named by ``fields``: when the row lists its estimates per
        field (``compartment_estimate``), only a side an estimate names is estimated; a row that lists none keeps the one source for all."""
        ests = [e for e in _list(raw.get("compartment_estimate")) if isinstance(e, dict) and e.get("to_state")]
        return raw.get("compartment_source") if not ests or any(e.get("field") in fields for e in ests) else None

    def _transports(self) -> None:
        E = self.ents
        for tidx, raw in enumerate(_list(self.procs.get("transports"))):
            if not isinstance(raw, dict):
                self.transports.append(None)
                continue
            name = _c(raw.get("name")) or "Transport %d" % (len(self.transports) + 1)
            items = _list(raw.get("transport_elements")) or ([{"element": _c(raw.get("cargo") or raw.get("cargo_complex"))}]
                                                              if _c(raw.get("cargo") or raw.get("cargo_complex")) else [])
            elements = []
            for it in items:
                it = {"element": it} if isinstance(it, str) else it
                if not isinstance(it, dict):
                    continue
                e = E.resolve(it.get("element") or it.get("cargo") or it.get("name"), "reaction_member")
                if not e:
                    continue
                sides = {}
                for side, keys, f in (("from", ("left_biological_state", "from_biological_state"), "from_biological_state"),
                                      ("to", ("right_biological_state", "to_biological_state"), "to_biological_state")):
                    k = next((k for k in keys if it.get(k)), None)
                    holder, fld = (it, k) if k else (raw, f)
                    v = holder.get(fld)
                    sides[side] = self._side(v, self._src(raw, keys + (f,)), holder, fld,
                                             {"transport": name, "payload_index": tidx, "element": e["name"], "side": "left" if side == "from" else "right"})
                elements.append({"rec": e, **sides})
            plan: Dict[str, Any] = {"name": name, "elements": elements, "withheld": [], "transporters": []}
            for el in elements:
                self._know(el["rec"], el["from"])
                self._know(el["rec"], el["to"])
                self._pending += [(el["rec"], el["from"]), (el["rec"], el["to"])]
            for actor in _list(raw.get("transporters")):
                n, hint, _ = _actor(actor)
                e = E.resolve(n, "transporter", hint) if n else None
                if e is None:
                    continue
                own = _c(actor.get("biological_state")) if isinstance(actor, dict) else ""
                sp = self._side(own, self._src(raw, ()), actor, "biological_state",
                                {"transport": name, "payload_index": tidx, "transporter": e["name"]}) if own else None
                unknown = sp is not None and "is not a stated place" in sp.why  # it named a state the payload lacks: say so, infer nothing
                if not unknown and (sp is None or sp.basis == L.NOT_STATED):
                    kn = self.known.get(e["key"], {})
                    if len(kn) == 1:  # the payload locates the transporter itself (TonB in the inner membrane): that place wins (OQ-50 round 5, B1)
                        pk, pl = next(iter(kn.items()))
                        sp = StepPlace(pl, L.STATED if (e["key"], pk) in self.firm else L.INFERRED, self.key_of_place(pk),
                                       "the one place the payload locates the transporter in" + ("" if (e["key"], pk) in self.firm else " (not stated by the paper)"))
                    elif len(kn) > 1 and self._enclosing(kn.values()) is not None:  # several places in one cell type: that cell type (OQ-50 round 7, B3)
                        pl = self._enclosing(kn.values())
                        sp = StepPlace(pl, L.INFERRED, self.key_of_place(pl.key), "the payload locates the transporter in several places (%s), all within %s; the transport names none" % (
                            ", ".join(sorted(p.name for p in kn.values())), pl.name))
                    elif len(kn) > 1:
                        sp = _not_stated("the payload locates the transporter in several places (%s) and the transport names none" % ", ".join(sorted(p.name for p in kn.values())))
                    elif self._member_place(e) is not None:  # a complex nowhere located itself: where its located members are (OQ-50 round 7, B2)
                        pl, names = self._member_place(e)
                        sp = StepPlace(pl, L.INFERRED, self.key_of_place(pl.key),
                                       "the complex has no place of its own; its located members (%s) are all in this one place" % ", ".join(names))
                    else:  # nowhere known: a transporter sits on the boundary, the from-side place of its cargo
                        first = elements[0]["from"] if elements else _not_stated("the transport has no cargo")
                        sp = StepPlace(first.place, L.INFERRED if first.place else L.NOT_STATED, first.state,
                                       "the transporter states no place of its own and is located nowhere else: the place the cargo leaves (%s)" % first.name)
                if e["entity_type"] not in ("protein", "protein_complex"):
                    self.report["actors_not_proteins"].append({"role": "transporter", "name": e["name"], "entity_type": e["entity_type"], "transport_payload_index": tidx})
                elif not any(x["rec"] is e and x["place"].key == sp.key for x in plan["transporters"]):
                    plan["transporters"].append({"rec": e, "place": sp, "prov": _prov(actor)})  # OQ-60: the actor's label
                    self._pending.append((e, sp))
            self.transports.append(plan)
            for el in elements:
                self.report["step_places"].append({"kind": "transport", "index": tidx, "cargo": el["rec"]["name"], "from": el["from"].name, "to": el["to"].name,
                                                   "from_basis": el["from"].basis, "to_basis": el["to"].basis})

    # -- interactions ------------------------------------------------------------------------------------------------
    def _interactions(self) -> None:
        E = self.ents
        for iidx, raw in enumerate(_list(self.procs.get("interactions"))):
            if not isinstance(raw, dict):
                self.interactions.append(None)
                continue
            a = E.resolve(raw.get("left") or raw.get("entity_1") or raw.get("source"), "interaction", make=False)
            b = E.resolve(raw.get("right") or raw.get("entity_2") or raw.get("target"), "interaction", make=False)
            if not a or not b or a is b:
                self.report["interactions_skipped"].append({"payload_index": iidx, "name": _c(raw.get("name"))})
                self.interactions.append(None)
                continue
            stated, st = self.state_place(raw.get("biological_state"))
            stated = self.label(stated, raw.get("compartment_source"), raw, "biological_state") if stated is not None else None
            if st == "none":
                self.report["states_defaulted"].append(_c(raw.get("biological_state")))
            if stated is not None:
                ends = (stated, stated)
            else:
                ends = self._ends(a, b)
            self.interactions.append({"left": a, "right": b, "left_place": ends[0], "right_place": ends[1]})
            for rec, sp in ((a, ends[0]), (b, ends[1])):  # a later link ends on the node this one drew (one node per entity per place)
                if sp.place is not None:
                    self._draw(rec, sp)
            self.report["step_places"].append({"kind": "interaction", "index": iidx, "left": ends[0].name, "right": ends[1].name,
                                               "left_basis": ends[0].basis, "right_basis": ends[1].basis})

    def _enclosing(self, places) -> Optional[L.Place]:
        """The place of a state that holds every one of ``places``: the cell-type place when they all name one cell type, else the tissue place
        when they all name one tissue; None when no state states that place (nothing is invented)."""
        places = list(places)
        for level, attr in (("cell_type", "cell_type"), ("tissue", "tissue")):
            vals = {getattr(p, attr).casefold() for p in places}
            if len(vals) == 1 and "" not in vals:
                return next((q for q in self.place if q is not None and q.level == level and getattr(q, attr).casefold() in vals), None)
        return None

    def _member_place(self, cx: dict) -> Optional[Tuple[L.Place, List[str]]]:
        """(the one place every located member of a complex is known in, those members' names), or None: not a complex, no member located,
        or the located members are in different places (the caller then falls back to the cargo's from-side)."""
        if cx["entity_type"] != "protein_complex":
            return None
        names = [_c(c.get("name")) for r in self.ents.members.get(cx["key"], []) for c in _list(r.get("components")) if isinstance(c, dict)]
        found: Dict[str, Dict[tuple, L.Place]] = {}
        for n in names:
            m = self.ents.resolve(n, "interaction", "protein", make=False) if n else None
            if m is not None and m["entity_type"] == "protein" and self.known.get(m["key"]):
                found[m["name"]] = self.known[m["key"]]
        places = {pk: pl for d in found.values() for pk, pl in d.items()}
        return (next(iter(places.values())), sorted(found)) if len(places) == 1 else None

    def _ends(self, a: dict, b: dict) -> Tuple[StepPlace, StepPlace]:
        """Where the two ends of a link with no state of its own are drawn: where an end is drawn already (the link ends on that node:
        one node per entity per place, whatever its roles), the place both are drawn in when they share one; an end drawn nowhere keeps
        the one place the paper locates it in, else the pathway's, else is not stated (never its partner's); neither is drawn: the one place both are known to be in, else each end as an end drawn nowhere (its own stated place, the pathway's, or not stated)."""
        da, db = self.drawn.get(a["key"], {}), self.drawn.get(b["key"], {})
        common = [k for k in da if k in db]

        def own(mine: dict, other: dict) -> Optional[StepPlace]:
            k = next((k for k in mine if k in other), None) or next(iter(mine), None)
            return mine[k] if k is not None else None

        def alone(rec: dict) -> StepPlace:
            """An end drawn nowhere else takes no place from its partner (the paper did not state it): the one place the paper locates it
            in, else not stated (OQ-50 round 4, N1)."""
            kn = self.known.get(rec["key"], {})
            firm = [pk for pk in kn if (rec["key"], pk) in self.firm]
            if len(firm) == 1 and len(kn) == 1:
                return StepPlace(kn[firm[0]], L.STATED, self.key_of_place(firm[0]), "the one place the paper locates it in; the link names no state")
            if self.pathway_place is not None:
                return self.pathway_place
            return _not_stated("the link names no state and this end is drawn in no step, so no place is stated for it")

        sa, sb = own(da, db), own(db, da)
        if common:
            sa, sb = da[common[0]], db[common[0]]
        if sa is None and sb is not None:
            sa = alone(a)
        if sb is None and sa is not None:
            sb = alone(b)
        if sa is not None and sb is not None:
            return sa, sb
        ka, kb = self.known.get(a["key"]), self.known.get(b["key"])
        if ka and kb and len(set(ka) & set(kb)) == 1:
            pk = next(iter(set(ka) & set(kb)))
            firm = (a["key"], pk) in self.firm and (b["key"], pk) in self.firm
            sp = StepPlace(ka[pk], L.SHARED if firm else L.INFERRED, self.key_of_place(pk), "the one place both ends of the link are otherwise known to be in%s" % (
                "" if firm else " (some of that evidence is a pipeline estimate or an inferred merge, not stated)"))
            return sp, sp
        return alone(a), alone(b)  # neither end is drawn and they share no one place: each keeps what the paper states for it (OQ-50 round 7, B1)


def resolve_model(kept: Dict[str, Any]) -> Resolved:
    """The one resolved model of a payload: what the drawing (``from_payload``) and the SBML (``clean_model.export.sbml``) both read."""
    return Resolved(kept)


# ===================================================================================================================
# the drawing model
# ===================================================================================================================

def from_payload(kept: Dict[str, Any], pathway_name: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """The drawing model of one payload, and the report of what had to be decided on the way. ``kept`` is not mutated."""
    res = resolve_model(kept)
    E = res.ents
    entities = kept.get("entities") if isinstance(kept.get("entities"), dict) else {}
    processes = res.procs
    report: Dict[str, Any] = {"merged_named_rows": E.report["merged_named_rows"], "unresolved_names": E.report["unresolved_names"],
                              "states_defaulted": res.report["states_defaulted"], "withheld_transports": res.report["withheld_transports"],
                              "withheld_transporters": res.report["withheld_transporters"], "transport_states_unknown": res.report["transport_states_unknown"], "modifiers_not_drawn": res.report["modifiers_not_drawn"],
                              "interactions_skipped": res.report["interactions_skipped"], "actors_not_proteins": res.report["actors_not_proteins"],
                              "merged_by_id": E.report["merged_by_id"], "merged_by_synonym": E.report["merged_by_synonym"],
                              "step_places": res.report["step_places"], "pathway_place": res.report["pathway_place"],
                              "enzymes_not_drawn": [], "stoichiometry_not_drawn": []}  # OQ-60
    dm: Dict[str, Any] = {"pathway": {"name": pathway_name}, "entities": E.recs, "cell_types": [],
                          "subcellular_locations": [], "biological_states": [],
                          "processes": {"reactions": [], "transports": [], "interactions": []}, "drawing_source": "payload"}

    # --- locations, cell types, states ----------------------------------------------------------------------------
    # One location model (vision.locations): a state's place is tissue > cell type > subcellular location, and spellings that
    # differ only in case, spacing or singular / plural are one term. Each merge is listed, like the row folds.
    reg = res.reg
    comp: Dict[str, Dict[str, dict]] = {"subcellular_locations": {}, "cell_types": {}}
    for bucket, prefix, kind in (("subcellular_locations", "scl", "location"), ("cell_types", "ct", "cell type")):
        for row in _list(entities.get(bucket)):
            name = reg.name(kind, row.get("name")) if isinstance(row, dict) else ""
            if name and L.fold(name) not in comp[bucket]:
                rec = {"key": "%s_%d" % (prefix, len(dm[bucket]) + 1), "name": name}
                dm[bucket].append(rec)
                for al in [name, *_list(row.get("aliases"))]:
                    comp[bucket].setdefault(L.fold(al), rec)

    def component(bucket: str, value: Any, prefix: str) -> Optional[str]:
        n = L.fold(value)
        if not n:
            return None
        if n not in comp[bucket]:  # a state names a place the entity list does not: draw it under its own name
            rec = {"key": "%s_%d" % (prefix, len(dm[bucket]) + 1), "name": _c(value)}
            dm[bucket].append(rec)
            comp[bucket][n] = rec
        return comp[bucket][n]["key"]

    raw_states = res.states or [{"name": "__auto_state__"}]
    for i, raw in enumerate(raw_states):
        pl = res.place[i] if res.states else None
        lk = component("subcellular_locations", pl.draw_loc if pl else "", "scl")
        dm["biological_states"].append({
            "key": "bs_%d" % (i + 1), "name": _c(raw.get("name")) or "State %d" % (i + 1), "subcellular_location_key": lk,
            "cell_type_key": component("cell_types", pl.group if pl else "", "ct"), "place": pl.name if pl else "",
            # Ruling 21: consumers read the basis, not the name (not_stated / inferred / stated)
            "place_basis": L.NOT_STATED if pl is None else (L.INFERRED if res.from_other[i] or _gap_made(res.states[i]) else L.STATED),
            # OQ-12 (OQ-60: carried, not worked out). OQ-76 (OQ-50 merge review S3): a default location has no registry place (``pl`` is None); a state that
            # the registry places (a stated cell type or tissue) is not a default, and its caption would contradict the stated place the SBML writes
            **({"place_is_default": True} if raw.get("subcellular_location_is_default") is True and pl is None else {})})
    # the one state of a step whose place is not stated: an unplaced state the renderer draws as "location not stated". The payload's own
    # __auto_state__ when it has one; otherwise a state of that name is added for it (no payload row, no reference to it)
    def ns() -> str:  # made on first use, so a drawing whose every step has a place gets no empty not-stated box (rule 5)
        k = next((s["key"] for s in dm["biological_states"] if s["name"].startswith("__auto") and not s["place"]), None)
        if k is None:
            k = "bs_%d" % (len(dm["biological_states"]) + 1)
            dm["biological_states"].append({"key": k, "name": "__auto_state__", "subcellular_location_key": None, "cell_type_key": None, "place": "",
                                           "place_basis": L.NOT_STATED})
            dm["not_stated_state"] = k
        return k

    key_of: Dict[tuple, str] = {}
    for i in range(len(res.states)):
        if res.place[i] is not None:
            key_of.setdefault(res.place[i].key, "bs_%d" % (i + 1))

    def skey(sp: StepPlace) -> str:
        """The drawing model's state key of a place: the first state that carries it, or the not-stated state."""
        return key_of.get(sp.place.key) or ns() if sp.place is not None else ns()

    def tag(sp: StepPlace) -> Dict[str, str]:
        return {"place_basis": sp.basis, "place_why": sp.why}

    # --- processes -------------------------------------------------------------------------------------------------
    def ref(rec: dict) -> dict:
        return {"entity_type": rec["entity_type"], "entity_key": rec["key"]}

    for ridx, raw in enumerate(_list(processes.get("reactions"))):
        if not isinstance(raw, dict):
            continue
        sp = res.reactions[ridx]
        r = {"key": "rxn_%d" % (len(dm["processes"]["reactions"]) + 1), "type": "reaction", "payload_index": ridx,
             "name": _c(raw.get("name")) or "Reaction %d" % (len(dm["processes"]["reactions"]) + 1),
             # OQ-60. Reversible is drawn when the paper stated it: ``reversible: true`` (OQ-30), or a direction the payload itself says is
             # both ways. ``reversible: false`` is a statement too and wins over a "both" direction. Never taken from a database record.
             "direction": drawn_direction(raw.get("direction"), raw.get("reversible"), raw.get("reversible_evidence")),
             "direction_stated": direction_stated(raw.get("direction"), raw.get("reversible"), raw.get("reversible_evidence")), "biological_state_key": skey(sp), **tag(sp),
             "left": [], "right": [], "enzymes": [], "regulators": [], "spontaneous": False}
        if raw.get("certainty") == "possible":  # the paper calls the step possible / unclear: drawn dashed, not in the SBML
            r["possible"] = True
        notes = _participant_notes(raw, kept, E.resolve, report, r["name"], ridx)
        for side, f in (("left", "inputs"), ("right", "outputs")):
            r[side] = []
            for slot, n in _slotted(raw.get(f)):
                e = E.resolve(n, "reaction_member")
                if e:
                    r[side].append(dict(ref(e), **notes.get(("input" if side == "left" else "output", slot), {})))
        comp = raw.get("completion") if isinstance(raw.get("completion"), dict) else None
        if comp and comp.get("source") in ("rhea", "rhea_generic", "none"):  # OQ-40: what the database did for this step
            r["completion"] = {k: comp[k] for k in ("source", "rhea_id", "ec", "enzyme", "reason") if comp.get(k)}
        if isinstance(raw.get("source_route"), dict) and raw["source_route"].get("accession"):  # F19: a whole step a database added
            r["db_step"] = {"source": raw["source_route"].get("source"), "accession": raw["source_route"]["accession"]}
        mismatched = {_norm(f.get("enzyme")): f for f in _list(raw.get("flags")) if isinstance(f, dict)
                      and _c(f.get("flag") or f.get("type") or f.get("kind")) == "enzyme_mismatch" and _norm(f.get("enzyme"))}
        done_mm: set = set()
        # OQ-13: a modifier that is not a catalyst is a regulator of the step (the renderer draws an activator / inhibitor as a
        # regulation link onto it, any other role as a labelled modifier). A modifier with no role is a plain "modifier".
        # One that names nothing in the entity list is listed in report["modifiers_not_drawn"], never invented.
        enz, regs = split_actors(raw)
        for name, hint, role, actor in regs:
            e = E.resolve(name, "interaction", hint, make=False) if name else None
            if e is not None and e["entity_type"] in DRAWN_TYPES and not any(
                    (x["entity_type"], x["entity_key"], x["role"]) == (e["entity_type"], e["key"], role) for x in r["regulators"]):
                r["regulators"].append(dict(ref(e), key="%s.m%d" % (r["key"], len(r["regulators"]) + 1), role=role,
                                            evidence=_c(actor.get("evidence")) if isinstance(actor, dict) else ""))
        for name, hint, actor in enz:
            e = E.resolve(name, "enzyme", hint) if name else None
            if e and e["entity_type"] in CATALYSTS:  # OQ-50: a ribozyme (nucleic acid) is a catalyst too; OQ-60's body below
                mm = mismatched.get(_norm(e["name"])) or mismatched.get(_norm(name))
                if mm:
                    done_mm.add(id(mm))
                    # OQ-41: an enzyme whose EC does not fit the step's database record is not a catalyst of it. It is not drawn as one; the
                    # step says so in its hover text, and the report names it.
                    _mismatch(r, report, ridx, mm, e["name"], ref(e))
                elif not any((x["entity_type"], x["entity_key"]) == (e["entity_type"], e["key"]) for x in r["enzymes"]):
                    x = ref(e)
                    if _prov(actor):  # OQ-20: an actor put back, or one the extraction only inferred, keeps its label
                        x["provenance"] = _prov(actor)
                    if isinstance(actor, dict) and actor.get("alternative_group") not in (None, ""):  # OQ-41: enzymes of one group are either / or
                        x["alternative_group"] = str(actor["alternative_group"])
                    r["enzymes"].append(x)
        for mm in mismatched.values():  # OQ-41 moves such an enzyme out of the step's enzyme list: only its flag is left, and it is still noted
            if id(mm) not in done_mm:
                e = E.resolve(_c(mm.get("enzyme")), "enzyme", make=False)
                _mismatch(r, report, ridx, mm, _c(mm.get("enzyme")), ref(e) if e and e["entity_type"] in ("protein", "protein_complex") else {})
        dm["processes"]["reactions"].append(r)

    for tidx, raw in enumerate(_list(processes.get("transports"))):
        if not isinstance(raw, dict):
            continue
        plan = res.transports[tidx]
        t = {"key": "tr_%d" % (len(dm["processes"]["transports"]) + 1), "type": "transport", "payload_index": tidx,
             "name": plan["name"], "transport_elements": [], "transporters": []}
        if plan["withheld"]:
            continue
        if _prov(raw):  # OQ-42: a transport the pipeline inferred (nothing stated in the paper); ``basis`` is its stated reason
            t["provenance"] = _prov(raw)
            inf = raw.get("inferred_transport") if isinstance(raw.get("inferred_transport"), dict) else {}  # OQ-42: the stage's own record
            if _c(inf.get("basis")):
                t["basis"] = _c(inf.get("basis"))
        for el in plan["elements"]:
            t["transport_elements"].append(dict(ref(el["rec"]), left_biological_state_key=skey(el["from"]), right_biological_state_key=skey(el["to"]),
                                                left_place_basis=el["from"].basis, right_place_basis=el["to"].basis,
                                                left_place_why=el["from"].why, right_place_why=el["to"].why))
        for x in plan["transporters"]:
            t["transporters"].append(dict(ref(x["rec"]), biological_state_key=skey(x["place"]), **tag(x["place"]),
                                          **({"provenance": x["prov"]} if x.get("prov") else {})))  # OQ-60
        dm["processes"]["transports"].append(t)

    for iidx, raw in enumerate(_list(processes.get("interactions"))):
        pl = res.interactions[iidx] if iidx < len(res.interactions) else None
        if pl is None:
            continue
        dm["processes"]["interactions"].append({
            "key": "int_%d" % (len(dm["processes"]["interactions"]) + 1), "type": "interaction", "payload_index": iidx,
            "name": _c(raw.get("name")), "interaction_type": _c(raw.get("interaction_type") or raw.get("relationship") or raw.get("class") or "interaction"),
            "biological_state_key": skey(pl["left_place"]), "left_biological_state_key": skey(pl["left_place"]),
            "right_biological_state_key": skey(pl["right_place"]), "left_place_basis": pl["left_place"].basis,
            "right_place_basis": pl["right_place"].basis, "left": ref(pl["left"]), "right": ref(pl["right"])})

    # OQ-20: what the paper names but assigns to no step. Listed under the legend, never a node (the renderer drops a name it does draw).
    seen_mnp: set = set()
    mnp = []
    for it in _list(kept.get("mentioned_not_placed")):
        nm = _c(it.get("name")) if isinstance(it, dict) else ""
        if nm and _norm(nm) not in seen_mnp:
            seen_mnp.add(_norm(nm))
            mnp.append({"name": nm, "role": _c(it.get("role")).lower(), "entity_type": _c(it.get("entity_type"))})
    if mnp:
        dm["mentioned_not_placed"] = mnp
    dm["folded_rows"] = report["merged_named_rows"]
    dm["location_merges"] = report["location_merges"] = reg.merges()
    return dm, report
