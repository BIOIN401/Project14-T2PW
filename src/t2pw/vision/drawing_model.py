"""The drawing model, built straight from the quarantine-kept payload (VIS-37 phase 1a).

``from_payload(kept, pathway_name)`` returns ``(dm, report)``. ``dm`` has the shape ``diagram.render.build`` reads from a PWML
IR (entities keyed ``cmp_N/prot_N/pc_N`` in payload order, states, locations, reactions, transports, interactions, the
pathway name), but needs no database id, no pathway id and no PWML export: a payload the PWML exporter refuses still draws.

This is the only drawing source (VIS-37 phase 1b): the drawing is ours and carries no PWML convention. It does not
generate an "X complex" for an enzyme stated as a bare protein and does not rename locations the way PathBank create
defaults do. Places come from ``vision.locations`` (tissue > cell type > subcellular location; spelling variants merged and
listed in ``location_merges``).

Same-name rows fold: the first row of a ``pwml.ir._norm`` group survives, as in the IR, and each later row folds into it.
Every fold is listed in ``report["merged_named_rows"]`` and in ``dup_rows`` on the survivor, and the node says so. Folded rows
that carry different non-empty ids are named as such, never folded silently.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from t2pw.pwml.ir import _norm  # the reference key the quarantine and the IR use
from t2pw.vision import locations as L
from t2pw.vision.diagram.render import KIND as DRAWN_TYPES  # the entity types the renderer draws (its own table, not a copy)

# (payload bucket, entity_type, key prefix): the IR's entity order, which is also its tie-break for an unqualified name
KINDS = (("compounds", "compound", "cmp"), ("proteins", "protein", "prot"), ("nucleic_acids", "nucleic_acid", "na"),
         ("element_collections", "element_collection", "ec"), ("protein_complexes", "protein_complex", "pc"))
_ORDER = {"reaction_member": ["compound", "nucleic_acid", "element_collection", "protein_complex", "protein"],
          "enzyme": ["protein_complex", "protein"], "transporter": ["protein_complex", "protein"],
          "interaction": ["protein", "protein_complex", "compound", "nucleic_acid", "element_collection"]}
_ID_KEYS = ("db_id", "pathwhiz_id", "pathbank_compound_id", "pathbank_protein_id", "pathbank_complex_id", "chebi_id", "kegg_id")
DIFFERENT_IDS = "rows with different ids drawn as one node"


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
            out[k] = re.sub(r"^CHEBI:", "", str(v).strip().upper())
    return out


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


def from_payload(kept: Dict[str, Any], pathway_name: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """The drawing model of one payload, and the report of what had to be decided on the way. ``kept`` is not mutated."""
    entities = kept.get("entities") if isinstance(kept.get("entities"), dict) else {}
    processes = kept.get("processes") if isinstance(kept.get("processes"), dict) else {}
    report: Dict[str, Any] = {"merged_named_rows": [], "unresolved_names": [], "states_defaulted": [], "withheld_transports": [],
                              "withheld_transporters": [], "modifiers_not_drawn": [], "interactions_skipped": [],
                              "actors_not_proteins": [], "merged_by_id": [], "merged_by_synonym": [], "enzymes_not_drawn": [],
                              "stoichiometry_not_drawn": []}  # an enzyme / transporter name that resolved to a compound: not drawn as one
    dm: Dict[str, Any] = {"pathway": {"name": pathway_name}, "entities": {b: [] for b, _, _ in KINDS}, "cell_types": [],
                          "subcellular_locations": [], "biological_states": [],
                          "processes": {"reactions": [], "transports": [], "interactions": []}, "drawing_source": "payload"}

    # --- entities: one record per _norm group, first row wins, later rows fold into it -----------------------------
    by_name: Dict[str, List[dict]] = {}   # _norm(name) -> records (name match)
    by_alias: Dict[str, List[dict]] = {}  # _norm(alias) -> records (alias match, used only when no name matches)
    by_key: Dict[str, dict] = {}
    def add_aliases(rec: dict, row: dict) -> None:
        for al in [row.get("raw_name"), row.get("short_name"), row.get("common_name"), *_list(row.get("synonyms"))]:
            if _norm(al) and rec not in by_alias.setdefault(_norm(al), []):
                by_alias[_norm(al)].append(rec)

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
                add_aliases(rec, row)  # a name only the folded row's synonym carries still resolves to the survivor
                rec["_syn"] |= {_norm(s) for s in _list(row.get("synonyms"))}
                continue
            rec = {"key": "%s_%d" % (prefix, len(dm["entities"][bucket]) + 1), "name": name, "entity_type": etype,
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
            dm["entities"][bucket].append(rec)
            by_key[rec["key"]] = rec
            by_name.setdefault(n, []).append(rec)
            add_aliases(rec, row)
    for rec in by_key.values():
        if rec["dup_rows"]:
            k = 1 + len(rec["dup_rows"])
            note = "%d rows in data share this name" % k + ("; " + DIFFERENT_IDS if rec["_diff"] else "")
            rec["fold_note"] = note
            report["merged_named_rows"].append({
                "name": rec["name"], "entity_type": rec["entity_type"], "kept": rec["pointer"], "key": rec["key"],
                "folded": [d["pointer"] for d in rec["dup_rows"]], "different_ids": rec["_diff"], "note": note,
                "ids": [rec["_ids"]] + [d["ids"] for d in rec["dup_rows"]]})

    # Compounds written twice under different names that carry the SAME database id are one molecule: one node (the first row's name
    # on it, the other names in its note and as synonyms). Never by name, never across kinds, never when ids conflict: a ChEBI, KEGG or
    # HMDB id that both rows carry with different values keeps them apart even if another id is shared. A compound is drawn once per
    # location anyway, so rows in different locations never share a node.
    groups: List[List[dict]] = []
    for rec in dm["entities"]["compounds"]:
        p = rec["_prim"]
        home = next((g for g in groups if p and any(set(p.items()) & set(m["_prim"].items()) for m in g)
                     and not any(k in m["_prim"] and m["_prim"][k] != v for m in g for k, v in p.items())), None)
        if home is None:
            groups.append([rec])
        else:
            home.append(rec)
    def absorb(keep: dict, m: dict) -> None:
        """Row ``m`` is drawn as ``keep``: out of the entity list, and every name and synonym of it resolves to ``keep`` now."""
        dm["entities"]["compounds"].remove(m)
        by_key.pop(m["key"], None)
        for d in (by_name, by_alias):
            for lst in d.values():
                lst[:] = [keep if x is m else x for x in lst]
                lst[:] = [x for i, x in enumerate(lst) if all(x is not y for y in lst[:i])]

    for g in groups:
        keep = g[0]
        for m in g[1:]:
            shared = {k: v for k, v in m["_prim"].items() if keep["_prim"].get(k) == v}
            absorb(keep, m)
            keep.setdefault("id_merged", []).append({"name": m["name"], "pointer": m["pointer"], "shared_ids": shared})
            report["merged_by_id"].append({"kept": keep["name"], "kept_pointer": keep["pointer"], "merged": m["name"],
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
    for i, a in enumerate(list(dm["entities"]["compounds"])):
        for b in list(dm["entities"]["compounds"])[i + 1:]:
            if id(a) in used or id(b) in used or _conflict(a["_prim"], b["_prim"]) or _conflict(b["_prim"], a["_prim"]):
                continue
            if not (_norm(b["name"]) in a["_syn"] or _norm(a["name"]) in b["_syn"]):
                continue
            lister, listed = (a, b) if _norm(b["name"]) in a["_syn"] else (b, a)
            diff = {k: [a["_ids"][k], b["_ids"][k]] for k in sorted(a["_ids"]) if k in b["_ids"] and a["_ids"][k] != b["_ids"][k]
                    and re.split(r"[:_]", k)[-1 if k.startswith("mapped:") else 0] not in ("chebi", "kegg", "hmdb")}  # the primary ids agree already
            absorb(a, b)
            used.update((id(a), id(b)))
            note = "same compound as %s (%s lists it as a synonym)%s; drawn as one node" % (
                b["name"], lister["name"], "; ids differ: " + ", ".join("%s %s vs %s" % (k, *v) for k, v in diff.items()) if diff else "")
            a["fold_note"] = (a["fold_note"] + "; " if a.get("fold_note") else "") + note
            a.setdefault("synonym_merged", []).append({"name": b["name"], "pointer": b["pointer"], "listed_by": lister["name"], "id_differences": diff})
            report["merged_by_synonym"].append({"kept": a["name"], "kept_pointer": a["pointer"], "merged": b["name"], "merged_pointer": b["pointer"],
                                                "listed_by": lister["name"], "listed_name": listed["name"], "id_differences": diff, "note": note})
            break

    def resolve(name: Any, role: str, hint: str = "", *, make: bool = True) -> Optional[dict]:
        """Name first, then alias; a hint or the role's type order picks among several. A name nothing carries becomes a
        compound drawn under its written name (listed in the report) when ``make``: a step is not dropped for a typo."""
        n = _norm(name)
        if not n:
            return None
        cands = by_name.get(n) or by_alias.get(n) or []
        if not cands:
            if not make:
                return None
            rec = {"key": "cmp_%d" % (len(dm["entities"]["compounds"]) + 1), "name": _c(name), "entity_type": "compound", "class": "",
                   "pointer": "", "dup_rows": [], "_ids": {}, "_diff": False, "fold_note": "name not in the entity list"}
            dm["entities"]["compounds"].append(rec)
            by_key[rec["key"]] = rec
            by_name[n] = [rec]
            report["unresolved_names"].append({"name": _c(name), "role": role, "key": rec["key"]})
            return rec
        for want in ([hint] if hint else []) + _ORDER.get(role, []):
            for c in cands:
                if c["entity_type"] == want:
                    return c
        return cands[0]

    # --- locations, cell types, states ----------------------------------------------------------------------------
    # One location model (vision.locations): a state's place is tissue > cell type > subcellular location, and spellings that
    # differ only in case, spacing or singular / plural are one term. Each merge is listed, like the row folds.
    reg = L.Registry().scan(kept)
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

    raw_states = [s for s in _list(kept.get("biological_states")) if isinstance(s, dict)] or [{"name": "__auto_state__"}]
    state_by_name: Dict[str, dict] = {}
    alias_state: Dict[str, dict] = {}
    by_loc: Dict[str, set] = {}
    for i, raw in enumerate(raw_states):
        name = _c(raw.get("name")) or "State %d" % (i + 1)
        loc_text = L.sub_text(raw)
        pl = reg.place(raw)
        lk = component("subcellular_locations", pl.draw_loc if pl else "", "scl")
        if not lk and L.fold(name) in comp["subcellular_locations"]:
            lk = comp["subcellular_locations"][L.fold(name)]["key"]
        st = {"key": "bs_%d" % (i + 1), "name": name, "subcellular_location_key": lk,
              "cell_type_key": component("cell_types", pl.group if pl else "", "ct"), "place": pl.name if pl else ""}
        if raw.get("subcellular_location_is_default") is True:  # OQ-12: the place is a default, not stated by the paper (carried, not worked out)
            st["place_is_default"] = True
        dm["biological_states"].append(st)
        earlier = state_by_name.get(_norm(name))
        if not (earlier and all(earlier[c] == st[c] for c in ("subcellular_location_key", "cell_type_key"))):
            state_by_name[_norm(name)] = st
            if _norm(loc_text):
                by_loc.setdefault(_norm(loc_text), set()).add(st["key"])
        for al in _list(raw.get("aliases")):
            alias_state.setdefault(_norm(al), st)
    default_bs = dm["biological_states"][0]["key"]

    def state(value: Any, *, withhold: bool = False) -> Optional[str]:
        """The state key ``value`` names: by name, by alias, then the one state of a location of that name. Nothing stated:
        the default state. A name nothing carries: the default state, listed (``withhold``: None, the caller drops its row)."""
        n = _norm(value)
        if not n:
            return default_bs
        hit = state_by_name.get(n) or alias_state.get(n)
        if hit:
            return hit["key"]
        cand = set(by_loc.get(n, set()))
        if _norm("%s state" % _c(value)) in state_by_name:
            cand.add(state_by_name[_norm("%s state" % _c(value))]["key"])
        if len(cand) == 1:
            return next(iter(cand))
        if withhold:
            return None
        report["states_defaulted"].append(_c(value))
        return default_bs

    # --- processes -------------------------------------------------------------------------------------------------
    def ref(rec: dict) -> dict:
        return {"entity_type": rec["entity_type"], "entity_key": rec["key"]}

    for ridx, raw in enumerate(_list(processes.get("reactions"))):
        if not isinstance(raw, dict):
            continue
        r = {"key": "rxn_%d" % (len(dm["processes"]["reactions"]) + 1), "type": "reaction", "payload_index": ridx,
             "name": _c(raw.get("name")) or "Reaction %d" % (len(dm["processes"]["reactions"]) + 1),
             # OQ-60. Reversible is drawn when the paper stated it: ``reversible: true`` (OQ-30), or a direction the payload itself says is
             # both ways. ``reversible: false`` is a statement too and wins over a "both" direction. Never taken from a database record.
             "direction": drawn_direction(raw.get("direction"), raw.get("reversible"), raw.get("reversible_evidence")),
             "direction_stated": direction_stated(raw.get("direction"), raw.get("reversible"), raw.get("reversible_evidence")), "biological_state_key": state(raw.get("biological_state")),
             "left": [], "right": [], "enzymes": [], "regulators": [], "spontaneous": False}
        notes = _participant_notes(raw, kept, resolve, report, r["name"], ridx)
        for side, f in (("left", "inputs"), ("right", "outputs")):
            r[side] = []
            for slot, n in _slotted(raw.get(f)):
                e = resolve(n, "reaction_member")
                if e:
                    r[side].append(dict(ref(e), **notes.get(("input" if side == "left" else "output", slot), {})))
        comp = raw.get("completion") if isinstance(raw.get("completion"), dict) else None
        if comp and comp.get("source") in ("rhea", "rhea_generic", "none"):  # OQ-40: what the database did for this step
            r["completion"] = {k: comp[k] for k in ("source", "rhea_id", "ec", "enzyme", "reason") if comp.get(k)}
        mismatched = {_norm(f.get("enzyme")): f for f in _list(raw.get("flags")) if isinstance(f, dict)
                      and _c(f.get("flag") or f.get("type") or f.get("kind")) == "enzyme_mismatch" and _norm(f.get("enzyme"))}
        done_mm: set = set()
        # OQ-13: a modifier that is not a catalyst is a regulator of the step (the renderer draws an activator / inhibitor as a
        # regulation link onto it, any other role as a labelled modifier). A modifier with no role is a plain "modifier".
        # One that names nothing in the entity list is listed in report["modifiers_not_drawn"], never invented.
        for actor, is_mod in [(a, False) for a in _list(raw.get("enzymes"))] + [(m, True) for m in _list(raw.get("modifiers"))]:  # a bare string is a name; anything else is listed as nameless
            name, hint, role = _actor(actor)
            if role not in ("catalyst", "enzyme") and (is_mod or role != ""):
                role = role or "modifier"
                e = resolve(name, "interaction", hint, make=False) if name else None
                if e is None or e["entity_type"] not in DRAWN_TYPES:
                    report["modifiers_not_drawn"].append({"reaction": r["name"], "reaction_payload_index": ridx, "name": name, "role": role,
                                                          "reason": ("no entity of that name in the entity list" if name else "no name") if e is None
                                                          else "entity type %s is not drawn" % e["entity_type"]})
                elif not any((x["entity_type"], x["entity_key"], x["role"]) == (e["entity_type"], e["key"], role) for x in r["regulators"]):
                    r["regulators"].append(dict(ref(e), key="%s.m%d" % (r["key"], len(r["regulators"]) + 1), role=role,
                                                evidence=_c(actor.get("evidence")) if isinstance(actor, dict) else ""))
                continue
            e = resolve(name, "enzyme", hint) if name else None
            if e and e["entity_type"] in ("protein", "protein_complex"):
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
            elif e:
                report["actors_not_proteins"].append({"role": "enzyme", "name": e["name"], "entity_type": e["entity_type"], "reaction_payload_index": ridx})
        for mm in mismatched.values():  # OQ-41 moves such an enzyme out of the step's enzyme list: only its flag is left, and it is still noted
            if id(mm) not in done_mm:
                e = resolve(_c(mm.get("enzyme")), "enzyme", make=False)
                _mismatch(r, report, ridx, mm, _c(mm.get("enzyme")), ref(e) if e and e["entity_type"] in ("protein", "protein_complex") else {})
        dm["processes"]["reactions"].append(r)

    for tidx, raw in enumerate(_list(processes.get("transports"))):
        if not isinstance(raw, dict):
            continue
        t = {"key": "tr_%d" % (len(dm["processes"]["transports"]) + 1), "type": "transport", "payload_index": tidx,
             "name": _c(raw.get("name")) or "Transport %d" % (len(dm["processes"]["transports"]) + 1),
             "transport_elements": [], "transporters": []}
        if _prov(raw):  # OQ-42: a transport the pipeline inferred (nothing stated in the paper); ``basis`` is its stated reason
            t["provenance"] = _prov(raw)
            inf = raw.get("inferred_transport") if isinstance(raw.get("inferred_transport"), dict) else {}  # OQ-42: the stage's own record
            if _c(inf.get("basis")):
                t["basis"] = _c(inf.get("basis"))
        items =_list(raw.get("transport_elements")) or ([{"element": _c(raw.get("cargo") or raw.get("cargo_complex"))}]
                                                          if _c(raw.get("cargo") or raw.get("cargo_complex")) else [])
        failed = []
        for it in items:
            it = {"element": it} if isinstance(it, str) else it
            if not isinstance(it, dict):
                continue
            e = resolve(it.get("element") or it.get("cargo") or it.get("name"), "reaction_member")
            if not e:
                continue
            sides = {}
            for side, keys, f in (("left", ("left_biological_state", "from_biological_state"), "from_biological_state"),
                                  ("right", ("right_biological_state", "to_biological_state"), "to_biological_state")):
                v = next((it.get(k) for k in keys if it.get(k)), None) or raw.get(f)
                sides[side] = state(v, withhold=True)
                if sides[side] is None:
                    failed.append({"element": e["name"], "side": side, "biological_state": _c(v)})
            t["transport_elements"].append(dict(ref(e), left_biological_state_key=sides["left"], right_biological_state_key=sides["right"]))
        if failed:  # a side that names no state would be drawn in the wrong place: this transport only is left out, and listed
            report["withheld_transports"].append({"name": t["name"], "payload_index": tidx, "failed_sides": failed})
            continue
        for actor in _list(raw.get("transporters")):
            name, hint, _ = _actor(actor)
            e = resolve(name, "transporter", hint) if name else None
            bs = state(actor.get("biological_state") if isinstance(actor, dict) else "", withhold=True)
            if e and bs is None:
                report["withheld_transporters"].append({"transport": t["name"], "transporter": e["name"], "payload_index": tidx})
            elif e and e["entity_type"] not in ("protein", "protein_complex"):
                report["actors_not_proteins"].append({"role": "transporter", "name": e["name"], "entity_type": e["entity_type"], "transport_payload_index": tidx})
            elif e and not any((x["entity_key"], x["biological_state_key"]) == (e["key"], bs) for x in t["transporters"]):
                t["transporters"].append(dict(ref(e), biological_state_key=bs, **({"provenance": _prov(actor)} if _prov(actor) else {})))
        dm["processes"]["transports"].append(t)

    for iidx, raw in enumerate(_list(processes.get("interactions"))):
        if not isinstance(raw, dict):
            continue
        a = resolve(raw.get("left") or raw.get("entity_1") or raw.get("source"), "interaction", make=False)
        b = resolve(raw.get("right") or raw.get("entity_2") or raw.get("target"), "interaction", make=False)
        if not a or not b or a is b:
            report["interactions_skipped"].append({"payload_index": iidx, "name": _c(raw.get("name"))})
            continue
        dm["processes"]["interactions"].append({
            "key": "int_%d" % (len(dm["processes"]["interactions"]) + 1), "type": "interaction", "payload_index": iidx,
            "name": _c(raw.get("name")), "interaction_type": _c(raw.get("interaction_type") or raw.get("relationship") or raw.get("class") or "interaction"),
            "biological_state_key": state(raw.get("biological_state")), "left": ref(a), "right": ref(b)})

    for rec in by_key.values():  # the private id bookkeeping stays out of the model
        rec.pop("_ids", None)
        rec.pop("_diff", None)
        rec.pop("_prim", None)
        rec.pop("_syn", None)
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
