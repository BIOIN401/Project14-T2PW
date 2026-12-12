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
    return "<" if t in ("<", "left", "reverse") else "<>" if t in ("<>", "<=>", "both", "reversible") else ">"


def _participants(v: Any) -> List[str]:
    out = []
    for it in _list(v):
        n = _c(it if isinstance(it, str) else next((it.get(k) for k in (
            "name", "compound", "protein", "protein_complex", "element", "entity") if isinstance(it, dict) and it.get(k)), ""))
        if n:
            out.append(n)
    return out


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


def _alternative(actor: Any) -> Optional[Dict[str, Any]]:
    """What the data says about an enzyme being an alternative (OQ-41 consolidation): ``{"basis", "to"}`` or None. An enzyme with only
    ``alternative_group`` is one of a group of the same class; one with ``alternative`` is one the step keeps although no quote names it."""
    if not isinstance(actor, dict) or not (actor.get("alternative") or actor.get("alternative_group") is not None):
        return None
    return {"basis": _c(actor.get("alternative_basis")) or "same enzyme class", "to": [_c(x) for x in _list(actor.get("alternative_to"))]}


def from_payload(kept: Dict[str, Any], pathway_name: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """The drawing model of one payload, and the report of what had to be decided on the way. ``kept`` is not mutated."""
    entities = kept.get("entities") if isinstance(kept.get("entities"), dict) else {}
    processes = kept.get("processes") if isinstance(kept.get("processes"), dict) else {}
    report: Dict[str, Any] = {"merged_named_rows": [], "unresolved_names": [], "states_defaulted": [], "withheld_transports": [],
                              "withheld_transporters": [], "modifiers_not_drawn": [], "interactions_skipped": [],
                              "actors_not_proteins": [], "merged_by_id": [], "merged_by_synonym": []}  # an enzyme / transporter name that resolved to a compound: not drawn as one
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
             "direction": _direction(raw.get("direction")), "biological_state_key": state(raw.get("biological_state")),
             "left": [], "right": [], "enzymes": [], "regulators": [], "spontaneous": False}
        for side, f in (("left", "inputs"), ("right", "outputs")):
            r[side] = [ref(e) for e in (resolve(n, "reaction_member") for n in _participants(raw.get(f))) if e]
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
                # OQ-41: an enzyme the data marks as an alternative of the step's other enzyme(s) (``alternative`` / ``alternative_group``) carries
                # the mark, so the renderer can say "alternative" on its line; the same enzyme in ``modifiers`` too is one enzyme
                alt = _alternative(actor)
                have = next((x for x in r["enzymes"] if x["entity_key"] == e["key"] and x["entity_type"] == e["entity_type"]), None)
                if have is None:
                    r["enzymes"].append(dict(ref(e), alternative=alt) if alt else ref(e))
                elif alt and "alternative" not in have:
                    have["alternative"] = alt
            elif e:
                report["actors_not_proteins"].append({"role": "enzyme", "name": e["name"], "entity_type": e["entity_type"], "reaction_payload_index": ridx})
        dm["processes"]["reactions"].append(r)

    for tidx, raw in enumerate(_list(processes.get("transports"))):
        if not isinstance(raw, dict):
            continue
        t = {"key": "tr_%d" % (len(dm["processes"]["transports"]) + 1), "type": "transport", "payload_index": tidx,
             "name": _c(raw.get("name")) or "Transport %d" % (len(dm["processes"]["transports"]) + 1),
             "transport_elements": [], "transporters": []}
        items = _list(raw.get("transport_elements")) or ([{"element": _c(raw.get("cargo") or raw.get("cargo_complex"))}]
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
                t["transporters"].append(dict(ref(e), biological_state_key=bs))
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
    dm["folded_rows"] = report["merged_named_rows"]
    dm["location_merges"] = report["location_merges"] = reg.merges()
    return dm, report
