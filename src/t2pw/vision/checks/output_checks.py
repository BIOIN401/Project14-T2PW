"""Output checks (task OQ-00a): does the drawing match the data, does the SBML match the drawing, are the names and the
model sane, and how does the output score against a reference answer.

Pure functions over data (dicts and text): no network, no LLM, no file reads except ``load_reference``. Every check returns a
list of findings ``{check, severity, where, detail}`` (severity: error | warning | info); ``finalize`` sorts and de-duplicates
them so the same input always gives the same bytes.

    model_vs_drawing(payload, kept, dm, rep, svgs)   every row of the model is drawn, or named as not drawn; every drawn node is in the model
    drawing_vs_sbml(dm, kept, geometry, sbml)        same steps, same participants and roles, same places, one species per drawn molecule
    names(kept, sbml=None)                           every displayed name is the paper's name or a name of its mapped record
    invariants(kept, dm=None, sbml=None)             duplicates, transports, place gaps, place labels, SBML validity, stoichiometry, balance
    score(payload, reference)                        paper-stated recall / wrong items, completion per step, must_not_appear
    run_all(...)                                     all of the above in one dict

The inputs are the artifacts of one run: ``payload`` = the final payload (the output model), ``kept`` = the payload the drawing and
the SBML were built from (today the strict-quarantine result; equal to ``payload`` when nothing is dropped), ``dm, rep`` =
``vision.drawing_model.from_payload(kept, ...)``, ``svgs`` = {style: svg text}, ``geometry`` = ``vision.diagram.drawing_geometry(dm)``,
``sbml`` = the served SBML text. Findings never change any input.
"""

from __future__ import annotations

import importlib
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from t2pw.pipeline.name_keys import reference_key as _rk
from t2pw.vision.currency import is_currency
from t2pw.vision.drawing_model import KINDS, _actor, _participants

SC = importlib.import_module("t2pw.vision.diagram.selfcheck")  # (the package also exports a function of this name)

SEVERITY = ("error", "warning", "info")
UNKNOWN = "?"  # the place key of a step the data does not place
_UNKNOWN_NAMES = {"", "location not stated", "location unknown", "unspecified location", "unspecified", "unknown"}
BUCKETS = tuple((b, et) for b, et, _ in KINDS)
CHECKS = ("model_vs_drawing", "drawing_vs_sbml", "names", "invariants")


# ---------------------------------------------------------------------------------------------------------------- helpers

def _f(check: str, severity: str, where: str, detail: str) -> Dict[str, str]:
    return {"check": check, "severity": severity, "where": where, "detail": detail}


def finalize(findings: Iterable[Dict[str, str]]) -> List[Dict[str, str]]:
    """Sorted, exact duplicates removed: the same findings always serialise to the same bytes."""
    uniq = {(x["check"], SEVERITY.index(x["severity"]), x["where"], x["detail"]) for x in findings}
    return [_f(c, SEVERITY[s], w, d) for c, s, w, d in sorted(uniq)]


def counts(findings: Iterable[Dict[str, str]]) -> Dict[str, Dict[str, int]]:
    """{check: {severity: n}} (checks with no finding are absent)."""
    out: Dict[str, Counter] = defaultdict(Counter)
    for x in findings:
        out[x["check"]][x["severity"]] += 1
    return {c: {s: n for s, n in sorted(v.items())} for c, v in sorted(out.items())}


def _k(v: Any) -> str:
    return _rk(v) if isinstance(v, str) else ""


def _c(v: Any) -> str:
    return re.sub(r"\s+", " ", str(v or "").strip())


def _list(v: Any) -> list:
    return v if isinstance(v, list) else []


def _dict(v: Any) -> dict:
    return v if isinstance(v, dict) else {}


def _rows(payload: dict, bucket: str) -> List[dict]:
    return [r for r in _list(_dict(payload.get("entities")).get(bucket)) if isinstance(r, dict)]


def _procs(payload: dict, kind: str) -> List[dict]:
    return _list(_dict(payload.get("processes")).get(kind))


def _by_pointer(payload: dict, ptr: Any) -> Optional[dict]:
    m = re.fullmatch(r"/entities/(\w+)/(\d+)", ptr or "")
    rows = _list(_dict(payload.get("entities")).get(m.group(1))) if m else []
    return rows[int(m.group(2))] if m and int(m.group(2)) < len(rows) and isinstance(rows[int(m.group(2))], dict) else None


def _alias_names(row: dict) -> List[str]:
    """The names a step may use for a row: what drawing_model resolves a reference through."""
    return [x for x in [row.get("name"), row.get("raw_name"), row.get("short_name"), row.get("common_name"), *_list(row.get("synonyms"))]
            if isinstance(x, str) and x.strip()]


def _rec_pointers(rec: dict) -> List[str]:
    """The payload row of a drawn entity and every row folded into it (same name, shared id, synonym, or a one-protein wrapper complex)."""
    return [rec.get("pointer")] + [d["pointer"] for k in ("dup_rows", "id_merged", "synonym_merged", "wrapper_merged") for d in rec.get(k, [])]


def _carried_names(row: dict) -> List[str]:
    """Names the row's mapped database record carries (its own synonym list, primary name, UniProt names)."""
    out = [row.get("short_name"), row.get("common_name"), row.get("gene_name"), *_list(row.get("synonyms"))]
    enr = _dict(row.get("enrichment"))
    comp = _dict(enr.get("compound"))
    out += [comp.get("primary_name"), *_list(comp.get("synonyms")), _dict(row.get("mapping_meta")).get("resolved_name")]
    uni = _dict(_dict(enr.get("protein")).get("uniprot"))
    out += [uni.get("recommended_name"), *_list(uni.get("alternative_names")), *_list(uni.get("gene_names"))]
    from t2pw.vision.drawing_model import one_protein
    out.append(one_protein(row))  # a complex that wraps one protein is that protein: the paper's name for it is the protein's (OQ-50 rule 2)
    return [x for x in out if isinstance(x, str) and x.strip()]


def _chebi(v: Any) -> str:
    t = re.sub(r"^CHEBI:", "", str(v or "").strip().upper())
    return t if t.isdigit() else ""


def _row_chebi(row: dict) -> set:
    mi = _dict(row.get("mapped_ids"))
    return {x for x in (_chebi(row.get("chebi_id")), _chebi(mi.get("chebi"))) if x}


_ID_KEYS = (("chebi_id", "chebi"), ("kegg_id", "kegg"), ("hmdb_id", "hmdb"), ("pubchem_cid", "pubchem"), ("drugbank_id", "drugbank"),
            ("uniprot", "uniprot"), ("uniprot_id", "uniprot"), ("pathbank_compound_id", "pathbank_compound"),
            ("pathbank_protein_id", "pathbank_protein"), ("cas", "cas"))
_NOT_ID = {"", "unknown", "none", "null", "n/a", "na", "0"}


def _row_ids(row: dict) -> Dict[str, str]:
    """Database identifiers a row states, {type: value}. Placeholders ("Unknown", 0) are not identifiers."""
    mi = _dict(row.get("mapped_ids"))
    out: Dict[str, str] = {}
    for key, typ in _ID_KEYS:
        for v in (row.get(key), mi.get(typ), mi.get(key)):
            t = re.sub(r"^CHEBI:", "", str(v).strip().upper()) if v is not None else ""
            if t.lower() not in _NOT_ID:
                out.setdefault(typ, t)
    return out


def _verified(row: dict) -> bool:
    """A verified identity: a compound the resolver matched, or a protein whose identity was verified."""
    return str(row.get("db_status") or "") in ("matched", "matched_offline_name_index") or str(
        row.get("identity_status") or _dict(row.get("mapping_meta")).get("identity_status") or "") == "verified"


_PLACE_ALIAS: Dict[str, str] = {}  # spelling key -> the key of the compartment the SBML wrote it as (set while drawing_vs_sbml runs)


def _place_key(name: Any) -> str:
    """The key of a place name. A spelling the SBML says it merged into a compartment ("Also written in the source as") is that
    compartment's key, so a place drawn under one spelling and written under another is one place, exactly as far as the SBML merged."""
    t = _c(name).casefold()
    if t in _UNKNOWN_NAMES:
        return UNKNOWN
    k = _rk(t)
    return _PLACE_ALIAS.get(k, k)


# --------------------------------------------------------------------------------------------- the model, read through dm

def _states(dm: dict) -> Dict[str, Dict[str, Any]]:
    """state key -> {ck, name}: the place key the renderer groups a state under (render.build) and the place's name."""
    locs = {s["key"]: s["name"] for s in dm.get("subcellular_locations", [])}
    out = {}
    for s in dm.get("biological_states", []):
        auto = s["name"].startswith("__auto") and s.get("subcellular_location_key") not in locs
        ck = ("auto",) if auto else (s.get("subcellular_location_key"), s.get("cell_type_key"))
        name = "" if auto else (s.get("place") or locs.get(s.get("subcellular_location_key")) or s["name"])
        out[s["key"]] = {"ck": ck, "name": name or "location not stated"}
    return out


def _ent(dm: dict) -> Dict[str, dict]:
    """'type:key' -> the dm entity record."""
    return {"%s:%s" % (r["entity_type"], r["key"]): r for b, _, _ in KINDS for r in dm["entities"].get(b, [])}


def _ref(x: dict) -> str:
    return "%s:%s" % (x["entity_type"], x["entity_key"])


def _is_cur(rec: dict) -> bool:
    mi = _dict(rec.get("mapped_ids"))
    return rec.get("entity_type") == "compound" and is_currency(rec.get("name"), rec.get("chebi_id") or mi.get("chebi"), rec.get("kegg_id") or mi.get("kegg"))


def _model_steps(dm: dict) -> List[dict]:
    """Every reaction and transport of the drawing model in one neutral form: {id, kind, idx, name, left, right, enz, ...}
    with entity refs 'type:key' and place keys (tuples); a transport is a list of cargo moves."""
    st, out = _states(dm), []
    for r in dm["processes"]["reactions"]:
        s = st.get(r.get("biological_state_key")) or {"ck": ("none",), "name": "location not stated"}
        out.append({"id": r["key"], "kind": "reaction", "idx": r.get("payload_index"), "name": r.get("name", ""),
                    "left": [_ref(x) for x in r["left"]], "right": [_ref(x) for x in r["right"]], "enz": [_ref(x) for x in r.get("enzymes", [])],
                    "ck": s["ck"], "place": s["name"], "direction": r.get("direction", ">")})
    for t in dm["processes"]["transports"]:
        moves = []
        for el in t.get("transport_elements", []):
            a = st.get(el.get("left_biological_state_key")) or {"ck": ("none",), "name": "location not stated"}
            b = st.get(el.get("right_biological_state_key")) or {"ck": ("none",), "name": "location not stated"}
            moves.append({"ent": _ref(el), "from": a["ck"], "to": b["ck"], "from_name": a["name"], "to_name": b["name"]})
        out.append({"id": t["key"], "kind": "transport", "idx": t.get("payload_index"), "name": t.get("name", ""), "moves": moves,
                    "trn": [_ref(x) for x in t.get("transporters", [])]})
    return out


def _unplaced(ck: Any) -> bool:
    return ck in (("auto",), ("none",), (None, None))


# ----------------------------------------------------------------------------------------------------------- model_vs_drawing

def _row_sig(section: str, row: dict, ren: Optional[Dict[str, str]] = None) -> tuple:
    """The identity of a row; ``ren`` ({key: name}) says a name a row mentions is that other name (a wrapper complex that is its protein, OQ-20)."""
    kk = (lambda x: _k((ren or {}).get(_k(x), x))) if ren else _k  # noqa: E731
    if section == "reaction":
        return (section, _k(row.get("name")), tuple(sorted(kk(x) for x in _participants(row.get("inputs")))),
                tuple(sorted(kk(x) for x in _participants(row.get("outputs")))))
    if section == "transport":
        return (section, _k(row.get("name")), kk(row.get("cargo") or row.get("cargo_complex")))
    if section == "interaction":
        return (section, _k(row.get("name")), kk(row.get("left") or row.get("entity_1") or row.get("source")),
                kk(row.get("right") or row.get("entity_2") or row.get("target")))
    return (section, _k(row.get("name")))


def _model_rows(payload: dict, ren: Optional[Dict[str, str]] = None) -> Dict[tuple, Tuple[str, dict]]:
    """{(signature, copy number): (label, row)} of every process and entity row (the copy number keeps two identical rows apart)."""
    seen: Counter = Counter()
    out: Dict[tuple, Tuple[str, dict]] = {}
    rows = [(s, r, "%s %r" % (s, _c(r.get("name")))) for s, kind in (("reaction", "reactions"), ("transport", "transports"), ("interaction", "interactions"))
            for r in _procs(payload, kind) if isinstance(r, dict)]
    rows += [(et, r, "%s %r" % (et.replace("_", " "), _c(r.get("name")))) for b, et in BUCKETS for r in _rows(payload, b) if _c(r.get("name"))]
    for section, r, label in rows:
        sig = _row_sig(section, r, ren)
        out[(sig, seen[sig])] = (label, r)
        seen[sig] += 1
    return out


_WRAPPER = "single_protein_pathwhiz_wrapper"
_ACTOR_FIELDS = ("enzymes", "modifiers", "transporters")


def _wrapper_rewrites(payload: dict, kept: dict) -> Dict[str, str]:
    """{key of a wrapper complex: name of its protein} for every generated single-protein wrapper of ``payload`` that ``kept`` really holds as that protein
    (OQ-20, the output rules: the complex is its protein). A true rewrite is: one member; kept has the protein of that member (over the "Unknown"
    placeholder: the protein of the wrapper's own functional name, as the rewrite names it); kept no longer has the complex. A wrapper of two proteins, a
    protein that is gone, or another protein in its place is no rewrite."""
    from t2pw.clean_model.builder import _is_sentinel
    prot = {_k(r.get("name")): _c(r.get("name")) for r in _rows(kept, "proteins")}
    cx_kept = {_k(r.get("name")) for r in _rows(kept, "protein_complexes")}
    out: Dict[str, str] = {}
    for c in _rows(payload, "protein_complexes"):
        comps = _list(c.get("components"))
        if c.get("generation_reason") != _WRAPPER or len(comps) != 1 or _k(c.get("name")) in cx_kept:
            continue
        m = comps[0]
        name = _c(m.get("name") if isinstance(m, dict) else m)
        if _is_sentinel(m):
            name = _c(_dict(c.get("mapping_meta")).get("functional_enzyme_name")) or re.sub(r"\s+complex$", "", _c(c.get("name")), flags=re.I)
        if _k(name) in prot:
            out[_k(c.get("name"))] = prot[_k(name)]
    return out


def _unwrapped_findings(payload: dict, kept: dict) -> List[Dict[str, str]]:
    """Step 1 of model_vs_drawing: every row of the payload is in the payload the drawing is built from. The OQ-20 rewrite (a wrapper complex is its
    protein, the Unknown placeholder is never kept) is accepted where it is true: the wrapper is read as its protein, and the protein must stand in the
    same field (enzymes, modifiers, transporters) of the same step."""
    C, out = "model_vs_drawing", []
    from t2pw.clean_model.builder import _is_sentinel
    ren = _wrapper_rewrites(payload, kept)
    have, kept_rows = _model_rows(payload, ren), _model_rows(kept)
    for key in sorted(set(have) - set(kept_rows), key=str):
        label, row = have[key]
        if key[0][0] == "protein_complex" and key[0][1] in ren:
            continue  # the wrapper is its protein in kept (checked below)
        if key[0][0] == "protein" and _is_sentinel(row):
            continue  # the placeholder is never kept (OQ-20)
        out.append(_f(C, "error", "payload->drawing input", "%s is in the output model but not in the payload the drawing and the SBML are built from (dropped before drawing)" % label))
    for key in sorted(set(have) & set(kept_rows), key=str):  # the same step in kept: the protein stands in the field the wrapper stood in
        if key[0][0] not in ("reaction", "transport", "interaction"):
            continue
        for f in _ACTOR_FIELDS:
            was, now = {_k(_actor(a)[0]) for a in _list(have[key][1].get(f))}, {_k(_actor(a)[0]) for a in _list(kept_rows[key][1].get(f))}
            for w in sorted(was & set(ren)):
                if _k(ren[w]) not in now:
                    out.append(_f(C, "error", "payload->drawing input", "%s: the complex %r became the protein %r, which is not in its %s in the payload the drawing is built from"
                                  % (have[key][0], w, ren[w], f)))
    return out


def _svg_views(svg: str):
    try:
        root = ET.fromstring(svg)
    except ET.ParseError:
        return None, None
    full, core = SC.view_of(root, "view-full"), SC.view_of(root, "view-core")
    if full is None or core is None:
        return root, core if core is not None else full
    # two views (regulation toggle): the one that draws the regulation links is the complete one; the other hides them (OQ-13, data-reg-default)
    return root, core if root.get("data-reg-default") == "shown" else full


def _step_participants(kept: dict, dm: dict, rep: dict) -> List[Dict[str, str]]:
    """Every name a payload step states (reaction: inputs, outputs, enzymes and ALL modifiers; transport: cargo and transporters) is on the matching
    drawing-model step, or in a drawing-model interaction, or in the report's named not-drawn list. The renderer's own report is not trusted:
    the base renderer drops an activator or inhibitor modifier and counts it nowhere."""
    C, out = "model_vs_drawing", []
    drawn = _drawn_entities(dm, kept)
    by_name: Dict[str, set] = defaultdict(set)
    for e, v in drawn.items():
        for n in v["names"] | {v["own"]}:
            by_name[n].add(e)
    links = [(_ref(p["left"]), _ref(p["right"])) for p in dm["processes"]["interactions"]]  # (source, target) of every drawn regulation link
    named = [x for x in _list(rep.get("modifiers_not_drawn")) if isinstance(x, dict)]  # OQ-13: {name, role, reaction, reaction_payload_index, reason}
    skip_actor = {_k(x.get("name")) for x in _list(rep.get("actors_not_proteins")) if isinstance(x, dict)} \
        | {_k(x.get("transporter")) for x in _list(rep.get("withheld_transporters")) if isinstance(x, dict)}
    withheld_t = {x.get("payload_index") for x in _list(rep.get("withheld_transports")) if isinstance(x, dict)}
    rx = {p.get("payload_index"): p for p in dm["processes"]["reactions"]}
    tr = {p.get("payload_index"): p for p in dm["processes"]["transports"]}

    def refs(items: Any) -> set:
        return {_ref(x) for x in items}

    def missing(name: str, drawn_refs: set) -> bool:
        ents = by_name.get(_k(name), set())
        return not (ents & drawn_refs)

    for i, raw in enumerate(_procs(kept, "reactions")):
        p = rx.get(i)
        if p is None or not isinstance(raw, dict):
            continue  # a step the drawing model lacks is counted by the process-count line
        label = "reaction #%d %r" % (i, _c(raw.get("name")))
        for side, f in (("left", "inputs"), ("right", "outputs")):
            for n in _participants(raw.get(f)):
                if missing(n, refs(p[side])):
                    out.append(_f(C, "error", label, "%s %r is not on the %s of the drawn step" % ("input" if side == "left" else "output", n, "substrate side" if side == "left" else "product side")))
        for a in _list(raw.get("enzymes")):
            n = _actor(a)[0]
            if n and _k(n) not in skip_actor and missing(n, refs(p.get("enzymes", []))):
                out.append(_f(C, "error", label, "enzyme %r is not on the drawn step" % n))
        for m in _list(raw.get("modifiers")):
            if not isinstance(m, dict):
                continue
            n, _hint, role = _actor(m)
            if not n:
                continue
            if role in ("catalyst", "enzyme"):
                if _k(n) not in skip_actor and missing(n, refs(p.get("enzymes", []))):
                    out.append(_f(C, "error", label, "%s modifier %r is not on the drawn step" % (role, n)))
                continue
            role = role or "modifier"
            sources, targets = by_name.get(_k(n), set()), refs(p.get("enzymes", []))
            if not missing(n, refs(p.get("regulators", []))) or any(a in sources and b in targets for a, b in links):
                continue  # drawn on the step (OQ-13), or as a regulation link that ends at this step's enzyme (a link to another target does not count)
            hit = next((x for x in named if _k(x.get("name")) == _k(n) and (x.get("reaction_payload_index") == i or x.get("reaction") == p.get("name"))), None)
            if hit:
                out.append(_f(C, "warning", label, "%s %r is not drawn, named in the drawing report: %s" % (role, n, hit.get("reason") or "no reason given")))
            else:
                out.append(_f(C, "error", label, "%s %r is stated on the step but is in no drawn step, no regulation link and no named not-drawn list" % (role, n)))
    for j, raw in enumerate(_procs(kept, "transports")):
        p = tr.get(j)
        if p is None or j in withheld_t or not isinstance(raw, dict):
            continue
        label = "transport #%d %r" % (j, _c(raw.get("name")))
        items = [x for x in _list(raw.get("transport_elements")) if isinstance(x, dict)]
        cargo = [_c(x.get("element") or x.get("cargo") or x.get("name")) for x in items] or [_c(raw.get("cargo") or raw.get("cargo_complex"))]
        for n in [c for c in cargo if c]:
            if missing(n, refs(p.get("transport_elements", []))):
                out.append(_f(C, "error", label, "cargo %r is not on the drawn step" % n))
        for a in _list(raw.get("transporters")):
            n = _actor(a)[0]
            if n and _k(n) not in skip_actor and missing(n, refs(p.get("transporters", []))):
                out.append(_f(C, "error", label, "transporter %r is not on the drawn step" % n))
    return out


def model_vs_drawing(payload: dict, kept: Optional[dict], dm: dict, rep: dict, svgs: Dict[str, str]) -> List[Dict[str, str]]:
    """Every reaction, transport, interaction and participant of the payload is drawn or named as not drawn; every drawn node is in the model."""
    C, out = "model_vs_drawing", []
    kept = payload if kept is None else kept
    # 1. payload -> the payload the drawing was built from
    out += _unwrapped_findings(payload, kept)
    # 2. kept -> drawing model, as the drawing model reports it
    for w in _list(rep.get("withheld_transports")):
        out.append(_f(C, "error", "drawing model", "transport %r (payload %s) not drawn: a side names no state (%s)" % (
            w.get("name"), w.get("payload_index"), ", ".join("%s %s %r" % (x.get("element"), x.get("side"), x.get("biological_state")) for x in _list(w.get("failed_sides"))))))
    for w in _list(rep.get("withheld_transporters")):
        out.append(_f(C, "error", "drawing model", "transporter %r of transport %r not drawn: it names no state" % (w.get("transporter"), w.get("transport"))))
    for w in _list(rep.get("actors_not_proteins")):
        out.append(_f(C, "error", "drawing model", "%s %r not drawn as a %s: it resolves to a %s" % (w.get("role"), w.get("name"), w.get("role"), w.get("entity_type"))))
    for w in _list(rep.get("interactions_skipped")):
        out.append(_f(C, "error", "drawing model", "interaction %r (payload %s) not drawn: an end is not an entity" % (w.get("name"), w.get("payload_index"))))
    if isinstance(rep.get("modifiers_not_drawn"), int) and rep["modifiers_not_drawn"]:  # the base renderer counts them; OQ-13 names them (checked per step below)
        out.append(_f(C, "error", "drawing model", "%d modifier(s) with a role other than catalyst or enzyme are not drawn" % rep["modifiers_not_drawn"]))
    out += _step_participants(kept, dm, rep)
    for w in _list(rep.get("unresolved_names")):
        out.append(_f(C, "warning", "drawing model", "%s name %r is no entity row: drawn as a new compound under the written name" % (w.get("role"), w.get("name"))))
    for n in sorted(set(_list(rep.get("states_defaulted")))):
        out.append(_f(C, "warning", "drawing model", "step names the state %r, which is no state: drawn in the default state" % n))
    for w in _list(rep.get("transport_states_unknown")):  # F25: the transport is drawn, the end that names no state is marked not stated
        out.append(_f(C, "warning", "drawing model", "transport %r (payload %s): %s names the state %r, which is no state: its place is drawn as not stated" % (
            w.get("transport"), w.get("payload_index"), w.get("transporter") and "transporter %s" % w.get("transporter") or "the %s side" % w.get("side"), w.get("biological_state"))))
    for kind, plist in (("reaction", "reactions"), ("transport", "transports"), ("interaction", "interactions")):
        n_kept, n_dm = len(_procs(kept, plist)), len(dm["processes"][plist])
        skipped = {"transport": len(_list(rep.get("withheld_transports"))), "interaction": len(_list(rep.get("interactions_skipped")))}.get(kind, 0)
        if n_kept != n_dm + skipped:
            out.append(_f(C, "error", "drawing model", "%d %s in the payload, %d in the drawing model (+%d named as not drawn)" % (n_kept, plist, n_dm, skipped)))
    ents = _ent(dm)
    used: set = set()
    for p in dm["processes"]["reactions"]:
        used.update(_ref(x) for x in p["left"] + p["right"] + p.get("enzymes", []) + p.get("regulators", []))
    for p in dm["processes"]["transports"]:
        used.update(_ref(x) for x in p.get("transport_elements", []) + p.get("transporters", []))
    for p in dm["processes"]["interactions"]:
        used.update((_ref(p["left"]), _ref(p["right"])))
    pointers = set()
    for rec in ents.values():
        pointers.update(_rec_pointers(rec))
    for b, et in BUCKETS:
        for i, row in enumerate(_list(_dict(kept.get("entities")).get(b))):
            if isinstance(row, dict) and _c(row.get("name")) and "/entities/%s/%d" % (b, i) not in pointers:
                out.append(_f(C, "error", "drawing model", "%s %r is in the payload but in no drawn node (not folded into one either)" % (et.replace("_", " "), _c(row.get("name")))))
    for key, rec in sorted(ents.items()):
        if key not in used:
            out.append(_f(C, "warning", "drawing model", "%s %r is in the model but no step uses it: not drawn (the drawing has no list of unplaced entities)" % (
                rec["entity_type"].replace("_", " "), rec["name"])))
    # 3. drawing model -> every SVG
    keys = {p["key"] for k in ("reactions", "transports", "interactions") for p in dm["processes"][k]}
    for style in sorted(svgs):
        svg = svgs[style]
        for issue in SC.check_svg(dm, svg):
            out.append(_f(C, "error", "svg " + style, "selfcheck: " + issue))
        root, view = _svg_views(svg)
        if view is None:
            continue
        jn, _edges, nodes = SC.scan(view)
        drawn = set()
        for n in nodes:
            ref = n.get("data-ent")
            drawn.add(ref)
            if ref not in ents:
                out.append(_f(C, "error", "svg " + style, "drawn node %s (%r) is in no entity of the drawing model" % (ref, "".join(t.text or "" for t in n if t.tag == SC.NS + "title"))))
        for tag, els in sorted(jn.items(), key=lambda kv: str(kv[0])):
            for k in els[0].get("data-k", "").split():
                if k not in keys:
                    out.append(_f(C, "error", "svg " + style, "junction %s stands for %s, which is no process of the drawing model" % (tag, k)))
        for ref in sorted(used - drawn):
            out.append(_f(C, "error", "svg " + style, "%s %r is used by a step but has no node in the drawing" % (ref.split(":")[0].replace("_", " "), ents[ref]["name"])))
    return out


# --------------------------------------------------------------------------------------------------------------- SBML facts

def sbml_facts(text: str) -> Dict[str, Any]:
    """The structure of a served SBML file: compartments, species, reactions (reactants, products, modifiers with their SBO role),
    the t2pw:interaction list, stoichiometry counts and the layout glyphs. Read with ElementTree: no SBML library needed."""
    root = ET.fromstring(text.encode("utf-8") if isinstance(text, str) else text)
    core = root.tag[:root.tag.index("}") + 1]
    t2, lay = "{urn:t2pw:clean-model:1}", "{http://www.sbml.org/sbml/level3/version1/layout/version1}"
    model = root.find(core + "model")
    comps = {c.get("id"): c.get("name") or c.get("id") for c in model.iter(core + "compartment")}
    species: Dict[str, dict] = {}
    for s in model.iter(core + "species"):
        e = s.find(core + "annotation/" + t2 + "info/" + t2 + "entity")
        species[s.get("id")] = {"id": s.get("id"), "name": s.get("name") or "", "comp_id": s.get("compartment"),
                                "comp": comps.get(s.get("compartment"), s.get("compartment")), "kind": e.get("kind") if e is not None else "",
                                "known_place": " ".join(x.text or "" for x in s.iter(t2 + "knownPlace")),  # OQ-50 round 7: the place note
                                "other_names": [x.text or "" for x in s.iter() if x.tag in (t2 + "databaseName", t2 + "synonym")]}  # OQ-76: the names it also bears
    reactions = []
    for r in model.iter(core + "reaction"):
        def refs(lst: str) -> List[Tuple[str, bool]]:  # (species id, stoichiometry stated)
            return [(x.get("species"), x.get("stoichiometry") is not None) for x in r.iterfind(core + lst + "/" + core + "speciesReference")]
        m = re.fullmatch(r"([rt])_(\d+)", r.get("id") or "")  # r_<n> / t_<n> is the n-th reaction / transport of the payload
        ds = r.find(core + "annotation/" + t2 + "info/" + t2 + "directionStated")
        dr = r.find(core + "annotation/" + t2 + "info/" + t2 + "direction")  # OQ-72: what the file says about the step's direction, and its Rhea ids
        rdf = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
        rhea = {(x.get(rdf + "resource") or "").rsplit("/", 1)[-1] for x in r.iterfind(core + "annotation//" + rdf + "li")
                if "identifiers.org/rhea/" in (x.get(rdf + "resource") or "")}
        reactions.append({"id": r.get("id"), "name": r.get("name") or "", "kind": "transport" if m and m.group(1) == "t" else "reaction",
                          "reversible": (r.get("reversible") or "").lower() == "true", "direction": dr.get("value") if dr is not None else None, "rhea": rhea,
                          "stated": ds is not None and (ds.text or "").strip().lower() == "true",
                          "idx": int(m.group(2)) - 1 if m else None, "reactants": refs("listOfReactants"), "products": refs("listOfProducts"),
                          # OQ-70: a transporter is SBO:0000019 plus a t2pw:transporter element; the role bucket below reads it as the catalyst term, not as a regulator
                          "modifiers": [(x.get("species"), "SBO:0000013" if x.find(".//" + t2 + "transporter") is not None else x.get("sboTerm") or "")
                                        for x in r.iter(core + "modifierSpeciesReference")],
                          # the same mark by species id, read by _is_catalyst_ref (any element named transporter in the reference's annotation)
                          "transporter_marked": {x.get("species") for x in r.iter(core + "modifierSpeciesReference") if any(y.tag.rsplit("}", 1)[-1] == "transporter" for y in x.iter())}})
    inter = [{"source": x.get("sourceName") or "", "target": x.get("targetName") or "", "kind": x.get("kind") or "", "sign": x.get("sign") or "", "relationship": x.get("relationship") or "",
              "source_species": x.get("sourceSpecies") or "", "target_species": x.get("targetSpecies") or ""}  # OQ-50: the species a link ends on (a name can be two entities)
             for x in model.iter(t2 + "interaction")]
    sc = model.find(core + "annotation/" + t2 + "info/" + t2 + "statedCounts")
    glyph = {"species": {g.get(lay + "species") for g in model.iter(lay + "speciesGlyph")},
             "reaction": {g.get(lay + "reaction") for g in model.iter(lay + "reactionGlyph")},
             "compartment": {g.get(lay + "compartment") for g in model.iter(lay + "compartmentGlyph")}}
    aliases: Dict[str, str] = {}
    for c in model.iter(core + "compartment"):
        notes = " ".join("".join(p.itertext()) for p in c.iter() if p.tag.endswith("}p"))
        m = re.search(r"Also written in the source as: (.*?)\. These spellings name the same place", notes)
        for other in (m.group(1).split("; ") if m else []):
            aliases[_rk(other.casefold())] = _rk((c.get("name") or "").casefold())
    unused = [{"name": x.get("name") or "", "unused_in": x.get("unusedIn") or ""} for u in model.iter(t2 + "unusedEntities") for x in u.iter(t2 + "entity")]
    # OQ-72: the arrowheads the Render section gives each reference glyph: reaction id -> [(role, head at the start, head at the end)]
    ren = "{http://www.sbml.org/sbml/level3/version1/render/version1}"
    head_of: Dict[str, Tuple[bool, bool]] = {}
    for st in model.iter(ren + "style"):
        g = st.find(ren + "g")
        for i in (st.get(ren + "idList") or "").split():
            if g is not None:
                head_of[i] = (bool(g.get(ren + "startHead")), bool(g.get(ren + "endHead")))
    heads: Dict[str, list] = defaultdict(list)
    for rg in model.iter(lay + "reactionGlyph"):
        for x in rg.iter(lay + "speciesReferenceGlyph"):
            heads[rg.get(lay + "reaction")].append((x.get(lay + "role"), *head_of.get(x.get(lay + "id"), (False, False))))
    return {"compartments": comps, "aliases": aliases, "species": species, "reactions": reactions, "interactions": inter, "heads": heads, "unused": unused,
            "counts": dict(sc.attrib) if sc is not None else {}, "glyphs": glyph, "has_layout": model.find(lay + "listOfLayouts") is not None}


# --------------------------------------------------------------------------------------------------------- drawing_vs_sbml

def _drawn_entities(dm: dict, kept: dict) -> Dict[str, dict]:
    """'type:key' -> {name, etype, names (folded: the name and every name of the rows folded into it)}."""
    out = {}
    for key, rec in _ent(dm).items():
        names = {_k(rec["name"])}
        for p in _rec_pointers(rec):
            row = _by_pointer(kept, p)
            if row:
                names |= {_k(x) for x in _alias_names(row)}
        out[key] = {"name": rec["name"], "etype": rec["entity_type"], "own": _k(rec["name"]), "names": names - {""}}
    return out


def _species_entity(name: str, kind: str, drawn: Dict[str, dict]) -> Optional[str]:
    """The drawn entity an SBML species name stands for: the entity of that exact name, else one that carries the name."""
    k = _k(name)
    want = {"complex": "protein_complex"}.get(kind, kind)
    exact = sorted(e for e, v in drawn.items() if v["own"] == k)
    alias = sorted(e for e, v in drawn.items() if k in v["names"])
    for pool in (exact, alias):
        same = [e for e in pool if drawn[e]["etype"] == want]
        if same or pool:
            return (same or pool)[0]
    return None


def _node_place(view: dict, n: dict) -> Tuple[str, str]:
    """(place key, place name) a drawn node sits in: the place its compartment stands for (the SBML compartment name)."""
    c = view["comps"][n["comp"]] if n.get("comp") is not None else None
    name = (c.get("place") or c.get("name")) if c and c.get("role") != "auto" else ""
    return _place_key(name), name or "location not stated"


def _drawing_steps(geometry: dict) -> List[dict]:
    """One entry per junction of the drawing: {label, kind, idx (payload indexes), parts {role: {(entity ref, place key)}}}, read from the
    geometry's nodes and edges (role from the edge kind)."""
    nodes = geometry["nodes"]
    place = lambda n: _node_place(geometry, n)  # noqa: E731
    steps = {n["i"]: {"label": n["label"], "kind": n["jkind"], "idx": [m["payload_index"] for m in n["members"]] if n["jkind"] == "reaction" or n.get("members")  # (OQ-13: identical transports drawn once list each)
                      else [n.get("payload_index")], "parts": defaultdict(set), "names": {}, "dir": n.get("dir"), "dq": n.get("dq")} for n in nodes if n["kind"] == "junction"}
    for e in geometry["edges"]:
        a, b, k = nodes[e["a"]], nodes[e["b"]], e["kind"]
        if k in ("act", "inh", "assoc") and e["b"] in steps and steps[e["b"]]["kind"] == "reaction":  # OQ-13: a regulator stated on a step (the base renderer links entities only)
            role, mol, j = "regulator", a, e["b"]
        elif k in ("sub", "xin", "cat") and e["b"] in steps:
            role, mol, j = ("substrate" if k != "cat" else "catalyst" if steps[e["b"]]["kind"] == "reaction" else "transporter"), a, e["b"]
        elif k in ("prod", "xout") and e["a"] in steps:
            role, mol, j = "product", b, e["a"]
        else:
            continue
        pk, pn = place(mol)
        steps[j]["parts"][role].add(("%s:%s" % (mol["et"], mol["ent"]), pk))
        steps[j]["names"][("%s:%s" % (mol["et"], mol["ent"]), pk)] = (mol["name"], pn)
    return [steps[i] for i in sorted(steps)]


def _is_catalyst_ref(sbo: str, marked: bool) -> bool:
    """A modifier reference that is the step's enzyme or transporter, in the two encodings the exporter has: SBO:0000013 (a catalyst; also what a
    transport's transporter carries on integration today), or, from OQ-70, SBO:0000019 with a transporter element in the reference's annotation
    (``marked``). Any other modifier is a regulator."""
    return sbo == "SBO:0000013" or marked


def _sbml_steps(sf: dict, drawn: Dict[str, dict]) -> Dict[Tuple[str, int], dict]:
    out = {}
    sp = sf["species"]
    for r in sf["reactions"]:
        parts: Dict[str, set] = defaultdict(set)
        names: Dict[tuple, tuple] = {}
        for role, items in (("substrate", r["reactants"]), ("product", r["products"])):
            for sid, _st in items:
                s = sp.get(sid)
                if s:
                    ent = _species_entity(s["name"], s["kind"], drawn) or "?:" + _k(s["name"])
                    parts[role].add((ent, _place_key(s["comp"])))
                    names[(ent, _place_key(s["comp"]))] = (s["name"], s["comp"])
        for sid, sbo in r["modifiers"]:
            s = sp.get(sid)
            if s:
                role = ("transporter" if r["kind"] == "transport" else "catalyst") if _is_catalyst_ref(sbo, sid in r["transporter_marked"]) else "regulator"
                ent = _species_entity(s["name"], s["kind"], drawn) or "?:" + _k(s["name"])
                parts[role].add((ent, _place_key(s["comp"])))
                names[(ent, _place_key(s["comp"]))] = (s["name"], s["comp"])
        out[(r["kind"], r["idx"])] = {"id": r["id"], "name": r["name"], "parts": parts, "names": names,
                                      "reversible": r["reversible"], "direction": r["direction"], "rhea": r["rhea"], "stated": r["stated"]}
    return out


DIRECTION_WORDS = {">": "forward", "<>": "two-way", "<": "backward"}


def _link_effect(kind: Any, sign: Any = "", relationship: Any = "") -> str:
    """activation / inhibition / other, read from the kind, then the relationship text (the exporter writes 'other_unsigned' for 'allosteric activation'), then the sign."""
    for v in (kind, relationship):
        if _effect(v) in ("activation", "inhibition"):
            return _effect(v)
    s = _c(sign).casefold()
    return "inhibition" if s.startswith("neg") or s == "-" else "activation" if s.startswith("pos") or s == "+" else "other"


_SBO_EFFECT = {"SBO:0000020": "inhibition", "SBO:0000459": "activation"}  # the sboTerm of an inhibitor / stimulator modifier: the term a model reader uses


def _link_modifiers(text: str) -> Tuple[Dict[str, List[dict]], Dict[str, dict]]:
    """OQ-70: the exporter also writes a signed regulation link as a modifier on the reactions its target enzyme catalyses, and marks that
    reference with ``t2pw:regulation interaction="i_N"``. The drawing draws such a link entity to entity (regulator -> enzyme), never onto the
    step, so a marked reference is read as the link it comes from, reference by reference.
    Returns ({reaction id: [{species, sbo, ids (interaction ids), link (carries t2pw:regulation), catalyst}]},
    {interaction id: the link as t2pw:interaction states it, with why = annotationOnlyBecause and not_on = notOn}); ``catalyst``: SBO:0000013
    or a t2pw:transporter mark, which no regulator check reads."""
    root = ET.fromstring(text.encode("utf-8") if isinstance(text, str) else text)
    core = root.tag[:root.tag.index("}") + 1]
    t2 = "{urn:t2pw:clean-model:1}"
    model = root.find(core + "model")
    mods: Dict[str, List[dict]] = {}
    for r in model.iter(core + "reaction"):
        for x in r.iter(core + "modifierSpeciesReference"):
            ids = [g.get("interaction") for g in x.iter(t2 + "regulation") if g.get("interaction")]
            sbo = x.get("sboTerm") or ""
            mods.setdefault(r.get("id"), []).append({"species": x.get("species"), "sbo": sbo, "ids": ids, "link": bool(ids),
                                                     "catalyst": sbo == "SBO:0000013" or x.find(".//" + t2 + "transporter") is not None})
    rows = {x.get("id"): {"source": x.get("sourceName") or "", "target": x.get("targetName") or "", "kind": x.get("kind") or "", "sign": x.get("sign") or "",
                          "relationship": x.get("relationship") or "", "why": x.get("annotationOnlyBecause") or "", "not_on": (x.get("notOn") or "").split()}
            for x in model.iter(t2 + "interaction")}
    return mods, rows


def _drawn_links(geometry: dict) -> set:
    """{(source entity, target entity, activation / inhibition, place key of the source end)} for every regulation link the drawing draws entity to
    entity (edges act / inh between two molecules), in the view shown and in the full view (the links are hidden above 12 of them)."""
    out = set()
    for view in [geometry] + ([geometry["full"]] if "full" in geometry else []):
        nodes = view["nodes"]
        for e in view["edges"]:
            if e["kind"] in ("act", "inh"):
                a, b = nodes[e["a"]], nodes[e["b"]]
                if a["kind"] != "junction" and b["kind"] != "junction" and a.get("et") and b.get("et"):
                    out.add(("%s:%s" % (a["et"], a["ent"]), "%s:%s" % (b["et"], b["ent"]), "activation" if e["kind"] == "act" else "inhibition", _node_place(view, a)[0]))
    return out


def drawing_vs_sbml(dm: dict, kept: Optional[dict], geometry: dict, sbml: str) -> List[Dict[str, str]]:
    """See ``_drawing_vs_sbml``; the spellings the SBML merged into one compartment are one place while it runs."""
    _PLACE_ALIAS.clear()
    _PLACE_ALIAS.update(sbml_facts(sbml)["aliases"])
    try:
        return _drawing_vs_sbml(dm, kept, geometry, sbml)
    finally:
        _PLACE_ALIAS.clear()


def _drawing_vs_sbml(dm: dict, kept: Optional[dict], geometry: dict, sbml: str) -> List[Dict[str, str]]:
    """The drawing (``geometry``) and the SBML say the same: the same steps, the same participants with the same role in the same place,
    one SBML species for each drawn molecule in one place, the same regulation links."""
    C, out = "drawing_vs_sbml", []
    kept = kept or {}
    sf = sbml_facts(sbml)
    drawn = _drawn_entities(dm, kept)
    # the SBML holds every step and link; the default view hides some on-step links the full view draws (and the reverse), so a step's
    # parts are what either view draws of it
    dsteps, ssteps = _drawing_steps(geometry), _sbml_steps(sf, drawn)
    if isinstance(geometry.get("full"), dict):
        by = {(s["kind"], tuple(s["idx"])): s for s in dsteps}
        for s in _drawing_steps(geometry["full"]):
            k = (s["kind"], tuple(s["idx"]))
            if k not in by:
                by[k] = s
                dsteps.append(s)
                continue
            for role, ps in s["parts"].items():
                by[k]["parts"][role] |= ps
            by[k]["names"].update(s["names"])
    eff = _link_effect
    drawn_int = Counter((_ref(it["left"]), _ref(it["right"]), eff(it.get("interaction_type"), "", it.get("relationship"))) for it in dm["processes"]["interactions"])
    link_mods, link_rows = _link_modifiers(sbml)
    dlinks = _drawn_links(geometry)
    dm_enz = {r.get("payload_index"): r.get("enzymes") or [] for r in dm["processes"]["reactions"]}
    covered = set()
    for st in dsteps:
        label = "%s (payload %s)" % (st["label"], ",".join(str(i) for i in st["idx"]))
        sm = [ssteps.get((st["kind"], i)) for i in st["idx"]]
        for i, s in zip(st["idx"], sm):
            if s is None:
                out.append(_f(C, "error", label, "the drawing has this %s; the SBML has no %s %s_%d" % (st["kind"], st["kind"], "r" if st["kind"] == "reaction" else "t", (i or 0) + 1)))
            covered.add((st["kind"], i))
        if not any(sm):
            continue
        sbml_parts: Dict[str, set] = defaultdict(set)
        sbml_names: Dict[tuple, tuple] = {}
        for s in sm:
            if s:
                for role, p in s["parts"].items():
                    sbml_parts[role] |= p
                sbml_names.update(s["names"])
        sid = "/".join(s["id"] for s in sm if s)
        if st["kind"] == "reaction":  # OQ-72: the arrowheads the drawing's model states, and the Rhea record, are in the SBML reaction
            for i, s in zip(st["idx"], sm):
                rec = next((p for p in dm["processes"]["reactions"] if p.get("payload_index") == i), None)
                if s is None or rec is None:
                    continue
                d = rec.get("direction") or ">"
                if s["reversible"] != (d == "<>"):
                    out.append(_f(C, "error", label, "the drawing's arrowheads say %r (%s), the SBML reaction %s has reversible=%s" % (
                        d, DIRECTION_WORDS[d], s["id"], str(s["reversible"]).lower())))
                if d != ">" and s["direction"] != d or s["direction"] not in (None, d):
                    out.append(_f(C, "error", label, "the drawing's arrowheads say %r (%s), the SBML reaction %s says t2pw:direction %r" % (
                        d, DIRECTION_WORDS[d], s["id"], s["direction"])))
                bad = [(r, a, b) for r, a, b in sf["heads"].get(s["id"], [])
                       if (r in ("substrate", "sidesubstrate") and (a, b) != ("<" in d, False)) or (r in ("product", "sideproduct") and (a, b) != (False, d != "<"))]
                if bad:
                    out.append(_f(C, "error", label, "the drawing's arrowheads say %r (%s), the SBML layout's Render section draws %d line(s) of %s otherwise (e.g. %s: head at start %s, at end %s)" % (
                        d, DIRECTION_WORDS[d], len(bad), s["id"], bad[0][0], bad[0][1], bad[0][2])))
                comp = rec.get("completion") or {}
                rid = re.sub(r"\D", "", str(comp.get("rhea_id") or ""))
                if comp.get("source") in ("rhea", "rhea_generic") and rid and rid not in s["rhea"]:
                    out.append(_f(C, "error", label, "the step is anchored to RHEA:%s but the SBML reaction %s carries no bqbiol:is identifiers.org/rhea/%s" % (rid, s["id"], rid)))
            if st.get("dir") == "<>":  # the drawn two-way step claims the paper (legend, tooltip) exactly when one of its SBML reactions says directionStated=true
                says, has = not st.get("dq"), any(s["stated"] for s in sm if s)
                if says != has:
                    out.append(_f(C, "error", label, "the drawing says this two-way step is %sstated by the paper, the SBML says t2pw:directionStated=%s on %s" % (
                        "" if says else "not ", str(has).lower(), "/".join(s["id"] for s in sm if s))))
        # OQ-70: a modifier written from a regulation link is that link (the drawing draws it regulator -> enzyme, never onto the step). Each such
        # reference is compared with the drawn link by its own sign (sboTerm), place and step, never by its label; the drawn links the step should
        # have are compared the other way round (a drawn link whose target is a drawn, not inferred, catalyst of the step needs its modifier).
        d_cat = {e for e, _ in st["parts"].get("catalyst", ())}
        link_keys, ord_keys = set(), set()
        for i, s in zip(st["idx"], sm):
            if not s:
                continue
            refs = link_mods.get(s["id"], [])
            enz_ok = {_ref(x) for x in dm_enz.get(i, ()) if x.get("provenance") != "inferred"}  # the drawing model holds the label
            want: Dict[tuple, set] = defaultdict(set)  # (source, effect, place) -> the target catalysts it is drawn onto in this step
            for a, b, e_, pk in (dlinks if st["kind"] == "reaction" else ()):
                if b in d_cat and b in enz_ok:
                    want[(a, e_, pk)].add(b)
            got = set()
            for ref in refs:
                sx = sf["species"].get(ref["species"])
                if sx is None or ref["catalyst"]:
                    continue
                src = _species_entity(sx["name"], sx["kind"], drawn) or "?:" + _k(sx["name"])
                key = (src, _place_key(sx["comp"]))
                if not ref["link"]:
                    ord_keys.add(key)
                    if (src, _SBO_EFFECT.get(ref["sbo"], "other"), key[1]) in want:
                        got.add((src, _SBO_EFFECT[ref["sbo"]], key[1]))  # the step's own reference of the same sign is the one the exporter shares with the link
                    continue
                link_keys.add(key)
                e_ = _SBO_EFFECT.get(ref["sbo"], "other")
                rows = [link_rows[x] for x in ref["ids"] if x in link_rows]
                ends = [(_species_entity(r["source"], "", drawn) or "?:" + _k(r["source"]), _species_entity(r["target"], "", drawn) or "?:" + _k(r["target"]), r) for r in rows]
                row_ok = any(a == src and eff(r["kind"], r["sign"], r["relationship"]) == e_ and (a, b, e_) in drawn_int and b in d_cat for a, b, r in ends)
                if row_ok and (src, e_, key[1]) in want:
                    got.add((src, e_, key[1]))
                else:
                    out.append(_f(C, "error", label, "regulator %r is written in the SBML (%s) as %s in %r from the link %s, but the drawing has no such link of that effect "
                                  "from that place onto a catalyst of this step" % (sx["name"], s["id"], e_, sx["comp"], " / ".join("%s -> %s (%s)" % (r["source"], r["target"], r["kind"]) for r in rows) or "?")))
            for (a, e_, pk), targets in sorted(want.items()):
                if (a, e_, pk) in got:
                    continue
                if all(any(r["why"] and r["sign"] == "unsigned" and _species_entity(r["source"], "", drawn) == a and _species_entity(r["target"], "", drawn) == b and eff(r["kind"], r["sign"], r["relationship"]) == e_
                           for r in link_rows.values()) for b in targets):
                    continue  # only an unsigned link is annotation only; `want` already leaves out the inferred catalysts
                nm = (drawn.get(a) or {}).get("name", a)
                out.append(_f(C, "error", label, "regulation link %r (%s) is drawn onto a catalyst of this step in %r; the SBML (%s) has no such modifier" % (nm, e_, pk, s["id"])))
        sbml_parts["regulator"] -= link_keys - ord_keys  # a molecule that is also a stated step regulator keeps that reference
        for role in ("substrate", "product", "catalyst", "transporter", "regulator"):
            d, s = st["parts"].get(role, set()), sbml_parts.get(role, set())
            d_by, s_by = defaultdict(set), defaultdict(set)
            for ent, pk in d:  # a transporter is drawn on its membrane, which depends on the style: no place is compared
                d_by[ent].add("*" if role == "transporter" else pk)
            for ent, pk in s:
                s_by[ent].add("*" if role == "transporter" else pk)
            for ent in sorted(set(d_by) | set(s_by)):
                nm = (drawn.get(ent) or {}).get("name") or next((v[0] for kk, v in sbml_names.items() if kk[0] == ent), ent)
                if ent in d_by and ent not in s_by:
                    other = sorted({r for r, pp in sbml_parts.items() if r != role for e2, _ in pp if e2 == ent})
                    out.append(_f(C, "error", label, "%s %r is a %s in the drawing but %s in the SBML (%s)" % (
                        role, nm, role, "a %s" % "/".join(other) if other else "absent", sid)))
                elif ent in s_by and ent not in d_by:
                    other = sorted({r for r, pp in st["parts"].items() if r != role for e2, _ in pp if e2 == ent})
                    out.append(_f(C, "error", label, "%s %r is a %s in the SBML (%s) but %s in the drawing" % (
                        role, nm, role, sid, "a %s" % "/".join(other) if other else "absent")))
                elif d_by[ent] != s_by[ent]:
                    dn = sorted({st["names"][(ent, pk)][1] for pk in d_by[ent]})
                    sn = sorted({sbml_names[(ent, pk)][1] for pk in s_by[ent]})
                    out.append(_f(C, "error", label, "%s %r: the drawing places it in %s, the SBML (%s) in %s" % (role, nm, " and ".join(map(repr, dn)), sid, " and ".join(map(repr, sn)))))
    for (kind, idx), s in sorted(ssteps.items(), key=lambda kv: (kv[0][0], kv[0][1] if kv[0][1] is not None else -1)):
        if (kind, idx) not in covered:
            out.append(_f(C, "error", s["id"], "the SBML has %s %r that the drawing does not draw" % (kind, s["name"])))
    # molecules: one drawn molecule in one place is one SBML species. A transporter's own place is the membrane it is drawn on
    # (it depends on the style), so only the molecules a step uses as substrate, product or catalyst are placed.
    d_places: Dict[str, Dict[str, str]] = defaultdict(dict)
    for st in dsteps:
        for role, ps in st["parts"].items():
            for ent, pk in ps if role != "transporter" else ():
                d_places[ent][pk] = st["names"][(ent, pk)][1]
    only_trn = {ent for st in dsteps for ent, _ in st["parts"].get("transporter", ())}
    for view in [geometry] + ([geometry["full"]] if "full" in geometry else []):  # the full view also draws molecules only a link names
        for n in view["nodes"]:
            ent = "%s:%s" % (n.get("et"), n.get("ent"))
            if n["kind"] != "junction" and n.get("et") and n.get("comp") is not None and ent not in only_trn:  # every node: a link's end is a second node of a step's molecule in another place
                pk, pn = _node_place(view, n)
                d_places[ent].setdefault(pk, pn)
    # a species the SBML only uses as the transporter of a transport sits on the membrane, which the drawing places by style: it is not
    # a place of the molecule when the molecule has a species for its other roles
    other_use = {sid for r in sf["reactions"] for sid, _ in r["reactants"] + r["products"]}
    other_use |= {sid for r in sf["reactions"] for sid, sbo in r["modifiers"] if not (r["kind"] == "transport" and sbo == "SBO:0000013")}
    other_use |= {x for i in sf["interactions"] for x in (i["source_species"], i["target_species"])}
    trn_only = {sid for r in sf["reactions"] if r["kind"] == "transport" for sid, sbo in r["modifiers"] if sbo == "SBO:0000013"} - other_use
    s_by_ent: Dict[str, List[dict]] = defaultdict(list)
    for s in sf["species"].values():
        ent = _species_entity(s["name"], s["kind"], drawn)
        if ent is None:
            out.append(_f(C, "error", "species " + s["id"], "SBML species %r (%s) is no entity of the drawing" % (s["name"], s["comp"])))
        else:
            s_by_ent[ent].append(s)
    for ent, ss in s_by_ent.items():
        kept_ss = [s for s in ss if s["id"] not in trn_only]
        if kept_ss and len(kept_ss) < len(ss):
            s_by_ent[ent] = kept_ss
    for ent in sorted(set(d_places) | set(s_by_ent)):
        nm = (drawn.get(ent) or {}).get("name", ent)
        sp = sorted(s_by_ent.get(ent, []), key=lambda s: (s["comp"], s["name"]))
        dp = d_places.get(ent, {})
        if not sp:
            if drawn.get(ent, {}).get("etype") in ("compound", "protein", "protein_complex", "nucleic_acid") and dp:
                out.append(_f(C, "error", "molecule " + nm, "drawn in %s but has no SBML species" % " and ".join(map(repr, sorted(dp.values())))))
            continue
        if not dp:
            continue
        per_place = defaultdict(list)
        for s in sp:
            per_place[_place_key(s["comp"])].append(s)
        desc = lambda ss: ", ".join("%r in %r" % (s["name"], s["comp"]) for s in ss)  # noqa: E731
        shown = " and ".join(map(repr, sorted(dp.values())))
        multi = [s for ss in per_place.values() if len(ss) > 1 for s in ss]
        if multi:
            out.append(_f(C, "error", "molecule " + nm, "one drawn molecule in one place is %d SBML species: %s" % (max(len(v) for v in per_place.values()), desc(multi))))
        if set(per_place) != set(dp):
            if len(dp) == 1 and len(sp) > 1:
                out.append(_f(C, "error", "molecule " + nm, "the drawing shows it once, in %s; the SBML has %d species: %s" % (shown, len(sp), desc(sp))))
            else:
                out.append(_f(C, "error", "molecule " + nm, "the drawing shows it in %s; the SBML has %d species of it, in %s" % (
                    shown, len(sp), " and ".join(map(repr, sorted({s["comp"] for s in sp}))))))
    # regulation links: the same source, target and effect (activation / inhibition / other) on both sides
    def end(x: dict, side: str) -> str:
        sp = sf["species"].get(x.get(side + "_species"))  # the species the link ends on, when the SBML names it; else the name as written
        return (_species_entity(sp["name"], sp["kind"], drawn) if sp else None) or _species_entity(x[side], "", drawn) or "?:" + _k(x[side])
    sbml_int = Counter((end(x, "source"), end(x, "target"), eff(x["kind"], x["sign"], x["relationship"])) for x in sf["interactions"])
    if drawn_int != sbml_int:
        label = lambda e: (drawn.get(e) or {}).get("name", e)  # noqa: E731
        only_d, only_s = sorted(drawn_int - sbml_int), sorted(sbml_int - drawn_int)
        out.append(_f(C, "error", "regulation", "%d regulation links drawn, %d in the SBML; only drawn: %s; only in the SBML: %s" % (
            sum(drawn_int.values()), sum(sbml_int.values()), ["%s -> %s (%s)" % (label(a), label(b), c) for a, b, c in only_d] or "none",
            ["%s -> %s (%s)" % (label(a), label(b), c) for a, b, c in only_s] or "none")))
    return out


# ------------------------------------------------------------------------------------------------------------------ names

def names(kept: dict, sbml: Optional[str] = None) -> List[Dict[str, str]]:
    """Every DISPLAYED name (OQ-50: the one the drawing and the SBML both show) is the paper's own name (``raw_name`` when the row has one) or
    a name or synonym its mapped record carries."""
    from t2pw.vision.drawing_model import Ents
    C, out = "names", []
    E = Ents(_dict(kept.get("entities")))
    for rec in E.by_key.values():
        rows = E.members.get(rec["key"]) or []
        ok = {_k(x) for r in rows for x in (_c(r.get("raw_name")), *_carried_names(r), _c(r.get("name")) if not _c(r.get("raw_name")) else "")}
        if not rows or _k(rec["name"]) in ok:
            continue
        out.append(_f(C, "error", "%s %s" % (rec["entity_type"].replace("_", " "), rec["pointer"] or rec["key"]),
                      "displayed name %r is a database name, not the paper's name, and not a name or synonym its mapped record carries (%s)" % (
                          rec["name"], ", ".join(sorted(map(repr, {x for r in rows for x in _carried_names(r)})))[:160] or "no names carried")))
    if sbml:
        row_names = {_k(x) for rec in E.by_key.values() for x in (rec["name"], rec.get("row_name"), rec.get("db_name")) if x}
        row_names |= {_k(x) for b, _ in BUCKETS for r in _rows(kept, b) for x in (r.get("name"), r.get("raw_name")) if x}
        for s in sbml_facts(sbml)["species"].values():
            if s["kind"] == "undeclared" or (_k(s["name"]) not in row_names):
                out.append(_f(C, "warning", "sbml species " + s["id"], "species %r (%s) is not the name of any entity row (a step names it, nothing declares it)" % (s["name"], s["comp"])))
    return out


# ------------------------------------------------------------------------------------------------------------------ invariants

def _osa(a: str, b: str) -> int:
    """Edit distance with adjacent transposition."""
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[len(a)][len(b)]


_STEREO = re.compile(r"^(?:[a-z]{1,2}|\d+[a-z]?|[a-z]-\d+)-")
_MULT = re.compile(r"mono|di|tri|tetra|penta|hexa")


def _near_dup(a: str, b: str) -> bool:
    ka, kb = _k(a), _k(b)
    if ka == kb or min(len(ka), len(kb)) < 6 or re.findall(r"\d+", a) != re.findall(r"\d+", b):
        return False
    if _STEREO.sub("", a.casefold()) == _STEREO.sub("", b.casefold()):  # L-ornithine / D-ornithine are two molecules
        return False
    if _MULT.sub("#", ka) == _MULT.sub("#", kb):  # adenosine diphosphate / triphosphate: the count of groups is the difference
        return False
    return _osa(ka, kb) <= (1 if min(len(ka), len(kb)) < 12 else 2)


def _formula(row: dict) -> Optional[Dict[str, int]]:
    f = _dict(_dict(row.get("enrichment")).get("compound")).get("formula") or row.get("formula")
    if not isinstance(f, str) or not re.fullmatch(r"(?:[A-Z][a-z]?\d*)+", f.strip()):
        return None
    out: Dict[str, int] = defaultdict(int)
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", f):
        out[el] += int(n or 1)
    return dict(out)


def _libsbml(sbml: str) -> Tuple[Optional[int], str]:
    """(number of libsbml errors, the first messages): the project's own validator (units checks off); None when libsbml is missing."""
    try:
        from t2pw.vision.checks.validate import validate_sbml
        r = validate_sbml(sbml.encode("utf-8"))
    except ImportError:  # pragma: no cover
        return None, "libsbml is not installed"
    return r["n_errors"], "; ".join("%s: %s" % (e["id"], " ".join(e["msg"].split())[:120]) for e in r["errors"][:3])


def _sbml_structure(sbml: str) -> List[str]:
    """PLAN 8.8, the second reader: an ElementTree read (no libsbml) of the references libsbml would reject. Empty and unique ids, a species in a
    compartment that does not exist, a reaction that names a species that does not exist. Independent of libsbml, so a missing libsbml is never
    read as '0 errors' (the summary then says 'not validated' and shows these)."""
    try:
        root = ET.fromstring(sbml.encode("utf-8") if isinstance(sbml, str) else sbml)
    except ET.ParseError as e:
        return ["not well-formed XML: %s" % e]
    core = root.tag[:root.tag.index("}") + 1] if root.tag.startswith("{") else ""
    model = root.find(core + "model")
    if model is None:
        return ["no model element"]
    probs: List[str] = []
    ids: Dict[str, str] = {}
    for tag in ("compartment", "species", "reaction"):
        for x in model.iter(core + tag):
            i = x.get("id")
            if not i:
                probs.append("a %s has no id" % tag)
            elif i in ids:
                probs.append("id %r is used twice (%s, %s)" % (i, ids[i], tag))
            else:
                ids[i] = tag
    comps = {i for i, t in ids.items() if t == "compartment"}
    species = {i for i, t in ids.items() if t == "species"}
    probs += ["species %r is in compartment %r, which does not exist" % (s.get("id"), s.get("compartment")) for s in model.iter(core + "species") if s.get("compartment") not in comps]
    for r in model.iter(core + "reaction"):
        for x in list(r.iter(core + "speciesReference")) + list(r.iter(core + "modifierSpeciesReference")):
            if x.get("species") not in species:
                probs.append("reaction %r refers to species %r, which does not exist" % (r.get("id"), x.get("species")))
    return probs


def _mentions(text: str, term: Any) -> bool:
    """The text (lower case) names the term as a whole word or phrase."""
    t = _c(term).casefold()
    return bool(t) and t not in ("cell", "whole cell") and re.search(r"(?<![a-z0-9])%s(?![a-z0-9])" % re.escape(t), text) is not None


def _place_basis(state: dict, place: str, pool: str = "") -> str:
    """How a state's place label is backed: stated | db | default | unsupported (added by the audit; no quote of its own, no other state's or
    location's evidence and not the paper's text (``pool``, lower case) names it; not marked a default)."""
    lin = [x for x in _list(state.get("provenance_lineage")) if isinstance(x, dict)]
    if any(("default" in str(k).lower() and v) or (isinstance(v, str) and "default" in v.lower() and k in ("origin", "basis", "location_basis", "place_basis"))
           for x in [state, *lin] for k, v in x.items()):
        return "default"
    if any(x.get("origin") == "database_grounded" for x in lin):
        return "db"
    if not any(x.get("origin") in ("audit_modified", "inferred", "unresolved") for x in lin):
        return "stated"
    ev = _k(state.get("evidence"))
    parts = [state.get("subcellular_location"), state.get("tissue"), state.get("cell_type"), place]
    if any(_k(p) and _k(p) not in ("cell", "wholecell") and _k(p) in ev for p in parts) or any(_mentions(pool, p) for p in parts):
        return "stated"
    return "unsupported"


def _completion(kept: dict, step: dict) -> dict:
    """The ``completion`` block the anchoring stage (OQ-40) wrote on the payload row of a drawn reaction; {} when the row has none."""
    rows = _procs(kept, "reactions")
    i = step.get("idx")
    c = _dict(rows[i]).get("completion") if isinstance(i, int) and 0 <= i < len(rows) else None
    return c if isinstance(c, dict) else {}


def _participant_name(kept: dict, step: dict, p: dict) -> Optional[str]:
    """The name a ``completion`` participant has in the reaction row now. A saved run's participants carry ``name_at_anchoring`` and ``slot``, not the
    ``payload_name`` the stage's docstring lists, so ``payload_name`` is used when present and the stage's own ``current_name`` otherwise."""
    if isinstance(p.get("payload_name"), str):
        return p["payload_name"]
    rows = _procs(kept, "reactions")
    i = step.get("idx")
    if not (isinstance(i, int) and 0 <= i < len(rows)):
        return None
    from t2pw.service.final_payload_reactions import current_name
    return current_name(kept, _dict(rows[i]), p)


def _anchor(completion: dict) -> str:
    """'rhea' (a specific record) or 'rhea_generic' (a class record) when the reaction is anchored to a Rhea record; '' for 'none', no block, anything else."""
    s = re.sub(r"[\s-]+", "_", str(completion.get("source", "")).strip().casefold())
    return s if s in ("rhea", "rhea_generic") else ""


def _carried(made: set, moves: set) -> set:
    """The places a molecule is available: where a reaction makes it, and every place a transport brings it to from a place it is available in."""
    have = set(made)
    grew = True
    while grew:
        grew = False
        for a, b in moves:
            if a in have and b not in have:
                have.add(b)
                grew = True
    return have


def invariants(kept: dict, dm: Optional[dict] = None, sbml: Optional[str] = None, paper_text: Optional[str] = None) -> List[Dict[str, str]]:
    """Duplicates, transports, place gaps, place labels, near-duplicate names, SBML validity, stoichiometry and balance."""
    from t2pw.vision.drawing_model import from_payload
    out: List[Dict[str, str]] = []
    dm = dm if dm is not None else from_payload(kept, "pathway")[0]
    ents, steps, st = _ent(dm), _model_steps(dm), _states(dm)
    nm = lambda e: ents[e]["name"] if e in ents else e  # noqa: E731
    pl = lambda ck, name: name if not _unplaced(ck) else "location not stated"  # noqa: E731

    # no two entities of one kind share an identifier; no row repeats a name
    for b, et in BUCKETS:
        rows = _rows(kept, b)
        owners: Dict[Tuple[str, str], List[int]] = defaultdict(list)
        names_: Dict[str, List[int]] = defaultdict(list)
        for i, r in enumerate(rows):
            for typ, v in _row_ids(r).items():
                owners[(typ, v)].append(i)
            if _k(r.get("name")):
                names_[_k(r["name"])].append(i)
        shared: Dict[Tuple[int, ...], List[str]] = defaultdict(list)  # one finding per group of rows, listing the identifiers they share
        for (typ, v), idx in sorted(owners.items()):
            if len(idx) > 1:
                shared[tuple(idx)].append("%s %s" % (typ, v))
        for idx, ids in sorted(shared.items()):
            ver = all(_verified(rows[i]) for i in idx)
            out.append(_f("invariants:shared_identifier", "error" if ver else "warning", "%ss" % et.replace("_", " "),
                          "rows %s (%s) share %s (%s)" % (", ".join(map(str, idx)), " / ".join(repr(_c(rows[i].get("name"))) for i in idx), "; ".join(ids),
                                                       "verified" if ver else "not verified: " + "/".join(sorted({str(rows[i].get("db_status") or rows[i].get("identity_status") or "no status") for i in idx})))))
        for k_, idx in sorted(names_.items()):
            if len(idx) > 1:
                out.append(_f("invariants:repeated_row", "warning", "%ss" % et.replace("_", " "), "rows %s all named %r" % (", ".join(map(str, idx)), _c(rows[idx[0]].get("name")))))
    # near-duplicate names (compounds): a misspelling is a second molecule
    comp_names = sorted({_c(r.get("name")) for r in _rows(kept, "compounds") if _c(r.get("name"))})
    sp_names = []
    if sbml:
        sf = sbml_facts(sbml)
        sp_names = sorted({s["name"] for s in sf["species"].values() if s["kind"] in ("compound", "undeclared")})
    ids_of: Dict[str, set] = defaultdict(set)  # two names whose rows carry different ChEBI ids are two molecules, not one written twice
    for r in _rows(kept, "compounds"):
        ids_of[_k(r.get("name"))] |= _row_chebi(r)
    for where, pool in (("entities", comp_names), ("sbml species", sp_names)):
        for a, b in combinations(pool, 2):
            ia, ib = ids_of.get(_k(a), set()), ids_of.get(_k(b), set())
            if ia and ib and not ia & ib:
                continue
            if _near_dup(a, b):
                out.append(_f("invariants:near_duplicate_names", "warning", where, "%r and %r differ by one or two letters: one molecule written two ways?" % (a, b)))
    # no two steps with the same participants on each side in the same place
    rx = [s for s in steps if s["kind"] == "reaction"]
    main = lambda side: frozenset(e for e in side if not _is_cur(ents.get(e, {})))  # noqa: E731  the molecules the pathway is about
    for label, keyf, sev, why in (
            ("duplicate_step", lambda s: (frozenset(s["left"]), frozenset(s["right"]), s["ck"]), "error", "the same substrates and products in the same place"),
            ("duplicate_step_main", lambda s: (main(s["left"]), main(s["right"]), s["ck"]), "warning", "the same main substrates and products (cofactors ignored) in the same place")):
        groups = defaultdict(list)
        for s in rx:
            k_ = keyf(s)
            if k_[0] and k_[1]:
                groups[k_].append(s)
        for k_, g in sorted(groups.items(), key=lambda kv: kv[1][0]["id"]):
            if len(g) > 1 and not (label == "duplicate_step_main" and len({(frozenset(x["left"]), frozenset(x["right"])) for x in g}) == 1):  # exact copies are reported once
                out.append(_f("invariants:" + label, sev, "reactions", "%s are %s (%s): %s -> %s" % (
                    ", ".join("#%s %r" % (x["idx"], x["name"]) for x in g), why, pl(g[0]["ck"], g[0]["place"]),
                    " + ".join(sorted(nm(e) for e in k_[0])), " + ".join(sorted(nm(e) for e in k_[1])))))
    # PLAN 8.5: no two steps share an anchor and a place. The same Rhea record twice in one place is one reaction drawn twice (error); a class record
    # (rhea_generic) may legitimately anchor two different substrates, so that is a warning.
    by_anchor = defaultdict(list)
    for s in rx:
        c = _completion(kept, s)
        if _anchor(c) and c.get("rhea_id"):
            by_anchor[(str(c["rhea_id"]), s["ck"])].append((s, _anchor(c)))
    for (rid, ck), g in sorted(by_anchor.items(), key=lambda kv: kv[1][0][0]["id"]):
        if len(g) > 1:
            generic = any(a == "rhea_generic" for _, a in g)
            out.append(_f("invariants:duplicate_step", "warning" if generic else "error", "reactions", "%s are anchored to the same Rhea record %s in the same place (%s)%s" % (
                ", ".join("#%s %r" % (x["idx"], x["name"]) for x, _ in g), rid, pl(ck, g[0][0]["place"]),
                ": a class record, which may stand for two different substrates" if generic else ": one record, one step per place")))
    # the same step in one subcellular place, where one copy's state names a cell type and the other's does not (a refinement, not another place)
    for label, side, sev, why in (("duplicate_step", frozenset, "error", "substrates and products"),
                                  ("duplicate_step_main", main, "warning", "main substrates and products (cofactors ignored)")):
        loose = defaultdict(list)
        for s in rx:
            if not _unplaced(s["ck"]) and s["ck"][0] is not None and side(s["left"]) and side(s["right"]):
                loose[(side(s["left"]), side(s["right"]), s["ck"][0])].append(s)
        for (left, right, _loc), g in sorted(loose.items(), key=lambda kv: kv[1][0]["id"]):
            cks = {x["ck"] for x in g}
            if len(g) > 1 and len(cks) > 1 and any(c[1] is None for c in cks):
                out.append(_f("invariants:" + label, sev, "reactions", "%s are the same %s in the same subcellular place, where one state names a cell type and another does not (%s): %s -> %s" % (
                    ", ".join("#%s %r" % (x["idx"], x["name"]) for x in g), why, " / ".join(sorted({x["place"] for x in g})),
                    " + ".join(sorted(nm(e) for e in left)), " + ".join(sorted(nm(e) for e in right)))))
    tr = [s for s in steps if s["kind"] == "transport"]
    by_move, by_dest = defaultdict(list), defaultdict(list)
    for s in tr:
        by_move[frozenset((m["ent"], m["from"], m["to"]) for m in s["moves"])].append(s)
        by_dest[frozenset((m["ent"], m["to"]) for m in s["moves"])].append(s)
    for g in by_move.values():
        if len(g) > 1 and g[0]["moves"]:
            m = g[0]["moves"][0]
            out.append(_f("invariants:duplicate_step", "error", "transports", "%s move %r from %r to %r" % (
                ", ".join("#%s %r" % (x["idx"], x["name"]) for x in g), nm(m["ent"]), pl(m["from"], m["from_name"]), pl(m["to"], m["to_name"]))))
    for g in by_dest.values():
        if len(g) > 1 and g[0]["moves"] and len({frozenset((m["ent"], m["from"], m["to"]) for m in x["moves"]) for x in g}) > 1:
            m = g[0]["moves"][0]
            out.append(_f("invariants:duplicate_step_main", "warning", "transports", "%s all bring %r into %r" % (
                ", ".join("#%s %r" % (x["idx"], x["name"]) for x in g), nm(m["ent"]), pl(m["to"], m["to_name"]))))
    # transports: two different places, a transporter
    for s in tr:
        for m in s["moves"]:
            if m["from"] == m["to"]:
                out.append(_f("invariants:transport_same_place", "error", "transport #%s %r" % (s["idx"], s["name"]), "%r moves from and to %r" % (nm(m["ent"]), pl(m["from"], m["from_name"]))))
        if not s["trn"]:
            out.append(_f("invariants:transport_without_transporter", "warning", "transport #%s %r" % (s["idx"], s["name"]), "no transporter is attached"))
    # no molecule made in one place and used in another with no transport between them
    made, used, moves = defaultdict(set), defaultdict(set), defaultdict(set)
    where_name: Dict[Tuple[str, Any], str] = {}
    for s in steps:
        if s["kind"] == "reaction":
            for e in s["left"]:
                used[e].add(s["ck"])
            for e in s["right"]:
                made[e].add(s["ck"])
            where_name.update({(e, s["ck"]): s["place"] for e in s["left"] + s["right"]})
        else:
            for m in s["moves"]:  # a transport is the movement itself: its source is where the molecule already is, not a use
                moves[m["ent"]].add((m["from"], m["to"]))
                where_name[(m["ent"], m["from"])], where_name[(m["ent"], m["to"])] = m["from_name"], m["to_name"]
    for e in sorted(set(made) & set(used)):  # only a molecule a reaction makes can be missing from a place
        if _is_cur(ents.get(e, {})):
            continue
        sources = {c for c in made[e] if not _unplaced(c)}
        have = _carried(made[e], moves[e])
        for c in sorted((c for c in used[e] if c not in have and not _unplaced(c)), key=str):
            if sources:
                out.append(_f("invariants:place_gap", "error", "molecule " + nm(e), "used in %r but made only in %s, and no transport brings it" % (
                    where_name[(e, c)], " and ".join(sorted(repr(where_name[(e, x)]) for x in sources)))))
    # every place label is stated, database-backed or marked as a default
    raw_states = [s_ for s_ in _list(kept.get("biological_states")) if isinstance(s_, dict)]  # dm's states are these, in order
    el = _dict(kept.get("element_locations"))
    pool = " ".join([_c(x.get("evidence")) for x in raw_states] + [_c(x.get("evidence")) for v in el.values() for x in _list(v) if isinstance(x, dict)]
                    + [_c(paper_text)]).casefold()
    for s_, d_ in zip(raw_states, dm.get("biological_states", [])):
        place = st.get(d_["key"], {}).get("name", "")
        if place and place != "location not stated" and _place_basis(s_, place, pool) == "unsupported":
            out.append(_f("invariants:place_label", "error", "state %r" % _c(s_.get("name")), "place %r is not stated in the data, not database-backed and not marked as a default" % place))
    if sbml:
        sf = sbml_facts(sbml)
        probs = _sbml_structure(sbml)
        if probs:
            out.append(_f("invariants:sbml_structure", "error", "sbml", "%d reference problems (second reader): %s" % (len(probs), "; ".join(probs[:3]))))
        n_err, why = _libsbml(sbml)
        if n_err is None:
            out.append(_f("invariants:sbml_valid", "info", "sbml", why + ": the SBML is NOT validated (second reader: %d problems)" % len(probs)))
        elif n_err:
            out.append(_f("invariants:sbml_valid", "error", "sbml", "libsbml reports %d errors: %s" % (n_err, why)))
        if sf["has_layout"]:
            for kind, items, label in (("species", sf["species"], "species"), ("reaction", {r["id"]: r for r in sf["reactions"]}, "reactions")):
                miss = sorted(set(items) - sf["glyphs"][kind])
                if miss:
                    out.append(_f("invariants:sbml_layout", "error", "sbml " + label, "%d %s without a layout glyph: %s" % (len(miss), label, ", ".join(miss[:6]))))
            miss = sorted(set(sf["compartments"]) - sf["glyphs"]["compartment"])
            if miss:
                out.append(_f("invariants:sbml_layout", "info", "sbml compartments", "%d compartments without a layout glyph: %s" % (len(miss), ", ".join(miss[:6]))))
        else:
            out.append(_f("invariants:sbml_layout", "error", "sbml", "the SBML has no layout"))
        refs = [x for r in sf["reactions"] for x in r["reactants"] + r["products"]]
        if refs and not any(stated for _, stated in refs):
            out.append(_f("invariants:stoichiometry_not_stated", "warning", "sbml", "stoichiometry is stated for 0 of %d participant references" % len(refs)))
        elif refs and not all(stated for _, stated in refs):
            out.append(_f("invariants:stoichiometry_not_stated", "info", "sbml", "stoichiometry is stated for %d of %d participant references" % (sum(1 for _, s in refs if s), len(refs))))
        # molecule produced and used in different compartments in the SBML itself
        sp = sf["species"]
        made2, used2, moves2 = defaultdict(set), defaultdict(set), defaultdict(set)
        drawn = _drawn_entities(dm, kept)
        ent_of = lambda sid: _species_entity(sp[sid]["name"], sp[sid]["kind"], drawn) or sp[sid]["name"]  # noqa: E731
        for r in sf["reactions"]:
            if r["kind"] == "transport":  # the movement itself: from the reactant's compartment to the product's, not a use
                src = defaultdict(set)
                for sid, _ in r["reactants"]:
                    if sid in sp:
                        src[ent_of(sid)].add(sp[sid]["comp"])
                for sid, _ in r["products"]:
                    if sid in sp:
                        moves2[ent_of(sid)] |= {(a, sp[sid]["comp"]) for a in src.get(ent_of(sid), ())}
                continue
            for items, tab in ((r["reactants"], used2), (r["products"], made2)):
                for sid, _ in items:
                    if sid in sp:
                        tab[ent_of(sid)].add(sp[sid]["comp"])
        for e in sorted(set(made2) & set(used2)):
            if _is_cur(ents.get(e, {})):
                continue
            have2 = _carried(made2[e], moves2[e])
            for c in sorted(used2[e] - have2):
                if made2[e] - {"unspecified location", "location not stated"} and c not in ("unspecified location", "location not stated"):
                    detail = "used in %r but made only in %s, and no transport brings it" % (c, " and ".join(sorted(repr(x) for x in made2[e] if x not in ("unspecified location", "location not stated"))))
                    if not any(f_["where"] == "molecule " + nm(e) and f_["detail"] == detail for f_ in out):  # the model-level finding above already says it
                        out.append(_f("invariants:place_gap", "error", "sbml molecule " + nm(e), detail))
        for r in sf["reactions"]:
            if r["kind"] == "transport" and r["reactants"] and r["products"]:
                a, b = sp.get(r["reactants"][0][0]), sp.get(r["products"][0][0])
                if a and b and a["comp"] == b["comp"]:
                    out.append(_f("invariants:transport_same_place", "error", "sbml " + r["id"], "%r moves from and to %r" % (a["name"], a["comp"])))
    # element balance of every step whose participants all have a formula. PLAN 8.6: a step anchored to a Rhea record (OQ-40) carries the record's
    # coefficients in ``completion.participants``; it is balanced with those, and an imbalance is an error. Any other step states no stoichiometry:
    # every participant counts as 1 and the finding is info.
    by_name = {_k(r.get("name")): r for b, _ in BUCKETS for r in _rows(kept, b)}
    drawn = _drawn_entities(dm, kept)
    for s in rx:
        c = _completion(kept, s)
        anch = _anchor(c)
        coef = {(p.get("side"), _k(_participant_name(kept, s, p))): p.get("coefficient") for p in _list(c.get("participants")) if isinstance(p, dict)} if anch else {}
        off = 0  # participants of the drawn step that the record does not list (stated by the paper only): counted as 1
        sides = []
        for side, key in (("left", "input"), ("right", "output")):
            tot: Dict[str, int] = defaultdict(int)
            ok = bool(s[side])
            for e in s[side]:
                f = _formula(by_name.get(_k(nm(e)), {}))
                if f is None:
                    ok = False
                    break
                names_ = (drawn[e]["names"] | {drawn[e]["own"]}) if e in drawn else {_k(nm(e))}
                n_rec = next((coef[(key, n_)] for n_ in sorted(names_) if (key, n_) in coef), None)
                k_ = n_rec if isinstance(n_rec, int) and not isinstance(n_rec, bool) and n_rec > 0 else 1
                off += 1 if anch and n_rec is None else 0
                for el, n in f.items():
                    tot[el] += n * k_
            sides.append(dict(tot) if ok else None)
        if sides[0] is not None and sides[1] is not None and sides[0] != sides[1]:
            diff = {el: sides[1].get(el, 0) - sides[0].get(el, 0) for el in set(sides[0]) | set(sides[1]) if sides[1].get(el, 0) != sides[0].get(el, 0)}
            if anch:
                held = len(_list(c.get("placeholders_not_added")))
                how = "anchored to %s%s, coefficients from the record%s" % (
                    c.get("rhea_id") or "a Rhea record", " (class record: %d placeholder(s) not added)" % held if anch == "rhea_generic" and held else "",
                    "; %d participant(s) the record does not list counted as 1" % off if off else "")
            else:
                how = "not anchored; no stoichiometry stated: counted as 1"
            out.append(_f("invariants:unbalanced_step", "error" if anch else "info", "reaction #%s %r" % (s["idx"], s["name"]),
                          "elements right minus left: %s (%s)" % (json.dumps(diff, sort_keys=True), how)))
    return out


# ------------------------------------------------------------------------------------------------------------------- score

_PLACE_SYN = {"cytosol": "cytoplasm", "cytosolic": "cytoplasm", "cytoplasmic": "cytoplasm", "intracellular": "cytoplasm", "environment": "extracellular",
              "extracellular space": "extracellular", "mitochondria": "mitochondrial", "mitochondrion": "mitochondrial", "nuclear": "nucleus",
              "peroxisomal": "peroxisome", "lysosomal": "lysosome", "vacuolar": "vacuole", "periplasmic": "periplasm"}
_COMPARTMENTS = {"cytoplasm", "mitochondrial", "nucleus", "extracellular", "peroxisome", "lysosome", "golgi", "endoplasmic", "vacuole", "chloroplast", "plastid", "periplasm"}


def _fold_plural(w: str) -> str:
    """hepatocytes / hepatocyte, cells / cell (a trailing 's' on a word of five letters or more; not -ss, -us, -is: nucleus, mass, axis)."""
    return w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us", "is")) else w


def _place_tokens(v: Any) -> frozenset:
    ws = [_fold_plural(w) for w in re.findall(r"[a-z0-9]+", _c(v).casefold())]
    return frozenset(_PLACE_SYN.get(w, w) for w in ws if w not in ("the", "of", "state", "in", "space"))


_GENERIC_PLACES = {frozenset(), frozenset({"cell"}), frozenset({"whole", "cell"}), frozenset({"location", "unknown"}), frozenset({"unknown"})}


def _place_eq(ref: Any, payload: Any, end: bool = False) -> bool:
    """One SINGLE reference place against one payload place: the reference's words are all in the payload's (a payload place may be more specific,
    never less). A payload place that is the default 'cell', 'whole cell' or unknown matches nothing: it says nothing. A reference 'cell' (the
    generic inside of the cell) is matched by a cytoplasm / cytosol place. ``end``: the end of a transport, where the reference itself says 'cell'
    ("cell -> extracellular space"): a payload 'cell' is then the same place."""
    tr, tp = _place_tokens(ref), _place_tokens(payload)
    if end and tr == tp == {"cell"}:
        return True
    if tp in _GENERIC_PLACES or not tr:
        return False
    if tr == {"cell"}:
        return "cytoplasm" in tp
    return tr <= tp


def _place_conflict(ref: Any, payload: Any) -> bool:
    """The reference place and the payload place name different cell compartments (cytoplasm / mitochondria): each names one and they share none.
    A tissue, a cell type or a region ('glandular trichomes', 'activated hepatic stellate cells', 'pericentral region') says nothing about the
    compartment, so it is never a conflict: only a contradiction is held against a payload step, never a difference in how exact the place is."""
    a, b = _place_tokens(ref) & _COMPARTMENTS, _place_tokens(payload) & _COMPARTMENTS
    return bool(a) and bool(b) and not a & b


def _split_places(text: Any) -> List[str]:
    """A reference place is free text that may name several places ("environment -> cell", "liver and intestine (CES expressed in both)",
    "cytoplasm (biosynthesis); cell membrane and environment (transport)", "whole body: blood"): the single places, parentheses dropped."""
    t = re.sub(r"\([^)]*\)", " ", _c(text))
    return [p for p in (_c(x) for x in re.split(r";|,|:|->|\band\b", t)) if p]


def _place_texts(v: Any) -> List[str]:
    """A reference ``stated.place``: null, one text, or a list of texts (the merged OQ-00b format) as a list of non-empty texts."""
    return [t for t in (_c(x) for x in (v if isinstance(v, (list, tuple)) else [v]) if isinstance(x, str)) if t]


def _effect(v: Any) -> str:
    t = _c(v).casefold()
    # a hyphen after in/de/dis counts only at a word start: inside a compound ("calmodulin-activated", "peptide-repressed") it joins a noun to the verb
    if re.search(r"disinhibit|derepress|\b(?:dis-inhibit|de-repress)", t):  # releasing an inhibition is an activation; "inhibit"/"repress" are substrings of these
        return "activation"
    if re.search(r"inhibit|repress|suppress|block|antagon|down|inactivat|deactivat|\b(?:in|de)-activat", t):  # "inactivates"/"deactivates" contain "activat"; "reactivat" stays activation
        return "inhibition"
    if re.search(r"activat|stimul|induc|promot|enhanc|up-?reg", t):
        return "activation"
    return t or "unspecified"


_QUALIFIER = re.compile(r"(?:mitochondri\w*|cytoplasm\w*|cytosol\w*|nuclear|nucleus|peroxisom\w*|lysosom\w*|microsom\w*|chloroplast\w*|plastidial|soluble|"
                        r"membrane|secreted|precursor|(?:isoform|isozyme|type|class|subunit)\s*\w+|\w+\s+(?:chain|subunit))")  # a comma tail that qualifies a name


def _split_names(t: str) -> List[str]:
    """The names a text lists ("CYP3A4 and CYP3A5", "UGT1A1 / UGT1A9"): split on '/', 'or', 'and' and ','; a fragment that only qualifies a name
    ("..., mitochondrial") is no name of its own and is dropped (it would identify any other 'X, mitochondrial' with this one). A comma between two digits
    is a locant of a chemical name ("Amorpha-4,11-diene synthase"), not a list separator. Only a comma with a digit on BOTH sides is a locant, so
    "CYP3A4,3A5" (no space) is not split either; "CYP3A4, 3A5" is."""
    return [x for x in re.split(r"\s*(?:/|\bor\b|\band\b|(?<!\d),|,(?!\d))\s*", t) if x and not _QUALIFIER.fullmatch(x.casefold())]


def _name_variants(s: Any) -> set:
    t = _c(s)
    out = {_k(t), _k(re.sub(r"\(.*?\)", "", t)), _k(re.sub(r"\s+complex$", "", t, flags=re.I))}
    out |= {_k(x) for x in _split_names(re.sub(r"\(.*?\)", "", t))}
    for m in re.findall(r"\(([^)]+)\)", t):  # an abbreviation, or a list of them: "NOS (nNOS, iNOS, eNOS)"
        out |= ({_k(m)} if not _QUALIFIER.fullmatch(m.strip().casefold()) else set()) | {_k(x) for x in _split_names(m)}  # "E1 (mitochondrial)": a qualifier is no key
    return {x for x in out if x}


_REF_KEYS = {  # what the score reads, and what it knows to be documentation; any other key is a reference problem (nothing is lost silently)
    "top": {"slug", "pathway_place", "molecules", "steps", "secondary_steps", "regulation", "must_not_appear",
            "paper", "organism", "text_limit", "mentioned_not_placed", "not_stated",
            "proteins", "non_proteins", "non_molecules", "notes"},  # read: proteins (aka); documentation: non_proteins, non_molecules, notes, mentioned_not_placed, not_stated
    "step": {"id", "kind", "stated", "complete", "tier", "quote", "quotes_extra", "notes", "stated_implied", "lumped_group", "complete_alt",
             "implied", "complete_parts", "basis"},  # read: implied, complete_parts, lumped_group; documentation: basis, notes, quotes_extra
    "stated": {"in", "out", "enzymes", "transporters", "place", "reversible", "cofactors", "cargo", "molecules", "stoichiometry"},
    "regulation": {"regulator", "target", "target_step", "effect", "tier", "quote", "note", "quotes_extra"},
    "implied": {"in", "out", "enzymes"},
    "protein": {"name", "role", "aka"},
}
_REF_NOT_SCORED = {"stoichiometry", "complete_alt", "stated_implied"}  # known, read by nobody yet (PLAN 8.1 stoichiometry); `lumped_group` is read


def _reference_key_problems(reference: dict, rsteps: List[dict]) -> List[Dict[str, str]]:
    """Every key of the reference the score does not read and does not know as documentation, as a reference problem."""
    out: List[Dict[str, str]] = []

    def check(where: str, d: dict, known: set) -> None:
        for k in sorted(set(d) - known):
            out.append({"step": where, "field": k, "name": "", "problem": "key not read by the score"})

    check("(top level)", reference, _REF_KEYS["top"])
    for n_, s in enumerate(rsteps):
        sid = s.get("id") or "step %d" % (n_ + 1)
        check(sid, s, _REF_KEYS["step"] | {"_group"})
        check(sid, _dict(s.get("stated")), _REF_KEYS["stated"])
        check(sid, _dict(s.get("implied")), _REF_KEYS["implied"])
    for i, r in enumerate(_list(reference.get("regulation"))):
        if isinstance(r, dict):
            check("regulation %d" % i, r, _REF_KEYS["regulation"])
    for i, p in enumerate(_list(reference.get("proteins"))):
        if isinstance(p, dict):
            check("proteins %d" % i, p, _REF_KEYS["protein"])
    return out


def _as_list(v: Any) -> list:
    """A reference field that may be one string or a list (a string is one item, never read character by character)."""
    return [v] if isinstance(v, str) else [x for x in v if isinstance(x, str)] if isinstance(v, (list, tuple)) else []


def _fold_pp(keys: Iterable[str]) -> set:
    """A folded name and its IUPAC twin: 'dimethylallyl pyrophosphate' and 'dimethylallyl diphosphate' are one molecule."""
    return {k for x in keys for k in (x, x.replace("pyrophosphate", "diphosphate"))}


class _Mols:
    """Reference molecules: identified by ChEBI id first, then by the folded name or an `aka`."""

    def __init__(self, molecules: List[dict]):
        self.m: List[dict] = []
        for x in molecules:
            if isinstance(x, dict) and x.get("name"):
                self.add(x["name"], _as_list(x.get("chebi")), _as_list(x.get("aka")))

    def find(self, names_: Iterable[str], chebi: Iterable[str] = ()) -> Optional[int]:
        ch = {_chebi(c) for c in chebi} - {""}
        for i, m in enumerate(self.m):
            if ch & m["chebi"]:
                return i
        ks = _fold_pp({_k(n) for n in names_}) - {""}
        for i, m in enumerate(self.m):
            if ks & m["keys"]:
                return i
        return None

    def resolve(self, name: str) -> Optional[int]:
        """The reference molecule a stated name (the paper's phrasing, e.g. 'isopentenyl pyrophosphate (IPP)') is, through every variant of the
        name against the molecules' names and aka lists; None when it is none of them. Never adds a molecule."""
        ks = _fold_pp(_name_variants(name))
        for i, m in enumerate(self.m):
            if ks & m["keys"]:
                return i
        return None

    def add(self, name: str, chebi: Iterable[str] = (), aka: Iterable[str] = ()) -> int:
        i = self.find([name, *aka], chebi)
        keys = _fold_pp({_k(x) for x in [name, *aka]}) - {""}
        ch ={_chebi(c) for c in chebi} - {""}
        if i is None:
            self.m.append({"name": name, "keys": keys, "chebi": ch})
            return len(self.m) - 1
        self.m[i]["keys"] |= keys
        self.m[i]["chebi"] |= ch
        return i


def _ratio(found: int, total: int) -> Optional[float]:
    return round(100.0 * found / total, 1) if total else None


def score(payload: dict, reference: Optional[dict], displayed_names: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """The payload against a reference answer (``docs/output_quality/reference/<slug>.json``). Tier 1: what the paper states (recall and
    wrong items for main participants, enzymes, transporters, places, regulation). Tier 2: completion, per reference step. Plus
    ``must_not_appear``. Molecules are matched by ChEBI id first, then by the reference's name and aka lists. ``reference=None``: skipped.

    The reference format read (OQ-00b merged): ``stated`` is what the paper says; ``implied`` is what it only implies (a payload molecule or
    enzyme listed there is neither a recall target nor a wrong addition, and it may identify the step); ``complete`` is one database record,
    ``complete_parts`` several (their union is the step's completion: a molecule one part makes and another uses is an intermediate and
    belongs to neither side); ``proteins[].aka`` are more names for an enzyme, transporter or regulator; ``target_step`` and ``stated.place``
    may be a list. The older shapes (string ``target_step``, ``secondary_steps``, ``lumped_group``) are still read."""
    if not reference:
        return {"available": False, "skipped": "no reference file"}
    from t2pw.vision.drawing_model import from_payload
    dm, _rep = from_payload(payload, "pathway")
    ents, steps, st = _ent(dm), _model_steps(dm), _states(dm)
    drawn = _drawn_entities(dm, payload)
    mols = _Mols(_list(reference.get("molecules")))
    # the steps: `steps` and the paper-stated `secondary_steps` (kept apart by `_group`, their own `tier` kept)
    rsteps = [s for s in _list(reference.get("steps")) if isinstance(s, dict)] \
        + [dict(s, _group="secondary_steps") for s in _list(reference.get("secondary_steps")) if isinstance(s, dict)]
    stated_ix: List[Dict[str, Any]] = []  # per reference step: stated / implied in / out, the complete record's in / out, as molecule indexes
    problems: List[Dict[str, str]] = []  # reference defects, named here and never scored: stated names that are no entry of ``molecules``, keys the score does not read
    problems += _reference_key_problems(reference, rsteps)
    bad_steps: set = set()  # steps with a stated name that resolved to nothing
    unres: Dict[str, set] = defaultdict(set)  # per step: the folded variants of every name that resolved to nothing (a payload molecule of that name is not scored either)
    sids = [s.get("id") or "step %d" % (n_ + 1) for n_, s in enumerate(rsteps)]
    prot_keys: Dict[str, set] = {}  # a protein's folded name -> its own variants and those of every `proteins[].aka` (compared case-insensitively: the keys are folded)
    for p in _list(reference.get("proteins")):
        if isinstance(p, dict) and isinstance(p.get("name"), str):
            prot_keys.setdefault(_k(p["name"]), set()).update({x for a in _as_list(p.get("aka")) for x in _name_variants(a) if not x.isdigit()})

    def pkeys(name: Any) -> set:
        """Every folded name a reference protein answers to: the name's variants and its aka."""
        return _name_variants(name) | prot_keys.get(_k(name), set())

    def stated_mol(sid: str, field: str, n: Any) -> Optional[int]:
        if not isinstance(n, str) or not n.strip():
            return None
        i = mols.resolve(n)
        if i is None:
            problems.append({"step": sid, "field": field, "name": n, "problem": "matches no name or aka of any entry of `molecules`"})
            bad_steps.add(sid)
            unres[sid] |= _fold_pp(_name_variants(n))
        return i

    def side_ix(rec: dict, field: str) -> set:
        return {mols.add(e["name"], _as_list(e.get("chebi"))) for e in _list(rec.get(field)) if isinstance(e, dict) and e.get("name")}

    for sid, s in zip(sids, rsteps):
        stt, comp, imp = _dict(s.get("stated")), _dict(s.get("complete")), _dict(s.get("implied"))
        ix: Dict[str, Any] = {"in": set(), "out": set(), "cin": set(), "cout": set(), "cof": set(), "iin": set(), "iout": set(), "call": set()}
        for field in ("in", "out"):
            ix[field] |= {i for i in (stated_mol(sid, field, n) for n in _list(stt.get(field))) if i is not None}
            ix["i" + field] |= {i for i in (stated_mol(sid, "implied." + field, n) for n in _list(imp.get(field))) if i is not None}  # only implied by the paper
        ix["cof"] |= {i for i in (stated_mol(sid, "cofactors", n) for n in _list(stt.get("cofactors"))) if i is not None}  # stated by the paper, on no side
        for n in _list(stt.get("cargo")) + _list(stt.get("molecules")):
            i = stated_mol(sid, "cargo", n)
            if i is not None:
                ix["in"].add(i)
                ix["out"].add(i)
        # the completion: one record (`complete`), and/or several (`complete_parts`: one step the paper states, more than one Rhea record to cover it)
        recs = [r for r in [comp] + [p for p in _list(s.get("complete_parts")) if isinstance(p, dict)] if _list(r.get("in")) or _list(r.get("out"))]
        rin, rout = [side_ix(r, "in") for r in recs], [side_ix(r, "out") for r in recs]
        used, made = set().union(*rin), set().union(*rout)
        ix["cin"], ix["cout"], ix["call"] = (used - made, made - used, used | made) if len(recs) > 1 else (used, made, used | made)
        ix["sources"] = [str(r.get("source") or "") for r in recs] or [str(comp.get("source") or "")]
        stated_ix.append(ix)

    def mol_of(ent: str) -> Any:
        """The reference molecule a drawn entity is (by ChEBI id, then by name or raw name), else ('?', name): not in the reference."""
        rec = ents.get(ent) or {}
        row = _by_pointer(payload, rec.get("pointer")) or {}
        chebi = _row_chebi(row) | ({_chebi(rec.get("chebi_id")), _chebi(_dict(rec.get("mapped_ids")).get("chebi"))} - {""})
        i = mols.find([rec.get("name", ""), row.get("raw_name") or ""], chebi)
        return i if i is not None else ("?", _k(rec.get("name")) or ent)

    def aliases(ent: str) -> set:
        """Every folded name the drawn entity answers to: its rows' names, and for a complex the names of its component rows (the paper names the gene,
        the drawing shows the complex under its database name)."""
        if ent not in drawn:
            return set()
        out = set(drawn[ent]["names"]) | _name_variants(drawn[ent]["name"])
        rec = ents.get(ent) or {}
        for p in _rec_pointers(rec):
            row = _by_pointer(payload, p) or {}
            for c in _list(row.get("components")):
                if not isinstance(c, dict):
                    continue
                cn = [c.get("name"), c.get("gene_name"), _dict(c.get("mapped_ids")).get("gene_name")]
                for prow in _rows(payload, "proteins"):  # the component's own protein row, when the payload has one
                    if _k(prow.get("name")) in {_k(x) for x in cn if x}:
                        cn += _alias_names(prow) + _carried_names(prow)
                for x in cn:
                    if isinstance(x, str) and x.strip():
                        out |= _name_variants(x)
        return out

    enz_cache: Dict[str, set] = {}

    def enz_keys(ents_: Iterable[str]) -> set:
        """Every folded name the drawn enzymes / transporters of a step answer to."""
        out_: set = set()
        for e in ents_:
            if e not in enz_cache:
                enz_cache[e] = aliases(e)
            out_ |= enz_cache[e]
        return out_

    psteps = []
    for s in steps:
        if s["kind"] == "reaction":
            left, right = {mol_of(e) for e in s["left"]}, {mol_of(e) for e in s["right"]}
            psteps.append({"kind": "reaction", "idx": s["idx"], "name": s["name"], "left": left, "right": right, "enz": s["enz"], "trn": [],
                           "place": s["place"], "ck": s["ck"], "dirn": s["direction"], "who": s["enz"]})
        else:
            cargo = {mol_of(m["ent"]) for m in s["moves"]}
            places = sorted({m["from_name"] for m in s["moves"]} | {m["to_name"] for m in s["moves"]})
            psteps.append({"kind": "transport", "idx": s["idx"], "name": s["name"], "left": cargo, "right": cargo, "enz": [], "trn": s["trn"], "place": " > ".join(places), "ck": None,
                           "moves": [(mol_of(m["ent"]), m["from_name"], m["to_name"]) for m in s["moves"]], "who": s["trn"]})
    pmols = {m for p in psteps for m in p["left"] | p["right"]}
    name_of = lambda m: (mols.m[m]["name"] if isinstance(m, int) else m[1])  # noqa: E731

    # the places of every reference step: a fragment that holds a step id or an enzyme name is a note, not a place (named, and left out)
    enz_names = {n for s in rsteps for d in ("stated", "implied") for f in ("enzymes", "transporters") for n in _as_list(_dict(s.get(d)).get(f))} \
        | {p["name"] for p in _list(reference.get("proteins")) if isinstance(p, dict) and isinstance(p.get("name"), str)}
    id_rx = [re.compile(r"(?<![A-Za-z0-9])%s(?![A-Za-z0-9])" % re.escape(str(i))) for i in sorted(set(sids))]
    name_rx = [re.compile(r"(?<![a-z0-9])%s(?![a-z0-9])" % re.escape(n.casefold())) for n in sorted(enz_names) if len(n) >= 3]

    def not_a_place(frag: str) -> bool:
        return any(r.search(frag) for r in id_rx) or any(r.search(frag.casefold()) for r in name_rx)

    step_places: Dict[str, List[str]] = {}
    for sid, s in zip(sids, rsteps):
        step_places[sid] = []
        for t in _place_texts(_dict(s.get("stated")).get("place")):
            for frag in _split_places(t):
                if not_a_place(frag):
                    problems.append({"step": sid, "field": "place", "name": frag, "problem": "place text names a step id or an enzyme: not a place (left out of the places)"})
                else:
                    step_places[sid].append(frag)

    # ---- tier 1
    neutral_all = set().union(*unres.values()) if unres else set()  # a payload molecule named by a stated name the reference cannot resolve is the reference's defect, not the payload's

    def is_neutral(m: Any, names_: set) -> bool:
        return isinstance(m, tuple) and m[1] in names_

    r_main = {m for ix in stated_ix for m in ix["in"] | ix["out"] | ix["cof"]}
    r_any = r_main | {m for ix in stated_ix for m in ix["cin"] | ix["cout"] | ix["call"] | ix["iin"] | ix["iout"]}
    t1: Dict[str, Any] = {}
    found = sorted(name_of(m) for m in r_main & pmols)
    t1["participants"] = {"total": len(r_main), "found": len(found), "recall_pct": _ratio(len(found), len(r_main)),
                          "missing": sorted(name_of(m) for m in r_main - pmols),
                          "wrong": sorted(name_of(m) for m in pmols - r_any if not is_neutral(m, neutral_all))}
    for cat, field, side in (("enzymes", "enzymes", "enz"), ("transporters", "transporters", "trn")):
        ref_n = sorted({n for s in rsteps for n in _list(_dict(s.get("stated")).get(field)) if isinstance(n, str)})
        imp_n = sorted({n for s in rsteps for n in _list(_dict(s.get("implied")).get(field)) if isinstance(n, str)})  # implied: no recall target, no wrong item
        pay = {e for p in psteps for e in p[side]}
        pay_keys = {e: aliases(e) for e in pay}
        got = [n for n in ref_n if any(pkeys(n) & v for v in pay_keys.values())]
        ref_keys = {n: pkeys(n) for n in ref_n + imp_n}
        t1[cat] = {"total": len(ref_n), "found": len(got), "recall_pct": _ratio(len(got), len(ref_n)), "missing": sorted(set(ref_n) - set(got)),
                   "wrong": sorted(ents[e]["name"] for e, v in pay_keys.items() if not any(v & rk for rk in ref_keys.values()))}  # a reference that lists none makes every one wrong
    rp = _dict(reference.get("pathway_place"))
    pw_places = [f for t in _place_texts(rp.get("value")) for f in _split_places(t) if not not_a_place(f)] if rp.get("basis") in ("stated", "implied by organism") else []
    ref_places = sorted({f for sid in sids for f in step_places[sid]} | set(pw_places))  # single places: "environment -> cell" is two
    pay_places = sorted({n for p in psteps for n in ([p["place"]] if p["kind"] == "reaction" else p["place"].split(" > ")) if n and n != "location not stated"})
    got_pl = [r for r in ref_places if any(_place_eq(r, p) for p in pay_places)]
    t1["places"] = {"total": len(ref_places), "found": len(got_pl), "recall_pct": _ratio(len(got_pl), len(ref_places)), "missing": sorted(set(ref_places) - set(got_pl)),
                    "wrong": sorted(p for p in pay_places if not any(_place_eq(r, p) for r in ref_places))}
    regs = [r for r in _list(reference.get("regulation")) if isinstance(r, dict)]
    step_enz = {sid: {v for d in ("stated", "implied") for n in _list(_dict(s.get(d)).get("enzymes")) if isinstance(n, str) for v in pkeys(n)} for sid, s in zip(sids, rsteps)}
    pregs = []
    for it in dm["processes"]["interactions"]:
        a, b = _ref(it["left"]), _ref(it["right"])
        pregs.append({"a": aliases(a), "b": aliases(b), "effect": _effect(it.get("interaction_type")), "label": "%s -> %s" % (nm_(ents, a), nm_(ents, b))})
    got_rg, eff_wrong, hit = [], [], set()
    for r in regs:
        ka = pkeys(r.get("regulator"))
        kb = pkeys(r.get("target")).union(*[step_enz.get(t, set()) for t in _as_list(r.get("target_step"))])  # the target is the text, or the enzymes of the step(s) it names
        found_link = False
        for i, p in enumerate(pregs):  # every drawn link that matches counts (CYP3A is CYP3A4 and CYP3A5)
            if ka & p["a"] and kb & p["b"]:
                hit.add(i)
                found_link = True
                if _effect(r.get("effect")) != p["effect"]:
                    eff_wrong.append("%s -> %s: reference %s, payload %s" % (r.get("regulator"), p["label"].split(" -> ")[-1], _effect(r.get("effect")), p["effect"]))
        if found_link:
            got_rg.append(r)
    t1["regulation"] = {"total": len(regs), "found": len(got_rg), "recall_pct": _ratio(len(got_rg), len(regs)),
                        "missing": sorted("%s -> %s" % (r.get("regulator"), r.get("target")) for r in regs if r not in got_rg),
                        "wrong": sorted(p["label"] for i, p in enumerate(pregs) if i not in hit), "effect_wrong": sorted(eff_wrong)}

    # ---- tier 2: completion, per reference step
    out_steps, wrongly = [], []
    # Statuses, best first. equals: the reference equation (a generic record: the stated molecules plus the concrete ones it adds). not_anchored: the step
    # adds nothing and says so (reaction ``completion.source`` "none"), or the reference has no usable completion for it. incomplete: the step adds nothing,
    # does not say so, and the reference has a completion. partial: adds some of the right ones. wrong: adds a participant neither stated nor in the record.
    # missing: no payload step has the chemistry AND the stated enzyme and place (a step with the chemistry but another stated enzyme or place is named under
    # ``rejected``; one that no reference step accounts for is a wrong item of tier 1, ``step_fit``).
    rank = {"equals": 0, "not_anchored": 1, "partial": 2, "incomplete": 3, "wrong": 4, "missing": 5}
    rx_rows = _procs(payload, "reactions")

    def says_not_anchored(p: dict) -> bool:
        row = rx_rows[p["idx"]] if p["kind"] == "reaction" and isinstance(p["idx"], int) and p["idx"] < len(rx_rows) else {}
        c = _dict(row).get("completion")
        return isinstance(c, dict) and re.sub(r"[\s_-]+", "", str(c.get("source", "")).casefold()) in ("none", "notanchored")

    group_mols: Dict[str, set] = {}  # lumped_group -> every molecule stated or recorded by any member step (one paper sentence, split in the reference)
    for s, ix in zip(rsteps, stated_ix):
        if s.get("lumped_group"):
            group_mols.setdefault(str(s["lumped_group"]), set()).update(*[v for v in ix.values() if isinstance(v, set)])

    def non_currency(side: set) -> set:
        return {m for m in side if isinstance(m, int) and not any(is_currency(mols.m[m]["name"], c) for c in mols.m[m]["chebi"] or [None])}

    def flows_of(p: dict, rev: bool, drop: frozenset = frozenset()) -> list:
        """The (substrates, products) readings of a payload reaction, with the molecules of ``drop`` left out."""
        lf, rt = p["left"] - drop, p["right"] - drop
        fl = [(lf, rt)] if p["dirn"] == ">" else [(rt, lf)] if p["dirn"] == "<" else [(lf, rt), (rt, lf)]
        return fl + [fl[0][::-1]] if rev and len(fl) == 1 else fl

    def plan(s: dict, ix: dict) -> dict:
        """What identifies a reference step in the payload: its candidate payload steps (substrates on the stated ``in``, products on the stated ``out``)."""
        stt, imp = _dict(s.get("stated")), _dict(s.get("implied"))
        s_in, s_out = ix["in"] | ix["iin"], ix["out"] | ix["iout"]  # stated or implied: what identifies the step
        cin_nc, cout_nc = non_currency(ix["cin"]), non_currency(ix["cout"])
        is_tr = s.get("kind") == "transport"
        rev = stt.get("reversible") is True
        ends = None  # the stated from -> to places of a transport
        if is_tr:
            arrows = [re.split(r"->", re.sub(r"\([^)]*\)", " ", t)) for t in _place_texts(stt.get("place")) if "->" in t]
            ends = [[_split_places(a[0]), _split_places(a[1])] for a in arrows if len(a) == 2] or None
        want = {k for f in ("transporters" if is_tr else "enzymes",) for d in (stt, imp) for n in _list(d.get(f)) if isinstance(n, str) for k in pkeys(n)}
        cands = []  # (payload step, the side that is the substrates, the side that is the products)
        said: set = set()  # (kind, idx) of the candidates whose chemistry matches the stated or implied sides
        for p in psteps:
            if p["kind"] != ("transport" if is_tr else "reaction"):
                continue
            if is_tr:  # the cargo moves, from the stated place to the stated place (an export is not an import)
                if any(m in ix["in"] and (not ends or any(any(_place_eq(r, f, True) for r in e0) and any(_place_eq(r, t, True) for r in e1) for e0, e1 in ends))
                       for m, f, t in p["moves"]):
                    cands.append((p, p["left"], p["right"]))
                    said.add((p["kind"], p["idx"]))
                continue
            flows = flows_of(p, rev)  # (a stated-reversible step is read both ways)
            for a, b in flows:  # substrates on the stated `in`, products on the stated `out`: the reverse of a step is another step
                if (a & s_in and b & s_out) or (a & cin_nc and b & cout_nc):  # the stated sides, or the record's own sides on a non-currency molecule
                    cands.append((p, a, b))
                    break
            if any(a & s_in and b & s_out for a, b in flows):
                said.add((p["kind"], p["idx"]))  # found through the stated sides: only these may count as answering the step (not the loose record match)
        return {"cands": cands, "want": want, "is_tr": is_tr, "s_in": s_in, "s_out": s_out, "said": said, "rev": rev}

    plans = {sid: plan(s, ix) for sid, s, ix in zip(sids, rsteps, stated_ix)}
    pby = {(q["kind"], q["idx"]): q for q in psteps}

    def contradiction(sid: str, s: dict, p: dict) -> List[str]:
        """Why reference step ``sid`` refuses payload step ``p``: a contradiction, never an absence (a step that names no enzyme, or sits in no stated place
        ('cell', unknown), is not contradicted)."""
        want, is_tr = plans[sid]["want"], plans[sid]["is_tr"]
        why, have = [], enz_keys(p["who"])
        if want and have and not want & have:
            why.append("enzyme: the payload step names %s, the reference %s" % (" / ".join(sorted(ents[e]["name"] for e in p["who"])),
                                                                                " / ".join(_list(_dict(s.get("stated")).get("transporters" if is_tr else "enzymes")))))
        if not is_tr and step_places[sid] and all(_place_conflict(r, p["place"]) for r in step_places[sid]):
            why.append("place: the payload step is in %r, the reference says %s" % (p["place"], " / ".join(map(repr, step_places[sid]))))
        return why

    # one payload step that answers several reference steps is a lumped step (the paper's sentence, split in the reference): the molecules of every
    # reference step it answers are expected on it, not additions. A reference step answers a payload step only if it does not refuse it (the same
    # contradiction tests as the loop below): a step that refuses it must not excuse its products there, or a sibling's product added to the wrong
    # branch of a branch point is reported nowhere (accepted and excused by its own step, refused by the sibling).
    # ponytail: a payload step that names no enzyme and sits in no contradicting place still answers both siblings (genuinely ambiguous).
    # A molecule never excuses itself: on a step that names an enzyme, a sibling excuses molecule m only through evidence that is not m (the step still
    # reads as that sibling's with m left out; or, by the enzyme, another molecule of the sibling on the step), else a wrong addition would be its own
    # link to the sibling that makes it and be reported nowhere.
    answers: Dict[Tuple[str, Any], set] = defaultdict(set)
    by_enzyme: Dict[Tuple[str, Any], set] = defaultdict(set)
    for sid, s, ix in zip(sids, rsteps, stated_ix):
        for k in plans[sid]["said"]:  # not the loose record-cofactor match: two steps sharing a cofactor pair would excuse each other's products
            if not contradiction(sid, s, pby[k]):
                answers[k].add(sid)
        for p in psteps:  # ... or that names the reference step's enzyme and one of its molecules ('ASS1 and ASL' for the step of ASL)
            if p["kind"] == "reaction" and plans[sid]["want"] & enz_keys(p["who"]) and (p["left"] | p["right"]) & (ix["in"] | ix["out"] | ix["iin"] | ix["iout"]) \
                    and not contradiction(sid, s, p):
                by_enzyme[(p["kind"], p["idx"])].add(sid)
    ix_of = dict(zip(sids, stated_ix))

    def lumped_with(p: dict, sid: str) -> set:
        """The molecules of ``p`` that a sibling reference step of ``sid`` expects there (never through the molecule itself)."""
        k, pm, out_ = (p["kind"], p["idx"]), p["left"] | p["right"], set()
        for o in answers[k] - {sid}:
            io = ix_of[o]
            theirs = set().union(*[v for v in io.values() if isinstance(v, set)]) & pm
            if p["kind"] != "reaction" or not enz_keys(p["who"]):  # ponytail: a step naming no enzyme stays ambiguous (the residual below)
                out_ |= theirs
            else:
                out_ |= {m for m in theirs if any(x & plans[o]["s_in"] and y & plans[o]["s_out"] for x, y in flows_of(p, plans[o]["rev"], frozenset({m})))}
        for o in by_enzyme[k] - {sid}:
            if not (plans[o]["want"] & enz_keys(p["who"])) - plans[sid]["want"]:
                continue  # the enzyme o is reached by is one the accepting step claims too: a branch point or consecutive steps of one enzyme, no lump
            io = ix_of[o]
            ev =pm & (io["in"] | io["out"] | io["iin"] | io["iout"])
            out_ |= {m for m in set().union(*[v for v in io.values() if isinstance(v, set)]) & pm if ev - {m}}
        return out_

    accepted: set = set()  # (kind, payload index) of every payload step some reference step accepted
    rejected: Dict[Tuple[str, Any], List[str]] = defaultdict(list)  # ... and of those that had a reference step's chemistry but not its enzyme or place
    for sid, s, ix in zip(sids, rsteps, stated_ix):
        stt = _dict(s.get("stated"))
        complete, lumped = ix["call"], group_mols.get(str(s.get("lumped_group")), set())
        tier = s.get("tier") or ("secondary" if s.get("_group") else None)
        csource = " + ".join(x for x in ix["sources"] if x) if len(ix["sources"]) > 1 else _dict(s.get("complete")).get("source")
        s_in, s_out = ix["in"] | ix["iin"], ix["out"] | ix["iout"]
        if sid in bad_steps and not (s_in and s_out):  # a stated name resolved to nothing: a reference problem, named, not scored
            out_steps.append({"id": sid, "status": "reference_problem", "tier": tier, "complete_source": csource, "matches": []})
            continue
        usable = bool(complete) and not any(x.casefold().startswith("unverified") for x in ix["sources"])
        generic = any("generic" in x.casefold() for x in ix["sources"])  # a generic record lists only the concrete molecules it adds (OQ-00b brief), not the stated ones
        stated = ix["in"] | ix["out"] | ix["cof"] | ix["iin"] | ix["iout"]
        pl = plans[sid]
        cands, want, is_tr = pl["cands"], pl["want"], pl["is_tr"]
        results, refused = [], []
        for p, pa, pb in cands:
            why = contradiction(sid, s, p)
            label = "#%s %s" % (p["idx"], p["name"])
            if why:
                refused.append({"payload_step": label, "reason": "; ".join(why)})
                rejected[(p["kind"], p["idx"])].append("%s: %s" % (sid, "; ".join(why)))
                continue
            accepted.add((p["kind"], p["idx"]))
            pm = p["left"] | p["right"]
            also = lumped | lumped_with(p, sid)
            known = stated | {m for m in pm if is_neutral(m, unres[sid])}  # a payload molecule the reference could not resolve is not accused
            extras = sorted(name_of(m) for m in pm - known - complete - also)  # a molecule of any member of the lumped group is not an addition
            if usable and ((generic and pm == known | complete) or (not generic and pa == ix["cin"] and pb == ix["cout"])) or (not usable and pm == known):
                status = "equals"
            elif extras:
                status = "wrong"
            elif (pm - known) & complete:  # adds some of the record's own participants
                status = "partial"
            else:
                status = "not_anchored" if (not usable or says_not_anchored(p)) else "incomplete"
            results.append({"payload_step": label, "status": status, "added_wrong": extras})
            wrongly += [{"reference_step": sid, "payload_step": label, "participant": x} for x in extras]
        best = min((r["status"] for r in results), key=lambda x: rank[x]) if results else "missing"
        out_steps.append(dict({"id": sid, "status": best, "tier": tier, "complete_source": csource, "matches": results}, **({"rejected": refused} if refused else {})))
    # a payload step that has the chemistry of a reference step, not its stated enzyme or place, and that no reference step accepts: a wrong item of tier 1
    t1["step_fit"] = {"total": 0, "found": 0, "recall_pct": None, "missing": [],
                      "wrong": sorted("#%s (%s): %s" % (k[1], k[0], " | ".join(v)) for k, v in rejected.items() if k not in accepted)}
    cnt = Counter(x["status"] for x in out_steps)
    not_scored = sorted("%s (%d)" % (k, n) for k, n in Counter(k for s in rsteps for k in list(s) + list(_dict(s.get("stated"))) if k in _REF_NOT_SCORED).items())
    # ---- must_not_appear
    shown = {_c(r.get("name")) for b, _ in BUCKETS for r in _rows(payload, b)} | {_c(s.get("name")) for s in _list(payload.get("biological_states")) if isinstance(s, dict)}
    shown |= {_c(p.get("name")) for k in ("reactions", "transports", "interactions") for p in _procs(payload, k) if isinstance(p, dict)}
    shown |= {_c(x) for x in (displayed_names or [])}
    hits = []
    for term in sorted({_c(t) for t in _list(reference.get("must_not_appear")) if _c(t)}):
        rx_ = re.compile(r"(?<![a-z0-9])%s(?![a-z0-9])" % re.escape(term.casefold()))
        where = sorted(n for n in shown if n and rx_.search(n.casefold()))
        if where:
            hits.append({"term": term, "shown_as": where[:5]})
    return {"available": True, "slug": reference.get("slug"), "stated": t1,
            "completion": {"steps": out_steps, "counts": {k: cnt.get(k, 0) for k in (*rank, "reference_problem")}, "wrongly_added": wrongly},
            "must_not_appear": {"hits": hits}, "reference_problems": problems, "reference_not_scored": not_scored,
            "totals": {"reference_problems": len(problems), "stated_recall_pct": _ratio(sum(v["found"] for v in t1.values()), sum(v["total"] for v in t1.values())),
                       "stated_wrong": sum(len(v["wrong"]) + len(v.get("effect_wrong", [])) for v in t1.values()),
                       "completion_ok": cnt.get("equals", 0) + cnt.get("not_anchored", 0), "completion_steps": len(out_steps) - cnt.get("reference_problem", 0),
                       "wrongly_added": len(wrongly), "must_not_hits": len(hits)}}


def nm_(ents: Dict[str, dict], e: str) -> str:
    return ents[e]["name"] if e in ents else e


def load_reference(tree: Any, slug: str) -> Optional[dict]:
    """The reference answer of a pathway in ``<tree>/docs/output_quality/reference/<slug>.json``, or None when there is none."""
    p = Path(tree) / "docs" / "output_quality" / "reference" / ("%s.json" % slug)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _state_places(kept: dict) -> Dict[str, Tuple[str, str]]:
    """folded state name or alias -> (the place the state states, its cell type). The place is the subcellular location; when that is only "cell"
    (liver, blood, bile or a cell line say nothing finer there), the cell type, else the tissue (OQ-76)."""
    out: Dict[str, Tuple[str, str]] = {}
    for s in _list(kept.get("biological_states")):
        if isinstance(s, dict) and (_c(s.get("subcellular_location")) or _c(s.get("cell_type")) or _c(s.get("tissue"))):
            pl = _c(s.get("subcellular_location"))
            if _place_tokens(pl) in _GENERIC_PLACES:
                pl = _c(s.get("cell_type")) or _c(s.get("tissue")) or pl
            for n in [s.get("name"), *_list(s.get("aliases"))]:
                out.setdefault(_k(n), (pl, _c(s.get("cell_type"))))
    return out


def _paper_stated(row: dict) -> bool:
    """A location row the paper states: no gap-resolver stage, no pipeline estimate, no inferred state merge."""
    return not (any(isinstance(ln, dict) and ln.get("stage") == "gap_resolution" for ln in _list(row.get("provenance_lineage")))
                or _c(row.get("compartment_source")) in ("neighbour_estimate", "llm_estimate", "estimated", "organism_default") or row.get("state_merges"))


def _located(kept: dict, states: Dict[str, Tuple[str, str]], firm_only: bool) -> Dict[str, set]:
    """folded protein / complex / entity name -> {(place, cell type)} of its element_locations rows (the gap resolver's default is no evidence;
    ``firm_only`` also drops every gap-made, estimated or merged row)."""
    where: Dict[str, set] = defaultdict(set)
    for rows in _dict(kept.get("element_locations")).values():
        for row in _list(rows):
            if not isinstance(row, dict):
                continue
            if firm_only and not _paper_stated(row):
                continue
            if any(ln.get("stage") == "gap_resolution" and ln.get("support") == "unsupported" for ln in _list(row.get("provenance_lineage")) if isinstance(ln, dict)):
                continue  # the gap resolver's default is no evidence
            nm_ = next((row[k] for k in ("protein", "protein_complex", "entity", "compound", "nucleic_acid", "element_collection") if _c(row.get(k))), None)
            pl = states.get(_k(row.get("biological_state")))
            if nm_ is not None and pl:
                where[_k(nm_)].add(pl)
    return where


def _members(kept: dict, name: Any) -> List[str]:
    """The component names of the protein complex called ``name``."""
    return [_c(c.get("name")) for r in _list(_dict(kept.get("entities")).get("protein_complexes")) if isinstance(r, dict) and _k(r.get("name")) == _k(name)
            for c in _list(r.get("components")) if isinstance(c, dict) and _c(c.get("name"))]


def _in_place(want: Any, got: Any) -> bool:
    """The SBML place ``got`` is the place the payload names (``want``): the same key, or every word of the payload's place is in the SBML's (the
    SBML adds a cell type or an organism); not the other way round."""
    return _place_key(want) == _place_key(got) or (bool(_place_tokens(want)) and _place_tokens(want) <= _place_tokens(got))


def transporter_places(kept: dict, sbml: Optional[str]) -> List[Dict[str, str]]:
    """OQ-50 rounds 5 and 7: where the SBML writes a transporter, read from the payload and the SBML (the SBO:0000013 modifier of t_<n>), not from the
    drawing model (drawing_vs_sbml maps transporters to "*"). The places the payload locates it in are its own rows, the transport's own state for it,
    else, for a complex, the rows of its members. One such place: the SBML writes that place. Several places in one cell type: the SBML does not
    write "location not stated"."""
    if not sbml:
        return []
    sf = sbml_facts(sbml)
    states = _state_places(kept)
    where = _located(kept, states, False)
    out: List[Dict[str, str]] = []
    by_idx = {r["idx"]: r for r in sf["reactions"] if r["kind"] == "transport"}
    for i, t in enumerate(_procs(kept, "transports")):
        r = by_idx.get(i)
        if r is None or not isinstance(t, dict):
            continue
        for actor in _list(t.get("transporters")):
            name = _actor(actor)[0]
            if not name:
                continue
            cand = set(where.get(_k(name), set()))
            own = states.get(_k(actor.get("biological_state"))) if isinstance(actor, dict) else None
            if own:
                cand.add(own)
            if not cand:  # a complex nowhere located itself: its located members
                for m in _members(kept, name):
                    cand |= where.get(_k(m), set())
            places = {_place_key(pl): pl for pl, _ in cand}
            cts = {ct.casefold() for _, ct in cand}
            for sid, sbo in r["modifiers"]:
                sp = sf["species"].get(sid)
                if sbo != "SBO:0000013" or sp is None or _k(sp["name"]) != _k(name):
                    continue
                where_ = "transport %d (%s)" % (i, _c(t.get("name")))
                if len(places) == 1:
                    want = next(iter(places.values()))
                    if not _in_place(want, sp["comp"]):
                        out.append(_f("invariants:transporter_place", "error", where_,
                                      "the payload locates transporter %r in %r only, the SBML writes it in %r" % (_c(name), want, sp["comp"])))
                elif len(places) > 1 and len(cts) == 1 and "" not in cts and _place_key(sp["comp"]) == UNKNOWN:
                    out.append(_f("invariants:transporter_place", "error", where_,
                                  "the payload locates transporter %r in %s, all in one cell type (%s), the SBML writes it in %r" % (
                                      _c(name), ", ".join(sorted(repr(p) for p in places.values())), next(iter(cand))[1], sp["comp"])))
    return out


def stated_place_kept(kept: dict, sbml: Optional[str]) -> List[Dict[str, str]]:
    """OQ-50 round 7: a place the paper states for an entity (an element_locations row of its own, not gap-made, estimated or merged) is not lost:
    some species of the entity is written in a compartment of that place, or says it in its known-place note (the entity is drawn elsewhere). An
    entity with no species of that name must be listed under unusedEntities, in that place (OQ-76). The place is the state's subcellular location, else its cell
    type, else its tissue."""
    if not sbml:
        return []
    sf = sbml_facts(sbml)
    states = _state_places(kept)
    out: List[Dict[str, str]] = []
    for bucket, rows in _dict(kept.get("element_locations")).items():
        for n, row in enumerate(_list(rows)):
            if not isinstance(row, dict) or not _paper_stated(row):
                continue
            nm_ = next((row[k] for k in ("protein", "protein_complex", "entity", "compound", "nucleic_acid", "element_collection") if _c(row.get(k))), None)
            pl = states.get(_k(row.get("biological_state")))
            if nm_ is None or not pl or _place_tokens(pl[0]) in _GENERIC_PLACES:
                continue
            sps = [x for x in sf["species"].values() if _k(x["name"]) == _k(nm_)]
            if not sps:  # written under its database name or a synonym (the paper's "Adenosine triphosphate" is the species "ATP")
                sps = [x for x in sf["species"].values() if _k(nm_) in {_k(o) for o in x["other_names"]}]
            un = [u for u in sf["unused"] if _k(u["name"]) == _k(nm_)]
            if not sps and not un:  # OQ-76: no species of that name: it must be listed as an unused entity
                out.append(_f("invariants:stated_place_kept", "error", "%s row %d (%s)" % (bucket, n, _c(nm_)),
                              "the paper states %r for %r; the SBML has no species and no unused entity of that name" % (pl[0], _c(nm_))))
            elif not sps and not any(_in_place(pl[0], u["unused_in"]) or _place_tokens(pl[0]) <= _place_tokens(u["unused_in"]) for u in un):  # and its row names that place
                out.append(_f("invariants:stated_place_kept", "error", "%s row %d (%s)" % (bucket, n, _c(nm_)),
                              "the paper states %r for %r; its unused-entity row says %s" % (pl[0], _c(nm_), ", ".join(sorted({repr(u["unused_in"]) for u in un})))))
            if sps and not any(_in_place(pl[0], x["comp"]) or _place_tokens(pl[0]) <= _place_tokens(x["known_place"]) for x in sps):
                out.append(_f("invariants:stated_place_kept", "error", "%s row %d (%s)" % (bucket, n, _c(nm_)),
                              "the paper states %r for %r; its species are written in %s and none names that place" % (
                                  pl[0], _c(nm_), ", ".join(sorted({repr(x["comp"]) for x in sps})))))
    return out


# ------------------------------------------------------------------------------------------------------------------ run_all

def run_all(payload: dict, kept: Optional[dict], dm: dict, rep: dict, svgs: Dict[str, str], geometry: Optional[dict], sbml: Optional[str],
            reference: Optional[dict] = None, paper_text: Optional[str] = None) -> Dict[str, Any]:
    """Every check on the artifacts of one run: {"findings": [...], "counts": {...}, "meta": {...}, "score": {...}}. Deterministic.
    The score is taken on ``kept``, the payload the two deliverables are built from; names shown in the drawing and the SBML count for must_not_appear."""
    kept = payload if kept is None else kept
    f: List[Dict[str, str]] = []
    f += model_vs_drawing(payload, kept, dm, rep, svgs)
    if geometry is not None and sbml:
        f += drawing_vs_sbml(dm, kept, geometry, sbml)
    f += names(kept, sbml)
    f += transporter_places(kept, sbml)
    f += stated_place_kept(kept, sbml)
    f += invariants(kept, dm, sbml, paper_text)
    f = finalize(f)
    sf = sbml_facts(sbml) if sbml else None
    meta = {"payload": {"reactions": len(_procs(payload, "reactions")), "transports": len(_procs(payload, "transports")), "interactions": len(_procs(payload, "interactions")),
                        "entities": sum(len(_rows(payload, b)) for b, _ in BUCKETS)},
            "drawing_input": {"reactions": len(_procs(kept, "reactions")), "transports": len(_procs(kept, "transports")), "interactions": len(_procs(kept, "interactions")),
                              "entities": sum(len(_rows(kept, b)) for b, _ in BUCKETS)},
            "drawing_model": {"reactions": len(dm["processes"]["reactions"]), "transports": len(dm["processes"]["transports"]),
                              "interactions": len(dm["processes"]["interactions"]), "entities": sum(len(v) for v in dm["entities"].values())},
            "sbml": {"reactions": len([r for r in sf["reactions"]]) if sf else None, "species": len(sf["species"]) if sf else None,
                     "compartments": len(sf["compartments"]) if sf else None,
                     "stoichiometry_stated": sum(1 for r in sf["reactions"] for x in r["reactants"] + r["products"] if x[1]) if sf else None,
                     "participant_references": sum(len(r["reactants"]) + len(r["products"]) for r in sf["reactions"]) if sf else None},
            "styles": sorted(svgs)}
    shown = [r["name"] for v in dm["entities"].values() for r in v] + ([s["name"] for s in sf["species"].values()] if sf else [])
    return {"findings": f, "counts": counts(f), "meta": meta, "score": score(kept, reference, shown)}
