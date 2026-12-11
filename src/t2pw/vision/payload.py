"""The big payload: the frozen paper payload (``base``, never edited) plus an overlay.

Shape (docs/vision/PLAN.md section 2.1)::

    {"schema": "t2pw.big_payload/1", "base": <final_mapped.json>, "extension": <rows in base section shapes>,
     "provenance": {<element key>: [record, ...]}, "hops": {<element key>: int | None},
     "sources": {<source id>: {kind, pmid, pmcid, doi, title, db, accession, url, retrieved}}}

Element key = ``<section path>:<signature>``; the signature is the normalized name for entities and
states, and a content signature for processes and element locations. Repeats get ``#2``, ``#3`` ...
in row order, base first, then extension, so appending extension rows never renames an existing key.

Provenance record = ``{kind, source, quote, stage, note}`` with kind one of paper | other_paper |
database | inferred | curation | unclassified. How today's fields map is in :func:`row_provenance`.
"""

from __future__ import annotations

import copy
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from t2pw.pipeline.cofactor_policy import _CURRENCY, _normalize as _currency_fold  # private, read-only
from t2pw.pipeline.name_keys import reference_key
from t2pw.rag.provenance import SEED_SOURCE_ID as SEED_TAG

SCHEMA = "t2pw.big_payload/1"
CONTAINERS = ("entities", "processes", "element_locations")
STATES = "biological_states"
LOCATION_ENTITY_KEYS = ("compound", "protein", "nucleic_acid", "element_collection")

ORIGIN_KIND = {
    "paper_stated": "paper",
    "rag_literature": "other_paper",
    "database_grounded": "database",
    "inferred": "inferred",
    "audit_modified": "curation",
}
# Lineage source_type values that name a paper (anything else is a database record).
PAPER_SOURCE_TYPES = ("", "paper")
# RAG tags chunks of the supplied paper SEED_TAG ("seed_paper"). rag/conform.py (~line 283) warns the
# tag means "a seed reaction registered this first", not "the base has it", so it never makes a row
# kind "paper": a rag_literature entry, or a seed-tagged row without lineage, stays other_paper.

# Ubiquitous currency metabolites (pipeline/cofactor_policy.py _CURRENCY, folded the same way). They
# are left out of reaction identity and never carry a hop edge.
# Spellings only, not family keys: the module drops bare "pi" (phosphatidylinositol) on purpose.
CURRENCY = frozenset(_currency_fold(s) for spellings in _CURRENCY.values() for s in spellings)


def is_currency(name: Any) -> bool:
    return isinstance(name, str) and _currency_fold(name) in CURRENCY


# spelling -> family ("water" and "H2O" are one), with the NADP pair folded onto NAD (VD-11 allows
# exactly those variants to match)
_FAMILY = {_currency_fold(s): fam for fam, spellings in _CURRENCY.items() for s in spellings}
_VARIANT = {"NADP+": "NAD+", "NADPH": "NADH"}


def currency_family(name: str) -> str:
    fam = _FAMILY[_currency_fold(name)]
    return _VARIANT.get(fam, fam)

ID_FIELDS = {"chebi_id": "chebi", "kegg_id": "kegg", "hmdb_id": "hmdb", "pubchem_cid": "pubchem",
             "pathbank_compound_id": "pathbank_compound", "drugbank_id": "drugbank", "uniprot": "uniprot",
             "uniprot_id": "uniprot", "pathbank_protein_id": "pathbank_protein"}
NO_ID = ("", "unknown", "none", "null", "n/a", "na", "0")


def norm(value: Any) -> str:
    """The shared reference key (pipeline/name_keys.py), '' for non-strings."""
    return reference_key(value) if isinstance(value, str) else ""


# ---------------------------------------------------------------- sections and references

def iter_sections(payload: Dict[str, Any]) -> Iterator[Tuple[str, List[Any]]]:
    """(section path, rows) for every list-valued row section, in payload order, states last."""
    for container in CONTAINERS:
        sub = payload.get(container)
        if isinstance(sub, dict):
            for name, rows in sub.items():
                if isinstance(rows, list):
                    yield f"{container}.{name}", rows
    if isinstance(payload.get(STATES), list):
        yield STATES, payload[STATES]


def section_rows(payload: Dict[str, Any], section: str, create: bool = False) -> Optional[List[Any]]:
    if section == STATES:
        if create:
            payload.setdefault(STATES, [])
        return payload.get(STATES)
    container, name = section.split(".", 1)
    if create:
        return payload.setdefault(container, {}).setdefault(name, [])
    sub = payload.get(container)
    return sub.get(name) if isinstance(sub, dict) else None


def refs(section: str, row: Any, rename: Optional[Callable[[str], str]] = None):
    """(entity names, state names, row) a row references. With ``rename``, the returned row is a
    copy with every entity reference passed through it (states are never renamed)."""
    ents: List[str] = []
    states: List[str] = []
    if not isinstance(row, dict):
        return ents, states, row
    out = dict(row)

    def ent(v):
        if isinstance(v, str) and v.strip():
            ents.append(v)
            return rename(v) if rename else v
        return v

    def actor(x):  # enzyme / modifier / transporter / complex component: a name or a dict naming one
        if isinstance(x, dict):
            x = dict(x)
            for k in [k for k in ("entity", "protein") if k in x] or ["name"]:
                if k in x:
                    x[k] = ent(x[k])
            return x
        return ent(x)

    def st(v):
        if isinstance(v, str) and v.strip():
            states.append(v)

    if section.startswith("processes."):
        for f in ("inputs", "outputs"):
            if isinstance(row.get(f), list):
                out[f] = [ent(x) for x in row[f]]
        for f in ("enzymes", "modifiers", "transporters"):
            if isinstance(row.get(f), list):
                out[f] = [actor(x) for x in row[f]]
        for f in ("cargo", "entity_1", "entity_2"):
            if f in row:
                out[f] = ent(row[f])
        for f in ("biological_state", "from_biological_state", "to_biological_state"):
            st(row.get(f))
        if isinstance(row.get("elements_with_states"), list):
            ews = []
            for x in row["elements_with_states"]:
                if isinstance(x, dict):
                    x = dict(x)
                    if "element" in x:
                        x["element"] = ent(x["element"])
                    st(x.get("biological_state"))
                ews.append(x)
            out["elements_with_states"] = ews
    elif section.startswith("element_locations."):
        for f in LOCATION_ENTITY_KEYS:
            if f in row:
                out[f] = ent(row[f])
        st(row.get("biological_state"))
    elif section in ("entities.proteins", "entities.protein_complexes"):
        if isinstance(row.get("components"), list):
            out["components"] = [actor(x) for x in row["components"]]
        if isinstance(row.get("species"), str):
            out["species"] = ent(row["species"])
    elif section == STATES:
        for f in ("species", "subcellular_location", "cell_type", "tissue"):
            if f in row:
                out[f] = ent(row[f])
    return ents, states, (out if rename else row)


# ---------------------------------------------------------------- element keys

def signature(section: str, row: Any) -> str:
    if not isinstance(row, dict):
        return ""
    if section == "processes.reactions":
        ins = "+".join(sorted(norm(x) for x in row.get("inputs") or []))
        outs = "+".join(sorted(norm(x) for x in row.get("outputs") or []))
        return f"{ins}>{outs}@{norm(row.get('biological_state'))}"
    if section == "processes.transports":
        return f"{norm(row.get('cargo'))}:{norm(row.get('from_biological_state'))}>{norm(row.get('to_biological_state'))}"
    if section == "processes.interactions":
        pair = "+".join(sorted([norm(row.get("entity_1")), norm(row.get("entity_2"))]))
        return f"{pair}:{norm(row.get('relationship'))}@{norm(row.get('biological_state'))}"
    if section.startswith("element_locations."):
        ents, states, _ = refs(section, row)
        return f"{norm(ents[0]) if ents else ''}@{norm(states[0]) if states else ''}"
    return norm(row.get("name"))


def next_key(section: str, row: Any, taken: Counter) -> str:
    base = f"{section}:{signature(section, row)}"
    taken[base] += 1
    return base if taken[base] == 1 else f"{base}#{taken[base]}"


def keyed_rows(big: Dict[str, Any], taken: Optional[Counter] = None) -> Iterator[Tuple[str, str, Any, bool]]:
    """(section, key, row, is_base) for every base row, then every extension row."""
    taken = Counter() if taken is None else taken
    for part, is_base in ((big.get("base") or {}, True), (big.get("extension") or {}, False)):
        for section, rows in iter_sections(part):
            for row in rows:
                yield section, next_key(section, row, taken), row, is_base


def element_keys(big: Dict[str, Any]) -> List[str]:
    return [key for _, key, _, _ in keyed_rows(big)]


# ---------------------------------------------------------------- provenance

def _blank_source(kind: str) -> Dict[str, Any]:
    return {"kind": kind, "pmid": None, "pmcid": None, "doi": None, "title": None, "db": None,
            "accession": None, "url": None, "retrieved": None}


def register_source(sources: Dict[str, Any], sid: str, stype: str, uri: str = "", title: Any = None) -> str:
    """Add a lineage / rag source to the table under a stable id and return the id."""
    sid, stype = str(sid or uri or "").strip(), str(stype or "").strip()
    paperish = stype.lower() in PAPER_SOURCE_TYPES
    if paperish or sid.lower().startswith(stype.lower() + ":"):
        table_id = sid
    else:
        table_id = f"{stype}:{sid}"
    if table_id not in sources:
        entry = _blank_source("other_paper" if paperish else "database")
        entry["title"] = title or None
        entry["url"] = uri or None
        if paperish:
            up = sid.upper()
            if up.startswith("PMC"):
                entry["pmcid"] = sid
            elif up.startswith("PMID:") or sid.isdigit():
                entry["pmid"] = sid.split(":")[-1]
            elif sid.startswith("10."):
                entry["doi"] = sid
            if "doi.org/" in (uri or ""):
                entry["doi"] = uri.split("doi.org/", 1)[1]
            if sid == SEED_TAG:
                entry["note"] = ("RAG tag for a chunk indexed from the supplied paper; not a reliable "
                                 "seed test (rag/conform.py), so rows citing it stay other_paper")
        else:
            entry["db"], entry["accession"] = stype, sid
        sources[table_id] = entry
    return table_id


def evidence_quote(row: Dict[str, Any]) -> Optional[str]:
    ev = row.get("evidence")
    if isinstance(ev, list) and ev:
        ev = ev[0].get("text") if isinstance(ev[0], dict) else ev[0]
    return ev.strip() if isinstance(ev, str) and ev.strip() else None


def row_provenance(row: Any, sources: Dict[str, Any], paper_source: Optional[str] = None) -> List[Dict[str, Any]]:
    """Provenance records for one payload row; registers every cited source in ``sources``.

    - each ``provenance_lineage`` entry -> one record (origin mapped by ORIGIN_KIND; unresolved,
      excluded and unknown origins -> kind ``unclassified`` with the origin kept in ``note``);
    - ``rag_provenance`` naming a source other than the seed tag -> other_paper / database record,
      unless lineage already gave that (kind, source); with lineage, the seed tag adds nothing;
    - no lineage and a seed-tagged ``rag_provenance`` -> one ``other_paper`` record (the row came in
      through RAG, so its evidence is a retrieved passage, not proof the paper states it);
    - otherwise no lineage but an ``evidence`` quote -> one ``paper`` record; neither -> ``unclassified``.
    """
    if not isinstance(row, dict):
        return [{"kind": "unclassified", "source": None, "quote": None, "stage": None, "note": "not a row"}]
    quote = evidence_quote(row)
    recs: List[Dict[str, Any]] = []
    lineage = [e for e in row.get("provenance_lineage") or [] if isinstance(e, dict)]
    for e in lineage:
        origin = str(e.get("origin") or "")
        kind = ORIGIN_KIND.get(origin, "unclassified")
        note = str(e.get("reason") or "")
        if kind == "unclassified":
            note = f"{origin}: {note}"
        ids = [register_source(sources, s.get("source_id"), s.get("source_type"), s.get("uri") or "")
               for s in e.get("sources") or [] if isinstance(s, dict) and (s.get("source_id") or s.get("uri"))]
        if len(ids) > 1:
            note += "; sources: " + ", ".join(ids)
        source = ids[0] if ids else (paper_source if kind == "paper" else None)
        recs.append({"kind": kind, "source": source, "quote": quote if kind in ("paper", "other_paper") else None,
                     "stage": e.get("stage"), "note": note})
    rp = row.get("rag_provenance")
    if isinstance(rp, dict) and str(rp.get("source_id") or "").strip() not in ("", SEED_TAG):
        sid = register_source(sources, rp["source_id"], rp.get("source_type"), rp.get("source_uri") or "",
                              rp.get("source_title"))
        kind = sources[sid]["kind"]
        if not any(r["kind"] == kind and r["source"] == sid for r in recs):
            recs.append({"kind": kind, "source": sid, "quote": quote, "stage": "rag_retrieval",
                         "note": "from rag_provenance"})
    if not lineage and not recs:
        if isinstance(rp, dict) and str(rp.get("source_id") or "").strip() == SEED_TAG:
            sid = register_source(sources, SEED_TAG, rp.get("source_type"), rp.get("source_uri") or "",
                                  rp.get("source_title"))
            recs.append({"kind": "other_paper", "source": sid, "quote": quote, "stage": "rag_retrieval",
                         "note": "no lineage; seed-tagged rag_provenance"})
        elif quote:
            recs.append({"kind": "paper", "source": paper_source, "quote": quote, "stage": None,
                         "note": "no lineage; evidence quote"})
        else:
            recs.append({"kind": "unclassified", "source": None, "quote": None, "stage": None,
                         "note": "no lineage, no evidence"})
    return recs


# ---------------------------------------------------------------- build / save / load

# ---------------------------------------------------------------- rows the PWML freeze took out (OQ-20)
#
# final_mapped.json is the payload after the PWML strict quarantine, so it lacks rows a PathWhiz format rule removed (a
# regulation link whose regulator has no database id, a protein no step uses). They are still in the run folder: the quarantine
# report keeps the original of every omitted step, removed_entity_report.json names every removed entity, merged_payload.json
# has the entity rows before mapping, and final_mapped's own ``quarantined_proteins`` keeps each dropped protein with its row.
# ``recover_for_output`` gathers them under two top-level keys that only the output path reads (generate._kept); the rows
# in entities / processes are never touched, so the PWML export of the same payload does not change.

OUTPUT_KEYS = ("output_recovered", "mentioned_not_placed")
_RECOVER_REASONS = ("protein_missing_external_identity", "protein_missing_species")  # a missing database id is the only reason undone
_KINDS = {"proteins": "protein", "protein_complexes": "protein_complex", "compounds": "compound", "nucleic_acids": "nucleic_acid"}
_NO_STEP = ("not_referenced_by_any_surviving_process", "degree_zero_after_normalization", "degree_zero_after_quarantine",
            "unreferenced_after_quarantine")
_ROLE_WORD = re.compile(r"\b(transporter|enzyme|receptor|channel|regulator|repressor|activator|kinase|carrier)s?\b", re.I)


#: the text between "such as / including" and a name is a list when it is short items (a parenthesised short form allowed), each ending in
#: a separator ("," / "and" / "or" / "/" / a dash), and the last separator is right before the name
_ITEM = r"[^,.;()/–—]{1,60}?(?:\s*\([^)]*\))?"
_SEP = r"(?:,\s*(?:and|or)\s+|,\s*|\s+(?:and|or)\s+|\s*/\s*|\s+[-–]\s+|\s*—\s*)"
_LIST_ITEMS = re.compile(r"^\s*(?:" + _ITEM + _SEP + r")*$")


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _row_names(row: Any) -> List[str]:
    if not isinstance(row, dict):
        return []
    names = [row.get("name"), row.get("raw_name")] + list(row.get("synonyms") or []) + list(row.get("aliases") or [])
    return [n for n in dict.fromkeys(norm(x) for x in names) if n]


def _paper_text(run: Path) -> str:
    for d in [run] + list(run.parents)[:3]:
        if (d / "01_source_text.txt").is_file():
            return (d / "01_source_text.txt").read_text(encoding="utf-8", errors="replace")
    return ""


def _raw_names(row: Any) -> List[str]:
    """The spellings a row carries besides its name (raw_name, synonyms, aliases), as written."""
    if not isinstance(row, dict):
        return []
    return [str(x) for x in [row.get("raw_name")] + list(row.get("synonyms") or []) + list(row.get("aliases") or []) if isinstance(x, str) and x.strip()]


def _quote(name: str, sentences: List[str], also: Tuple[str, ...] = ()) -> Tuple[str, str]:
    """(the sentence of the paper that names ``name`` as a whole token, also by its parenthesised short form or one of the
    ``also`` spellings; the role word that sentence gives it). The role word counts only when it stands right before the name
    ("the ECF-type transporter BioY") or introduces a list the name is in ("transporters such as / including ... BioY"); else ''.
    The first sentence that gives a role wins (an abbreviation list names it first and says nothing); with none, the first
    sentence that names it, role ''."""
    forms = [name, re.sub(r"\s*\([^)]*\)", "", name).strip()] + re.findall(r"\(([^)]+)\)", name) + list(also)
    first = ("", "")
    for s in sentences:
        for f in dict.fromkeys(forms):
            m = re.search(r"(?<![\w-])" + re.escape(f) + r"(?![\w-])", s) if f else None
            if m:
                before = s[:m.start()]
                tie = re.search(_ROLE_WORD.pattern + r"\s*$", before, re.I)
                for k in reversed(list(re.finditer(_ROLE_WORD.pattern + r"\W{0,3}(?:such as|including)\b", before, re.I))):
                    if tie is None and len(before) - k.end() <= 200 and _LIST_ITEMS.match(before[k.end():]):  # only list items between the keyword and the name
                        tie = k
                if tie:
                    return s[:400], tie.group(1).lower()
                first = first if first[0] else (s[:400], "")
                break
    return first


def recover_for_output(base: Dict[str, Any], run_dir) -> Dict[str, Any]:
    """The two output-only keys for ``base`` (a final_mapped payload) from the files of its run folder; {} when there is nothing.

    ``output_recovered``: steps the quarantine omitted only because a protein has no database id (their original rows), and the
    entity rows and places those steps name that the payload lacks. ``mentioned_not_placed``: the entities the paper names that
    no step in the output uses, from the payload's own list (OQ-30), ``quarantined_proteins`` (the orphan and disconnected
    drops) and removed_entity_report.json (the strict quarantine's degree-zero removals). Entry: name, entity_type, evidence
    (the paper's sentence), ``reason``, ``source``, and ``relation`` / ``role`` only when stated. Nothing is invented: a row is
    only moved back, never made up."""
    run = Path(run_dir)
    qr, rer = _read_json(run / "quarantine_report.json"), _read_json(run / "removed_entity_report.json")
    merged = _read_json(run / "merged_payload.json")
    qr, rer, merged = (x if isinstance(x, dict) else {} for x in (qr, rer, merged))
    have = {n for rows in (base.get("entities") or {}).values() if isinstance(rows, list) for r in rows for n in _row_names(r)}
    dropped = [q for q in base.get("quarantined_proteins") or [] if isinstance(q, dict) and isinstance(q.get("original_row"), dict)]

    def find(name: str):  # (bucket, row copy) of a named entity from the saved files
        n = norm(name)
        for q in dropped:
            if n in _row_names(q["original_row"]):
                return "proteins", copy.deepcopy(q["original_row"])
        for bucket in _KINDS:
            for row in (merged.get("entities") or {}).get(bucket) or []:
                if n in _row_names(row):
                    return bucket, copy.deepcopy(row)
        return None, None

    out: Dict[str, Any] = {}
    rec: Dict[str, Any] = {"processes": {}, "entities": {}, "element_locations": {}, "notes": []}
    for q in qr.get("quarantined") or []:
        row, bucket = q.get("original_process"), q.get("bucket")
        if not (isinstance(row, dict) and bucket in ("reactions", "transports", "interactions")
                and q.get("state") == "quarantined_unmapped_entity" and str(q.get("reason") or "").startswith(_RECOVER_REASONS)):
            continue
        row = copy.deepcopy(row)
        row["provenance_lineage"] = [e for e in row.get("provenance_lineage") or [] if not (isinstance(e, dict) and e.get("stage") == "quarantine")]
        row["output_recovery"] = {"reason": q["reason"], "source": "quarantine_report.json"}
        rec["processes"].setdefault(bucket, []).append(row)
        for name in refs("processes." + bucket, row)[0]:
            if norm(name) in have:
                continue
            ebucket, erow = find(name)
            if erow is None:
                rec["notes"].append({"name": name, "note": "named by %s, no entity row in the run folder" % row.get("name")})
                continue
            erow["output_recovery"] = {"reason": "named by a recovered step", "source": "merged_payload.json / quarantined_proteins"}
            rec["entities"].setdefault(ebucket, []).append(erow)
            have.update(_row_names(erow))
    unplaced: List[Dict[str, Any]] = []  # actor drops that cannot be put back unambiguously: listed, with the step and why
    steps: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}
    msteps: List[Tuple[str, Dict[str, Any]]] = []
    for part, into in ((base.get("processes") or {}, steps), (merged.get("processes") or {}, None)):
        for b in ("reactions", "transports", "interactions"):
            for r in part.get(b) or []:
                if isinstance(r, dict):
                    (msteps if into is None else into.setdefault(norm(r.get("name")), [])).append((b, r))
    drops: List[Dict[str, Any]] = []  # an actor a PathWhiz rule took off a step: (step, protein, slot, why, the mapper's reason, the pass)
    for q in base.get("quarantined_proteins") or []:  # a protein with no id taken off a step's actor list beside an identified one
        if isinstance(q, dict) and q.get("action") == "dropped_from_reaction_actor_list":
            field = (re.search(r"/(enzymes|modifiers|transporters)/", str(q.get("json_pointer") or "")) or [None, "enzymes"])[1]
            drops.append({"step": q.get("process"), "name": q.get("name"), "field": field, "reason": q.get("reason"), "pass": q.get("pass"),
                          "why": "dropped from the %s of step '%s' (%s)" % (field, q.get("process"), q.get("reason")), "evidence": None})
    for q in base.get("quarantined_process_claims") or []:  # a protein whose declared role is not a transporter claim, taken off a transport
        m = re.match(r"/processes/(\w+)/(\d+)/(enzymes|modifiers|transporters)/", str((q or {}).get("json_pointer") or "")) if isinstance(q, dict) else None
        if not (m and q.get("action") == "quarantined_from_process_actors"):
            continue
        rows = (base.get("processes") or {}).get(m.group(1)) or []
        step = rows[int(m.group(2))] if int(m.group(2)) < len(rows) and isinstance(rows[int(m.group(2))], dict) else {}
        kind = "transport" if m.group(1) == "transports" else "step"
        oa = q.get("original_actor") if isinstance(q.get("original_actor"), dict) else {}
        drops.append({"step": step.get("name") or q.get("json_pointer"), "name": q.get("actor"), "field": m.group(3), "reason": q.get("reason"), "pass": "quarantined_process_claims",
                      "why": "removed from %s '%s': %s" % (kind, step.get("name") or q.get("json_pointer"), str(q.get("reason") or "").replace("_", " ")),
                      "evidence": oa.get("evidence")})
    actor_keys = set()
    for q in drops:
        key = (norm(q["step"]), norm(q["name"]), q["field"])
        if key in actor_keys:
            continue
        actor_keys.add(key)
        field, why, src = q["field"], q["why"], q["pass"] or "quarantined_proteins"
        mine = steps.get(key[0]) or []
        if len(mine) != 1:
            unplaced.append({"name": q["name"], "entity_type": "protein", "reason": why + "; the step is not in the output payload", "source": src})
            continue
        bucket, step = mine[0]
        ins, outs = (frozenset(norm(x) for x in step.get(k) or []) for k in ("inputs", "outputs"))
        cand = [m for b2, m in msteps if b2 == bucket and (norm(m.get("name")) == key[0] or (bucket == "reactions" and ins and (
            frozenset(norm(x) for x in m.get("inputs") or []), frozenset(norm(x) for x in m.get("outputs") or [])) == (ins, outs)))]
        found = {json.dumps(a, sort_keys=True, ensure_ascii=False): a for m in cand for f in ("enzymes", "modifiers", "transporters")
                 for a in m.get(f) or [] if isinstance(a, dict) and norm(a.get("protein") or a.get("entity") or a.get("name")) == key[1]
                 and (q["evidence"] is None or a.get("evidence") == q["evidence"])}
        ebucket, erow = (None, None) if key[1] in have else find(str(q["name"]))
        if len(found) != 1 or (key[1] not in have and erow is None):
            unplaced.append({"name": q["name"], "entity_type": "protein", "source": src,
                             "reason": why + ("; the paper's step row names it %d times differently" % len(found) if len(found) > 1 else
                                              "; no step row of merged_payload.json carries it" if not found else "; no entity row for it in the run folder")})
            continue
        a = next(iter(found.values()))
        act = {k: v for k, v in a.items() if k not in ("protein", "name")}
        act.update({"entity": a.get("protein") or a.get("entity") or a.get("name"), "entity_type": "protein"})
        act.setdefault("role", "transporter" if field == "transporters" else "catalyst")
        act["output_recovery"] = {"reason": q["reason"], "source": "final_mapped.%s + merged_payload.json" % ("quarantined_process_claims" if src == "quarantined_process_claims" else "quarantined_proteins")}
        rec.setdefault("actors", []).append({"bucket": bucket, "step": step.get("name"), "field": field, "actor": act})
        if erow is not None:
            erow["output_recovery"] = {"reason": "an actor put back on step '%s'" % step.get("name"), "source": "merged_payload.json / quarantined_proteins"}
            rec["entities"].setdefault(ebucket, []).append(erow)
            have.update(_row_names(erow))
    states = {norm(s.get("name")) for s in base.get("biological_states") or [] if isinstance(s, dict)}
    for key, rows in (merged.get("element_locations") or {}).items():
        for lrow in rows if isinstance(rows, list) else []:
            names, sts, _ = refs("element_locations." + key, lrow)
            if names and norm(names[0]) in {n for lst in rec["entities"].values() for r in lst for n in _row_names(r)} \
                    and sts and all(norm(s) in states for s in sts):
                rec["element_locations"].setdefault(key, []).append(copy.deepcopy(lrow))
    if rec["processes"] or rec["entities"] or rec.get("actors"):
        out["output_recovered"] = {k: v for k, v in rec.items() if v}

    used = {norm(n) for part in (base.get("processes") or {}, rec["processes"]) for k, rows in part.items() if isinstance(rows, list)
            for r in rows for n in refs("processes." + k, r)[0]} | {norm(a["actor"]["entity"]) for a in rec.get("actors") or []}
    for c in (base.get("entities") or {}).get("protein_complexes") or []:
        if isinstance(c, dict):
            used |= {norm(x.get("name") if isinstance(x, dict) else x) for x in c.get("components") or []}
    cands: List[Dict[str, Any]] = [dict(e) for e in base.get("mentioned_not_placed") or [] if isinstance(e, dict) and e.get("name")]
    for q in dropped:
        if q.get("reason") in _NO_STEP:
            cands.append({"name": q["name"], "entity_type": "protein", "reason": q["reason"], "source": q.get("pass") or "quarantined_proteins",
                          **({"evidence": q["original_row"]["evidence"]} if isinstance(q["original_row"].get("evidence"), str) else {}),
                          "class": q["original_row"].get("class")})
    for e in rer.get("removed_entities") or []:
        if isinstance(e, dict) and e.get("bucket") in _KINDS and e.get("reason") in _NO_STEP:
            ebucket, erow = find(str(e.get("name") or ""))
            cands.append({"name": e["name"], "entity_type": _KINDS[e["bucket"]], "reason": e["reason"], "source": "pre_export_strict_quarantine",
                          "class": (erow or {}).get("class")})
    cands = unplaced + cands  # an actor drop names the step it left, so it wins over the generic "no step" record of the same protein
    actor_removed: Dict[str, str] = {}  # removed as an actor of a step by a stage outside this output path: say so, not "no step"
    for e in rer.get("removed_entities") or []:
        if isinstance(e, dict) and e.get("bucket") in ("enzymes", "modifiers", "transporters") and isinstance(e.get("detail"), dict):
            for rm in e["detail"].get("actor_removed_from") or []:
                if isinstance(rm, dict) and rm.get("process_name"):
                    actor_removed.setdefault(norm(e.get("name")), "removed from step '%s': %s" % (rm["process_name"], str(e.get("reason") or "").replace("_", " ")))
    text = _paper_text(run)
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z(\[])", text)
    listed: Dict[str, Dict[str, Any]] = {}
    for c in cands:
        n = norm(c["name"])
        if n in used or n in listed:
            continue
        cls = str(c.pop("class", "") or "").strip().lower()
        if n in actor_removed and not str(c.get("reason") or "").startswith(("dropped from the", "removed from")):
            c["reason"] = actor_removed[n]
        quote, word = _quote(c["name"], sentences, tuple(_raw_names(find(c["name"])[1])))
        if quote and not c.get("evidence"):
            c["evidence"] = quote
        if not c.get("evidence"):
            c["evidence_note"] = "no sentence of the paper names it under this name" if text else "the paper text is not in the run folder"
        if not c.get("role"):
            if word:
                c["role"], c["role_source"] = word, "the paper's sentence"
            elif cls and cls not in ("protein", "protein_complex", "compound", "nucleic_acid", "gene", "enzyme"):
                c["role"], c["role_source"] = cls, "stage1 class"
        c.setdefault("reason", "the paper names it; no step in the output uses it")
        listed[n] = c
    if listed:
        out["mentioned_not_placed"] = list(listed.values())
    return out


def build_big_payload(base: Dict[str, Any], *, paper_meta: Optional[Dict[str, Any]] = None, run_dir=None) -> Dict[str, Any]:
    """``run_dir``: the run folder of ``base``; when given, the rows the PWML freeze took out are carried as the output-only keys
    (``recover_for_output``). Without it nothing changes."""
    base = copy.deepcopy(base)
    if run_dir is not None:
        base.update(recover_for_output(base, run_dir))
    sources: Dict[str, Any] = {}
    paper_source = None
    if paper_meta:
        sources["paper"] = {**_blank_source("paper"), **paper_meta}
        paper_source = "paper"
    provenance, hops = {}, {}
    big = {"schema": SCHEMA, "base": base, "extension": {}, "provenance": provenance, "hops": hops,
           "sources": sources}
    for _, key, row, _ in keyed_rows(big):
        provenance[key] = row_provenance(row, sources, paper_source)
        hops[key] = 0
    return big


def save_big_payload(big: Dict[str, Any], path) -> None:
    Path(path).write_text(json.dumps(big, ensure_ascii=False, indent=1), encoding="utf-8")


def load_big_payload(path) -> Dict[str, Any]:
    big = json.loads(Path(path).read_text(encoding="utf-8"))
    if big.get("schema") != SCHEMA:
        raise ValueError(f"{path}: not a {SCHEMA} file")
    return big


def big_from_run(run_dir, *, paper_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    base = json.loads((Path(run_dir) / "final_mapped.json").read_text(encoding="utf-8"))
    return build_big_payload(base, paper_meta=paper_meta, run_dir=run_dir)


# ---------------------------------------------------------------- merge and hops

def grounded_ids(row: Dict[str, Any]) -> set:
    # VIS-20: no id the PWML writer refuses for this compound counts as grounding it.
    from t2pw.pwml.compound_id_guards import _KEYS, REFUSED_FLAG, _pathbank_id, clean_compound_row
    from t2pw.pwml.ir import _entity_record, _to_int

    orig = row
    try:
        row = clean_compound_row(orig)
    except (TypeError, AttributeError, KeyError, ValueError):  # VIS-21: a row the guard cannot read shows no ids (fail closed, never the raw row's)
        return set()
    refused = bool(row.get(REFUSED_FLAG))
    # VIS-21: hide only the refused PathBank id, not an unrelated one a mapped_ids key may carry
    pid = _pathbank_id(_entity_record(orig, "cmp_1", _KEYS, "pathbank_compound_id")) if refused else None

    def _other_pathbank_id(v) -> bool:  # fail closed: kept only if it parses (prefix stripped) to a different int
        n = _to_int(str(v).rsplit(":", 1)[-1])
        return n is not None and pid is not None and n != pid
    pairs = [(f, row.get(f)) for f in ID_FIELDS]
    if isinstance(row.get("mapped_ids"), dict):
        pairs += [(k, v) for k, v in row["mapped_ids"].items()
                  if not (refused and k in _KEYS and not _other_pathbank_id(v))]
    out = set()
    for field, value in pairs:
        ns = ID_FIELDS.get(field, field).lower()
        ns = ns[:-3] if ns.endswith("_id") else ns
        for v in value if isinstance(value, list) else [value]:
            if v is None or isinstance(v, bool):
                continue
            v = str(v).strip().lower()
            v = v[len(ns) + 1:] if v.startswith(ns + ":") else v
            if v not in NO_ID:
                out.add((ns, v))
    return out


def _ids_conflict(a: set, b: set) -> bool:
    """True when two rows have ids in a shared namespace and none of those ids agree."""
    shared = {ns for ns, _ in a} & {ns for ns, _ in b}
    return any(not ({v for n, v in a if n == ns} & {v for n, v in b if n == ns}) for ns in shared)


def _names(row: Dict[str, Any]) -> List[str]:
    names = [row.get("name")] + list(row.get("synonyms") or [])
    return [n for n in (norm(x) for x in names) if n]


class _Index:
    """Identity lookups over base + extension rows (rebuilt per merge; payloads are small)."""

    def __init__(self, big: Dict[str, Any]):
        self.taken: Counter = Counter()
        self.by_id: Dict[tuple, str] = {}
        self.by_name: Dict[tuple, str] = {}
        self.ent_key: Dict[str, str] = {}     # normalized name / synonym -> entity element key
        self.canon: Dict[str, str] = {}       # normalized name / synonym -> the row's own name
        self.proc: Dict[tuple, str] = {}
        self.rx: Dict[tuple, List[Tuple[str, str]]] = {}  # (inputs, outputs) -> [(state, key)]
        self.key_name: Dict[str, Any] = {}    # entity element key -> the row's own name
        self.key_ids: Dict[str, set] = {}     # entity element key -> its grounded ids
        rows = list(keyed_rows(big, self.taken))  # self.taken: new rows continue the ordinals
        for primary in (True, False):         # primary names win over synonyms
            for section, key, row, _ in rows:
                if section.startswith("entities.") and isinstance(row, dict):
                    self.key_name[key] = row.get("name")
                    self.key_ids[key] = grounded_ids(row)
                    names = _names(row)
                    for n in names[:1] if primary else names[1:]:
                        self.ent_key.setdefault(n, key)
                        self.canon.setdefault(n, row.get("name"))
        for section, key, row, _ in rows:
            self._add(section, row, key)

    def ident(self, name: Any) -> str:
        n = norm(name)
        return self.ent_key.get(n, "name:" + n)

    def rename(self, name: str) -> str:
        return self.canon.get(norm(name)) or name

    def edge(self, name: Any) -> Optional[str]:
        """The entity key a name gives a hop edge through: grounded and not a currency metabolite."""
        if is_currency(name):
            return None
        key = self.ident(name)
        return key if self.key_ids.get(key) else None

    def _rx_sets(self, row: Dict[str, Any]) -> tuple:
        """(inputs, outputs, currency in, currency out): identity sets without currency metabolites
        (all participants if that leaves both sides empty), plus the folded currency on each side."""
        ins, outs = row.get("inputs") or [], row.get("outputs") or []
        cur_in = frozenset(currency_family(n) for n in ins if is_currency(n))
        cur_out = frozenset(currency_family(n) for n in outs if is_currency(n))
        core_in = [n for n in ins if not is_currency(n)]
        core_out = [n for n in outs if not is_currency(n)]
        if core_in or core_out:
            ins, outs = core_in, core_out
        return frozenset(map(self.ident, ins)), frozenset(map(self.ident, outs)), cur_in, cur_out

    def _add(self, section: str, row: Any, key: str) -> None:
        if not isinstance(row, dict):
            return
        if section.startswith("entities."):
            for i in grounded_ids(row):
                self.by_id.setdefault((section,) + i, key)
            for n in _names(row):
                self.by_name.setdefault((section, n), key)
        elif section == "processes.reactions":
            ins, outs, cur_in, cur_out = self._rx_sets(row)
            self.rx.setdefault((ins, outs), []).append(
                (norm(row.get("biological_state")), key, cur_in, cur_out))
        else:
            self.proc.setdefault((section, signature(section, row)), key)

    def _rx_match(self, sets: tuple, state: str, cur: tuple, reversed_: bool) -> Optional[str]:
        """First reaction with these identity sets whose state agrees (a row without a state matches
        any state) and whose currency is compatible with the incoming ``cur`` = (in, out), by VD-11
        (a missed merge shows a step twice; a wrong one loses a step, so under-merge wins):
        forward  - either row lists no currency, or the currency is equal;
        reversed - both rows list currency and it mirrors. A row with no currency never
                   reverse-merges, and hexokinase (glucose + ATP -> G6P + ADP) never absorbs
                   G6Pase (G6P + H2O -> glucose + Pi).
        Currency compares by family with NADP+/NADPH folded onto NAD+/NADH."""
        has = bool(cur[0] or cur[1])
        for s, k, c_in, c_out in self.rx.get(sets, []):
            if s and state and s != state:
                continue
            other = bool(c_in or c_out)
            if reversed_:
                ok = has and other and (c_in, c_out) == (cur[1], cur[0])
            else:
                ok = not has or not other or (c_in, c_out) == cur
            if ok:
                return k
        return None

    def match(self, section: str, row: Any) -> Tuple[Optional[str], bool]:
        if not isinstance(row, dict):
            return None, False
        if section.startswith("entities."):
            ids = grounded_ids(row)
            for i in sorted(ids):
                if (section,) + i in self.by_id:
                    return self.by_id[(section,) + i], False
            for n in _names(row):
                key = self.by_name.get((section, n))
                if key and not _ids_conflict(ids, self.key_ids.get(key, set())):
                    return key, False
            return None, False
        if section == "processes.reactions":
            ins, outs, cur_in, cur_out = self._rx_sets(row)
            state = norm(row.get("biological_state"))
            hit = self._rx_match((ins, outs), state, (cur_in, cur_out), False)
            if hit or ins == outs:
                return hit, False
            hit = self._rx_match((outs, ins), state, (cur_in, cur_out), True)
            return hit, hit is not None
        return self.proc.get((section, signature(section, row))), False

    def alias(self, row: Dict[str, Any], key: str, canonical_name: Any) -> None:
        for n in _names(row):
            self.ent_key.setdefault(n, key)
            self.canon.setdefault(n, canonical_name)

    def add_new(self, section: str, row: Dict[str, Any]) -> str:
        key = next_key(section, row, self.taken)
        if section.startswith("entities.") and isinstance(row, dict):
            self.key_name[key] = row.get("name")
            self.key_ids[key] = grounded_ids(row)
            self.alias(row, key, row.get("name"))
        self._add(section, row, key)
        return key


def _rank(section: str) -> int:
    return {"entities": 0, STATES: 1, "processes": 2, "element_locations": 3}[section.split(".")[0]]


def merge_extension(big: Dict[str, Any], rows_by_section: Dict[str, List[Dict[str, Any]]],
                    provenance_by_row: Optional[Dict[str, List[List[Dict[str, Any]]]]] = None,
                    sources: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return a copy of ``big`` with incoming rows merged into the extension.

    ``rows_by_section`` maps a section path (``entities.compounds``, ``processes.reactions``,
    ``biological_states`` ...) to rows in the base shape; ``provenance_by_row`` maps the same path to
    one record list per row. A row matching an existing element (base or extension) by identity is
    not added: its records are appended to that element. Identity: entities by a shared grounded id,
    else a normalized name or synonym (same section) unless both rows carry different ids in one
    namespace; reactions by the identity sets of inputs and outputs without currency metabolites
    and the same normalized state when both rows have one, plus the currency rule VD-11: a FORWARD
    match needs either row to list no currency or equal currency; a REVERSED match (note
    "orientation reversed") needs both rows to list currency and the currency to mirror. Currency
    compares by family with only the NAD+/NADP+ and NADH/NADPH variants folded together, so
    A + NAD+ -> B + NADH and A + NADP+ -> B + NADPH are one element, while kinase / phosphatase
    pairs (ATP/ADP vs H2O/Pi) stay apart. Other rows match by their signature. Entity names an incoming row references (participants,
    actors, complex components, species, state parts) are rewritten to the matched row's name, so a
    view stays reference-closed. Hops are recomputed.
    """
    big = copy.deepcopy(big)
    for sid, entry in (sources or {}).items():
        big["sources"].setdefault(sid, entry)
    index = _Index(big)
    ext = big.setdefault("extension", {})
    for section in sorted(rows_by_section, key=_rank):
        recs_list = (provenance_by_row or {}).get(section) or []
        for i, row in enumerate(rows_by_section[section]):
            recs = copy.deepcopy(recs_list[i]) if i < len(recs_list) else []
            _, _, row = refs(section, copy.deepcopy(row), rename=index.rename)
            hit, reversed_ = index.match(section, row)
            if hit:
                if reversed_:
                    for r in recs:
                        r["note"] = (r["note"] + "; " if r.get("note") else "") + "orientation reversed"
                big["provenance"].setdefault(hit, []).extend(recs)
                if section.startswith("entities."):
                    index.alias(row, hit, index.key_name.get(hit))
                continue
            section_rows(ext, section, create=True).append(row)
            big["provenance"][index.add_new(section, row)] = recs
    big["hops"] = compute_hops(big, index)
    return big


def compute_hops(big: Dict[str, Any], index: Optional[_Index] = None) -> Dict[str, Optional[int]]:
    """Base rows 0. Edges run only through shared GROUNDED, non-currency entities (PLAN 2.1; ATP or
    water would otherwise make everything hop 1). An extension process is 1 + the smallest hop among
    its edge entities; an extension entity takes the smallest hop of the processes naming it; a
    location row or state takes its entity's / users' hop. Unreachable -> None (full view only)."""
    index = index or _Index(big)
    rows = list(keyed_rows(big))
    hops: Dict[str, Optional[int]] = {}
    ent_hop: Dict[str, int] = {}   # edge entity key -> hop
    ext_procs = []
    for section, key, row, is_base in rows:
        if is_base:
            hops[key] = 0
            if section.startswith("entities."):
                ent_hop[key] = 0
        elif section.startswith("processes."):
            names = refs(section, row)[0]
            ext_procs.append((key, {e for e in map(index.edge, names) if e}, {index.ident(n) for n in names}))
    changed = True
    while changed:  # ponytail: relax-until-stable, O(rounds * processes); BFS if overlays get large
        changed = False
        for key, edges, _ in ext_procs:
            near = [ent_hop[e] for e in edges if e in ent_hop]
            if near and (hops.get(key) is None or min(near) + 1 < hops[key]):
                hops[key] = min(near) + 1
                changed = True
            if hops.get(key) is not None:
                for e in edges:
                    if e not in ent_hop or hops[key] < ent_hop[e]:
                        ent_hop[e] = hops[key]
                        changed = True
    member_hop = dict(ent_hop)  # any entity a reached process names, edge or not
    for key, _, members in ext_procs:
        if hops.get(key) is not None:
            for e in members:
                member_hop[e] = min(member_hop.get(e, hops[key]), hops[key])

    def ext(h):  # an extension row is never hop 0, even when it touches the base directly
        return None if h is None else max(h, 1)

    state_hop: Dict[str, int] = {}
    for section, key, row, is_base in rows:
        if is_base:
            continue
        if section.startswith("entities."):
            hops[key] = ext(member_hop.get(key))
        elif section.startswith("element_locations."):
            ents = refs(section, row)[0]
            hops[key] = ext(member_hop.get(index.ident(ents[0]))) if ents else None
        elif section.startswith("processes."):
            hops.setdefault(key, None)
        if section != STATES and hops.get(key) is not None:
            for s in refs(section, row)[1]:
                state_hop[norm(s)] = min(state_hop.get(norm(s), hops[key]), hops[key])
    for section, key, row, is_base in rows:
        if not is_base and section == STATES:
            hops[key] = state_hop.get(norm(row.get("name") if isinstance(row, dict) else None))
    return hops
