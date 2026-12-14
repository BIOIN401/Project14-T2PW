from __future__ import annotations

import argparse
import json
import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from t2pw.curation.apply_audit_patch import (
    APPLIED_PATCH_LOG_FILENAME,
    REJECTED_PATCH_LOG_FILENAME,
    apply_patch_with_policy,
    committed_change_count,
)
from t2pw.pipeline.reaction_preservation_validator import load_locked_reaction_manifest
from t2pw.pipeline.reaction_lock_manifest import MANIFEST_FILENAME
from t2pw.pipeline.lineage import (
    LineageEntry,
    LineageError,
    LineageSource,
    record as record_lineage,
)
try:
    from t2pw.llm.client import chat, chat_with_tools
except ModuleNotFoundError as exc:  # pragma: no cover - exercised only when optional LLM deps are absent
    _LLM_IMPORT_ERROR = exc

    def chat(*args: Any, **kwargs: Any) -> str:
        raise RuntimeError(f"LLM client dependencies are not available: {_LLM_IMPORT_ERROR}") from _LLM_IMPORT_ERROR

    def chat_with_tools(*args: Any, **kwargs: Any) -> str:
        raise RuntimeError(f"LLM client dependencies are not available: {_LLM_IMPORT_ERROR}") from _LLM_IMPORT_ERROR
from t2pw.paths import PROMPTS_DIR
from t2pw.mapping.map_ids import (
    HttpClient,
    PathBankDbResolver,
    lookup_compound_api_background,
    lookup_hmdb_background,
    lookup_protein_api_background,
    map_compound_all,
    map_protein_uniprot,
)


def _safe_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _safe_list(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def _load_nearby_locked_manifest(*paths: Path) -> Any | None:
    seen_dirs: set[Path] = set()
    for path in paths:
        parent = path if path.is_dir() else path.parent
        if parent in seen_dirs:
            continue
        seen_dirs.add(parent)
        manifest = load_locked_reaction_manifest(parent / MANIFEST_FILENAME)
        if manifest is not None:
            return manifest
    return None


def _normalize(value: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", re.sub(r"\s+", " ", (value or "").strip().casefold()))


def _canonical(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "").strip())


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", _normalize(value)).strip("_") or "state"


#: The stage every entry written here names. A row this stage filled was NOT stated by
#: the paper, so ``paper_stated`` is not available to it whatever it fills in; a
#: consumer that cannot separate a gap-filled row from a paper-stated one cannot tell a
#: re-derivation from a leak, which is the ambiguity these records close.
_GAP_LINEAGE_STAGE = "gap_resolution"

#: Gap resolution reads the payload, PathBank and the web APIs -- never the paper text --
#: so the only honest answer it has to "did the paper state this?" is that it never
#: looked. Collapsing that into ``not_explicit`` would assert a check this stage skipped.
_GAP_LINEAGE_PAPER_EXPLICIT = "not_evaluated"


def _record_gap_lineage(
    row: Any,
    *,
    origin: str,
    support: str,
    reason: str,
    sources: Tuple[LineageSource, ...] = (),
    review_required: bool = False,
    uncertainty: str = "",
    errors: Optional[List[str]] = None,
) -> bool:
    """Attribute one gap-filled row to this stage, in place. Returns whether it wrote.

    Attribution is positional (F-004: :class:`LineageEntry` carries no entity id), so
    ``row`` must be the row that owns the change -- never a sibling, an index, or a
    parallel structure. :func:`record_lineage` re-emits every entry already there, so an
    earlier stage's attribution survives and is never overwritten.

    A malformed lineage arriving on ``row`` is reported through ``errors``, not raised:
    recording provenance must not change which gaps this stage resolves, and a stage
    that died on a bad inbound record would change exactly that.
    """
    if not isinstance(row, dict):
        return False
    try:
        record_lineage(
            row,
            LineageEntry(
                stage=_GAP_LINEAGE_STAGE,
                origin=origin,
                support=support,
                paper_explicit=_GAP_LINEAGE_PAPER_EXPLICIT,
                reason=reason,
                review_required=review_required,
                uncertainty=uncertainty,
                sources=sources,
            ),
        )
    except LineageError as exc:
        if errors is not None:
            errors.append(str(exc))
        return False
    return True


def _location_lineage_facts(
    chosen_location: str,
    candidates: List[Dict[str, Any]],
    *,
    kind: str,
    name: str,
) -> Dict[str, Any]:
    """What actually backs ``chosen_location``, read off the candidate that was chosen.

    A retrieved PathBank location record is a named source, so a row placed on it is
    ``database_grounded``. Its support is ``indirect``: the record reports where this
    entity is seen in OTHER pathways, which supports this pathway's placement only by
    implication. The whole-cell fallback is backed by nothing -- it is this stage's own
    inference, and it says so and asks for review rather than borrowing the evidence of
    a candidate that was never selected.
    """
    chosen = _normalize(chosen_location)
    match = next(
        (
            candidate
            for candidate in candidates
            if isinstance(candidate, dict)
            and chosen
            and _normalize(str(candidate.get("location") or "")) == chosen
        ),
        None,
    )
    source_name = _canonical(str(_safe_dict(match).get("source") or ""))
    if match is None or not source_name or source_name == "default":
        return {
            "origin": "inferred",
            "support": "unsupported",
            "sources": (),
            "review_required": True,
            "uncertainty": (
                "no location evidence was retrieved for this entity; the compartment is "
                "this stage's default, not a reported one"
            ),
        }
    locator = f"{kind}={name}"
    evidence = _canonical(str(match.get("evidence") or ""))
    return {
        "origin": "database_grounded",
        "support": "indirect",
        "sources": (
            LineageSource(
                source_id=_canonical(chosen_location),
                source_type=source_name,
                locator=f"{locator}; {evidence}" if evidence else locator,
            ),
        ),
        "review_required": False,
        "uncertainty": "",
    }


def _mapped_id_lineage_sources(
    mapped_ids: Dict[str, Any], selected: Dict[str, Any]
) -> Tuple[LineageSource, ...]:
    """One source per identifier committed, each pointing at the record it names.

    An identifier that resolves to nothing names no record, so it yields no source --
    and an origin that requires one then records nothing at all, rather than claiming a
    database backing this stage cannot produce.
    """
    locator = _canonical(str(selected.get("provider") or "")) or _canonical(
        str(selected.get("source") or "")
    )
    sources: List[LineageSource] = []
    for key, value in sorted(mapped_ids.items(), key=lambda item: str(item[0])):
        identifier = _canonical(str(value))
        if not identifier:
            continue
        sources.append(
            LineageSource(
                source_id=identifier, source_type=_canonical(str(key)), locator=locator
            )
        )
    return tuple(sources)


def _species_confidence(row: Dict[str, Any]) -> float:
    meta = _safe_dict(row.get("mapping_meta"))
    species_resolution = _safe_dict(meta.get("species_resolution"))
    mapping_resolution = _safe_dict(meta.get("resolution"))
    return max(
        _to_float(row.get("confidence")),
        _to_float(species_resolution.get("confidence")),
        _to_float(mapping_resolution.get("confidence")),
    )


def _species_usage_counts(entities: Dict[str, Any]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for bucket in ("proteins", "protein_complexes"):
        for item in _safe_list(entities.get(bucket)):
            if not isinstance(item, dict):
                continue
            species = (
                item.get("species")
                or item.get("organism")
                or item.get("species_name")
                or _safe_dict(item.get("species_ref")).get("name")
                or ""
            )
            if not isinstance(species, str):
                continue
            norm = _normalize(species)
            if norm:
                counts[norm] = counts.get(norm, 0) + 1
    return counts


def _extract_global_organism(payload: Dict[str, Any]) -> str:
    entities = _safe_dict(payload.get("entities"))
    species_rows: List[Tuple[str, Dict[str, Any], int]] = []
    seen_species = set()
    for index, item in enumerate(_safe_list(entities.get("species"))):
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            continue
        name = _canonical(item["name"])
        norm = _normalize(name)
        if not name or not norm or norm in seen_species:
            continue
        seen_species.add(norm)
        species_rows.append((name, item, index))
    if len(species_rows) == 1:
        return species_rows[0][0]
    if len(species_rows) > 1:
        usage_counts = _species_usage_counts(entities)

        def score(entry: Tuple[str, Dict[str, Any], int]) -> Tuple[float, int, int, int]:
            name, row, index = entry
            has_db_id = int(bool(row.get("pathbank_species_id") or row.get("species_id") or row.get("taxonomy_id")))
            return (_species_confidence(row), usage_counts.get(_normalize(name), 0), has_db_id, -index)

        return max(species_rows, key=score)[0]
    biological_states = _safe_list(payload.get("biological_states"))
    state_species = {
        (state.get("species") or "").strip()
        for state in biological_states
        if isinstance(state, dict) and isinstance(state.get("species"), str) and state.get("species").strip()
    }
    if len(state_species) == 1:
        return sorted(state_species)[0]
    return ""


def infer_entity_species(
    payload: Dict[str, Any],
    *,
    entity_type: str,
    entity_name: str,
    use_llm: bool = True,
    temperature: float = 0.0,
    max_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """Infer a species name for a protein/protein-complex gap.

    This is intentionally narrow so ID mapping can call it as a species-only
    gap resolver without invoking the broader stage-3 enrichment workflow.
    """
    name = _canonical(entity_name)
    kind = _canonical(entity_type).lower()
    if not name or kind not in {"protein", "protein_complex"}:
        return {"status": "unmapped", "reason": "invalid_entity", "name": "", "confidence": 0.0}
    if not use_llm:
        return {"status": "unmapped", "reason": "llm_disabled", "name": "", "confidence": 0.0}

    entities = _safe_dict(payload.get("entities"))
    species_rows = [
        {
            "name": _canonical(str(row.get("name", ""))),
            "taxonomy_id": _canonical(str(row.get("taxonomy_id") or row.get("taxonomy-id") or "")),
            "pathbank_species_id": row.get("pathbank_species_id") or row.get("species_id") or row.get("pathwhiz_id"),
        }
        for row in _safe_list(entities.get("species"))
        if isinstance(row, dict) and _canonical(str(row.get("name", "")))
    ][:8]
    biological_states = [
        {
            "name": _canonical(str(state.get("name", ""))),
            "species": _canonical(str(state.get("species") or state.get("organism") or state.get("species_name") or "")),
            "subcellular_location": _canonical(str(state.get("subcellular_location", ""))),
        }
        for state in _safe_list(payload.get("biological_states"))
        if isinstance(state, dict)
    ][:12]
    metadata = _safe_dict(payload.get("metadata"))
    processes = _safe_dict(payload.get("processes"))
    reaction_evidence: List[Dict[str, Any]] = []
    for reaction in _safe_list(processes.get("reactions"))[:12]:
        if not isinstance(reaction, dict):
            continue
        enzymes = [
            enz for enz in _safe_list(reaction.get("enzymes"))
            if isinstance(enz, dict) and name.casefold() in json.dumps(enz, ensure_ascii=False).casefold()
        ]
        if enzymes:
            reaction_evidence.append(
                {
                    "reaction": _canonical(str(reaction.get("name", ""))),
                    "evidence": _canonical(str(reaction.get("evidence", "")))[:280],
                    "enzymes": enzymes[:3],
                }
            )
    prompt = {
        "task": "Infer the organism/species for this protein or protein complex.",
        "entity": {"type": kind, "name": name},
        "metadata": metadata,
        "known_pathway_species": species_rows,
        "biological_states": biological_states,
        "reaction_evidence": reaction_evidence[:6],
        "rules": [
            "Return JSON only with keys: name, taxonomy_id, confidence, reason.",
            "Use a known_pathway_species name when the context clearly indicates it.",
            "If the species cannot be inferred, return an empty name and confidence 0.",
            "Do not infer a species from generic protein names alone (e.g., 'kinase', 'transferase', 'reductase', 'oxidase' are generic — do not infer species from these).",
            "If known_pathway_species is empty and biological_states carry no species field, return empty name and confidence 0.",
            "For multi-example review documents: infer species only from local evidence directly associated with the entity's named example. Do not infer species from a global review-level species list that may contain species from other examples.",
            "If a protein candidate's organism conflicts with the known selected-example organism, return empty name and confidence 0 unless the text explicitly supports that organism for this entity.",
            "For selected examples from review papers: species may be inferred from the producer organism of the same local example when the protein is explicitly described as part of that example's biosynthesis. For instance, if obafluorin is stated to be produced by Pseudomonas fluorescens and ObaG is described as an enzyme in obafluorin biosynthesis, Pseudomonas fluorescens is a valid species inference for ObaG.",
        ],
    }
    system = "You are a strict biological species resolver. Return only compact JSON. Never infer species from ambiguous or generic evidence."
    raw = ""
    try:
        raw = chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
            temperature=float(temperature),
            max_tokens=max_tokens,
            response_json=True,
            model_env_var="OPENROUTER_GAP_MODEL",
            stage_name="gap resolver",
        )
        parsed = _extract_json_object(raw) or {}
        species_name = _canonical(str(parsed.get("name") or parsed.get("species") or ""))
        confidence = max(0.0, min(1.0, float(parsed.get("confidence", 0.0) or 0.0)))
        if not species_name or confidence < 0.55:
            return {
                "status": "unmapped",
                "reason": str(parsed.get("reason") or "low_confidence"),
                "name": "",
                "confidence": confidence,
                "raw": raw[:400],
            }
        return {
            "status": "mapped",
            "name": species_name,
            "taxonomy_id": _canonical(str(parsed.get("taxonomy_id") or "")),
            "confidence": confidence,
            "reason": _canonical(str(parsed.get("reason") or "llm_inferred_species")),
            "raw": raw[:400],
        }
    except Exception as exc:  # noqa: BLE001
        return {"status": "unmapped", "reason": f"llm_error:{exc}", "name": "", "confidence": 0.0, "raw": raw[:400]}


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    raw = (text or "").strip()
    if not raw:
        return None
    if raw.startswith("```"):
        raw = raw.replace("```json", "```").replace("```", "").strip()
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        obj = json.loads(raw[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _index_locations(payload: Dict[str, Any], *, key: str, field: str) -> Dict[str, List[Dict[str, Any]]]:
    rows = _safe_list(_safe_dict(payload.get("element_locations")).get(key))
    out: Dict[str, List[Dict[str, Any]]] = {}
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        name = (row.get(field) or "").strip() if isinstance(row.get(field), str) else ""
        if not name:
            continue
        out.setdefault(name, []).append({"index": idx, "row": row})
    return out


def _state_context_key(
    *,
    species: str = "",
    subcellular_location: str = "",
    cell_type: str = "",
    tissue: str = "",
) -> Tuple[str, str, str, str]:
    return (
        _normalize(species),
        _normalize(subcellular_location),
        _normalize(cell_type),
        _normalize(tissue),
    )


def _state_maps(payload: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], Dict[Tuple[str, str, str, str], str]]:
    by_name: Dict[str, Dict[str, Any]] = {}
    by_context: Dict[Tuple[str, str, str, str], str] = {}
    for state in _safe_list(payload.get("biological_states")):
        if not isinstance(state, dict):
            continue
        name = (state.get("name") or "").strip() if isinstance(state.get("name"), str) else ""
        if not name:
            continue
        by_name[name] = state
        location = (state.get("subcellular_location") or "").strip() if isinstance(state.get("subcellular_location"), str) else ""
        species = (state.get("species") or state.get("organism") or "").strip() if isinstance(state.get("species") or state.get("organism"), str) else ""
        cell_type = (state.get("cell_type") or "").strip() if isinstance(state.get("cell_type"), str) else ""
        tissue = (state.get("tissue") or "").strip() if isinstance(state.get("tissue"), str) else ""
        if species and location:
            by_context.setdefault(
                _state_context_key(
                    species=species,
                    subcellular_location=location,
                    cell_type=cell_type,
                    tissue=tissue,
                ),
                name,
            )
    return by_name, by_context


_CANONICAL_COMPARTMENT_VOCAB = {
    "cytosol", "nucleus", "mitochondrion", "mitochondrial_matrix",
    "endoplasmic_reticulum", "golgi", "lysosome", "peroxisome",
    "plasma_membrane", "extracellular", "endosome",
}

# Maps common synonyms/aliases to canonical compartment names.
_COMPARTMENT_ALIAS_MAP: Dict[str, str] = {
    "cytoplasm": "cytosol",
    "cytosolic": "cytosol",
    "cytoplasmic": "cytosol",
    "mitochondria": "mitochondrion",
    "mitochondrial": "mitochondrion",
    "mitochondrial matrix": "mitochondrial_matrix",
    "er": "endoplasmic_reticulum",
    "endoplasmic reticulum": "endoplasmic_reticulum",
    "golgi apparatus": "golgi",
    "golgi body": "golgi",
    "cell membrane": "plasma_membrane",
    "plasma membrane": "plasma_membrane",
    "extracellular space": "extracellular",
    "extracellular matrix": "extracellular",
    "nuclear": "nucleus",
    "peroxisomal": "peroxisome",
    "lysosomal": "lysosome",
    "endosomal": "endosome",
}

_EUKARYOTIC_ONLY_LOCATION_TERMS = {
    "chloroplast",
    "endoplasmic reticulum",
    "endoplasmic reticulum membrane",
    "endosome",
    "er membrane",
    "golgi",
    "golgi apparatus",
    "lysosome",
    "mitochondria",
    "mitochondrial matrix",
    "mitochondrial membrane",
    "mitochondrion",
    "nuclear membrane",
    "nucleus",
    "peroxisome",
    "vacuole",
}
_NEUTRAL_LOCATION_TERMS = {
    "cell",
    "cell membrane",
    "cytoplasm",
    "cytosol",
    "extracellular",
    "extracellular space",
    "inner membrane",
    "outer membrane",
    "periplasm",
    "plasma membrane",
}
_PROKARYOTIC_ORGANISM_MARKERS = {
    "archaea",
    "bacteria",
    "prokaryote",
    "pseudomonas",
    "escherichia",
    "bacillus",
    "streptomyces",
    "staphylococcus",
    "salmonella",
    "klebsiella",
    "mycobacterium",
    "cyanobacter",
}
_EUKARYOTIC_ORGANISM_MARKERS = {
    "eukaryota",
    "animalia",
    "fungi",
    "metazoa",
    "plantae",
    "arabidopsis",
    "homo sapiens",
    "saccharomyces",
}


def _resolve_canonical_compartment(location: str) -> str:
    """Return canonical compartment name for location, or empty string if no match."""
    if not location:
        return ""
    norm = location.strip().lower()
    if norm in _CANONICAL_COMPARTMENT_VOCAB:
        return norm
    alias = _COMPARTMENT_ALIAS_MAP.get(norm, "")
    if alias:
        return alias
    # Try matching against vocab by checking if location contains a vocab term.
    for term in _CANONICAL_COMPARTMENT_VOCAB:
        if term in norm:
            return term
    return ""


def _organism_taxonomy_context(payload: Dict[str, Any], organism: str) -> Dict[str, str]:
    organism_name = _canonical(organism)
    organism_norm = _normalize(organism_name)
    entities = _safe_dict(payload.get("entities"))
    matched: Dict[str, Any] = {}
    for row in _safe_list(entities.get("species")):
        if not isinstance(row, dict):
            continue
        row_name = _canonical(str(row.get("name") or row.get("species") or ""))
        if organism_norm and _normalize(row_name) == organism_norm:
            matched = row
            break
        if not organism_norm and not matched and row_name:
            matched = row

    taxonomy_id = _canonical(
        str(
            matched.get("taxonomy_id")
            or matched.get("taxonomy-id")
            or matched.get("ncbi_taxonomy_id")
            or ""
        )
    )
    lineage_parts = [
        matched.get("domain"),
        matched.get("kingdom"),
        matched.get("superkingdom"),
        matched.get("lineage"),
        matched.get("taxonomy_lineage"),
    ]
    lineage = " ".join(str(part) for part in lineage_parts if _canonical(str(part or "")))
    classification_text = _normalize(" ".join((organism_name, taxonomy_id, lineage)))
    if taxonomy_id in {"2", "2157"} or any(
        marker in classification_text for marker in _PROKARYOTIC_ORGANISM_MARKERS
    ):
        cell_type = "prokaryote"
    elif taxonomy_id == "2759" or any(
        marker in classification_text for marker in _EUKARYOTIC_ORGANISM_MARKERS
    ):
        cell_type = "eukaryote"
    else:
        cell_type = "unknown"
    return {
        "organism": organism_name,
        "taxonomy_id": taxonomy_id,
        "lineage": _canonical(lineage),
        "cell_type": cell_type,
    }


def _location_term_matches(location: str, terms: set[str]) -> bool:
    normalized = _normalize(location)
    padded = f" {normalized} "
    return any(f" {_normalize(term)} " in padded for term in terms)


def _location_has_source_support(candidate: Dict[str, Any]) -> bool:
    if candidate.get("source_supported") is True:
        return True
    source = _normalize(str(candidate.get("source") or ""))
    evidence = _normalize(str(candidate.get("evidence") or ""))
    return source in {"source text", "biological state", "explicit", "user"} or any(
        marker in evidence for marker in ("source text", "explicit evidence", "biological state")
    )


def _rank_compatible_location_candidates(
    candidates: List[Dict[str, Any]],
    *,
    organism_context: Dict[str, str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    cell_type = organism_context.get("cell_type", "unknown")
    ranked: List[Tuple[Tuple[int, int, int, float, int], Dict[str, Any]]] = []
    rejected: List[Dict[str, Any]] = []
    for index, raw_candidate in enumerate(candidates):
        if not isinstance(raw_candidate, dict):
            continue
        candidate = dict(raw_candidate)
        location = _canonical(str(candidate.get("location") or ""))
        if not location:
            continue
        eukaryotic_only = _location_term_matches(location, _EUKARYOTIC_ONLY_LOCATION_TERMS)
        neutral = _location_term_matches(location, _NEUTRAL_LOCATION_TERMS)
        source_supported = _location_has_source_support(candidate)
        if cell_type == "prokaryote" and eukaryotic_only:
            candidate["organism_compatibility"] = "incompatible_eukaryotic_organelle"
            candidate["organism_context"] = dict(organism_context)
            rejected.append(candidate)
            continue

        if cell_type == "unknown" and eukaryotic_only:
            compatibility_rank = 0
            compatibility = "uncertain_eukaryotic_organelle"
        else:
            compatibility_rank = 2 if cell_type != "unknown" or neutral else 1
            compatibility = "compatible" if cell_type != "unknown" else "uncertain"
        candidate["organism_compatibility"] = compatibility
        candidate["organism_context"] = dict(organism_context)
        score = _to_float(candidate.get("score"))
        sort_key = (
            1 if source_supported else 0,
            compatibility_rank,
            1 if neutral else 0,
            score,
            -index,
        )
        ranked.append((sort_key, candidate))
    ranked.sort(key=lambda entry: entry[0], reverse=True)
    return [candidate for _, candidate in ranked], rejected


def _ensure_biological_state(
    payload: Dict[str, Any],
    location: str,
    species: str,
    *,
    cell_type: str = "",
    tissue: str = "",
) -> str:
    states = payload.setdefault("biological_states", [])
    if not isinstance(states, list):
        states = []
        payload["biological_states"] = states
    by_name, by_context = _state_maps(payload)
    context_key = _state_context_key(
        species=species,
        subcellular_location=location,
        cell_type=cell_type,
        tissue=tissue,
    )
    existing_name = by_context.get(context_key)
    if existing_name:
        return existing_name
    if not _canonical(species) or not _canonical(location):
        return ""
    name_parts = [species, location, cell_type, tissue]
    candidate_name = f"AutoState_{_slug('_'.join(part for part in name_parts if _canonical(part)))}"
    used = set(by_name.keys())
    if candidate_name in used:
        i = 2
        while f"{candidate_name}_{i}" in used:
            i += 1
        candidate_name = f"{candidate_name}_{i}"
    canonical = _resolve_canonical_compartment(location)
    state_obj: Dict[str, Any] = {"name": candidate_name, "subcellular_location": _canonical(location)}
    if canonical:
        state_obj["compartment_canonical"] = canonical
    if species:
        state_obj["species"] = species
    if cell_type:
        state_obj["cell_type"] = cell_type
    if tissue:
        state_obj["tissue"] = tissue
    states.append(state_obj)
    return candidate_name


def _db_location_candidates(db: Optional[PathBankDbResolver], *, kind: str, name: str, max_items: int = 6) -> List[Dict[str, Any]]:
    if not db or not db.available():
        return []
    term = _canonical(name)
    if not term:
        return []
    if kind == "compound":
        sql = (
            "SELECT sl.name AS location, COUNT(*) AS freq "
            "FROM compounds c "
            "JOIN compound_locations cl ON cl.compound_id = c.id "
            "JOIN biological_states bs ON bs.id = cl.biological_state_id "
            "JOIN subcellular_locations sl ON sl.id = bs.subcellular_location_id "
            "WHERE LOWER(c.name)=LOWER(%s) "
            "   OR LOWER(c.short_name)=LOWER(%s) "
            "   OR LOWER(c.synonyms) LIKE LOWER(%s) "
            "GROUP BY sl.name "
            "ORDER BY freq DESC "
            f"LIMIT {int(max_items)}"
        )
    else:
        sql = (
            "SELECT sl.name AS location, COUNT(*) AS freq "
            "FROM proteins p "
            "JOIN protein_locations pl ON pl.protein_id = p.id "
            "JOIN biological_states bs ON bs.id = pl.biological_state_id "
            "JOIN subcellular_locations sl ON sl.id = bs.subcellular_location_id "
            "WHERE LOWER(p.name)=LOWER(%s) "
            "   OR LOWER(p.gene_name)=LOWER(%s) "
            "   OR LOWER(p.synonyms) LIKE LOWER(%s) "
            "GROUP BY sl.name "
            "ORDER BY freq DESC "
            f"LIMIT {int(max_items)}"
        )
    rows = db._query(sql, (term, term, f"%{term}%"))  # pylint: disable=protected-access
    out: List[Dict[str, Any]] = []
    for row in rows:
        loc = (row.get("location") or "").strip() if isinstance(row.get("location"), str) else ""
        if not loc:
            continue
        out.append(
            {
                "location": loc,
                "score": float(row.get("freq") or 0.0),
                "source": "pathbank_db",
                "evidence": f"location_frequency={int(row.get('freq') or 0)}",
            }
        )
    return out


def _llm_choose_location(
    *,
    kind: str,
    name: str,
    candidates: List[Dict[str, Any]],
    use_llm: bool,
    temperature: float,
    max_tokens: Optional[int],
) -> Dict[str, Any]:
    if not candidates:
        return {"choice": "", "confidence": 0.0, "reason": "no_candidates", "source": "none"}
    if len(candidates) == 1:
        only = candidates[0]
        return {
            "choice": only.get("location", ""),
            "confidence": 0.95,
            "reason": "single_candidate",
            "source": "deterministic",
        }
    if not use_llm:
        top = candidates[0]
        return {
            "choice": top.get("location", ""),
            "confidence": min(0.95, 0.55 + 0.08 * len(candidates)),
            "reason": "deterministic_top_candidate",
            "source": "deterministic",
        }

    prompt = {
        "task": "Choose best subcellular location for missing entity location.",
        "entity_type": kind,
        "entity_name": name,
        "candidate_locations": candidates,
        "rules": [
            "Pick exactly one candidate location from candidate_locations.",
            "Do not invent locations outside candidate list.",
            "Prefer higher evidence score and biological plausibility.",
            "Return JSON only with keys: choice, confidence, reason.",
            "If no candidate is explicitly supported by source text evidence, biological_state evidence, or high-confidence DB context, return choice '' (empty string) with confidence 0 and reason 'no_supported_candidate'.",
            "Do NOT assign default compartments (e.g., cytosol, cell) for review-derived partial biosynthetic examples or natural-product pathway snippets when the compartment is not stated in the source text.",
            "Allowing no selection is correct when the evidence is absent — do not force a location solely to fill the field.",
        ],
    }
    system = (
        "You are a strict location resolver. Return only JSON. "
        "Never invent a location not present in candidate list. "
        "Returning an empty choice is correct when no candidate is well-supported."
    )
    try:
        raw = chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
            temperature=float(temperature),
            max_tokens=max_tokens,
            response_json=True,
            model_env_var="OPENROUTER_GAP_MODEL",
            stage_name="gap resolver",
        )
        parsed = _extract_json_object(raw) or {}
        choice = _canonical(str(parsed.get("choice", "")))
        confidence = float(parsed.get("confidence", 0.0) or 0.0)
        reason = str(parsed.get("reason", "") or "").strip()
        if choice and any(_normalize(choice) == _normalize(str(c.get("location", ""))) for c in candidates):
            return {
                "choice": choice,
                "confidence": max(0.0, min(1.0, confidence)),
                "reason": reason or "llm_selected_candidate",
                "source": "llm",
                "raw": raw[:400],
            }
        return {
            "choice": candidates[0].get("location", ""),
            "confidence": 0.55,
            "reason": "llm_invalid_choice_fallback_top",
            "source": "llm_fallback",
            "raw": raw[:400],
        }
    except Exception as exc:  # noqa: BLE001
        top = candidates[0]
        return {
            "choice": top.get("location", ""),
            "confidence": 0.55,
            "reason": f"llm_error_fallback:{exc}",
            "source": "deterministic_fallback",
        }


def _issue_key(kind: str, name: str) -> str:
    return f"{kind}:{_normalize(name)}"


def _present(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (int, float)):
        return value > 0
    return bool(value)


def _first_present(row: Dict[str, Any], *keys: str) -> Any:
    for key in keys:
        value = row.get(key)
        if _present(value):
            return value
    return None


def _row_species_name(row: Dict[str, Any]) -> str:
    ref = _safe_dict(row.get("species_ref"))
    return _canonical(
        str(
            row.get("species")
            or row.get("organism")
            or row.get("species_name")
            or ref.get("name")
            or ""
        )
    )


def _has_species_ref(row: Dict[str, Any]) -> bool:
    ref = _safe_dict(row.get("species_ref"))
    return bool(
        _row_species_name(row)
        or _first_present(row, "pathbank_species_id", "species_id", "pw_species_id")
        or _first_present(ref, "pathbank_species_id", "species_id", "pw_species_id")
    )


def _has_entity_db_id(row: Dict[str, Any], kind: str) -> bool:
    if kind == "species":
        return bool(_first_present(row, "pathbank_species_id", "species_id", "pw_species_id", "pathwhiz_id"))
    if kind == "compound":
        return bool(
            _first_present(
                row,
                "pathbank_compound_id",
                "pw_compound_id",
                "pwc_id",
                "pathwhiz_id",
            )
            or _safe_dict(row.get("mapped_ids"))
        )
    if kind == "protein":
        return bool(
            _first_present(row, "pathbank_protein_id", "pw_protein_id", "pathwhiz_id")
            or _safe_dict(row.get("mapped_ids"))
        )
    if kind == "protein_complex":
        return bool(
            _first_present(
                row,
                "pathbank_protein_complex_id",
                "pathbank_complex_id",
                "pw_complex_id",
                "pathwhiz_id",
            )
            or _safe_dict(row.get("mapped_ids"))
        )
    return bool(_safe_dict(row.get("mapped_ids")))


def _component_name(value: Any) -> str:
    if isinstance(value, str):
        return _canonical(value)
    if isinstance(value, dict):
        return _canonical(
            str(
                value.get("name")
                or value.get("protein")
                or value.get("component")
                or value.get("entity")
                or ""
            )
        )
    return ""


def _component_has_stoichiometry(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    return _present(value.get("stoichiometry")) or _present(value.get("coefficient"))


def _component_is_resolved(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    if _first_present(value, "pathbank_protein_id", "pw_protein_id", "pathwhiz_id"):
        return True
    mapped_ids = _safe_dict(value.get("mapped_ids"))
    if mapped_ids.get("uniprot") or mapped_ids.get("pathbank_protein_id") or mapped_ids.get("pw_protein_id"):
        return True
    return str(value.get("mapping_status") or "").strip().lower() == "mapped"


def _protein_member_identity(row: Dict[str, Any]) -> Dict[str, Any]:
    identity: Dict[str, Any] = {}
    for field in ("pathbank_protein_id", "pw_protein_id", "pathwhiz_id"):
        if _present(row.get(field)):
            identity[field] = row[field]

    mapped_ids = dict(_safe_dict(row.get("mapped_ids")))
    mapping_meta = _safe_dict(row.get("mapping_meta"))
    for source_field, mapped_field in (
        ("uniprot", "uniprot"),
        ("uniprot_id", "uniprot"),
        ("drugbank", "drugbank"),
        ("drugbank_id", "drugbank"),
    ):
        value = _canonical(str(row.get(source_field) or mapping_meta.get(source_field) or ""))
        if value and not mapped_ids.get(mapped_field):
            mapped_ids[mapped_field] = value
    if mapped_ids:
        identity["mapped_ids"] = mapped_ids
    return identity


def _mapped_proteins_by_name(entities: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    indexed: Dict[str, Dict[str, Any]] = {}
    for row in _safe_list(entities.get("proteins")):
        if not isinstance(row, dict):
            continue
        name = _canonical(str(row.get("name") or ""))
        identity = _protein_member_identity(row)
        if name and identity:
            indexed.setdefault(_normalize(name), row)
    return indexed


def _resolve_declared_complex_components(
    complex_row: Dict[str, Any],
    *,
    complex_index: int,
    proteins_by_name: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    original_components = _safe_list(complex_row.get("components"))
    structured_components: List[Dict[str, Any]] = []
    resolved_components: List[Dict[str, Any]] = []
    unresolved_components: List[Dict[str, Any]] = []
    missing_stoichiometry: List[Dict[str, Any]] = []

    for component_index, raw_component in enumerate(original_components):
        component_name = _component_name(raw_component)
        pointer = f"/entities/protein_complexes/{complex_index}/components/{component_index}"
        component = dict(raw_component) if isinstance(raw_component, dict) else {}
        if component_name:
            component["name"] = component_name

        declared_protein = proteins_by_name.get(_normalize(component_name)) if component_name else None
        member_identity = _protein_member_identity(declared_protein) if declared_protein else {}
        if declared_protein is not None and member_identity:
            component["name"] = _canonical(str(declared_protein.get("name") or component_name))
            existing_ids = _safe_dict(component.get("mapped_ids"))
            declared_ids = _safe_dict(member_identity.get("mapped_ids"))
            if declared_ids or existing_ids:
                component["mapped_ids"] = {**existing_ids, **declared_ids}
            for field in ("pathbank_protein_id", "pw_protein_id", "pathwhiz_id"):
                if _present(member_identity.get(field)):
                    component[field] = member_identity[field]
            component["mapping_status"] = "mapped"
            resolved_components.append(
                {
                    "component_index": component_index,
                    "component": component["name"],
                    "path": pointer,
                }
            )
        else:
            unresolved_components.append(
                {
                    "component_index": component_index,
                    "component": component_name or f"component_{component_index}",
                    "path": pointer,
                    "code": "component_protein_unresolved",
                }
            )

        if not _component_has_stoichiometry(component):
            missing_stoichiometry.append(
                {
                    "component_index": component_index,
                    "component": component_name or f"component_{component_index}",
                    "path": pointer,
                    "code": "component_missing_stoichiometry",
                    "resolution_owner": "audit",
                }
            )
        structured_components.append(component)

    if structured_components != original_components:
        complex_row["components"] = structured_components
    return {
        "changed": structured_components != original_components,
        "resolved_components": resolved_components,
        "unresolved_components": unresolved_components,
        "missing_stoichiometry": missing_stoichiometry,
    }


def _refresh_complex_component_issue(issue: Dict[str, Any], resolution: Dict[str, Any]) -> None:
    unresolved_components = _safe_list(resolution.get("unresolved_components"))
    missing_stoichiometry = _safe_list(resolution.get("missing_stoichiometry"))
    issue["component_protein_unresolved"] = bool(unresolved_components)
    issue["unresolved_components"] = unresolved_components
    issue["component_missing_stoichiometry"] = bool(missing_stoichiometry)
    issue["missing_component_stoichiometry"] = missing_stoichiometry
    issue["needs_id_mapping"] = False
    issue["complex_level_id_optional"] = True

    reasons = [
        reason
        for reason in _safe_list(issue.get("reasons"))
        if reason not in {"protein_complex_missing_id_mapping", "component_protein_unresolved", "component_missing_stoichiometry"}
    ]
    missing_fields = [
        field
        for field in _safe_list(issue.get("missing_fields"))
        if field not in {"pathbank_protein_complex_id", "components.pathbank_protein_id", "components.stoichiometry"}
    ]
    if unresolved_components:
        reasons.append("component_protein_unresolved")
        missing_fields.append("components.member_identity")
    if missing_stoichiometry:
        missing_fields.append("components.stoichiometry")
    # An unstated stoichiometry is reported (above) but is deliberately not a
    # reason to hold the issue open: PathWhiz accepts a nil coefficient, and any
    # stoichiometry patch the enrichment agent produced would be discarded by
    # _defer_complex_stoichiometry_patches anyway. Keeping it out of `reasons`
    # stops a complex whose only gap is an unstated count from burning an
    # enrichment round-trip on every run.
    issue["reasons"] = reasons
    issue["missing_fields"] = missing_fields
    issue["resolved_by_gap_resolver"] = not bool(reasons)


def _defer_complex_stoichiometry_patches(
    patches: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    allowed: List[Dict[str, Any]] = []
    deferred: List[Dict[str, Any]] = []
    pattern = re.compile(
        r"^/entities/protein_complexes/\d+/components/\d+/(?:stoichiometry|coefficient)$"
    )
    for patch in patches:
        if not isinstance(patch, dict):
            continue
        if pattern.match(_canonical(str(patch.get("path") or ""))):
            deferred.append(
                {
                    **patch,
                    "deferred_reason": "component_stoichiometry_requires_source_evidence_or_audit",
                    "resolution_owner": "audit",
                }
            )
            continue
        allowed.append(patch)
    return allowed, deferred


def _append_unresolved_stage3_issues(
    report: Dict[str, Any], issues: List[Dict[str, Any]]
) -> None:
    stage3 = _safe_dict(report.get("stage3"))
    destination = stage3.setdefault("unresolved_issues", [])
    if not isinstance(destination, list):
        destination = []
        stage3["unresolved_issues"] = destination
    existing = {
        (str(issue.get("code") or ""), str(issue.get("path") or ""))
        for issue in destination
        if isinstance(issue, dict)
    }
    for issue in issues:
        identity = (str(issue.get("code") or ""), str(issue.get("path") or ""))
        if identity in existing:
            continue
        destination.append(dict(issue))
        existing.add(identity)


def _indexed_locations(payload: Dict[str, Any]) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    locations = _safe_dict(payload.get("element_locations"))
    out: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        "compound": {},
        "protein": {},
        "protein_complex": {},
    }
    specs = [
        ("compound_locations", "compound", "compound"),
        ("protein_locations", "protein", "protein"),
        ("protein_locations", "protein_complex", "protein_complex"),
        # Protein complexes are still often stored in the legacy protein key.
        ("protein_locations", "protein_complex", "protein"),
    ]
    for list_key, kind, name_field in specs:
        for idx, row in enumerate(_safe_list(locations.get(list_key))):
            if not isinstance(row, dict):
                continue
            name = _canonical(str(row.get(name_field) or ""))
            if not name:
                continue
            out.setdefault(kind, {}).setdefault(name, []).append({"index": idx, "row": row, "list_key": list_key})
    return out


def _location_gap_fields(location_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    has_location_row = bool(location_rows)
    has_location_state = any(
        isinstance(_safe_dict(wrap.get("row")).get("biological_state"), str)
        and _safe_dict(wrap.get("row")).get("biological_state", "").strip()
        for wrap in location_rows
    )
    return {
        "needs_location_link": not has_location_row,
        "needs_location_state_fill": has_location_row and not has_location_state,
        "visible_entity_missing_location": not has_location_row,
    }


def _compound_unmapped_after_db_pass(row: Dict[str, Any]) -> bool:
    if _first_present(row, "pathbank_compound_id", "pw_compound_id", "pwc_id", "pathwhiz_id"):
        return False
    meta = _safe_dict(row.get("mapping_meta"))
    resolution = _safe_dict(meta.get("resolution"))
    providers = meta.get("providers")
    provider_text = " ".join(str(p) for p in providers) if isinstance(providers, list) else str(meta.get("provider") or "")
    source_text = str(meta.get("source") or "")
    db_attempted = bool(resolution or "pathbank" in provider_text.casefold() or source_text.casefold() == "db")
    if not db_attempted:
        return False
    status = str(resolution.get("status") or "").strip().lower()
    issue = str(resolution.get("issue") or "").strip().lower()
    return status in {"unresolved", "ambiguous"} or issue in {"no_db_candidates", "db_unavailable"}


def _direct_protein_complex_enzyme_issues(
    payload: Dict[str, Any],
    *,
    protein_names: set[str],
    complex_names: set[str],
) -> List[Dict[str, Any]]:
    issues: List[Dict[str, Any]] = []
    processes = _safe_dict(payload.get("processes"))
    complexish = re.compile(r"\b(complex|holoenzyme|heterodimer|homodimer|multimer|subunit)\b|:", re.IGNORECASE)
    for reaction_idx, reaction in enumerate(_safe_list(processes.get("reactions"))):
        if not isinstance(reaction, dict):
            continue
        reaction_name = _canonical(str(reaction.get("name") or reaction.get("id") or f"reaction_{reaction_idx}"))
        rows: List[Tuple[str, int, Dict[str, Any]]] = []
        rows.extend(("enzymes", idx, row) for idx, row in enumerate(_safe_list(reaction.get("enzymes"))) if isinstance(row, dict))
        rows.extend(("modifiers", idx, row) for idx, row in enumerate(_safe_list(reaction.get("modifiers"))) if isinstance(row, dict))
        for list_key, row_idx, row in rows:
            entity_name = _canonical(str(row.get("protein") or row.get("protein_name") or ""))
            if not entity_name and str(row.get("entity_type") or "").strip().lower() == "protein":
                entity_name = _canonical(str(row.get("entity") or row.get("name") or ""))
            if not entity_name:
                continue
            norm = _normalize(entity_name)
            requires_complex = norm in complex_names or bool(complexish.search(entity_name))
            represented_as_protein = "protein" in row or str(row.get("entity_type") or "").strip().lower() == "protein"
            if represented_as_protein and requires_complex:
                issues.append(
                    {
                        "issue_key": f"enzyme_direct_protein_requires_complex:{reaction_idx}:{row_idx}:{_normalize(entity_name)}",
                        "entity_type": "reaction_modifier",
                        "name": entity_name,
                        "reaction": reaction_name,
                        "path": f"/processes/reactions/{reaction_idx}/{list_key}/{row_idx}",
                        "enzyme_still_direct_protein_when_complex_required": True,
                        "protein_entity_exists": norm in protein_names,
                        "protein_complex_entity_exists": norm in complex_names,
                        "missing_fields": ["protein_complex_reference"],
                        "reasons": ["enzyme_direct_protein_requires_complex"],
                    }
                )
    return issues


def _collect_stage3_issues(payload: Dict[str, Any], *, max_items: int) -> List[Dict[str, Any]]:
    entities = _safe_dict(payload.get("entities"))
    locations_by_kind = _indexed_locations(payload)
    issues: List[Dict[str, Any]] = []

    for idx, item in enumerate(_safe_list(entities.get("species"))):
        if not isinstance(item, dict):
            continue
        name = _canonical(str(item.get("name") or item.get("common_name") or item.get("taxonomy_id") or f"species_{idx}"))
        if not _has_entity_db_id(item, "species"):
            issues.append(
                {
                    "issue_key": _issue_key("species", name),
                    "entity_type": "species",
                    "name": name,
                    "path": f"/entities/species/{idx}",
                    "needs_id_mapping": True,
                    "species_missing_db_id": True,
                    "taxonomy_id": _canonical(str(item.get("taxonomy_id") or "")),
                    "missing_fields": ["pathbank_species_id"],
                    "reasons": ["species_missing_db_id"],
                }
            )

    for idx, state in enumerate(_safe_list(payload.get("biological_states"))):
        if not isinstance(state, dict):
            continue
        name = _canonical(str(state.get("name") or f"biological_state_{idx}"))
        missing_fields: List[str] = []
        reasons: List[str] = []
        needs_species = not _has_species_ref(state)
        # OQ-12: a state that has a tissue or a cell type already says where it is.
        needs_subcellular_location = not any(
            _canonical(str(state.get(key) or "")) for key in ("subcellular_location", "tissue", "cell_type")
        )
        if needs_species:
            missing_fields.append("species")
            reasons.append("biological_state_missing_species")
        if needs_subcellular_location:
            missing_fields.append("subcellular_location")
            reasons.append("biological_state_missing_subcellular_location")
        if missing_fields:
            issues.append(
                {
                    "issue_key": _issue_key("biological_state", name),
                    "entity_type": "biological_state",
                    "name": name,
                    "path": f"/biological_states/{idx}",
                    "needs_species": needs_species,
                    "needs_subcellular_location": needs_subcellular_location,
                    "missing_fields": missing_fields,
                    "reasons": reasons,
                }
            )

    for kind, rows in [("protein", _safe_list(entities.get("proteins"))), ("compound", _safe_list(entities.get("compounds")))]:
        for idx, item in enumerate(rows):
            if not isinstance(item, dict):
                continue
            name = _canonical(str(item.get("name", "")))
            if not name:
                continue
            location_fields = _location_gap_fields(locations_by_kind.get(kind, {}).get(name, []))
            needs_id_mapping = not _has_entity_db_id(item, kind)
            needs_species = kind == "protein" and not _has_species_ref(item)
            compound_missing_class_type = bool(
                kind == "compound"
                and not _canonical(str(item.get("class") or item.get("type") or item.get("compound_class") or item.get("compound_type") or ""))
            )
            compound_unmapped_after_db_pass = bool(kind == "compound" and _compound_unmapped_after_db_pass(item))
            missing_fields: List[str] = []
            reasons: List[str] = []
            if needs_id_mapping:
                missing_fields.append("mapped_ids")
                reasons.append("entity_missing_id_mapping")
            if needs_species:
                missing_fields.append("species")
                reasons.append("protein_missing_species")
            if compound_missing_class_type:
                missing_fields.append("class_or_type")
                reasons.append("compound_missing_class_type")
            if compound_unmapped_after_db_pass:
                reasons.append("compound_unmapped_after_db_pass")
            if bool(location_fields["needs_location_link"]):
                missing_fields.append("location")
                reasons.append("visible_entity_missing_location")
            if bool(location_fields["needs_location_state_fill"]):
                missing_fields.append("biological_state")
                reasons.append("location_row_missing_biological_state")
            issue = {
                "issue_key": _issue_key(kind, name),
                "entity_type": kind,
                "name": name,
                "path": f"/entities/{'proteins' if kind == 'protein' else 'compounds'}/{idx}",
                "needs_id_mapping": needs_id_mapping,
                "needs_location_link": bool(location_fields["needs_location_link"]),
                "needs_location_state_fill": bool(location_fields["needs_location_state_fill"]),
                "visible_entity_missing_location": bool(location_fields["visible_entity_missing_location"]),
                "needs_organism": needs_species,
                "needs_species": needs_species,
                "compound_missing_class_type": compound_missing_class_type,
                "compound_unmapped_after_db_pass": compound_unmapped_after_db_pass,
                "missing_fields": missing_fields,
                "reasons": reasons,
            }
            if reasons:
                issues.append(issue)

    for idx, item in enumerate(_safe_list(entities.get("protein_complexes"))):
        if not isinstance(item, dict):
            continue
        name = _canonical(str(item.get("name", "")))
        if not name:
            continue
        location_fields = _location_gap_fields(locations_by_kind.get("protein_complex", {}).get(name, []))
        components = _safe_list(item.get("components"))
        missing_stoich = []
        unresolved_components = []
        for component_idx, component in enumerate(components):
            component_name = _component_name(component) or f"component_{component_idx}"
            if not _component_has_stoichiometry(component):
                missing_stoich.append(
                    {"component_index": component_idx, "component": component_name, "path": f"/entities/protein_complexes/{idx}/components/{component_idx}"}
                )
            if not _component_is_resolved(component):
                unresolved_components.append(
                    {"component_index": component_idx, "component": component_name, "path": f"/entities/protein_complexes/{idx}/components/{component_idx}"}
                )
        needs_species = not _has_species_ref(item)
        missing_components = not bool(components)
        has_complex_db_id = _has_entity_db_id(item, "protein_complex")
        # A novel complex is valid from its member structure. A PathBank-level
        # complex ID is useful when available, but it is not a required gap.
        needs_id_mapping = False
        missing_fields = []
        reasons = []
        if needs_species:
            missing_fields.append("species")
            reasons.append("protein_complex_missing_species")
        if missing_components:
            missing_fields.append("components")
            reasons.append("protein_complex_missing_components")
        if missing_stoich:
            missing_fields.append("components.stoichiometry")
            reasons.append("component_missing_stoichiometry")
        if unresolved_components:
            missing_fields.append("components.pathbank_protein_id")
            reasons.append("component_protein_unresolved")
        if bool(location_fields["needs_location_link"]):
            missing_fields.append("location")
            reasons.append("visible_entity_missing_location")
        if bool(location_fields["needs_location_state_fill"]):
            missing_fields.append("biological_state")
            reasons.append("location_row_missing_biological_state")
        if reasons:
            issues.append(
                {
                    "issue_key": _issue_key("protein_complex", name),
                    "entity_type": "protein_complex",
                    "name": name,
                    "path": f"/entities/protein_complexes/{idx}",
                    "needs_id_mapping": needs_id_mapping,
                    "has_complex_db_id": has_complex_db_id,
                    "complex_level_id_optional": True,
                    "needs_species": needs_species,
                    "needs_location_link": bool(location_fields["needs_location_link"]),
                    "needs_location_state_fill": bool(location_fields["needs_location_state_fill"]),
                    "visible_entity_missing_location": bool(location_fields["visible_entity_missing_location"]),
                    "protein_complex_missing_components": missing_components,
                    "component_missing_stoichiometry": bool(missing_stoich),
                    "component_protein_unresolved": bool(unresolved_components),
                    "missing_component_stoichiometry": missing_stoich,
                    "unresolved_components": unresolved_components,
                    "missing_fields": missing_fields,
                    "reasons": reasons,
                }
            )

    protein_names = {
        _normalize(str(item.get("name") or ""))
        for item in _safe_list(entities.get("proteins"))
        if isinstance(item, dict) and _canonical(str(item.get("name") or ""))
    }
    complex_names = {
        _normalize(str(item.get("name") or ""))
        for item in _safe_list(entities.get("protein_complexes"))
        if isinstance(item, dict) and _canonical(str(item.get("name") or ""))
    }
    issues.extend(_direct_protein_complex_enzyme_issues(payload, protein_names=protein_names, complex_names=complex_names))
    return issues[: max(1, int(max_items))]


def _default_stage3_plan(issues: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    ops: List[Dict[str, Any]] = []
    for issue in issues:
        kind = _canonical(str(issue.get("entity_type", ""))).lower()
        ops.append(
            {
                "issue_key": issue.get("issue_key", ""),
                "resolve_ids": {"strategy": "db_then_api"},
                "resolve_location": {"strategy": "db_then_default"},
                "background": {"api_lookup": "auto", "hmdb_lookup": bool(kind == "compound"), "max_results": 6},
                "rationale": "default_plan",
            }
        )
    return ops


def _llm_plan_stage3(
    issues: List[Dict[str, Any]],
    *,
    use_llm: bool,
    temperature: float,
    max_tokens: Optional[int],
) -> Dict[str, Any]:
    if not issues or not use_llm:
        return {"source": "deterministic_default", "operations": _default_stage3_plan(issues), "raw": ""}

    prompt_obj = {
        "task": "Plan DB/API resolution operations for entity gaps.",
        "issues": issues,
        "rules": [
            "Return JSON only.",
            "Do not invent issue_key values outside provided list.",
            "Before planning any lookup, assign expected_entity_type from the source JSON: compound/cofactor/ion → compound databases only; protein/transporter/enzyme → protein databases only; protein_complex → complex lookup only after protein/component evidence exists; species → species lookup only; subcellular_location → location lookup only.",
            "For ambiguous abbreviations (PLP, FAD, CoA, SAM, TPP, NAD, NADP, etc.): require expanded source evidence or explicit local context before planning any lookup. Do not plan a protein lookup for a biochemical cofactor abbreviation.",
            "For resolve_ids.strategy use one of: db_then_api, api_then_db, db_only, api_only, skip.",
            "For resolve_location.strategy use one of: db_then_default, default_only, skip.",
            "For background.api_lookup use one of: auto, none, full.",
            "For background.hmdb_lookup use true only for compounds when additional ID context is useful.",
            "For background.max_results use an integer from 1 to 12.",
            "Plan should prefer deterministic evidence sources and minimize API calls.",
            "For multi-example review documents: include selected_example or candidate_example ownership in lookup context. Avoid broad global-review lookups that may return candidates from unrelated examples.",
        ],
        "output_schema": {
            "operations": [
                {
                    "issue_key": "string",
                    "resolve_ids": {"strategy": "db_then_api|api_then_db|db_only|api_only|skip"},
                    "resolve_location": {"strategy": "db_then_default|default_only|skip"},
                    "background": {"api_lookup": "auto|none|full", "hmdb_lookup": "boolean", "max_results": "integer"},
                    "rationale": "string",
                }
            ]
        },
    }
    system = "You are a strict planner for deterministic DB/API resolution. Output JSON only. Assign entity type before planning — type determines which databases to search."
    raw = ""
    try:
        raw = chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(prompt_obj, ensure_ascii=False)},
            ],
            temperature=float(temperature),
            max_tokens=max_tokens,
            response_json=True,
            model_env_var="OPENROUTER_GAP_MODEL",
            stage_name="gap resolver",
        )
        parsed = _extract_json_object(raw) or {}
        operations_raw = _safe_list(parsed.get("operations"))
        allowed_issue_keys = {str(i.get("issue_key", "")) for i in issues}
        out_ops: List[Dict[str, Any]] = []
        for op in operations_raw:
            if not isinstance(op, dict):
                continue
            issue_key = _canonical(str(op.get("issue_key", "")))
            if issue_key not in allowed_issue_keys:
                continue
            issue_obj = next((it for it in issues if str(it.get("issue_key", "")) == issue_key), {})
            issue_kind = _canonical(str(_safe_dict(issue_obj).get("entity_type", ""))).lower()
            ids_strategy = _canonical(str(_safe_dict(op.get("resolve_ids")).get("strategy", "db_then_api"))).lower()
            if ids_strategy not in {"db_then_api", "api_then_db", "db_only", "api_only", "skip"}:
                ids_strategy = "db_then_api"
            loc_strategy = _canonical(str(_safe_dict(op.get("resolve_location")).get("strategy", "db_then_default"))).lower()
            if loc_strategy not in {"db_then_default", "default_only", "skip"}:
                loc_strategy = "db_then_default"
            bg_raw = _safe_dict(op.get("background"))
            bg_api_lookup = _canonical(str(bg_raw.get("api_lookup", "auto"))).lower()
            if bg_api_lookup not in {"auto", "none", "full"}:
                bg_api_lookup = "auto"
            bg_hmdb_lookup = bool(bg_raw.get("hmdb_lookup", bool(issue_kind == "compound")))
            bg_max_results = int(bg_raw.get("max_results", 6) or 6)
            bg_max_results = max(1, min(12, bg_max_results))
            out_ops.append(
                {
                    "issue_key": issue_key,
                    "resolve_ids": {"strategy": ids_strategy},
                    "resolve_location": {"strategy": loc_strategy},
                    "background": {"api_lookup": bg_api_lookup, "hmdb_lookup": bg_hmdb_lookup, "max_results": bg_max_results},
                    "rationale": _canonical(str(op.get("rationale", ""))),
                }
            )
        if not out_ops:
            out_ops = _default_stage3_plan(issues)
            return {"source": "llm_empty_fallback_default", "operations": out_ops, "raw": raw[:500]}
        # Ensure one op per issue by filling missing with defaults.
        existing = {str(op.get("issue_key", "")) for op in out_ops}
        for fallback in _default_stage3_plan(issues):
            if str(fallback.get("issue_key", "")) not in existing:
                out_ops.append(fallback)
        return {"source": "llm", "operations": out_ops, "raw": raw[:500]}
    except Exception as exc:  # noqa: BLE001
        return {
            "source": "llm_error_fallback_default",
            "error": str(exc),
            "operations": _default_stage3_plan(issues),
            "raw": raw[:500],
        }


def _collect_id_candidates(kind: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    for result in results:
        if not isinstance(result, dict):
            continue
        if str(result.get("status", "")).strip().lower() != "mapped":
            continue
        mapped_ids = _safe_dict(result.get("mapped_ids"))
        if not mapped_ids:
            continue
        conf = float(result.get("confidence", 0.0) or 0.0)
        source = str(result.get("source", "")).strip() or "unknown"
        provider = str(result.get("provider", "")).strip() or "unknown"
        candidates.append(
            {
                "source": source,
                "provider": provider,
                "confidence": conf,
                "mapped_ids": mapped_ids,
                "chosen_rule": str(result.get("chosen_rule", "")).strip(),
            }
        )
    # deterministic ordering: confidence desc, prefer db ties
    candidates.sort(key=lambda c: (float(c.get("confidence", 0.0)), 1 if str(c.get("source", "")) == "db" else 0), reverse=True)
    return candidates


def _llm_choose_id_candidate(
    *,
    issue: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    background_context: Optional[Dict[str, Any]],
    use_llm: bool,
    temperature: float,
    max_tokens: Optional[int],
) -> Dict[str, Any]:
    if not candidates:
        return {"selected_index": -1, "confidence": 0.0, "reason": "no_candidates", "source": "none"}
    if len(candidates) == 1 or not use_llm:
        return {"selected_index": 0, "confidence": float(candidates[0].get("confidence", 0.0)), "reason": "deterministic_top", "source": "deterministic"}

    prompt_obj = {
        "task": "Select the best ID-mapping candidate.",
        "issue": issue,
        "candidates": candidates,
        "background_context": _safe_dict(background_context),
        "rules": [
            "Choose exactly one index from candidates by mapped ID quality and confidence.",
            "Selection priority (in order): (1) exact entity type match, (2) exact expanded-name or recognized synonym match, (3) organism/species match when relevant, (4) database-backed identifier quality, (5) confidence score.",
            "Confidence score must NOT override type or organism conflicts — type compatibility is a hard gate.",
            "Reject all candidates (return selected_index: -1) when ANY of the following apply:",
            "  - The candidate entity type conflicts with the source entity type (e.g., compound candidate for a protein entity).",
            "  - The candidate organism conflicts with the known selected-example species.",
            "  - The match is only an ambiguous abbreviation with no expanded-name confirmation (e.g., 'PLP' matching proteolipid protein when the source context is a biosynthesis cofactor).",
            "  - The candidate belongs to a different pathway or natural-product example than the source entity.",
            "  - All candidates have only weak synonym evidence despite high generic confidence scores.",
            "Do not force-select a candidate solely because confidence >= 0.55. Rejecting is correct when type or scope conflicts exist.",
            "Return JSON only with keys: selected_index, confidence, reason.",
        ],
    }
    try:
        raw = chat(
            [
                {"role": "system", "content": "You are a strict candidate selector. Output JSON only. Returning selected_index: -1 (reject all) is correct when type, organism, or scope conflicts exist."},
                {"role": "user", "content": json.dumps(prompt_obj, ensure_ascii=False)},
            ],
            temperature=float(temperature),
            max_tokens=max_tokens,
            response_json=True,
            model_env_var="OPENROUTER_GAP_MODEL",
            stage_name="gap resolver",
        )
        parsed = _extract_json_object(raw) or {}
        selected_index = int(parsed.get("selected_index", -1))
        if os.getenv("T2PW_ID_REJECT") == "1" and "selected_index" in parsed and selected_index == -1:
            # F24 (opt-in T2PW_ID_REJECT=1, read per call): -1 is the selector's explicit "reject all" (the prompt asks for it); it is not an invalid index, so no candidate is forced in
            return {"selected_index": -1, "confidence": 0.0, "reason": _canonical(str(parsed.get("reason", ""))) or "llm_rejected_all",
                    "source": "llm", "raw": raw[:400]}
        if 0 <= selected_index < len(candidates):
            return {
                "selected_index": selected_index,
                "confidence": float(parsed.get("confidence", candidates[selected_index].get("confidence", 0.0)) or 0.0),
                "reason": _canonical(str(parsed.get("reason", ""))) or "llm_selected",
                "source": "llm",
                "raw": raw[:400],
            }
        return {"selected_index": 0, "confidence": float(candidates[0].get("confidence", 0.0)), "reason": "llm_invalid_index_fallback", "source": "llm_fallback"}
    except Exception as exc:  # noqa: BLE001
        return {"selected_index": 0, "confidence": float(candidates[0].get("confidence", 0.0)), "reason": f"llm_error_fallback:{exc}", "source": "deterministic_fallback"}


def _id_candidates_from_hmdb_background(background: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen: set = set()
    rows = _safe_list(background.get("candidates"))
    for row in rows:
        if not isinstance(row, dict):
            continue
        hid = _canonical(str(row.get("hmdb_id", ""))).upper()
        if not hid or not hid.startswith("HMDB"):
            continue
        if hid in seen:
            continue
        seen.add(hid)
        score = float(row.get("score", 0.0) or 0.0)
        confidence = max(0.45, min(0.88, score))
        out.append(
            {
                "source": "api",
                "provider": "HMDB",
                "confidence": confidence,
                "mapped_ids": {"hmdb": hid},
                "chosen_rule": "stage3_hmdb_background_candidate",
            }
        )
    return out


def _id_candidates_from_api_background(kind: str, background: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen: set = set()
    rows = _safe_list(background.get("candidates"))
    if kind == "protein":
        for row in rows:
            if not isinstance(row, dict):
                continue
            accession = _canonical(str(row.get("accession", "")))
            if not accession:
                continue
            key = f"uniprot:{accession}"
            if key in seen:
                continue
            seen.add(key)
            raw_score = float(row.get("score", 0.0) or 0.0)
            confidence = max(0.42, min(0.9, raw_score))
            out.append(
                {
                    "source": "api",
                    "provider": "UniProt",
                    "confidence": confidence,
                    "mapped_ids": {"uniprot": accession},
                    "chosen_rule": "stage3_api_background_candidate",
                }
            )
    else:
        for row in rows:
            if not isinstance(row, dict):
                continue
            db = _canonical(str(row.get("database", ""))).lower()
            cid = _canonical(str(row.get("id", "")))
            if not db or not cid:
                continue
            key = f"{db}:{cid}"
            if key in seen:
                continue
            seen.add(key)
            raw_score = float(row.get("score", 0.0) or 0.0)
            confidence = max(0.42, min(0.9, raw_score))
            out.append(
                {
                    "source": "api",
                    "provider": "CompoundAPI",
                    "confidence": confidence,
                    "mapped_ids": {db: cid},
                    "chosen_rule": "stage3_api_background_candidate",
                }
            )
    return out


def _id_candidates_from_attempt_candidates(kind: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen: set = set()
    for result in results:
        if not isinstance(result, dict):
            continue
        source = _canonical(str(result.get("source", ""))) or "api"
        provider = _canonical(str(result.get("provider", ""))) or ("UniProt" if kind == "protein" else "CompoundAPI")
        rows = _safe_list(result.get("candidates"))
        for row in rows:
            if not isinstance(row, dict):
                continue
            mapped_ids: Dict[str, str] = {}
            if kind == "protein":
                accession = _canonical(str(row.get("accession", "")))
                if accession:
                    mapped_ids = {"uniprot": accession}
            else:
                db = _canonical(str(row.get("database", ""))).lower()
                cid = _canonical(str(row.get("id", "")))
                if db and cid:
                    mapped_ids = {db: cid}
            if not mapped_ids:
                continue
            norm_key = tuple(sorted((k, v) for k, v in mapped_ids.items()))
            if norm_key in seen:
                continue
            seen.add(norm_key)
            raw_score = float(row.get("score", result.get("confidence", 0.0)) or 0.0)
            if raw_score < 0.5:
                continue
            confidence = max(0.4, min(0.88, raw_score * 0.95))
            out.append(
                {
                    "source": source,
                    "provider": provider,
                    "confidence": confidence,
                    "mapped_ids": mapped_ids,
                    "chosen_rule": "stage3_attempt_candidate_promotion",
                }
            )
    return out


def _run_id_strategy(
    *,
    kind: str,
    name: str,
    organism: str,
    strategy: str,
    db: Optional[PathBankDbResolver],
    client: HttpClient,
) -> Dict[str, Any]:
    strategy_norm = _canonical(strategy).lower()
    if strategy_norm not in {"db_then_api", "api_then_db", "db_only", "api_only", "skip"}:
        strategy_norm = "db_then_api"

    ordered_sources: List[str] = []
    if strategy_norm == "skip":
        ordered_sources = []
    elif strategy_norm == "db_only":
        ordered_sources = ["db"]
    elif strategy_norm == "api_only":
        ordered_sources = ["api"]
    elif strategy_norm == "api_then_db":
        ordered_sources = ["api", "db"]
    else:
        ordered_sources = ["db", "api"]

    attempts: List[Dict[str, Any]] = []
    for source in ordered_sources:
        if source == "db":
            if kind == "protein":
                result = db.map_protein(name, organism) if db and db.available() else {"status": "unmapped", "reason": "db_unavailable", "source": "db", "provider": "PathBankDB"}
            else:
                result = db.map_compound(name) if db and db.available() else {"status": "unmapped", "reason": "db_unavailable", "source": "db", "provider": "PathBankDB"}
        else:
            if kind == "protein":
                result = map_protein_uniprot(client, name, organism)
                result.setdefault("provider", "UniProt")
                result.setdefault("source", "api")
            else:
                result = map_compound_all(client, name)
                result.setdefault("provider", "ChEBI/KEGG/HMDB")
                result.setdefault("source", "api")
        attempts.append(result)
        if str(result.get("status", "")).strip().lower() == "mapped":
            # keep gathering in case planner wants comparison; do not break
            continue
    return {"strategy": strategy_norm, "attempts": attempts}


def _map_ids_for_entity(
    *,
    kind: str,
    name: str,
    organism: str,
    id_source: str,
    db: Optional[PathBankDbResolver],
    client: HttpClient,
) -> Dict[str, Any]:
    mode = (id_source or "hybrid").strip().lower()
    if mode not in {"api", "db", "hybrid"}:
        mode = "hybrid"

    if kind == "protein":
        if mode in {"db", "hybrid"} and db and db.available():
            db_result = db.map_protein(name, organism)
            if db_result.get("status") == "mapped" or mode == "db":
                return db_result
        if mode in {"api", "hybrid"}:
            api_result = map_protein_uniprot(client, name, organism)
            api_result.setdefault("provider", "UniProt")
            api_result.setdefault("source", "api")
            return api_result
    else:
        if mode in {"db", "hybrid"} and db and db.available():
            db_result = db.map_compound(name)
            if db_result.get("status") == "mapped" or mode == "db":
                return db_result
        if mode in {"api", "hybrid"}:
            api_result = map_compound_all(client, name)
            api_result.setdefault("provider", "ChEBI/KEGG/HMDB")
            api_result.setdefault("source", "api")
            return api_result
    return {"status": "unmapped", "reason": "no_strategy"}


# ---------------------------------------------------------------------------
# Step 10 — Agentic enrichment helpers
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Agentic enrichment — tool schemas and prompt loader
# ---------------------------------------------------------------------------

def _function_tool(
    name: str,
    description: str,
    properties: Dict[str, Any],
    required: List[str],
) -> Dict[str, Any]:
    parameters: Dict[str, Any] = {
        "type": "object",
        "properties": properties,
    }
    if required:
        parameters["required"] = required
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }


_ID_OBJECT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "description": "Known identifiers supplied by the payload. Do not invent IDs.",
    "additionalProperties": {"type": "string"},
}


_ENRICHMENT_TOOLS: List[Dict[str, Any]] = [
    _function_tool(
        "lookup_species",
        "Return PathBank species candidates by name and/or taxonomy ID. This lookup returns candidates only.",
        {
            "name": {"type": "string", "description": "Species or organism name", "default": ""},
            "taxonomy_id": {"type": "string", "description": "NCBI taxonomy ID if present", "default": ""},
        },
        [],
    ),
    _function_tool(
        "lookup_subcellular_location",
        "Return PathBank subcellular location candidates by name. This lookup returns candidates only.",
        {"name": {"type": "string", "description": "Subcellular location name or synonym"}},
        ["name"],
    ),
    _function_tool(
        "lookup_biological_state",
        "Return PathBank biological state candidates for species + subcellular location, optionally narrowed by cell type/tissue.",
        {
            "species": {"type": "string", "description": "Species name"},
            "subcellular_location": {"type": "string", "description": "Subcellular location name"},
            "cell_type": {"type": "string", "description": "Optional cell type", "default": ""},
            "tissue": {"type": "string", "description": "Optional tissue", "default": ""},
        },
        ["species", "subcellular_location"],
    ),
    _function_tool(
        "lookup_compound_db",
        "Return PathBank compound candidates from DB IDs first, then name/synonym/fuzzy search. This lookup returns candidates only.",
        {
            "name": {"type": "string", "description": "Compound name or synonym", "default": ""},
            "ids": _ID_OBJECT_SCHEMA,
        },
        [],
    ),
    _function_tool(
        "lookup_protein_db",
        "Return PathBank protein candidates from direct IDs or species-aware name/gene search. Name/gene search requires species.",
        {
            "name": {"type": "string", "description": "Protein name or gene", "default": ""},
            "species": {"type": "string", "description": "Species name required for name/gene search", "default": ""},
            "ids": _ID_OBJECT_SCHEMA,
        },
        [],
    ),
    _function_tool(
        "lookup_protein_complex_db",
        "Return PathBank protein complex candidates by direct complex ID or complex name + species. This lookup returns candidates only.",
        {
            "name": {"type": "string", "description": "Protein complex name", "default": ""},
            "species": {"type": "string", "description": "Species name required for name search", "default": ""},
            "ids": _ID_OBJECT_SCHEMA,
        },
        [],
    ),
    _function_tool(
        "lookup_complex_by_component",
        "Return PathBank protein complex candidates containing a named protein component, filtered by species.",
        {
            "component_name": {"type": "string", "description": "Protein component name or gene"},
            "species": {"type": "string", "description": "Species name"},
        },
        ["component_name", "species"],
    ),
    _function_tool(
        "create_novel_compound",
        "Create a structured novel compound record for patching when DB lookup candidates are absent or unsafe. Does not create DB IDs.",
        {
            "name": {"type": "string", "description": "Compound name"},
            "compound_class": {"type": "string", "description": "Compound class/type if known", "default": ""},
            "reason": {"type": "string", "description": "Why this should be treated as novel", "default": ""},
        },
        ["name"],
    ),
    _function_tool(
        "create_novel_protein",
        "Create a structured novel protein record for patching when DB lookup candidates are absent or unsafe. Does not create DB IDs.",
        {
            "name": {"type": "string", "description": "Protein name"},
            "species": {"type": "string", "description": "Species name", "default": ""},
            "gene_name": {"type": "string", "description": "Gene symbol if known", "default": ""},
            "reason": {"type": "string", "description": "Why this should be treated as novel", "default": ""},
        },
        ["name"],
    ),
    _function_tool(
        "create_novel_complex",
        "Create a structured novel protein complex record around supplied components. Does not create DB IDs.",
        {
            "name": {"type": "string", "description": "Protein complex name"},
            "species": {"type": "string", "description": "Species name", "default": ""},
            "components": {
                "type": "array",
                "description": "Component records. Use DB IDs only if they came from lookup tools.",
                "items": {"type": "object"},
            },
            "reason": {"type": "string", "description": "Why this should be treated as novel", "default": ""},
        },
        ["name"],
    ),
    _function_tool(
        "propose_patch",
        "Commit a JSON patch operation to the pathway payload. Use this to write decisions based on tool results.",
        {
            "op": {
                "type": "string",
                "enum": ["add", "replace", "remove"],
                "description": "JSON patch operation type",
            },
            "path": {
                "type": "string",
                "description": "JSON Pointer path e.g. /entities/protein_complexes/0/species_id",
            },
            "value": {
                "description": "New value to write. Required for add/replace.",
            },
            "evidence": {
                "type": "string",
                "description": "One sentence explaining which tool result supports this patch",
            },
            "confidence": {
                "type": "number",
                "description": "Confidence score from 0.0 to 1.0",
            },
        },
        ["op", "path", "evidence", "confidence"],
    ),
    _function_tool(
        "lookup_compound",
        "Compatibility alias for lookup_compound_db. Returns candidates only.",
        {
            "name": {"type": "string", "description": "Compound name to look up"},
            "ids": _ID_OBJECT_SCHEMA,
        },
        ["name"],
    ),
    _function_tool(
        "lookup_protein",
        "Compatibility alias for lookup_protein_db. Returns candidates only.",
        {
            "name": {"type": "string", "description": "Protein name to look up"},
            "organism": {"type": "string", "description": "Organism/species name", "default": ""},
            "species": {"type": "string", "description": "Organism/species name", "default": ""},
            "ids": _ID_OBJECT_SCHEMA,
        },
        ["name"],
    ),
    _function_tool(
        "lookup_compartment_candidates",
        "Compatibility alias for lookup_subcellular_location/location evidence. Returns candidates only.",
        {
            "entity_name": {"type": "string", "description": "Name of the entity"},
            "entity_type": {
                "type": "string",
                "enum": ["compound", "protein", "protein_complex"],
                "description": "Entity type",
            },
        },
        ["entity_name", "entity_type"],
    ),
]

_ENRICHMENT_AGENTIC_SYSTEM_PROMPT: Optional[str] = None


def _get_enrichment_agentic_system_prompt() -> str:
    global _ENRICHMENT_AGENTIC_SYSTEM_PROMPT  # noqa: PLW0603
    if _ENRICHMENT_AGENTIC_SYSTEM_PROMPT is None:
        prompt_path = PROMPTS_DIR / "enrichment_agentic_system.txt"
        _ENRICHMENT_AGENTIC_SYSTEM_PROMPT = (
            prompt_path.read_text(encoding="utf-8")
            if prompt_path.exists()
            else "You are an enrichment agent. Use tools to look up IDs and propose patches."
        )
    return _ENRICHMENT_AGENTIC_SYSTEM_PROMPT


def _candidate_lookup_response(result: Dict[str, Any], *, max_candidates: int = 10) -> Dict[str, Any]:
    candidates = [dict(c) for c in _safe_list(result.get("candidates")) if isinstance(c, dict)][:max_candidates]
    if candidates and _safe_list(result.get("components")):
        candidates[0].setdefault("components", _safe_list(result.get("components")))
    if candidates and _safe_list(result.get("issues")):
        candidates[0].setdefault("issues", _safe_list(result.get("issues")))
    return {
        "status": str(result.get("status") or "unmapped"),
        "reason": str(result.get("reason") or ""),
        "source": str(result.get("source") or "pathbank_db"),
        "provider": str(result.get("provider") or "PathBankDB"),
        "chosen_rule": str(result.get("chosen_rule") or ""),
        "confidence": float(result.get("confidence", 0.0) or 0.0),
        "candidates": candidates,
    }


def _db_tool_unavailable(db: Optional[PathBankDbResolver]) -> Dict[str, Any]:
    return {
        "status": "unavailable",
        "reason": "db_unavailable",
        "source": "pathbank_db",
        "provider": "PathBankDB",
        "chosen_rule": "",
        "confidence": 0.0,
        "candidates": [],
        "last_error": getattr(db, "last_error", "") if db is not None else "db_not_configured",
    }


def _tool_ids(tool_args: Dict[str, Any]) -> Dict[str, str]:
    alias_map = {
        "pathwhiz_id": "pathwhiz_id",
        "pathbank_compound_id": "pathbank_compound_id",
        "pathbank_protein_id": "pathbank_protein_id",
        "pathbank_complex_id": "pathbank_protein_complex_id",
        "pathbank_protein_complex_id": "pathbank_protein_complex_id",
        "pw_compound_id": "pathbank_compound_id",
        "pw_protein_id": "pathbank_protein_id",
        "pw_complex_id": "pathbank_protein_complex_id",
        "pwc_id": "pwc_id",
        "hmdb_id": "hmdb",
        "hmdb": "hmdb",
        "kegg_id": "kegg",
        "kegg": "kegg",
        "chebi_id": "chebi",
        "chebi": "chebi",
        "pubchem_cid": "pubchem",
        "pubchem_id": "pubchem",
        "pubchem": "pubchem",
        "cas_id": "cas",
        "cas_number": "cas",
        "cas": "cas",
        "drugbank_id": "drugbank",
        "drugbank": "drugbank",
        "biocyc_id": "biocyc",
        "biocyc": "biocyc",
        "chemspider_id": "chemspider",
        "chemspider": "chemspider",
        "uniprot_id": "uniprot",
        "uniprot": "uniprot",
        "gene": "gene_name",
        "gene_name": "gene_name",
    }
    ids = dict(_safe_dict(tool_args.get("ids")))
    for key in alias_map:
        if key in tool_args and key not in ids:
            ids[key] = tool_args[key]
    out: Dict[str, str] = {}
    for key, value in ids.items():
        sval = _canonical(str(value or ""))
        if sval:
            out[alias_map.get(str(key), str(key))] = sval
    return out


def _first_lookup_with_candidates(*results: Dict[str, Any]) -> Dict[str, Any]:
    fallback: Dict[str, Any] = {
        "status": "unmapped",
        "reason": "no_lookup_attempted",
        "provider": "PathBankDB",
        "source": "db",
        "chosen_rule": "",
        "confidence": 0.0,
        "candidates": [],
    }
    for result in results:
        if not isinstance(result, dict):
            continue
        fallback = result
        if _safe_list(result.get("candidates")):
            return result
        if result.get("status") == "mapped":
            return result
    return fallback


def _lookup_compound_db_candidates(db: PathBankDbResolver, tool_args: Dict[str, Any]) -> Dict[str, Any]:
    ids = _tool_ids(tool_args)
    name = _canonical(str(tool_args.get("name") or ""))
    attempts: List[Dict[str, Any]] = []

    pathbank_id = ids.get("pathbank_compound_id") or ids.get("pathwhiz_id")
    if pathbank_id and hasattr(db, "_map_compound_by_pathbank_id"):
        attempts.append(db._map_compound_by_pathbank_id(pathbank_id))  # noqa: SLF001
    if ids.get("pwc_id") and hasattr(db, "_map_compound_by_pwc_id"):
        attempts.append(db._map_compound_by_pwc_id(ids["pwc_id"]))  # noqa: SLF001

    external_ids = {
        key: value
        for key, value in ids.items()
        if key in {"hmdb", "kegg", "chebi", "pubchem", "cas", "drugbank", "biocyc", "chemspider"}
    }
    if external_ids:
        attempts.append(db.map_compound_by_ids(external_ids))
    if name:
        attempts.append(db.map_compound_by_name(name))

    return _first_lookup_with_candidates(*attempts)


def _lookup_protein_db_candidates(db: PathBankDbResolver, tool_args: Dict[str, Any]) -> Dict[str, Any]:
    ids = _tool_ids(tool_args)
    name = _canonical(str(tool_args.get("name") or ""))
    species = _canonical(str(tool_args.get("species") or tool_args.get("organism") or ""))
    attempts: List[Dict[str, Any]] = []

    pathbank_id = ids.get("pathbank_protein_id") or ids.get("pathwhiz_id")
    if pathbank_id and hasattr(db, "_map_protein_by_pathbank_id"):
        attempts.append(db._map_protein_by_pathbank_id(pathbank_id))  # noqa: SLF001

    protein_ids = {key: value for key, value in ids.items() if key in {"uniprot", "gene_name"}}
    if protein_ids:
        attempts.append(db.map_protein_by_ids(protein_ids, species=species or None))
    if name:
        if species:
            attempts.append(db.map_protein_by_name_species(name, species))
        else:
            attempts.append(
                {
                    "status": "unmapped",
                    "reason": "needs_species",
                    "provider": "PathBankDB",
                    "source": "db",
                    "chosen_rule": "",
                    "confidence": 0.0,
                    "candidates": [],
                }
            )

    return _first_lookup_with_candidates(*attempts)


def _lookup_protein_complex_db_candidates(db: PathBankDbResolver, tool_args: Dict[str, Any]) -> Dict[str, Any]:
    ids = _tool_ids(tool_args)
    name = _canonical(str(tool_args.get("name") or ""))
    species = _canonical(str(tool_args.get("species") or tool_args.get("organism") or ""))
    attempts: List[Dict[str, Any]] = []

    pathbank_id = ids.get("pathbank_protein_complex_id") or ids.get("pathwhiz_id")
    if pathbank_id and hasattr(db, "_map_complex_by_pathbank_id"):
        attempts.append(db._map_complex_by_pathbank_id(pathbank_id))  # noqa: SLF001
    if name:
        if species:
            attempts.append(db.map_protein_complex(name, species))
        else:
            attempts.append(
                {
                    "status": "unmapped",
                    "reason": "needs_species",
                    "provider": "PathBankDB",
                    "source": "db",
                    "chosen_rule": "",
                    "confidence": 0.0,
                    "candidates": [],
                }
            )

    return _first_lookup_with_candidates(*attempts)


def _novel_compound_record(tool_args: Dict[str, Any]) -> Dict[str, Any]:
    name = _canonical(str(tool_args.get("name") or ""))
    record: Dict[str, Any] = {
        "name": name,
        "mapping_meta": {
            "provider": "novel",
            "source": "llm_tool",
            "resolution": {"status": "novel", "issue": "no_safe_db_candidate"},
        },
    }
    compound_class = _canonical(str(tool_args.get("compound_class") or tool_args.get("class") or tool_args.get("type") or ""))
    if compound_class:
        record["class"] = compound_class
    reason = _canonical(str(tool_args.get("reason") or ""))
    if reason:
        record["mapping_meta"]["novel_reason"] = reason
    return {"status": "novel", "record": record}


def _novel_protein_record(tool_args: Dict[str, Any]) -> Dict[str, Any]:
    name = _canonical(str(tool_args.get("name") or ""))
    species = _canonical(str(tool_args.get("species") or tool_args.get("organism") or ""))
    gene_name = _canonical(str(tool_args.get("gene_name") or tool_args.get("gene") or ""))
    record: Dict[str, Any] = {
        "name": name,
        "mapping_meta": {
            "provider": "novel",
            "source": "llm_tool",
            "resolution": {"status": "novel", "issue": "no_safe_db_candidate"},
        },
    }
    if species:
        record["species"] = species
    if gene_name:
        record["gene_name"] = gene_name
    reason = _canonical(str(tool_args.get("reason") or ""))
    if reason:
        record["mapping_meta"]["novel_reason"] = reason
    return {"status": "novel", "record": record}


def _novel_complex_record(tool_args: Dict[str, Any]) -> Dict[str, Any]:
    name = _canonical(str(tool_args.get("name") or ""))
    species = _canonical(str(tool_args.get("species") or tool_args.get("organism") or ""))
    components: List[Dict[str, Any]] = []
    for raw in _safe_list(tool_args.get("components")):
        if not isinstance(raw, dict):
            continue
        component = dict(raw)
        component.pop("pathbank_complex_id", None)
        component.pop("pathbank_protein_complex_id", None)
        if not _component_has_stoichiometry(component):
            component["stoichiometry"] = 1
        components.append(component)
    record: Dict[str, Any] = {
        "name": name,
        "components": components,
        "mapping_meta": {
            "provider": "novel",
            "source": "llm_tool",
            "resolution": {"status": "novel", "issue": "no_safe_db_candidate"},
        },
    }
    if species:
        record["species"] = species
    reason = _canonical(str(tool_args.get("reason") or ""))
    if reason:
        record["mapping_meta"]["novel_reason"] = reason
    return {"status": "novel", "record": record}


def _build_entity_index(payload: Dict[str, Any]) -> Dict[str, Tuple[str, int]]:
    """Return {normalized_name: (array_path_prefix, index)} for path construction.

    E.g. "glucose 6 phosphate" -> ("/entities/compounds", 3)
    so the entity's JSON pointer is /entities/compounds/3
    """
    out: Dict[str, Tuple[str, int]] = {}
    entities = _safe_dict(payload.get("entities"))
    for list_key, path_prefix in [
        ("species", "/entities/species"),
        ("compounds", "/entities/compounds"),
        ("proteins", "/entities/proteins"),
        ("protein_complexes", "/entities/protein_complexes"),
        ("nucleic_acids", "/entities/nucleic_acids"),
    ]:
        for idx, item in enumerate(_safe_list(entities.get(list_key))):
            if not isinstance(item, dict):
                continue
            name = _canonical(str(item.get("name", "")))
            if name:
                out[_normalize(name)] = (path_prefix, idx)
    for idx, item in enumerate(_safe_list(payload.get("biological_states"))):
        if not isinstance(item, dict):
            continue
        name = _canonical(str(item.get("name", "")))
        if name:
            out[_normalize(name)] = ("/biological_states", idx)
    return out


def _pre_fetch_for_flag(
    flag_type: str,
    flag_entry: Dict[str, Any],
    *,
    db: Optional[PathBankDbResolver],
    client: HttpClient,
    global_organism: str,
    max_candidates: int = 3,
) -> Dict[str, Any]:
    """Pre-fetch API/DB candidates for a single QA flag entry.

    Returns a dict with pre-fetched data to include in the enrichment LLM context.
    No LLM call is made here — this is pure deterministic API/DB retrieval.
    """
    entity_name = _canonical(str(flag_entry.get("entity", flag_entry.get("reaction", ""))))
    entity_type = _canonical(str(flag_entry.get("type", ""))).lower()

    result: Dict[str, Any] = {
        "flag_type": flag_type,
        "entity": entity_name,
        "entity_type": entity_type,
        "candidates": [],
    }

    if flag_type == "missing_ids":
        if entity_type in {"protein", "protein_complex"}:
            api_result = map_protein_uniprot(client, entity_name, global_organism)
            if api_result.get("status") == "mapped":
                result["candidates"].append(
                    {
                        "source": "UniProt",
                        "mapped_ids": _safe_dict(api_result.get("mapped_ids")),
                        "confidence": float(api_result.get("confidence", 0.8) or 0.8),
                    }
                )
            bg = lookup_protein_api_background(client, entity_name, global_organism, max_results=max_candidates)
            for cand in _safe_list(_safe_dict(bg).get("candidates", []))[:max_candidates]:
                if not isinstance(cand, dict):
                    continue
                acc = _canonical(str(cand.get("accession", "")))
                if acc:
                    result["candidates"].append(
                        {
                            "source": "UniProt",
                            "mapped_ids": {"uniprot": acc},
                            "name": _canonical(str(cand.get("name", ""))),
                            "confidence": float(cand.get("score", 0.7) or 0.7),
                        }
                    )
        else:
            # compound (default)
            api_result = map_compound_all(client, entity_name)
            if api_result.get("status") == "mapped":
                result["candidates"].append(
                    {
                        "source": "ChEBI/KEGG/HMDB",
                        "mapped_ids": _safe_dict(api_result.get("mapped_ids")),
                        "confidence": float(api_result.get("confidence", 0.8) or 0.8),
                    }
                )
            bg = lookup_compound_api_background(client, entity_name, max_results=max_candidates)
            for cand in _safe_list(_safe_dict(bg).get("candidates", []))[:max_candidates]:
                if not isinstance(cand, dict):
                    continue
                db_key = _canonical(str(cand.get("database", ""))).lower()
                cid = _canonical(str(cand.get("id", "")))
                if db_key and cid:
                    result["candidates"].append(
                        {
                            "source": db_key,
                            "mapped_ids": {db_key: cid},
                            "name": _canonical(str(cand.get("name", ""))),
                            "confidence": float(cand.get("score", 0.7) or 0.7),
                        }
                    )
            hmdb_bg = lookup_hmdb_background(client, entity_name, max_results=max_candidates)
            for cand in _safe_list(_safe_dict(hmdb_bg).get("candidates", []))[:max_candidates]:
                if not isinstance(cand, dict):
                    continue
                hid = _canonical(str(cand.get("hmdb_id", ""))).upper()
                if hid and hid.startswith("HMDB"):
                    result["candidates"].append(
                        {
                            "source": "HMDB",
                            "mapped_ids": {"hmdb": hid},
                            "name": _canonical(str(cand.get("name", ""))),
                            "confidence": float(cand.get("score", 0.7) or 0.7),
                        }
                    )

    elif flag_type == "missing_compartments":
        kind = entity_type if entity_type in {"compound", "protein"} else "compound"
        result["location_candidates"] = _db_location_candidates(db, kind=kind, name=entity_name, max_items=max_candidates)

    elif flag_type == "possible_complexes":
        bg = lookup_protein_api_background(client, entity_name, global_organism, max_results=max_candidates)
        result["uniprot_candidates"] = _safe_list(_safe_dict(bg).get("candidates", []))[:max_candidates]

    elif flag_type == "transport_like_reactions":
        result["note"] = "Reaction name or structure implies transport; consider whether a transport process is more appropriate."

    return result


def _format_enrichment_context(
    pre_fetched_items: List[Dict[str, Any]],
    entity_index: Dict[str, Tuple[str, int]],
) -> str:
    """Render pre-fetched candidates as a structured text block for the enrichment LLM."""
    lines: List[str] = []

    for entry in pre_fetched_items:
        flag_type = entry.get("flag_type", "")
        entity_name = entry.get("entity", "")
        entity_type = entry.get("entity_type", "")

        norm_name = _normalize(entity_name)
        path_info = entity_index.get(norm_name)
        json_path = f"{path_info[0]}/{path_info[1]}" if path_info else None

        lines.append("\n---")
        lines.append(f"ENTITY: {entity_name}")
        lines.append(f"TYPE: {entity_type or 'unknown'}")
        lines.append(f"FLAG: {flag_type}")
        if json_path:
            lines.append(f"JSON_PATH: {json_path}")

        if flag_type == "missing_ids":
            candidates = entry.get("candidates", [])
            if candidates:
                lines.append("API CANDIDATES:")
                for cand in candidates[:3]:
                    mids = cand.get("mapped_ids", {})
                    ids_str = " | ".join(f"{k}={v}" for k, v in mids.items() if v)
                    cand_name = cand.get("name", "")
                    conf = float(cand.get("confidence", 0.0))
                    name_part = f" | name: {cand_name}" if cand_name else ""
                    lines.append(f"  - {ids_str}{name_part} | confidence={conf:.2f}")
            else:
                lines.append("API CANDIDATES: none found")
            lines.append(
                "INSTRUCTION: Assign the best matching ID(s). "
                "If confidence < 0.60, emit a warning instead of a patch."
            )

        elif flag_type == "missing_compartments":
            loc_candidates = entry.get("location_candidates", [])
            if loc_candidates:
                lines.append("LOCATION CANDIDATES (from PathBank DB):")
                for lc in loc_candidates[:3]:
                    lines.append(
                        f"  - {lc.get('location', '')} | source={lc.get('source', '')} | score={lc.get('score', 0)}"
                    )
            else:
                lines.append("LOCATION CANDIDATES: none from DB — infer from entity class.")
            lines.append(
                "INSTRUCTION: Assign the most supported compartment. "
                "If uncertain, set provenance=inferred and confidence=0.70."
            )

        elif flag_type == "possible_complexes":
            uniprot_cands = entry.get("uniprot_candidates", [])
            if uniprot_cands:
                lines.append("UNIPROT CANDIDATES:")
                for uc in uniprot_cands[:3]:
                    acc = uc.get("accession", "")
                    cand_name = uc.get("name", "")
                    lines.append(f"  - UniProt:{acc} | {cand_name}")
            else:
                lines.append("UNIPROT CANDIDATES: none found")
            lines.append(
                "INSTRUCTION: If this is a known complex subunit, add a warning. "
                "Do not rename or reclassify the entity."
            )

        elif flag_type == "transport_like_reactions":
            lines.append(f"NOTE: {entry.get('note', '')}")
            lines.append(
                "INSTRUCTION: Do not modify the reaction. "
                "Add a warning entry if transport reclassification should be reviewed."
            )

    return "\n".join(lines)


def _run_enrichment_agent(
    payload: Dict[str, Any],
    qa_report: Dict[str, Any],
    *,
    db: Optional[PathBankDbResolver],
    client: HttpClient,
    global_organism: str,
    llm_temperature: float,
    llm_max_tokens: Optional[int],
    max_flags_per_type: int = 20,
    reaction_summary: Optional[str] = None,
    stage3_issues: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Agentic enrichment: LLM uses tools to look up IDs/compartments and propose patches.

    Returns (normalized_patches, enrichment_report).
    The patches use the same format as apply_audit_patch (op/evidence) after normalization.
    """
    flags = _safe_dict(qa_report.get("flags"))
    entity_index = _build_entity_index(payload)

    actionable = ["missing_ids", "missing_compartments", "possible_complexes", "transport_like_reactions"]
    flags_for_agent: Dict[str, Any] = {}
    total_flag_entries = 0
    for flag_type in actionable:
        entries = [e for e in _safe_list(flags.get(flag_type, [])) if isinstance(e, dict)][:max_flags_per_type]
        if entries:
            flags_for_agent[flag_type] = entries
            total_flag_entries += len(entries)
    stage3_for_agent = [
        issue for issue in _safe_list(stage3_issues)
        if isinstance(issue, dict) and _safe_list(issue.get("reasons"))
    ][: max(1, max_flags_per_type * 2)]

    enrichment_report: Dict[str, Any] = {
        "flags_processed": total_flag_entries,
        "stage3_issues_processed": len(stage3_for_agent),
    }

    if total_flag_entries == 0 and not stage3_for_agent:
        enrichment_report["patches_proposed"] = 0
        return [], enrichment_report

    accumulated_patches: List[Dict[str, Any]] = []
    tool_calls: List[Dict[str, Any]] = []

    def tool_executor(tool_name: str, tool_args: Dict[str, Any]) -> Any:
        result: Dict[str, Any]
        if tool_name in {"lookup_species"}:
            if db is None or not db.available():
                result = _db_tool_unavailable(db)
            else:
                result = _candidate_lookup_response(
                    db.find_species(
                        _canonical(str(tool_args.get("name") or "")),
                        taxonomy_id=_canonical(str(tool_args.get("taxonomy_id") or "")) or None,
                    )
                )

        elif tool_name in {"lookup_subcellular_location"}:
            if db is None or not db.available():
                result = _db_tool_unavailable(db)
            else:
                result = _candidate_lookup_response(db.find_subcellular_location(_canonical(str(tool_args.get("name") or ""))))

        elif tool_name in {"lookup_biological_state"}:
            if db is None or not db.available():
                result = _db_tool_unavailable(db)
            else:
                result = _candidate_lookup_response(
                    db.find_biological_state(
                        _canonical(str(tool_args.get("species") or "")),
                        _canonical(str(tool_args.get("subcellular_location") or "")),
                        cell_type=_canonical(str(tool_args.get("cell_type") or "")) or None,
                        tissue=_canonical(str(tool_args.get("tissue") or "")) or None,
                    )
                )

        elif tool_name in {"lookup_compound_db", "lookup_compound"}:
            if db is None or not db.available():
                result = _db_tool_unavailable(db)
            else:
                result = _candidate_lookup_response(_lookup_compound_db_candidates(db, tool_args))

        elif tool_name in {"lookup_protein_db", "lookup_protein"}:
            if db is None or not db.available():
                result = _db_tool_unavailable(db)
            else:
                result = _candidate_lookup_response(_lookup_protein_db_candidates(db, tool_args))

        elif tool_name in {"lookup_protein_complex_db"}:
            if db is None or not db.available():
                result = _db_tool_unavailable(db)
            else:
                result = _candidate_lookup_response(_lookup_protein_complex_db_candidates(db, tool_args))

        elif tool_name in {"lookup_complex_by_component"}:
            if db is None or not db.available():
                result = _db_tool_unavailable(db)
            else:
                result = _candidate_lookup_response(
                    db.find_complex_by_component(
                        _canonical(str(tool_args.get("component_name") or "")),
                        _canonical(str(tool_args.get("species") or tool_args.get("organism") or "")),
                    )
                )

        elif tool_name == "lookup_compartment_candidates":
            if db is None or not db.available():
                result = _db_tool_unavailable(db)
            else:
                entity_name = _canonical(str(tool_args.get("entity_name") or ""))
                entity_type = _canonical(str(tool_args.get("entity_type") or "compound")).lower()
                kind = entity_type if entity_type in {"compound", "protein"} else "protein"
                result = {
                    "status": "mapped",
                    "reason": "",
                    "source": "pathbank_db",
                    "provider": "PathBankDB",
                    "chosen_rule": "location_frequency",
                    "confidence": 0.0,
                    "candidates": _db_location_candidates(db, kind=kind, name=entity_name),
                }

        elif tool_name == "create_novel_compound":
            result = _novel_compound_record(tool_args)

        elif tool_name == "create_novel_protein":
            result = _novel_protein_record(tool_args)

        elif tool_name == "create_novel_complex":
            result = _novel_complex_record(tool_args)

        elif tool_name == "propose_patch":
            patch = {
                "op": tool_args.get("op"),
                "path": tool_args.get("path"),
                "value": tool_args.get("value"),
                "evidence": tool_args.get("evidence", ""),
                "confidence": tool_args.get("confidence", 0.7),
            }
            accumulated_patches.append(patch)
            result = {"accepted": True, "patch_index": len(accumulated_patches) - 1}

        else:
            result = {"error": f"unknown tool: {tool_name}"}

        tool_calls.append(
            {
                "tool": tool_name,
                "args": {k: v for k, v in tool_args.items() if k not in {"value", "components"}},
                "status": result.get("status", "ok") if isinstance(result, dict) else "ok",
                "candidate_count": len(_safe_list(result.get("candidates"))) if isinstance(result, dict) else 0,
            }
        )
        return result

    user_content_dict: Dict[str, Any] = {
        "task": "Process these QA flags and Stage 3 gap issues. Use DB lookup tools before patching DB-backed IDs.",
        "global_organism": global_organism,
        "entity_index": {k: list(v) for k, v in entity_index.items()},
        "qa_flags": flags_for_agent,
        "stage3_issues": stage3_for_agent,
        "rules": [
            "Lookup tools return candidates only; choose IDs only from returned candidates.",
            "If candidates are absent or unsafe, use create_novel_* and patch the structured novel record, not a DB ID.",
            "For protein and complex name searches, resolve or provide species first.",
            "For complexes, use lookup_species, lookup_protein_db or lookup_complex_by_component, then propose_patch for species/components.",
        ],
    }
    if reaction_summary and isinstance(reaction_summary, str) and reaction_summary.strip():
        user_content_dict["pathway_reaction_summary"] = reaction_summary.strip()
    user_content = json.dumps(user_content_dict, ensure_ascii=False)

    final_text = ""
    try:
        final_text = chat_with_tools(
            messages=[
                {"role": "system", "content": _get_enrichment_agentic_system_prompt()},
                {"role": "user", "content": user_content},
            ],
            tools=_ENRICHMENT_TOOLS,
            tool_executor=tool_executor,
            temperature=llm_temperature,
            max_tokens=llm_max_tokens,
            max_tool_rounds=15,
            model_env_var="OPENROUTER_GAP_MODEL",
            stage_name="gap resolver",
        )

        # Also try to parse patches from the final text response
        parsed = _extract_json_object(final_text) or {}
        final_response_patches = _safe_list(parsed.get("patches"))
        enrichment_report["warnings"] = _safe_list(parsed.get("warnings"))
        enrichment_report["raw"] = final_text[:800]

        # Merge: prefer mid-loop tool-call patches, deduplicate by (op, path)
        seen: Dict[Tuple[str, str], bool] = {}
        merged: List[Dict[str, Any]] = []
        for patch in accumulated_patches:
            key = (str(patch.get("op", "")), str(patch.get("path", "")))
            if key not in seen:
                seen[key] = True
                merged.append(patch)
        for patch in final_response_patches:
            if not isinstance(patch, dict):
                continue
            key = (str(patch.get("op", patch.get("action", ""))), str(patch.get("path", "")))
            if key not in seen:
                seen[key] = True
                merged.append(patch)

        enrichment_report["patches_from_tool_calls"] = len(accumulated_patches)
        enrichment_report["patches_from_final_response"] = len(final_response_patches)
        enrichment_report["patches_proposed"] = len(merged)
        enrichment_report["tool_calls"] = tool_calls

        # Normalize patch format → apply_audit_patch format (action → op, reason → evidence)
        normalized: List[Dict[str, Any]] = []
        for patch in merged:
            if not isinstance(patch, dict):
                continue
            norm = dict(patch)
            if "action" in norm and "op" not in norm:
                norm["op"] = norm.pop("action")
            if "reason" in norm and "evidence" not in norm:
                norm["evidence"] = norm.pop("reason")
            normalized.append(norm)

        return normalized, enrichment_report

    except Exception as exc:  # noqa: BLE001
        enrichment_report["error"] = str(exc)
        enrichment_report["raw"] = final_text[:400]
        enrichment_report["patches_proposed"] = 0
        enrichment_report["tool_calls"] = tool_calls
        return [], enrichment_report


def resolve_gaps(
    payload: Dict[str, Any],
    *,
    id_source: str = "hybrid",
    db_config: Optional[Dict[str, Any]] = None,
    use_llm: bool = True,
    llm_temperature: float = 0.15,
    llm_max_tokens: Optional[int] = None,
    max_items: int = 80,
    enable_id_resolution: bool = True,
    qa_report: Optional[Dict[str, Any]] = None,
    reaction_summary: Optional[str] = None,
    locked_manifest: Any | None = None,
    patch_log_dir: Path | None = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    working = deepcopy(payload)
    report: Dict[str, Any] = {
        "summary": {
            "mapped_ids_added": 0,
            "organisms_added": 0,
            "locations_added": 0,
            "location_states_filled": 0,
            "complex_components_structured": 0,
            "complex_components_resolved": 0,
            "complex_stoichiometry_issues_deferred": 0,
            "items_considered": 0,
        },
        "actions": [],
        "stage3": {
            "issues": [],
            "planner": {},
            "operations": [],
            "executions": [],
            "unresolved_issues": [],
        },
    }
    lineage_errors: List[str] = []
    entities = _safe_dict(working.get("entities"))
    elem_locs = _safe_dict(working.setdefault("element_locations", {}))
    if not isinstance(elem_locs.get("compound_locations"), list):
        elem_locs["compound_locations"] = []
    if not isinstance(elem_locs.get("protein_locations"), list):
        elem_locs["protein_locations"] = []

    global_organism = _extract_global_organism(working)
    client = HttpClient()
    db = PathBankDbResolver.from_env(db_config) if id_source in {"db", "hybrid"} else None

    issues = _collect_stage3_issues(working, max_items=max_items)
    report["summary"]["items_considered"] = len(issues)
    report["stage3"]["issues"] = issues
    plan = _llm_plan_stage3(
        issues,
        use_llm=use_llm,
        temperature=llm_temperature,
        max_tokens=llm_max_tokens,
    )
    report["stage3"]["planner"] = {
        "source": plan.get("source", ""),
        "error": plan.get("error", ""),
        "raw": plan.get("raw", ""),
    }
    operations = _safe_list(plan.get("operations"))[: max(1, int(max_items))]
    report["stage3"]["operations"] = operations

    issue_by_key = {str(issue.get("issue_key", "")): issue for issue in issues if isinstance(issue, dict)}
    entity_by_key: Dict[str, Dict[str, Any]] = {}
    for kind, rows in [
        ("protein", _safe_list(entities.get("proteins"))),
        ("compound", _safe_list(entities.get("compounds"))),
        ("protein_complex", _safe_list(entities.get("protein_complexes"))),
    ]:
        for row in rows:
            if not isinstance(row, dict):
                continue
            name = _canonical(str(row.get("name", "")))
            if not name:
                continue
            entity_by_key[_issue_key(kind, name)] = row
    proteins_by_name = _mapped_proteins_by_name(entities)

    fallback_location = "cell"
    for op in operations:
        if not isinstance(op, dict):
            continue
        issue_key = _canonical(str(op.get("issue_key", "")))
        issue = _safe_dict(issue_by_key.get(issue_key))
        item = entity_by_key.get(issue_key)
        if not issue or not isinstance(item, dict):
            report["stage3"]["executions"].append(
                {"issue_key": issue_key, "status": "skipped", "reason": "issue_not_found"}
            )
            continue

        kind = _canonical(str(issue.get("entity_type", "")))
        name = _canonical(str(issue.get("name", "")))
        op_exec: Dict[str, Any] = {"issue_key": issue_key, "entity_type": kind, "name": name, "status": "ok"}

        if kind == "protein_complex":
            complex_index = next(
                (
                    index
                    for index, complex_row in enumerate(_safe_list(entities.get("protein_complexes")))
                    if complex_row is item
                ),
                -1,
            )
            if complex_index >= 0:
                component_resolution = _resolve_declared_complex_components(
                    item,
                    complex_index=complex_index,
                    proteins_by_name=proteins_by_name,
                )
                _refresh_complex_component_issue(issue, component_resolution)
                resolved_components = _safe_list(component_resolution.get("resolved_components"))
                missing_stoichiometry = _safe_list(component_resolution.get("missing_stoichiometry"))
                if component_resolution.get("changed"):
                    report["summary"]["complex_components_structured"] += 1
                    # The complex row owns its component list, so the attribution goes
                    # there; a component carries no lineage of its own, and writing one
                    # onto a component dict would also make this restructuring look like
                    # a content change to _resolve_declared_complex_components.
                    _record_gap_lineage(
                        item,
                        origin="inferred",
                        support="derived",
                        reason=(
                            "gap resolution restructured this complex's declared components "
                            f"and resolved {len(resolved_components)} of them against proteins "
                            "already mapped in this payload"
                        ),
                        errors=lineage_errors,
                    )
                report["summary"]["complex_components_resolved"] += len(resolved_components)
                op_exec["component_resolution"] = component_resolution
                if resolved_components:
                    report["actions"].append(
                        {
                            "type": "protein_complex_components_resolved",
                            "entity_type": kind,
                            "name": name,
                            "components": resolved_components,
                            "source": "declared_mapped_proteins",
                            "stage": "stage3",
                        }
                    )
                if missing_stoichiometry:
                    _append_unresolved_stage3_issues(report, missing_stoichiometry)
                    report["summary"]["complex_stoichiometry_issues_deferred"] = len(
                        report["stage3"]["unresolved_issues"]
                    )
                    op_exec["unresolved_issues"] = missing_stoichiometry

        if kind in {"protein", "protein_complex"} and bool(
            issue.get("needs_organism") or issue.get("needs_species")
        ) and global_organism:
            if not _has_species_ref(item):
                species_field = "organism" if kind == "protein" else "species"
                item[species_field] = global_organism
                issue["needs_species"] = False
                issue["needs_organism"] = False
                issue["missing_fields"] = [
                    field for field in _safe_list(issue.get("missing_fields")) if field != "species"
                ]
                issue["reasons"] = [
                    reason
                    for reason in _safe_list(issue.get("reasons"))
                    if reason not in {"protein_missing_species", "protein_complex_missing_species"}
                ]
                report["summary"]["organisms_added"] += 1
                report["actions"].append(
                    {
                        "type": "organism_added",
                        "entity_type": kind,
                        "name": name,
                        "organism": global_organism,
                        "source": "global_species",
                    }
                )
                op_exec["organism_added"] = global_organism
                _record_gap_lineage(
                    item,
                    origin="inferred",
                    support="derived",
                    reason=(
                        f"gap resolution filled a missing species on this {kind} by "
                        "deterministically carrying over the pathway's global organism "
                        f"{global_organism!r}; the row itself stated none"
                    ),
                    errors=lineage_errors,
                )

        # Stage 3A: ID query plan -> deterministic execution -> LLM selection
        if enable_id_resolution:
            ids_strategy = _canonical(str(_safe_dict(op.get("resolve_ids")).get("strategy", "db_then_api"))).lower()
            background_cfg = _safe_dict(op.get("background"))
            background_api_lookup = _canonical(str(background_cfg.get("api_lookup", "auto"))).lower()
            if background_api_lookup not in {"auto", "none", "full"}:
                background_api_lookup = "auto"
            background_hmdb_lookup = bool(background_cfg.get("hmdb_lookup", bool(kind == "compound")))
            background_max_results = max(1, min(12, int(background_cfg.get("max_results", 6) or 6)))
            background_context: Dict[str, Any] = {}

            if background_api_lookup in {"auto", "full"}:
                if kind == "compound":
                    background_context["compound_api"] = lookup_compound_api_background(
                        client, name, max_results=background_max_results
                    )
                elif kind == "protein":
                    org_for_bg = _canonical(str(item.get("organism", ""))) or global_organism
                    background_context["protein_api"] = lookup_protein_api_background(
                        client, name, org_for_bg, max_results=background_max_results
                    )
            if kind == "compound" and background_hmdb_lookup:
                background_context["hmdb"] = lookup_hmdb_background(client, name, max_results=background_max_results)
            if background_context:
                op_exec["background"] = background_context

            if bool(issue.get("needs_id_mapping")) and ids_strategy != "skip":
                organism = _canonical(str(item.get("organism", ""))) if kind == "protein" else ""
                id_exec = _run_id_strategy(
                    kind=kind,
                    name=name,
                    organism=organism,
                    strategy=ids_strategy,
                    db=db,
                    client=client,
                )
                id_candidates = _collect_id_candidates(kind, _safe_list(id_exec.get("attempts")))
                id_candidates.extend(_id_candidates_from_attempt_candidates(kind, _safe_list(id_exec.get("attempts"))))
                if kind == "compound":
                    if isinstance(background_context.get("compound_api"), dict):
                        id_candidates.extend(_id_candidates_from_api_background(kind, _safe_dict(background_context.get("compound_api"))))
                    if isinstance(background_context.get("hmdb"), dict):
                        id_candidates.extend(_id_candidates_from_hmdb_background(_safe_dict(background_context.get("hmdb"))))
                elif kind == "protein":
                    if isinstance(background_context.get("protein_api"), dict):
                        id_candidates.extend(_id_candidates_from_api_background(kind, _safe_dict(background_context.get("protein_api"))))

                # de-duplicate by mapped_ids and keep strongest confidence.
                deduped: Dict[Tuple[Tuple[str, str], ...], Dict[str, Any]] = {}
                for cand in id_candidates:
                    if not isinstance(cand, dict):
                        continue
                    mapped_ids = _safe_dict(cand.get("mapped_ids"))
                    if not mapped_ids:
                        continue
                    key = tuple(sorted((str(k), str(v)) for k, v in mapped_ids.items()))
                    existing = deduped.get(key)
                    if not existing or float(cand.get("confidence", 0.0)) > float(existing.get("confidence", 0.0)):
                        deduped[key] = cand
                id_candidates = list(deduped.values())
                id_candidates.sort(
                    key=lambda c: (float(c.get("confidence", 0.0)), 1 if str(c.get("source", "")) == "db" else 0),
                    reverse=True,
                )
                id_choice = _llm_choose_id_candidate(
                    issue=issue,
                    candidates=id_candidates,
                    background_context=background_context,
                    use_llm=use_llm,
                    temperature=llm_temperature,
                    max_tokens=llm_max_tokens,
                )
                op_exec["id_execution"] = id_exec
                op_exec["id_candidates"] = id_candidates[:8]
                op_exec["id_choice"] = id_choice
                idx = int(id_choice.get("selected_index", -1))
                if 0 <= idx < len(id_candidates):
                    selected = id_candidates[idx]
                    new_ids = _safe_dict(selected.get("mapped_ids"))
                    if new_ids:
                        old_ids = _safe_dict(item.get("mapped_ids"))
                        merged_ids = {**old_ids, **new_ids}
                        if merged_ids != old_ids:
                            item["mapped_ids"] = merged_ids
                            item.setdefault("mapping_meta", {})
                            item["mapping_meta"]["provider"] = selected.get("provider", "")
                            item["mapping_meta"]["source"] = selected.get("source", "")
                            item["mapping_meta"]["confidence"] = float(selected.get("confidence", 0.0))
                            item["mapping_meta"]["chosen_rule"] = selected.get("chosen_rule", "")
                            report["summary"]["mapped_ids_added"] += 1
                            report["actions"].append(
                                {
                                    "type": "mapped_ids_added",
                                    "entity_type": kind,
                                    "name": name,
                                    "mapped_ids": new_ids,
                                    "provider": selected.get("provider", ""),
                                    "source": selected.get("source", ""),
                                    "confidence": float(selected.get("confidence", 0.0)),
                                    "stage": "stage3",
                                }
                            )
                            id_sources = _mapped_id_lineage_sources(new_ids, selected)
                            selected_source = _canonical(str(selected.get("source") or "")).lower()
                            if id_sources:
                                _record_gap_lineage(
                                    item,
                                    origin="database_grounded",
                                    # A PathBank row IS this entity's record and states
                                    # the identifier; an API name search returned a record
                                    # whose identity match is the resolver's, so it
                                    # supports the mapping only by implication.
                                    support="direct" if selected_source == "db" else "indirect",
                                    reason=(
                                        f"gap resolution filled a missing identifier mapping for "
                                        f"this {kind} from a {selected_source or 'lookup'} "
                                        "candidate the paper never supplied"
                                    ),
                                    sources=id_sources,
                                    errors=lineage_errors,
                                )
        else:
            op_exec["id_resolution"] = {
                "status": "skipped",
                "reason": "disabled_by_configuration",
            }

        # Stage 3B: location query plan -> deterministic execution -> LLM selection
        loc_strategy = _canonical(str(_safe_dict(op.get("resolve_location")).get("strategy", "db_then_default"))).lower()
        if (bool(issue.get("needs_location_link")) or bool(issue.get("needs_location_state_fill"))) and loc_strategy != "skip":
            compound_locs = _index_locations(working, key="compound_locations", field="compound")
            protein_locs = _index_locations(working, key="protein_locations", field="protein")
            loc_key = "compound_locations" if kind == "compound" else "protein_locations"
            name_key = "compound" if kind == "compound" else "protein"
            by_name = compound_locs if kind == "compound" else protein_locs
            rows = by_name.get(name, [])
            has_valid_state = any(
                isinstance(_safe_dict(wrap.get("row")).get("biological_state"), str)
                and _safe_dict(wrap.get("row")).get("biological_state", "").strip()
                for wrap in rows
            )
            need_fill_state = bool(rows) and not has_valid_state
            need_add_row = not bool(rows)

            loc_candidates: List[Dict[str, Any]] = []
            if loc_strategy in {"db_then_default"} and kind in {"compound", "protein"}:
                loc_candidates = _db_location_candidates(db, kind=kind, name=name, max_items=6)
            entity_organism = (
                _row_species_name(item)
                if kind in {"protein", "protein_complex"}
                else global_organism
            ) or global_organism
            organism_context = _organism_taxonomy_context(working, entity_organism)
            loc_candidates, rejected_location_candidates = _rank_compatible_location_candidates(
                loc_candidates,
                organism_context=organism_context,
            )
            if not loc_candidates:
                loc_candidates = [
                    {
                        "location": fallback_location,
                        "score": 1.0,
                        "source": "default",
                        "evidence": "fallback_cell",
                        "organism_compatibility": "neutral_fallback",
                        "organism_context": organism_context,
                    }
                ]
            loc_decision = _llm_choose_location(
                kind=kind,
                name=name,
                candidates=loc_candidates,
                use_llm=use_llm,
                temperature=llm_temperature,
                max_tokens=llm_max_tokens,
            )
            chosen_loc = _canonical(str(loc_decision.get("choice", ""))) or fallback_location
            states_before = {
                _canonical(str(state.get("name") or ""))
                for state in _safe_list(working.get("biological_states"))
                if isinstance(state, dict)
            }
            state_name = _ensure_biological_state(working, chosen_loc, global_organism)
            loc_lineage = _location_lineage_facts(
                chosen_loc, loc_candidates, kind=kind, name=name
            )
            if state_name and state_name not in states_before:
                # A biological state this stage synthesized is content the payload did
                # not have. It is recorded on the state row it created -- the row that
                # owns it -- and inherits the compartment decision's own uncertainty.
                created_state = next(
                    (
                        state
                        for state in _safe_list(working.get("biological_states"))
                        if isinstance(state, dict)
                        and _canonical(str(state.get("name") or "")) == state_name
                    ),
                    None,
                )
                if created_state is not None and loc_lineage["origin"] == "inferred":
                    # OQ-12 marker (same literal as audit_json_llm.DEFAULT_LOCATION_FIELD): the
                    # compartment is this stage's default, not stated and not from a database.
                    created_state["subcellular_location_is_default"] = True
                _record_gap_lineage(
                    created_state,
                    origin="inferred",
                    support="derived",
                    reason=(
                        "gap resolution synthesized this biological state to place "
                        f"{kind} {name!r} at {chosen_loc!r}; no existing state matched "
                        "that species and compartment"
                    ),
                    review_required=bool(loc_lineage["review_required"]),
                    uncertainty=str(loc_lineage["uncertainty"]),
                    errors=lineage_errors,
                )
            op_exec["location_candidates"] = loc_candidates[:6]
            op_exec["rejected_location_candidates"] = rejected_location_candidates[:6]
            op_exec["organism_context"] = organism_context
            op_exec["location_decision"] = loc_decision
            op_exec["chosen_location"] = chosen_loc
            op_exec["chosen_state"] = state_name
            if not state_name:
                report["actions"].append(
                    {
                        "type": "biological_state_not_created",
                        "entity_type": kind,
                        "name": name,
                        "chosen_location": chosen_loc,
                        "reason": "missing_species_or_location",
                        "stage": "stage3",
                    }
                )

            if need_fill_state and state_name:
                for row_wrap in rows:
                    row = _safe_dict(row_wrap.get("row"))
                    if _canonical(str(row.get("biological_state", ""))):
                        continue
                    row["biological_state"] = state_name
                    report["summary"]["location_states_filled"] += 1
                    report["actions"].append(
                        {
                            "type": "location_state_filled",
                            "entity_type": kind,
                            "name": name,
                            "chosen_location": chosen_loc,
                            "biological_state": state_name,
                            "decision": loc_decision,
                            "candidates": loc_candidates[:6],
                            "stage": "stage3",
                        }
                    )
                    _record_gap_lineage(
                        row,
                        origin=str(loc_lineage["origin"]),
                        support=str(loc_lineage["support"]),
                        reason=(
                            f"gap resolution placed {kind} {name!r} at {chosen_loc!r} to fill "
                            "the biological state this existing location row left blank"
                        ),
                        sources=loc_lineage["sources"],
                        review_required=bool(loc_lineage["review_required"]),
                        uncertainty=str(loc_lineage["uncertainty"]),
                        errors=lineage_errors,
                    )

            if need_add_row and state_name:
                new_row = {name_key: name, "biological_state": state_name}
                _record_gap_lineage(
                    new_row,
                    origin=str(loc_lineage["origin"]),
                    support=str(loc_lineage["support"]),
                    reason=(
                        f"gap resolution created this location row to place {kind} {name!r} "
                        f"at {chosen_loc!r}; the payload linked it to no compartment at all"
                    ),
                    sources=loc_lineage["sources"],
                    review_required=bool(loc_lineage["review_required"]),
                    uncertainty=str(loc_lineage["uncertainty"]),
                    errors=lineage_errors,
                )
                _safe_list(elem_locs.get(loc_key)).append(new_row)
                report["summary"]["locations_added"] += 1
                report["actions"].append(
                    {
                        "type": "location_added",
                        "entity_type": kind,
                        "name": name,
                        "location_key": loc_key,
                        "row": new_row,
                        "decision": loc_decision,
                        "candidates": loc_candidates[:6],
                        "stage": "stage3",
                    }
                )

        report["stage3"]["executions"].append(op_exec)

    # -----------------------------------------------------------------------
    # Step 10: Enrichment agent - uses QA flags and Stage 3 issues for tool-backed patches
    # -----------------------------------------------------------------------
    agent_issue_types = {"species", "biological_state", "protein_complex", "reaction_modifier"}
    stage3_agent_issues = [
        issue for issue in issues
        if isinstance(issue, dict)
        and str(issue.get("entity_type") or "") in agent_issue_types
        and not bool(issue.get("resolved_by_gap_resolver"))
    ]
    if use_llm and (qa_report is not None or stage3_agent_issues):
        enrichment_patches, enrichment_report = _run_enrichment_agent(
            working,
            qa_report or {"flags": {}},
            db=db,
            client=client,
            global_organism=global_organism,
            llm_temperature=llm_temperature,
            llm_max_tokens=llm_max_tokens,
            max_flags_per_type=max(1, max_items // 4),
            reaction_summary=reaction_summary,
            stage3_issues=stage3_agent_issues,
        )
        report["enrichment"] = enrichment_report

        if enrichment_patches:
            enrichment_patches, deferred_stoichiometry_patches = _defer_complex_stoichiometry_patches(
                enrichment_patches
            )
            report["enrichment"]["deferred_stoichiometry_patches"] = deferred_stoichiometry_patches
            _append_unresolved_stage3_issues(
                report,
                [
                    {
                        "code": "component_missing_stoichiometry",
                        "path": re.sub(
                            r"/(?:stoichiometry|coefficient)$",
                            "",
                            str(patch.get("path") or ""),
                        ),
                        "resolution_owner": "audit",
                        "reason": patch.get("deferred_reason", ""),
                    }
                    for patch in deferred_stoichiometry_patches
                ],
            )
            report["summary"]["complex_stoichiometry_issues_deferred"] = len(
                report["stage3"]["unresolved_issues"]
            )

        if enrichment_patches:
            # No lineage is written for this leg, deliberately. A patch names a JSON
            # pointer, not a row, and several of them land on a field inside a component
            # rather than on anything that owns an attribution; guessing which row a
            # pointer belongs to is exactly the sibling misattribution F-004 warns about,
            # and a row asserting provenance it does not have is worse than one with
            # none. apply_patch_with_policy is the writer here and attributes what it
            # rewrote; this stage does not restate that fact over the top of it.
            working, patch_apply_report = apply_patch_with_policy(
                working,
                enrichment_patches,
                locked_manifest=locked_manifest,
                stage="gap_resolver",
                applied_log_path=(patch_log_dir / APPLIED_PATCH_LOG_FILENAME)
                if locked_manifest is not None and patch_log_dir is not None
                else None,
                rejected_log_path=(patch_log_dir / REJECTED_PATCH_LOG_FILENAME)
                if locked_manifest is not None and patch_log_dir is not None
                else None,
            )
            report["enrichment"]["patch_application"] = patch_apply_report
            # Committed, not accepted: a rolled-back enrichment batch changed
            # nothing and must not be counted as patches applied.
            report["summary"]["enrichment_patches_accepted"] = committed_change_count(patch_apply_report)
            report["summary"]["enrichment_patches_rejected"] = patch_apply_report.get("summary", {}).get("rejected_count", 0)
        else:
            report["summary"]["enrichment_patches_accepted"] = 0
            report["summary"]["enrichment_patches_rejected"] = 0
    else:
        report["summary"]["enrichment_patches_accepted"] = 0
        report["summary"]["enrichment_patches_rejected"] = 0

    if db is not None:
        report["db"] = {"available": db.available(), "last_error": db.last_error}
        db.close()
    else:
        report["db"] = {"available": False, "last_error": "db_not_used"}

    # Reported, not raised, and not silent either: a dropped entry would read as "this
    # content was original". The key appears only when something was actually rejected.
    if lineage_errors:
        report["lineage_errors"] = lineage_errors

    return working, report


def run_gap_resolution(
    input_path: Path,
    output_path: Path,
    report_path: Path,
    *,
    id_source: str = "hybrid",
    db_config: Optional[Dict[str, Any]] = None,
    use_llm: bool = True,
    llm_temperature: float = 0.15,
    llm_max_tokens: Optional[int] = None,
    max_items: int = 80,
    enable_id_resolution: bool = True,
    qa_report: Optional[Dict[str, Any]] = None,
    qa_report_path: Optional[Path] = None,
    reaction_summary: Optional[str] = None,
    locked_manifest_path: Optional[Path] = None,
) -> Dict[str, Any]:
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Input JSON must be an object.")

    # Load QA report from path if not passed directly
    effective_qa_report = qa_report
    if effective_qa_report is None and qa_report_path is not None and qa_report_path.exists():
        raw_qa = json.loads(qa_report_path.read_text(encoding="utf-8"))
        effective_qa_report = raw_qa if isinstance(raw_qa, dict) else None

    locked_manifest = (
        load_locked_reaction_manifest(locked_manifest_path)
        if locked_manifest_path is not None
        else _load_nearby_locked_manifest(input_path, output_path, report_path)
    )

    resolved, report = resolve_gaps(
        payload,
        id_source=id_source,
        db_config=db_config,
        use_llm=use_llm,
        llm_temperature=llm_temperature,
        llm_max_tokens=llm_max_tokens,
        max_items=max_items,
        enable_id_resolution=enable_id_resolution,
        qa_report=effective_qa_report,
        reaction_summary=reaction_summary,
        locked_manifest=locked_manifest,
        patch_log_dir=report_path.parent if locked_manifest is not None else None,
    )
    output_path.write_text(json.dumps(resolved, indent=2, ensure_ascii=False), encoding="utf-8")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Resolve missing pathway JSON fields via DB/API retrieval and constrained LLM decisions.")
    parser.add_argument("--in", dest="input_path", required=True, help="Input JSON path")
    parser.add_argument("--out", dest="output_path", required=True, help="Output JSON path")
    parser.add_argument("--report", dest="report_path", default="gap_resolution_report.json", help="Gap resolution report path")
    parser.add_argument("--id-source", dest="id_source", choices=["api", "db", "hybrid"], default="hybrid")
    parser.add_argument("--db-host", dest="db_host", default="")
    parser.add_argument("--db-port", dest="db_port", type=int, default=3306)
    parser.add_argument("--db-user", dest="db_user", default="")
    parser.add_argument("--db-password", dest="db_password", default="")
    parser.add_argument("--db-schema", dest="db_schema", default="pathbank")
    parser.add_argument("--no-llm", action="store_true", help="Disable LLM candidate selection and use deterministic top-choice.")
    parser.add_argument(
        "--skip-id-resolution",
        action="store_true",
        help="Skip Stage-3 ID resolution and only fill organism/location gaps.",
    )
    parser.add_argument("--temperature", type=float, default=0.15)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--max-items", type=int, default=80)
    parser.add_argument("--locked-manifest", dest="locked_manifest_path", default=None)
    args = parser.parse_args()

    run_gap_resolution(
        Path(args.input_path),
        Path(args.output_path),
        Path(args.report_path),
        id_source=args.id_source,
        db_config={
            "host": args.db_host,
            "port": args.db_port,
            "user": args.db_user,
            "password": args.db_password,
            "schema": args.db_schema,
        },
        use_llm=not args.no_llm,
        llm_temperature=float(args.temperature),
        llm_max_tokens=args.max_tokens,
        max_items=int(args.max_items),
        enable_id_resolution=not args.skip_id_resolution,
        locked_manifest_path=Path(args.locked_manifest_path) if args.locked_manifest_path else None,
    )


if __name__ == "__main__":
    main()
