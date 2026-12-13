from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import unicodedata
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import quote_plus
from xml.etree import ElementTree

import requests

from t2pw.curation.prompt_payload_keys import BORROWED_PROTEIN_IDENTITIES_KEY, DUPLICATE_PROTEIN_FOLDS_KEY
from t2pw.mapping import identity_admission
from t2pw.pipeline.entity_identity import (
    IDENTITY_PLACEHOLDER,
    IDENTITY_UNRESOLVED,
    IDENTITY_VERIFIED,
    PATHBANK_UNKNOWN_FALLBACK_RULE,
    PATHBANK_UNKNOWN_PROTEIN_ID,
    PATHBANK_UNKNOWN_PROTEIN_NAME,
    PATHBANK_UNKNOWN_PROTEIN_UNIPROT,
    VERIFICATION_REJECTED,
    component_stoichiometry,
    compound_name_block_rule,
    has_protein_external_identity,
    is_generated_complex_wrapper,
    is_pathbank_unknown_protein,
    protein_external_identity,
    protein_species_context,
    route_entity_for_mapping,
)
from t2pw.pipeline.export_mode import DEFAULT_EXPORT_MODE, ExportMode, is_research
from t2pw.pipeline.lineage import (
    LineageEntry,
    LineageError,
    LineageSource,
    read as read_lineage,
    record as record_lineage,
)
from t2pw.pwml.compound_resolution import CLASS_TERM_NEVER_NARROWED, is_class_participant_term
from t2pw.pwml.interaction_types import interaction_relationship_word, pwml_export_interaction_type, relationship_stated
from t2pw.pipeline.name_keys import reference_key
from t2pw.pipeline.reference_repair import (
    ReplacementRecord,
    repair_entity_references,
)


def _safe_list(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def _safe_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _normalize_name(value: str) -> str:
    lowered = re.sub(r"\s+", " ", value.strip().casefold())
    return re.sub(r"[^a-z0-9 ]+", "", lowered)


def _wrapper_complex_name(protein_name: str) -> str:
    """Name a single-protein PathWhiz wrapper without doubling ' complex' when
    the source protein name already ends in it (e.g. 'QTRT1/QTRT2 complex')."""
    base = str(protein_name or "").strip()
    if base.casefold().endswith(" complex"):
        return base
    return f"{base} complex"


def _canonical_name(value: str) -> str:
    text = (value or "").strip()
    if not text:
        return ""
    text = (
        text.replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2212", "-")
        .replace("\u00a0", " ")
    )
    return re.sub(r"\s+", " ", text).strip()


def _name_variants(value: str, *, max_variants: int = 4) -> List[str]:
    base = _canonical_name(value)
    variants: List[str] = []
    candidates = [
        base,
        re.sub(r"\([^)]*\)", " ", base),
        re.sub(r"[/,;:_-]", " ", base),
        re.sub(r"\b(protein|enzyme|complex)\b", " ", base, flags=re.IGNORECASE),
    ]
    seen_norm: set = set()
    for candidate in candidates:
        cleaned = re.sub(r"\s+", " ", candidate).strip()
        norm = _normalize_name(cleaned)
        if not cleaned or not norm or norm in seen_norm:
            continue
        seen_norm.add(norm)
        variants.append(cleaned)
        if len(variants) >= max_variants:
            break
    return variants or ([base] if base else [])


def _looks_like_gene_symbol_token(value: str) -> bool:
    text = _canonical_name(value)
    if not re.fullmatch(r"[A-Za-z0-9_.-]{3,24}", text):
        return False
    if ":" in text or not re.search(r"[A-Za-z]", text):
        return False
    if text.casefold() in {"isoform", "mitochondrial", "chloroplast", "cytosolic", "nuclear", "membrane"}:
        return False
    has_digit = bool(re.search(r"\d", text))
    has_upper = bool(re.search(r"[A-Z]", text))
    has_lower = bool(re.search(r"[a-z]", text))
    return bool(has_digit or (has_upper and not has_lower))


def _parenthetical_gene_symbol_aliases(name: str) -> List[Dict[str, str]]:
    aliases: List[Dict[str, str]] = []
    for match in re.finditer(r"\(([^()]+)\)", _canonical_name(name)):
        token = _canonical_name(match.group(1)).strip()
        if _looks_like_gene_symbol_token(token):
            aliases.append({"alias": token, "source": "parenthetical_gene_symbol"})
    return aliases


def _arabidopsis_at_prefix_gene_aliases(name: str) -> List[Dict[str, str]]:
    text = _canonical_name(name)
    # Arabidopsis literature commonly prefixes gene symbols with "At" (for example
    # AtACH1), while UniProt gene fields often store the unprefixed symbol (ACH1).
    # Keep this to a single token with an uppercase letter immediately after At so
    # locus IDs such as At1g20510 and names like At4CL1 are not rewritten.
    if not re.fullmatch(r"At[A-Z][A-Z0-9_.-]{2,23}", text):
        return []
    alias = text[2:]
    if alias and _looks_like_gene_symbol_token(alias):
        return [{"alias": alias, "source": "arabidopsis_at_prefix_gene_symbol"}]
    return []


def _protein_alias_entries(name: str, protein_row: Optional[Dict[str, Any]] = None) -> List[Dict[str, str]]:
    row = _safe_dict(protein_row)
    entries: List[Dict[str, str]] = []

    def add(value: Any, source: str) -> None:
        if isinstance(value, str):
            text = _canonical_name(value)
            if text and _normalize_name(text) != _normalize_name(name):
                entries.append({"alias": text, "source": source})
        elif isinstance(value, list):
            for item in value:
                add(item, source)

    for field in [
        "full_name",
        "recommended_name",
        "protein_name",
        "description",
        "function",
        "gene",
        "gene_name",
        "locus_tag",
    ]:
        add(row.get(field), f"row:{field}")
    for field in ["aliases", "alias", "synonyms", "synonym", "gene_names", "locus_tags"]:
        add(row.get(field), f"row:{field}")

    mapped_ids = _safe_dict(row.get("mapped_ids"))
    add(mapped_ids.get("gene_name"), "mapped_ids:gene_name")

    for entry in _parenthetical_gene_symbol_aliases(name):
        add(entry["alias"], entry["source"])
    for entry in _arabidopsis_at_prefix_gene_aliases(name):
        add(entry["alias"], entry["source"])

    name_no_parens = _canonical_name(re.sub(r"\([^)]*\)", " ", name))
    if name_no_parens and _normalize_name(name_no_parens) != _normalize_name(name):
        add(name_no_parens, "name_without_parenthetical")

    domain_parent_patterns = [
        r"^([A-Za-z][A-Za-z0-9_.-]*)\s+[A-Za-z0-9_-]+\s+domain$",
        r"^([A-Za-z][A-Za-z0-9_.-]*)\s+.+\s+domain$",
    ]
    for pattern in domain_parent_patterns:
        match = re.match(pattern, name_no_parens or _canonical_name(name), flags=re.IGNORECASE)
        if match:
            parent = match.group(1)
            add(parent, "domain_parent")
            descriptor = re.sub(r"^" + re.escape(parent) + r"\s+", "", name_no_parens or _canonical_name(name), flags=re.IGNORECASE)
            descriptor = re.sub(r"\bdomain\b", " ", descriptor, flags=re.IGNORECASE)
            descriptor = _canonical_name(descriptor)
            if descriptor:
                add(f"{parent} {descriptor}", "domain_parent_descriptor")
                add(descriptor, "domain_descriptor")
            break

    deduped: List[Dict[str, str]] = []
    seen: set = set()
    for entry in entries:
        alias = entry.get("alias", "")
        norm = _normalize_name(alias)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        deduped.append(entry)
    return deduped[:12]


def _candidate_alias_text(value: str) -> str:
    text = re.sub(r"<[^>]+>", " ", str(value or ""))
    text = text.replace("&beta;", "beta").replace("&alpha;", "alpha")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _extract_aliases_from_literature_text(name: str, text: str) -> List[Dict[str, str]]:
    body = _candidate_alias_text(text)
    if not body:
        return []
    escaped = re.escape(name)
    aliases: List[Dict[str, str]] = []

    def add(value: str, source: str) -> None:
        alias = _canonical_name(value)
        alias = re.sub(r"^(?:the|an?|known as|called)\s+", "", alias, flags=re.IGNORECASE)
        alias = alias.strip(" ,;:.()[]")
        if not alias or _normalize_name(alias) == _normalize_name(name):
            return
        if len(alias) > 96:
            return
        aliases.append({"alias": alias, "source": source})

    gene_token = r"([A-Za-z][A-Za-z0-9_.-]{2,20})"
    for pattern in [
        gene_token + r"\s*\(\s*(?:or|also known as|aka|a\.k\.a\.|formerly)\s+" + escaped + r"\s*\)",
        escaped + r"\s*\(\s*(?:or|also known as|aka|a\.k\.a\.|formerly)\s+" + gene_token + r"\s*\)",
        gene_token + r"\s*\(\s*" + escaped + r"\s*\)",
        escaped + r"\s*\(\s*" + gene_token + r"\s*\)",
    ]:
        for match in re.finditer(pattern, body, flags=re.IGNORECASE):
            add(match.group(1), "literature_alias")

    function_patterns = [
        escaped + r"[^.]{0,120}?\b(?:encodes(?:\s+for)?|is|as|being|known as)\s+(?:an?|the)?\s*([A-Za-z][A-Za-z0-9,\- /]+?(?:ase|protein|enzyme))\b",
        escaped + r"[^.]{0,120}?\b(?:catalys(?:es|es|ed)|catalyzes|catalyzed)\s+[^.]{0,80}?\b([A-Za-z][A-Za-z0-9,\- /]+?(?:ase|enzyme))\b",
    ]
    for pattern in function_patterns:
        for match in re.finditer(pattern, body, flags=re.IGNORECASE):
            add(match.group(1), "literature_function")

    deduped: List[Dict[str, str]] = []
    seen: set = set()
    for item in aliases:
        norm = _normalize_name(item["alias"])
        if not norm or norm in seen:
            continue
        seen.add(norm)
        deduped.append(item)
    return deduped[:8]


def _plain_text_from_xml(value: str) -> str:
    text = str(value or "")
    if not text:
        return ""
    try:
        root = ElementTree.fromstring(text)
        return _candidate_alias_text(" ".join(root.itertext()))
    except Exception:  # noqa: BLE001
        return _candidate_alias_text(re.sub(r"<[^>]+>", " ", text))


def _europepmc_full_text(client: HttpClient, item: Dict[str, Any]) -> str:
    source = _canonical_name(str(item.get("source") or ""))
    raw_id = _canonical_name(str(item.get("id") or ""))
    pmcid = _canonical_name(str(item.get("pmcid") or ""))
    candidates: List[str] = []
    if pmcid:
        candidates.append(pmcid if pmcid.upper().startswith("PMC") else f"PMC{pmcid}")
    if source.upper() == "PMC" and raw_id:
        candidates.append(raw_id if raw_id.upper().startswith("PMC") else f"PMC{raw_id}")
    if raw_id.upper().startswith("PMC"):
        candidates.append(raw_id)

    seen: set = set()
    for ident in candidates[:3]:
        if not ident or ident in seen:
            continue
        seen.add(ident)
        url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{ident}/fullTextXML"
        try:
            resp = client.get(url)
        except Exception:  # noqa: BLE001
            continue
        if resp.status_code != 200:
            continue
        text = getattr(resp, "text", "")
        if text:
            plain = _plain_text_from_xml(text)
            if plain or os.getenv("T2PW_NCBI_FULLTEXT") != "1":
                return plain
    # F13: Europe PMC errors (HTTP 500), times out or has no text for papers NCBI serves.
    # Lives here so both callers (fetch_full_text and the literature lookup) get it.
    # Opt-in: recorded-HTTP replays have no NCBI requests, so unset must match the old code.
    if os.getenv("T2PW_NCBI_FULLTEXT") != "1":
        return ""
    for ident in seen:
        _ncbi_throttle()
        try:
            resp = client.get(
                f"{_NCBI_EUTILS_BASE}/efetch.fcgi",
                params=_ncbi_eutils_params({"db": "pmc", "id": ident[3:]}),
            )
        except Exception:  # noqa: BLE001
            continue
        text = getattr(resp, "text", "") if resp.status_code == 200 else ""
        if "<body" in text:  # an abstract-only reply is not full text
            plain = _plain_text_from_xml(text)
            if plain:
                return plain
    return ""


def lookup_literature_protein_aliases(
    client: HttpClient,
    name: str,
    organism: str = "",
    *,
    max_results: int = 8,
) -> Dict[str, Any]:
    query_parts = [f'"{name}"']
    if organism:
        query_parts.append(f'"{organism}"')
    query = " AND ".join(query_parts)
    params = {
        "query": query,
        "format": "json",
        "pageSize": max_results,
        "resultType": "core",
    }
    try:
        resp = client.get("https://www.ebi.ac.uk/europepmc/webservices/rest/search", params=params)
    except Exception as exc:  # noqa: BLE001
        return {"status": "unmapped", "reason": f"literature_lookup_error:{exc}", "query": query, "aliases": []}
    if resp.status_code != 200:
        return {"status": "unmapped", "reason": f"literature_lookup_status:{resp.status_code}", "query": query, "aliases": []}

    payload = resp.json()
    results = _safe_list(_safe_dict(payload.get("resultList")).get("result"))
    aliases: List[Dict[str, str]] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        text = " ".join(
            str(item.get(field) or "")
            for field in ["title", "abstractText"]
            if item.get(field)
        )
        for alias in _extract_aliases_from_literature_text(name, text):
            alias["literature_title"] = str(item.get("title") or "")[:180]
            aliases.append(alias)

    if not aliases:
        for item in results[: min(4, len(results))]:
            if not isinstance(item, dict):
                continue
            text = _europepmc_full_text(client, item)
            if not text:
                continue
            for alias in _extract_aliases_from_literature_text(name, text):
                alias["literature_title"] = str(item.get("title") or "")[:180]
                aliases.append(alias)
            if any(alias.get("source") == "literature_alias" for alias in aliases):
                break

    deduped: List[Dict[str, str]] = []
    seen: set = set()
    aliases.sort(key=lambda alias: 0 if alias.get("source") == "literature_alias" else 1)
    for alias in aliases:
        norm = _normalize_name(alias.get("alias", ""))
        if not norm or norm in seen:
            continue
        seen.add(norm)
        deduped.append(alias)

    return {
        "status": "mapped" if deduped else "unmapped",
        "query": query,
        "aliases": deduped[:8],
        "reason": "" if deduped else "no_literature_aliases",
    }


#: Version tag on the memoized alias question. The key is the QUESTION -- the
#: normalized protein name and the normalized organism -- and nothing else. The
#: organism is not optional in it: a human alias decision replayed for a plant or
#: a bacterium is exactly the cross-organism identity error the ladder exists to
#: prevent, so the two must never share a slot.
_AI_ALIAS_CACHE_PREFIX = "alias-v1"


def _ai_alias_cache_key(name: str, organism: str) -> str:
    return f"{_AI_ALIAS_CACHE_PREFIX}::{_normalize_name(name)}::{_normalize_name(organism)}"


def _ai_protein_synonym_lookup(
    name: str,
    organism: str,
    cache: Optional["MappingCache"] = None,
) -> List[Dict[str, str]]:
    """Ask the LLM for alternate names/gene symbols for a protein that failed UniProt lookup.

    Returns a list of alias dicts with keys 'alias' and 'source', same format as
    lookup_literature_protein_aliases. Never returns hallucinated UniProt IDs — only
    name strings that will be fed back into the UniProt search API.

    ``cache`` is the run's existing :class:`MappingCache`, threaded down from the
    caller rather than reached for globally. The answer is memoized in its
    ``proteins`` section under :func:`_ai_alias_cache_key`. **A negative answer is
    stored too**: "this protein has no other names" is the common case, and it is
    the repeat of that question -- once per unresolved row, run after run -- that
    the memo exists to stop. A transport or parse failure is NOT stored; a dead
    provider is not evidence that a protein has no synonyms.
    """
    cache_key = _ai_alias_cache_key(name, organism)
    if cache is not None:
        memo = cache.get("proteins", cache_key)
        if memo is not None:
            out: List[Dict[str, str]] = []
            for entry in _safe_list(memo.get("aliases")):
                alias = str(_safe_dict(entry).get("alias") or "")
                source = str(_safe_dict(entry).get("source") or "ai_synonym") or "ai_synonym"
                if alias:
                    out.append({"alias": alias, "source": source})
            return out

    try:
        from t2pw.llm.client import chat  # pylint: disable=import-outside-toplevel
    except ImportError:
        return []

    organism_clause = f" from {organism}" if organism else ""
    prompt = (
        f"The protein '{name}'{organism_clause} could not be matched in UniProt by its primary name.\n"
        "Provide a JSON object with key \"aliases\": an array of objects, each with:\n"
        "  \"alias\": an alternate name, gene symbol, gene synonym, or common abbreviation "
        "that UniProt or NCBI might use for this protein\n"
        "  \"source\": one of \"gene_name\", \"synonym\", or \"alternate_abbreviation\"\n"
        "Rules:\n"
        "- Only include names plausibly listed in a protein database entry\n"
        "- Do NOT include the original name\n"
        "- Do NOT guess or invent UniProt accession IDs\n"
        "- Maximum 6 aliases\n"
        "- If you have no reliable information, return {\"aliases\": []}\n"
        "Return ONLY valid JSON, no markdown."
    )
    try:
        raw = chat(
            [{"role": "user", "content": prompt}],
            temperature=0.0,
            response_json=True,
            model_env_var="OPENROUTER_GAP_MODEL",
        )
        data = json.loads(raw) if isinstance(raw, str) else (raw if isinstance(raw, dict) else {})
        aliases = _safe_list(_safe_dict(data).get("aliases"))
        result: List[Dict[str, str]] = []
        for entry in aliases:
            alias = _canonical_name(str(_safe_dict(entry).get("alias") or ""))
            source = _canonical_name(str(_safe_dict(entry).get("source") or "ai_synonym")) or "ai_synonym"
            if alias and len(alias) <= 96:
                result.append({"alias": alias, "source": source})
        answer = result[:6]
        if cache is not None:
            cache.set(
                "proteins",
                cache_key,
                {"query": _canonical_name(name), "organism": _canonical_name(organism), "aliases": answer},
            )
        return answer
    except Exception:  # noqa: BLE001
        # Deliberately NOT memoized. This branch covers a provider timeout and a
        # malformed response as well as an empty one, and caching it would turn a
        # transient outage into a permanent "no synonyms exist" for that protein.
        return []


def _search_terms(value: str, *, max_terms: int = 6) -> List[str]:
    base = _canonical_name(value)
    if not base:
        return []
    candidates = [
        base,
        re.sub(r"[+/]", " ", base),
        re.sub(r"[-_]", " ", base),
        re.sub(r"[^A-Za-z0-9 ]+", " ", base),
        _normalize_name(base),
        _normalize_name(base).replace(" ", ""),
    ]
    out: List[str] = []
    seen: set = set()
    for cand in candidates:
        cleaned = re.sub(r"\s+", " ", str(cand)).strip()
        norm = _normalize_name(cleaned)
        if not cleaned or len(cleaned) < 2 or not norm or norm in seen:
            continue
        seen.add(norm)
        out.append(cleaned)
        if len(out) >= max_terms:
            break
    return out or [base]


def _token_set(value: str) -> set:
    return {tok for tok in _normalize_name(value).split(" ") if tok}


def _punct_token_set(value: str) -> set:
    """Token set replacing all punctuation/hyphens with spaces before splitting.
    Fixes cases like 'fructose-1,6-bisphosphate' vs 'Fructose 1,6-bisphosphate'
    where _normalize_name produces different token counts."""
    return {tok for tok in re.sub(r"[^a-z0-9]+", " ", value.strip().casefold()).split() if tok}


def _punct_jaccard(a: str, b: str) -> float:
    """Jaccard similarity using punctuation-replaced token sets."""
    sa = _punct_token_set(a)
    sb = _punct_token_set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _jaccard(a: str, b: str) -> float:
    sa = _token_set(a)
    sb = _token_set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


# ── Name-plausibility vocabulary ─────────────────────────────────────────────
# Run 2026-07-28_0919, paper PMC13278307 ("An Overview of Mobile Colistin
# Resistance (mcr) Genes", strict) PASSED every gate with 0 errors while shipping
# three identifiers whose resolution status was "matched" and whose molecule is
# not remotely the entity it was attached to:
#
#   'PhoP'       (a DNA-binding response regulator protein, routed through the
#                 compound mapper) -> KEGG C00003 / CHEBI:15846 / CAS 53-84-9 /
#                 PathBank compound 721 -- i.e. NAD+.
#   'pmrHFIJKLM' (an LPS-modification operon) -> UniProt P03023 "Lactose operon
#                 repressor" (LacI). Its queries_tried array literally contains
#                 '(protein_name:"operon" OR gene:"operon")': the query ladder
#                 degraded to the bare literature alias 'operon'.
#   'mcr genes'  (mobile colistin resistance genes, attached as the enzyme of 10
#                 of that paper's 14 reactions) -> UniProt P08235, the HUMAN
#                 mineralocorticoid receptor.
#
# Every one of those three has a property the correct matches in the same file do
# not: the name of the thing we shipped shares no meaningful word with the name
# of the entity we were asked to resolve. The good matches all do share one --
# 'MCR-1' -> "Phosphatidylethanolamine transferase Mcr-1" shares 'mcr1'/'mcr',
# 'pmrD' -> "Signal transduction protein PmrD" shares 'pmrd', 'LPS' -> "LPS with
# O-antigen" shares 'lps'. 'PhoP' -> "NAD" shares nothing at all.
#
# The two vocabularies below define what "meaningful" excludes. A token on either
# list is carried by so many unrelated biological names that sharing it is no
# evidence whatsoever: "pmrHFIJKLM operon" and "Lactose operon repressor" share
# 'operon' and are still completely different molecules.
_NAME_GATE_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "into",
        "is", "it", "its", "of", "on", "or", "per", "that", "the", "these", "this",
        "those", "to", "via", "was", "were", "with", "within",
    }
)

# Generic biology words. Ordinary nouns of the domain: they classify a molecule
# instead of naming it. 'transferase' is on this list because run 2026-07-28_0919
# matched the entity "PEtN transferase" to UniProt P79281 and "PEtN transferases"
# to Q9UBM1 -- two different accessions, neither of which is the EptA the audit
# trail claimed -- on the strength of the shared word 'transferase' alone.
# Specific enzyme classes ('acyltransferase', 'cytidylyltransferase', 'kinase',
# 'reductase', ...) are deliberately NOT here: they are narrow enough to be real
# evidence, and dropping them would reject good matches such as
# "PlsB glycerol-3-phosphate acyltransferase" -> "Glycerol-3-phosphate
# acyltransferase".
_NAME_GATE_GENERIC_TOKENS = frozenset(
    {
        "activity", "associated", "chain", "chains", "cluster", "complex", "complexes",
        "component", "components", "conserved", "containing", "domain", "domains",
        "enzyme", "enzymes", "family", "gene", "genes", "group", "homolog", "homologue",
        "hypothetical", "isoform", "isoforms", "like", "operon", "operons", "partial",
        "pathway", "precursor", "predicted", "probable", "protein", "proteins",
        "putative", "region", "related", "subunit", "subunits", "system", "transferase",
        "transferases", "type", "uncharacterised", "uncharacterized", "unknown",
    }
)


def _name_gate_tokens(value: str) -> Set[str]:
    """Meaningful tokens of a name, for the name-plausibility gate.

    Both tokenisations are unioned on purpose. ``_punct_token_set`` splits on
    punctuation ('MCR-1' -> {'mcr', '1'}) while ``_token_set`` deletes it
    ('MCR-1' -> {'mcr1'}); UniProt writes the same protein both ways
    ("Phosphatidylethanolamine transferase Mcr-1" tokenises to both 'mcr' and
    'mcr1'), so accepting either spelling is what keeps the genuinely correct
    MCR-1 -> A0A0R6L508 match of run 2026-07-28_0919 alive.

    Pure numbers and single characters are dropped: they are what is left of
    'MCR-1' after the symbol, and letting '1' count as a shared token would make
    "MCR-1" plausible against every "...-1" protein in UniProt.
    """
    text = _canonical_name(value)
    if not text:
        return set()
    tokens = _punct_token_set(text) | _token_set(text)
    out: Set[str] = set()
    for token in tokens:
        if len(token) < 2 or token.isdigit():
            continue
        if token in _NAME_GATE_STOPWORDS or token in _NAME_GATE_GENERIC_TOKENS:
            continue
        out.add(token)
    return out


def _is_generic_query_name(value: str) -> bool:
    """True when a name consists entirely of stopwords/generic biology words.

    Such a string must never be issued as a standalone identifier query. In run
    2026-07-28_0919 the entity 'pmrHFIJKLM' picked up the literature alias
    'operon' and the ladder issued '(protein_name:"operon" OR gene:"operon")',
    which returns every operon regulator in E. coli; the top hit was the lactose
    operon repressor and it shipped as the identity of an LPS-modification operon.
    """
    text = _canonical_name(value)
    if not text:
        return False
    return not _name_gate_tokens(text)


def _names_share_meaningful_token(left: str, right: str) -> bool:
    return bool(_name_gate_tokens(left) & _name_gate_tokens(right))


def _name_match_is_plausible(query_name: str, resolved_name: str) -> bool:
    """Could ``resolved_name`` plausibly be the thing called ``query_name``?

    The rule is deliberately weak -- one shared meaningful token is enough -- so
    that it only fires on matches that have no lexical support of any kind. It
    returns True whenever either side has no meaningful token to compare, because
    absence of evidence must never be read as evidence of a wrong match.

    Verified against the real payloads of run 2026-07-28_0919:
      ('MCR-1', 'Phosphatidylethanolamine transferase Mcr-1')  -> True  ('mcr1')
      ('mcr genes', 'Mineralocorticoid receptor')              -> False
      ('pmrHFIJKLM', 'Lactose operon repressor')               -> False
      ('PhoP', 'NAD')                                          -> False
    """
    query_tokens = _name_gate_tokens(query_name)
    resolved_tokens = _name_gate_tokens(resolved_name)
    if not query_tokens or not resolved_tokens:
        return True
    return bool(query_tokens & resolved_tokens)


def _split_synonyms(value: str, *, max_items: int = 64) -> List[str]:
    if not isinstance(value, str) or not value.strip():
        return []
    parts = re.split(r"[;|]", value)
    out: List[str] = []
    seen: set = set()
    for part in parts:
        cleaned = _canonical_name(part)
        norm = _normalize_name(cleaned)
        if not cleaned or not norm or norm in seen:
            continue
        seen.add(norm)
        out.append(cleaned)
        if len(out) >= max_items:
            break
    return out


def _merge_mapped_ids(*mapped_dicts: Dict[str, Any]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in mapped_dicts:
        for key, value in _safe_dict(item).items():
            sval = str(value or "").strip()
            if sval and key not in out:
                out[key] = sval
    return out


def _first_row_value(row: Dict[str, Any], *keys: str) -> str:
    mapped_ids = _safe_dict(row.get("mapped_ids"))
    for key in keys:
        value = row.get(key)
        if value is None or str(value).strip() == "":
            value = mapped_ids.get(key)
        if value is None or str(value).strip() == "":
            value = mapped_ids.get(key.replace("_id", ""))
        sval = str(value or "").strip()
        if sval:
            return sval
    return ""


def _to_positive_int(value: Any) -> Optional[int]:
    if value in (None, "") or isinstance(value, bool):
        return None
    try:
        parsed = int(float(str(value).strip()))
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _row_external_ids(row: Dict[str, Any], id_keys: List[Tuple[str, Tuple[str, ...]]]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for canonical_key, aliases in id_keys:
        value = _first_row_value(row, canonical_key, *aliases)
        if value:
            out[canonical_key] = value
    return out


def _component_name(value: Any) -> str:
    if isinstance(value, str):
        return _canonical_name(value)
    if not isinstance(value, dict):
        return ""
    return _canonical_name(
        str(
            value.get("name")
            or value.get("protein")
            or value.get("component")
            or value.get("entity")
            or value.get("gene")
            or value.get("gene_name")
            or ""
        )
    )


def _component_stoichiometry(value: Any) -> Optional[int]:
    return component_stoichiometry(value)


def _component_mapped_ids(value: Any) -> Dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    return _merge_mapped_ids(
        _safe_dict(value.get("mapped_ids")),
        _row_external_ids(value, [("uniprot", ("uniprot_id",)), ("gene_name", ("gene",))]),
    )


def _with_resolution(
    result: Dict[str, Any],
    resolution_status: str,
    *,
    issue: str = "",
    order_step: str = "",
) -> Dict[str, Any]:
    result.setdefault("resolution", {})
    resolution = _safe_dict(result.get("resolution"))
    resolution["status"] = resolution_status
    if issue:
        resolution["issue"] = issue
    if order_step:
        resolution["order_step"] = order_step
    result["resolution"] = resolution
    return result


class HttpClient:
    def __init__(self, timeout: int = 15, max_retries: int = 3, backoff_seconds: float = 0.6) -> None:
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "Project14-T2PW-IDMapper/1.0"})

    def get(
        self,
        url: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> requests.Response:
        last_exc: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.session.get(url, params=params, headers=headers, timeout=self.timeout)
                if resp.status_code >= 500:
                    raise requests.HTTPError(f"Server error {resp.status_code}")
                return resp
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(self.backoff_seconds * attempt)
        raise RuntimeError(f"HTTP request failed after retries: {url}; last error: {last_exc}")


class MappingCache:
    def __init__(self, path: Path, *, enabled: bool = True) -> None:
        self.path = path
        self.enabled = enabled
        self.data: Dict[str, Dict[str, Any]] = {"proteins": {}, "compounds": {}, "complexes": {}}
        if enabled and path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for section, values in raw.items():
                    if isinstance(values, dict):
                        self.data[section] = values
                self.data.setdefault("proteins", {})
                self.data.setdefault("compounds", {})
                self.data.setdefault("complexes", {})

    def get(self, section: str, key: str) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None
        value = _safe_dict(self.data.get(section)).get(key)
        return value if isinstance(value, dict) else None

    def set(self, section: str, key: str, value: Dict[str, Any]) -> None:
        if not self.enabled:
            return
        self.data.setdefault(section, {})
        self.data[section][key] = value

    def invalidate(self, section: str, key: str) -> bool:
        values = _safe_dict(self.data.get(section))
        if key not in values:
            return False
        del values[key]
        return True

    def save(self) -> None:
        if not self.enabled:
            return
        self.path.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")


def _pathbank_species_alternatives(species: str, row: Any) -> List[str]:
    """FX3: other spellings PathBank may file ``species`` under -- the row's taxonomy id
    (``_find_species_ids`` already matches ``taxonomy_id=``), then "<name> (strain <code>)"."""

    out: List[str] = []
    taxonomy_id = str(_safe_dict(row).get("taxonomy_id") or "").strip()
    if taxonomy_id.isdigit():
        out.append(taxonomy_id)
    tokens = _canonical_name(species).split(" ")
    if len(tokens) >= 3 and "(" not in species and re.search(r"\d", tokens[-1]):
        out.append(f"{' '.join(tokens[:-1])} (strain {tokens[-1]})")
    return out


class PathBankDbResolver:
    def __init__(
        self,
        *,
        host: str,
        port: int,
        user: str,
        password: str,
        schema: str,
        connect_timeout: int = 6,
        read_timeout: int = 20,
        write_timeout: int = 20,
    ) -> None:
        self.host = host
        self.port = port
        self.user = user
        self.password = password
        self.schema = schema
        self.connect_timeout = connect_timeout
        self.read_timeout = read_timeout
        self.write_timeout = write_timeout
        self._driver = None
        self._conn = None
        self.last_error = ""
        # Species rows this resolver has scored, keyed by PathBank ``species.id``.
        # The protein tables carry only that integer FK, so a candidate row built
        # from them says nothing a species/taxon check can read. This side map is
        # what lets the builders stamp the real ``name`` / ``taxonomy_id`` back
        # onto those rows -- see :meth:`stamp_candidate_species`.
        self._species_meta: Dict[int, Dict[str, str]] = {}
        # Organisms already pushed through :meth:`_find_species_ids` for the sake
        # of populating the side map, so read-time hydration of a cached result
        # costs one species query per organism rather than one per protein.
        self._species_meta_lookups: Set[str] = set()
        try:
            import pymysql  # type: ignore[import-not-found]

            self._driver = pymysql
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"pymysql_unavailable:{exc}"

    @classmethod
    def from_env(cls, overrides: Optional[Dict[str, Any]] = None) -> Optional["PathBankDbResolver"]:
        # Ensure the project .env is loaded before reading os.getenv, so the
        # resolution DB connects regardless of import order (the root cause of
        # spurious ``db_not_configured`` offline degradation).
        try:
            from t2pw.config import ensure_dotenv_loaded

            ensure_dotenv_loaded()
        except Exception:  # noqa: BLE001 - never let config loading break resolution
            pass

        cfg = _safe_dict(overrides)

        def _pick(key: str, env_key: str, default: str = "") -> str:
            value = cfg.get(key)
            if value is None or str(value).strip() == "":
                return str(os.getenv(env_key, default) or "").strip()
            return str(value).strip()

        host = _pick("host", "PATHBANK_DB_HOST")
        user = _pick("user", "PATHBANK_DB_USER")
        password = _pick("password", "PATHBANK_DB_PASSWORD")
        schema = _pick("schema", "PATHBANK_DB_SCHEMA", "pathbank")

        if not host or not user:
            return None

        try:
            port = int(_pick("port", "PATHBANK_DB_PORT", "3306") or "3306")
        except ValueError:
            port = 3306
        try:
            connect_timeout = int(_pick("connect_timeout", "PATHBANK_DB_CONNECT_TIMEOUT", "6") or "6")
        except ValueError:
            connect_timeout = 6
        try:
            read_timeout = int(_pick("read_timeout", "PATHBANK_DB_READ_TIMEOUT", "20") or "20")
        except ValueError:
            read_timeout = 20
        try:
            write_timeout = int(_pick("write_timeout", "PATHBANK_DB_WRITE_TIMEOUT", "20") or "20")
        except ValueError:
            write_timeout = 20

        return cls(
            host=host,
            port=port,
            user=user,
            password=password,
            schema=schema,
            connect_timeout=connect_timeout,
            read_timeout=read_timeout,
            write_timeout=write_timeout,
        )

    def available(self) -> bool:
        return self._driver is not None

    def close(self) -> None:
        try:
            if self._conn is not None:
                self._conn.close()
        except Exception:  # noqa: BLE001
            pass
        self._conn = None

    def _ensure_connection(self) -> bool:
        if self._conn is not None:
            return True
        if self._driver is None:
            return False
        try:
            self._conn = self._driver.connect(
                host=self.host,
                port=self.port,
                user=self.user,
                password=self.password,
                database=self.schema,
                charset="utf8mb4",
                connect_timeout=self.connect_timeout,
                read_timeout=self.read_timeout,
                write_timeout=self.write_timeout,
                cursorclass=self._driver.cursors.DictCursor,
                autocommit=True,
            )
            return True
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"db_connect_failed:{exc}"
            self._conn = None
            return False

    def _query(self, sql: str, params: Tuple[Any, ...]) -> List[Dict[str, Any]]:
        if not self._ensure_connection():
            return []
        try:
            assert self._conn is not None
            with self._conn.cursor() as cursor:
                cursor.execute(sql, params)
                rows = cursor.fetchall()
            return [dict(row) for row in rows]
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"db_query_failed:{exc}"
            return []

    def _ensure_species_side_map(self) -> None:
        """Make the species side map safe to touch on any instance.

        ``__init__`` builds both containers; this covers instances constructed
        through ``__new__``, which several test helpers do to avoid a live DB.
        """
        if not isinstance(getattr(self, "_species_meta", None), dict):
            self._species_meta = {}
        if not isinstance(getattr(self, "_species_meta_lookups", None), set):
            self._species_meta_lookups = set()

    def _find_species_ids(self, organism: str) -> List[int]:
        """PathBank ``species.id`` values plausibly naming ``organism``.

        Fuzzy, and deliberately so: it returns up to six ids scored within 0.08
        of the best match, so ``species_id IN (...)`` narrows a protein query --
        it does not prove taxonomic equality. Scoring every row also fills
        :attr:`_species_meta` with that row's ``name`` / ``taxonomy_id``, which
        is the evidence a species check can actually judge.
        """
        text = _canonical_name(organism)
        if not text:
            return []
        self._ensure_species_side_map()
        self._species_meta_lookups.add(text)
        rows = self._query(
            (
                "SELECT id, name, common_name, taxonomy_id "
                "FROM species "
                "WHERE LOWER(name)=LOWER(%s) "
                "   OR LOWER(common_name)=LOWER(%s) "
                "   OR taxonomy_id=%s "
                "   OR LOWER(name) LIKE LOWER(%s) "
                "   OR LOWER(common_name) LIKE LOWER(%s) "
                "LIMIT 40"
            ),
            (text, text, text, f"%{text}%", f"%{text}%"),
        )
        if not rows:
            return []
        scored: List[Tuple[float, int]] = []
        norm_text = _normalize_name(text)
        for row in rows:
            sid = int(row.get("id") or 0)
            if sid <= 0:
                continue
            name = str(row.get("name") or "")
            common_name = str(row.get("common_name") or "")
            taxonomy_id = str(row.get("taxonomy_id") or "")
            score = 0.0
            if norm_text and norm_text == _normalize_name(name):
                score = max(score, 1.0)
            if norm_text and norm_text == _normalize_name(common_name):
                score = max(score, 0.95)
            if text and text == taxonomy_id:
                score = max(score, 0.98)
            score = max(score, 0.45 + 0.5 * _jaccard(text, name), 0.42 + 0.5 * _jaccard(text, common_name))
            # The return type stays ``List[int]`` -- eight call sites depend on it.
            # The other three columns go to the side map instead of being dropped.
            self._species_meta[sid] = {
                "name": name,
                "common_name": common_name,
                "taxonomy_id": taxonomy_id,
            }
            scored.append((score, sid))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        if not scored:
            return []
        top = scored[0][0]
        chosen = [sid for score, sid in scored if score >= max(0.7, top - 0.08)]
        return chosen[:6]

    def stamp_candidate_species(self, candidates: Any, organism: str) -> None:
        """Copy this resolver's species evidence onto candidate rows, in place.

        A protein row out of the DB carries ``species_id`` -- a PathBank foreign
        key -- and nothing else about the organism, so the identity ladder's
        species rung reads it as silent and the ladder fails closed with
        ``identity_evidence_missing`` before the later rungs run. This restores
        the ``name`` / ``taxonomy_id`` of the species row the resolver already
        looked up, which is what the rung needs to make a taxonomic judgement.

        A row whose ``species_id`` has no entry in the side map is left exactly
        as it was. Missing evidence stays missing: ``unknown`` is the correct
        verdict there, and inventing a species would defeat the gate.
        """
        rows = [row for row in list(candidates or []) if isinstance(row, dict)]
        if not rows:
            return
        self._ensure_species_side_map()
        text = _canonical_name(organism)
        if text and text not in self._species_meta_lookups:
            # Fills the side map. Required for candidates read back from the
            # mapping cache, where no species lookup ran in this process.
            self._find_species_ids(organism)
        for row in rows:
            meta = self._species_meta.get(_to_positive_int(row.get("species_id")) or 0)
            if not meta:
                continue
            species_name = str(meta.get("name") or "")
            taxonomy_id = str(meta.get("taxonomy_id") or "")
            if species_name and not str(row.get("organism") or "").strip():
                row["organism"] = species_name
            if taxonomy_id and not str(row.get("taxonomy_id") or "").strip():
                row["taxonomy_id"] = taxonomy_id

    # ------------------------------------------------------------------
    # Public DB lookup primitives
    # ------------------------------------------------------------------

    def _compound_result_from_row(
        self,
        row: Dict[str, Any],
        *,
        confidence: float,
        chosen_rule: str,
        candidates: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        cid = int(row.get("id") or row.get("pathbank_compound_id") or 0)
        mapped_ids = {
            "hmdb": str(row.get("hmdb_id") or "").strip(),
            "kegg": str(row.get("kegg_id") or "").strip(),
            "chebi": (lambda v: f"CHEBI:{v}" if v and not v.upper().startswith("CHEBI:") else v)(
                str(row.get("chebi_id") or "").strip()
            ),
            "pubchem": str(row.get("pubchem_cid") or row.get("pubchem_id") or "").strip(),
            "cas": str(row.get("cas") or "").strip(),
            "biocyc": str(row.get("biocyc_id") or "").strip(),
            "chemspider": str(row.get("chemspider_id") or "").strip(),
            "drugbank": str(row.get("drugbank_id") or "").strip(),
            "pwc_id": str(row.get("pwc_id") or "").strip(),
        }
        mapped_ids = {k: v for k, v in mapped_ids.items() if v}
        if cid:
            mapped_ids["pathbank_compound_id"] = str(cid)
        candidate = {
            "pathbank_compound_id": cid,
            "name": str(row.get("name") or ""),
            "short_name": str(row.get("short_name") or ""),
            "score": round(confidence, 4),
            "mapped_ids": mapped_ids,
        }
        return {
            "status": "mapped",
            "provider": "PathBankDB",
            "source": "db",
            "mapped_ids": mapped_ids,
            "pathbank_compound_id": cid,
            "confidence": float(confidence),
            "chosen_rule": chosen_rule,
            "candidates": candidates or [candidate],
        }

    def _protein_result_from_row(
        self,
        row: Dict[str, Any],
        *,
        confidence: float,
        chosen_rule: str,
        candidates: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        pid = int(row.get("id") or row.get("pathbank_protein_id") or 0)
        uniprot = str(row.get("uniprot_id") or row.get("uniprot") or "").strip()
        mapped_ids: Dict[str, str] = {}
        if uniprot:
            mapped_ids["uniprot"] = uniprot
        if pid:
            mapped_ids["pathbank_protein_id"] = str(pid)
        gene_name = str(row.get("gene_name") or "").strip()
        if gene_name:
            mapped_ids["gene_name"] = gene_name
        candidate = {
            "pathbank_protein_id": pid,
            "name": str(row.get("name") or ""),
            "uniprot": uniprot,
            "gene_name": gene_name,
            "species_id": int(row.get("species_id") or 0),
            "score": round(confidence, 4),
        }
        return {
            "status": "mapped",
            "provider": "PathBankDB",
            "source": "db",
            "mapped_ids": mapped_ids,
            "pathbank_protein_id": pid,
            "confidence": float(confidence),
            "chosen_rule": chosen_rule,
            "candidates": candidates or [candidate],
        }

    def _complex_component_rows(self, complex_id: int) -> List[Dict[str, Any]]:
        if complex_id <= 0:
            return []
        rows = self._query(
            (
                "SELECT pcp.protein_id, p.name AS protein_name, p.uniprot_id, p.gene_name, p.species_id "
                "FROM protein_complex_proteins pcp "
                "JOIN proteins p ON p.id = pcp.protein_id "
                "WHERE pcp.protein_complex_id=%s"
            ),
            (complex_id,),
        )
        out: List[Dict[str, Any]] = []
        for row in rows:
            protein_id = int(row.get("protein_id") or 0)
            if protein_id <= 0:
                continue
            component: Dict[str, Any] = {
                "name": str(row.get("protein_name") or ""),
                "pathbank_protein_id": protein_id,
                "stoichiometry": 1,
            }
            uniprot = str(row.get("uniprot_id") or row.get("uniprot") or "").strip()
            if uniprot:
                component["uniprot"] = uniprot
                component["mapped_ids"] = {"uniprot": uniprot, "pathbank_protein_id": str(protein_id)}
            else:
                component["mapped_ids"] = {"pathbank_protein_id": str(protein_id)}
            gene_name = str(row.get("gene_name") or "").strip()
            if gene_name:
                component["gene_name"] = gene_name
            species_id = _to_positive_int(row.get("species_id"))
            if species_id:
                component["species_id"] = species_id
            out.append(component)
        return out

    def _complex_result_from_row(
        self,
        row: Dict[str, Any],
        *,
        confidence: float,
        chosen_rule: str,
        candidates: Optional[List[Dict[str, Any]]] = None,
        components: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        cid = int(row.get("id") or row.get("pathbank_complex_id") or row.get("pathbank_protein_complex_id") or 0)
        species_id = _to_positive_int(row.get("species_id"))
        hydrated_components = components if components is not None else self._complex_component_rows(cid)
        candidate = {
            "pathbank_complex_id": cid,
            "pathbank_protein_complex_id": cid,
            "name": str(row.get("name") or ""),
            "species_id": species_id,
            "score": round(confidence, 4),
            "component_count": len(hydrated_components),
        }
        issues: List[Dict[str, Any]] = []
        if not hydrated_components:
            issues.append(
                {
                    "issue": "protein_complex_missing_components",
                    "reason": "mapped_complex_has_no_components",
                    "pathbank_protein_complex_id": cid,
                }
            )
        return {
            "status": "mapped",
            "provider": "PathBankDB",
            "source": "db",
            "pathbank_complex_id": cid,
            "pathbank_protein_complex_id": cid,
            "species_id": species_id,
            "components": hydrated_components,
            "confidence": float(confidence),
            "chosen_rule": chosen_rule,
            "candidates": candidates or [candidate],
            "issues": issues,
        }

    def _map_compound_by_pathbank_id(self, pathbank_id: str) -> Dict[str, Any]:
        cid_text = str(pathbank_id or "").strip()
        if not cid_text:
            return {"status": "unmapped", "reason": "no_id_provided", "candidates": [], "chosen_rule": "", "confidence": 0.0}
        rows = self._query(
            (
                "SELECT id, name, short_name, hmdb_id, kegg_id, chebi_id, pubchem_cid, cas, "
                "biocyc_id, chemspider_id, drugbank_id "
                "FROM compounds WHERE id=%s LIMIT 2"
            ),
            (cid_text,),
        )
        if not rows:
            return {"status": "unmapped", "reason": "no_db_match", "provider": "PathBankDB", "source": "db", "candidates": []}
        return self._compound_result_from_row(rows[0], confidence=1.0, chosen_rule="pathbank_compound_id")

    def _map_compound_by_pwc_id(self, pwc_id: str) -> Dict[str, Any]:
        text = str(pwc_id or "").strip()
        if not text:
            return {"status": "unmapped", "reason": "no_id_provided", "candidates": [], "chosen_rule": "", "confidence": 0.0}
        rows = self._query(
            (
                "SELECT id, name, short_name, hmdb_id, kegg_id, chebi_id, pubchem_cid, cas, "
                "biocyc_id, chemspider_id, drugbank_id, pwc_id "
                "FROM compounds WHERE LOWER(pwc_id)=LOWER(%s) LIMIT 20"
            ),
            (text,),
        )
        if not rows:
            return {"status": "unmapped", "reason": "no_db_match", "provider": "PathBankDB", "source": "db", "candidates": []}
        if len(rows) > 1:
            candidates = [
                self._compound_result_from_row(row, confidence=1.0, chosen_rule="pwc_id")["candidates"][0]
                for row in rows
            ]
            return {
                "status": "unmapped",
                "reason": "ambiguous",
                "provider": "PathBankDB",
                "source": "db",
                "confidence": 1.0,
                "chosen_rule": "pwc_id",
                "candidates": candidates[:10],
            }
        return self._compound_result_from_row(rows[0], confidence=1.0, chosen_rule="pwc_id")

    def _map_protein_by_pathbank_id(self, pathbank_id: str) -> Dict[str, Any]:
        pid_text = str(pathbank_id or "").strip()
        if not pid_text:
            return {"status": "unmapped", "reason": "no_id_provided", "candidates": [], "chosen_rule": "", "confidence": 0.0}
        rows = self._query(
            (
                "SELECT id, name, uniprot_id, gene_name, species_id "
                "FROM proteins WHERE id=%s LIMIT 2"
            ),
            (pid_text,),
        )
        if not rows:
            return {"status": "unmapped", "reason": "no_db_match", "provider": "PathBankDB", "source": "db", "candidates": []}
        return self._protein_result_from_row(rows[0], confidence=1.0, chosen_rule="pathbank_protein_id")

    def _map_complex_by_pathbank_id(self, pathbank_id: str) -> Dict[str, Any]:
        cid_text = str(pathbank_id or "").strip()
        if not cid_text:
            return {"status": "unmapped", "reason": "no_id_provided", "candidates": [], "chosen_rule": "", "confidence": 0.0}
        rows = self._query(
            "SELECT id, name, species_id FROM protein_complexes WHERE id=%s LIMIT 2",
            (cid_text,),
        )
        if not rows:
            return {
                "status": "unmapped",
                "reason": "no_db_match",
                "provider": "PathBankDB",
                "source": "db",
                "candidates": [],
                "chosen_rule": "pathbank_protein_complex_id",
                "confidence": 0.0,
            }
        return self._complex_result_from_row(rows[0], confidence=1.0, chosen_rule="pathbank_protein_complex_id")

    def find_species(
        self,
        organism: str,
        *,
        taxonomy_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Resolve a species name/taxonomy ID to PathBank species candidates."""
        text = _canonical_name(organism)
        tid = (taxonomy_id or "").strip()
        if not text and not tid:
            return {"status": "unmapped", "reason": "empty_query", "candidates": [], "chosen_rule": "", "confidence": 0.0}
        if tid:
            rows = self._query(
                (
                    "SELECT id, name, common_name, taxonomy_id "
                    "FROM species "
                    "WHERE taxonomy_id=%s "
                    "   OR LOWER(name)=LOWER(%s) "
                    "   OR LOWER(common_name)=LOWER(%s) "
                    "   OR LOWER(name) LIKE LOWER(%s) "
                    "   OR LOWER(common_name) LIKE LOWER(%s) "
                    "LIMIT 40"
                ),
                (tid, text, text, f"%{text}%", f"%{text}%"),
            )
        else:
            rows = self._query(
                (
                    "SELECT id, name, common_name, taxonomy_id "
                    "FROM species "
                    "WHERE LOWER(name)=LOWER(%s) "
                    "   OR LOWER(common_name)=LOWER(%s) "
                    "   OR LOWER(name) LIKE LOWER(%s) "
                    "   OR LOWER(common_name) LIKE LOWER(%s) "
                    "LIMIT 40"
                ),
                (text, text, f"%{text}%", f"%{text}%"),
            )
        if not rows:
            return {"status": "unmapped", "reason": "no_db_match", "candidates": [], "chosen_rule": "", "confidence": 0.0}
        norm_text = _normalize_name(text)
        candidates: List[Dict[str, Any]] = []
        for row in rows:
            sid = int(row.get("id") or 0)
            if sid <= 0:
                continue
            name_db = str(row.get("name") or "")
            common_name = str(row.get("common_name") or "")
            row_tid = str(row.get("taxonomy_id") or "")
            score = 0.0
            if tid and row_tid == tid:
                score = max(score, 0.98)
            norm_name_db = _normalize_name(name_db)
            norm_common = _normalize_name(common_name)
            if norm_text and norm_text == norm_name_db:
                score = max(score, 1.0)
            if norm_text and norm_text == norm_common:
                score = max(score, 0.95)
            if norm_text and (norm_text + "s" == norm_name_db or norm_name_db + "s" == norm_text):
                score = max(score, 0.92)
            if norm_text and (norm_text + "s" == norm_common or norm_common + "s" == norm_text):
                score = max(score, 0.92)
            score = max(score, 0.45 + 0.5 * _jaccard(text, name_db), 0.42 + 0.5 * _jaccard(text, common_name))
            candidates.append({
                "pathbank_species_id": sid,
                "name": name_db,
                "common_name": common_name,
                "taxonomy_id": row_tid,
                "confidence": round(score, 4),
            })
        candidates.sort(key=lambda c: c["confidence"], reverse=True)
        if not candidates:
            return {"status": "unmapped", "reason": "no_db_match", "candidates": [], "chosen_rule": "", "confidence": 0.0}
        best = candidates[0]
        threshold = max(0.7, best["confidence"] - 0.08)
        top = [c for c in candidates if c["confidence"] >= threshold]
        chosen_rule = "exact_match" if best["confidence"] >= 0.95 else "fuzzy_match"
        return {
            "status": "mapped" if best["confidence"] >= 0.7 else "unmapped",
            "reason": "" if best["confidence"] >= 0.7 else "low_confidence",
            "candidates": top[:6],
            "chosen_rule": chosen_rule,
            "confidence": best["confidence"],
        }

    def find_species_by_pathbank_id(self, pathbank_species_id: Any) -> Dict[str, Any]:
        """Resolve a PathBank species ID to a species candidate."""
        sid = _to_positive_int(pathbank_species_id)
        if sid is None:
            return {"status": "unmapped", "reason": "empty_query", "candidates": [], "chosen_rule": "", "confidence": 0.0}
        rows = self._query(
            (
                "SELECT id, name, common_name, taxonomy_id "
                "FROM species "
                "WHERE id=%s "
                "LIMIT 2"
            ),
            (sid,),
        )
        if not rows:
            return {"status": "unmapped", "reason": "no_db_match", "candidates": [], "chosen_rule": "", "confidence": 0.0}
        row = rows[0]
        candidate = {
            "pathbank_species_id": int(row.get("id") or sid),
            "name": str(row.get("name") or ""),
            "common_name": str(row.get("common_name") or ""),
            "taxonomy_id": str(row.get("taxonomy_id") or ""),
            "confidence": 1.0,
        }
        return {
            "status": "mapped",
            "reason": "",
            "candidates": [candidate],
            "chosen_rule": "pathbank_species_id",
            "confidence": 1.0,
        }

    def find_subcellular_location(self, name: str) -> Dict[str, Any]:
        """Find a subcellular location by name."""
        text = _canonical_name(name)
        if not text:
            return {"status": "unmapped", "reason": "empty_query", "candidates": [], "chosen_rule": "", "confidence": 0.0}
        rows = self._query(
            (
                "SELECT id, name "
                "FROM subcellular_locations "
                "WHERE LOWER(name)=LOWER(%s) "
                "   OR LOWER(name) LIKE LOWER(%s) "
                "LIMIT 40"
            ),
            (text, f"%{text}%"),
        )
        if not rows:
            return {"status": "unmapped", "reason": "no_db_match", "candidates": [], "chosen_rule": "", "confidence": 0.0}
        norm_text = _normalize_name(text)
        candidates: List[Dict[str, Any]] = []
        for row in rows:
            lid = int(row.get("id") or 0)
            if lid <= 0:
                continue
            loc_name = str(row.get("name") or "")
            score = 1.0 if norm_text == _normalize_name(loc_name) else max(0.4, 0.4 + 0.55 * _jaccard(text, loc_name))
            candidates.append({"pathbank_subcellular_location_id": lid, "name": loc_name, "confidence": round(score, 4)})
        candidates.sort(key=lambda c: c["confidence"], reverse=True)
        best = candidates[0]
        return {
            "status": "mapped" if best["confidence"] >= 0.6 else "unmapped",
            "reason": "" if best["confidence"] >= 0.6 else "low_confidence",
            "candidates": candidates[:8],
            "chosen_rule": "exact_match" if best["confidence"] >= 0.95 else "fuzzy_match",
            "confidence": best["confidence"],
        }

    def find_cell_type(self, name: str) -> Dict[str, Any]:
        """Find a cell type by name."""
        text = _canonical_name(name)
        if not text:
            return {"status": "unmapped", "reason": "empty_query", "candidates": [], "chosen_rule": "", "confidence": 0.0}
        rows = self._query(
            (
                "SELECT id, name "
                "FROM cell_types "
                "WHERE LOWER(name)=LOWER(%s) "
                "   OR LOWER(name) LIKE LOWER(%s) "
                "LIMIT 40"
            ),
            (text, f"%{text}%"),
        )
        if not rows:
            return {"status": "unmapped", "reason": "no_db_match", "candidates": [], "chosen_rule": "", "confidence": 0.0}
        norm_text = _normalize_name(text)
        candidates: List[Dict[str, Any]] = []
        for row in rows:
            cid = int(row.get("id") or 0)
            if cid <= 0:
                continue
            ct_name = str(row.get("name") or "")
            score = 1.0 if norm_text == _normalize_name(ct_name) else max(0.4, 0.4 + 0.55 * _jaccard(text, ct_name))
            candidates.append({"pathbank_cell_type_id": cid, "name": ct_name, "confidence": round(score, 4)})
        candidates.sort(key=lambda c: c["confidence"], reverse=True)
        best = candidates[0]
        return {
            "status": "mapped" if best["confidence"] >= 0.6 else "unmapped",
            "reason": "" if best["confidence"] >= 0.6 else "low_confidence",
            "candidates": candidates[:8],
            "chosen_rule": "exact_match" if best["confidence"] >= 0.95 else "fuzzy_match",
            "confidence": best["confidence"],
        }

    def find_tissue(self, name: str) -> Dict[str, Any]:
        """Find a tissue by name."""
        text = _canonical_name(name)
        if not text:
            return {"status": "unmapped", "reason": "empty_query", "candidates": [], "chosen_rule": "", "confidence": 0.0}
        rows = self._query(
            (
                "SELECT id, name "
                "FROM tissues "
                "WHERE LOWER(name)=LOWER(%s) "
                "   OR LOWER(name) LIKE LOWER(%s) "
                "LIMIT 40"
            ),
            (text, f"%{text}%"),
        )
        if not rows:
            return {"status": "unmapped", "reason": "no_db_match", "candidates": [], "chosen_rule": "", "confidence": 0.0}
        norm_text = _normalize_name(text)
        candidates: List[Dict[str, Any]] = []
        for row in rows:
            tid = int(row.get("id") or 0)
            if tid <= 0:
                continue
            tissue_name = str(row.get("name") or "")
            score = 1.0 if norm_text == _normalize_name(tissue_name) else max(0.4, 0.4 + 0.55 * _jaccard(text, tissue_name))
            candidates.append({"pathbank_tissue_id": tid, "name": tissue_name, "confidence": round(score, 4)})
        candidates.sort(key=lambda c: c["confidence"], reverse=True)
        best = candidates[0]
        return {
            "status": "mapped" if best["confidence"] >= 0.6 else "unmapped",
            "reason": "" if best["confidence"] >= 0.6 else "low_confidence",
            "candidates": candidates[:8],
            "chosen_rule": "exact_match" if best["confidence"] >= 0.95 else "fuzzy_match",
            "confidence": best["confidence"],
        }

    def find_biological_state(
        self,
        species: str,
        subcellular_location: str,
        *,
        cell_type: Optional[str] = None,
        tissue: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Find a biological state matching species + subcellular location + optional cell type/tissue."""
        species_result = self.find_species(species)
        loc_result = self.find_subcellular_location(subcellular_location)
        if species_result["status"] != "mapped" or not species_result["candidates"]:
            return {
                "status": "unmapped",
                "reason": f"species_not_found:{species}",
                "candidates": [],
                "chosen_rule": "",
                "confidence": 0.0,
            }
        if loc_result["status"] != "mapped" or not loc_result["candidates"]:
            return {
                "status": "unmapped",
                "reason": f"subcellular_location_not_found:{subcellular_location}",
                "candidates": [],
                "chosen_rule": "",
                "confidence": 0.0,
            }
        species_ids = [c["pathbank_species_id"] for c in species_result["candidates"][:3]]
        loc_ids = [c["pathbank_subcellular_location_id"] for c in loc_result["candidates"][:3]]

        # Build parameterised IN clauses
        sp_marks = ", ".join(["%s"] * len(species_ids))
        loc_marks = ", ".join(["%s"] * len(loc_ids))

        extra_sql = ""
        extra_params: List[Any] = []
        cell_type_id: Optional[int] = None
        tissue_id: Optional[int] = None

        if cell_type:
            ct_result = self.find_cell_type(cell_type)
            if ct_result["status"] == "mapped" and ct_result["candidates"]:
                cell_type_id = ct_result["candidates"][0]["pathbank_cell_type_id"]
                extra_sql += " AND (cell_type_id=%s OR cell_type_id IS NULL)"
                extra_params.append(cell_type_id)

        if tissue:
            tissue_result = self.find_tissue(tissue)
            if tissue_result["status"] == "mapped" and tissue_result["candidates"]:
                tissue_id = tissue_result["candidates"][0]["pathbank_tissue_id"]
                extra_sql += " AND (tissue_id=%s OR tissue_id IS NULL)"
                extra_params.append(tissue_id)

        rows = self._query(
            (
                "SELECT id, species_id, subcellular_location_id, cell_type_id, tissue_id "
                "FROM biological_states "
                f"WHERE species_id IN ({sp_marks}) "
                f"  AND subcellular_location_id IN ({loc_marks})"
                f"{extra_sql} "
                "LIMIT 40"
            ),
            tuple(species_ids + loc_ids + extra_params),
        )
        if not rows:
            return {
                "status": "unmapped",
                "reason": "no_db_match",
                "candidates": [],
                "chosen_rule": "",
                "confidence": 0.0,
            }

        sp_conf = {c["pathbank_species_id"]: c["confidence"] for c in species_result["candidates"][:3]}
        loc_conf = {c["pathbank_subcellular_location_id"]: c["confidence"] for c in loc_result["candidates"][:3]}

        candidates: List[Dict[str, Any]] = []
        for row in rows:
            bs_id = int(row.get("id") or 0)
            if bs_id <= 0:
                continue
            row_sp = int(row.get("species_id") or 0)
            row_loc = int(row.get("subcellular_location_id") or 0)
            row_ct = row.get("cell_type_id")
            row_ti = row.get("tissue_id")
            sp_score = sp_conf.get(row_sp, 0.5)
            loc_score = loc_conf.get(row_loc, 0.5)
            ct_bonus = 0.05 if (cell_type_id and row_ct == cell_type_id) else 0.0
            ti_bonus = 0.05 if (tissue_id and row_ti == tissue_id) else 0.0
            score = round((sp_score + loc_score) / 2.0 + ct_bonus + ti_bonus, 4)
            candidates.append({
                "pathbank_biological_state_id": bs_id,
                "species_id": row_sp,
                "subcellular_location_id": row_loc,
                "cell_type_id": row_ct,
                "tissue_id": row_ti,
                "confidence": score,
            })
        candidates.sort(key=lambda c: c["confidence"], reverse=True)
        best = candidates[0]
        return {
            "status": "mapped" if best["confidence"] >= 0.6 else "unmapped",
            "reason": "" if best["confidence"] >= 0.6 else "low_confidence",
            "candidates": candidates[:8],
            "chosen_rule": "species_and_location_match",
            "confidence": best["confidence"],
        }

    def map_compound_by_ids(self, ids: Dict[str, str]) -> Dict[str, Any]:
        """Direct compound lookup by external IDs (hmdb, kegg, chebi, pubchem, cas, drugbank, biocyc, chemspider).

        Tries IDs in priority order; first match wins.
        """
        _id_cols = [
            ("hmdb", "hmdb_id"),
            ("kegg", "kegg_id"),
            ("chebi", "chebi_id"),
            ("pubchem", "pubchem_cid"),
            ("cas", "cas"),
            ("drugbank", "drugbank_id"),
            ("biocyc", "biocyc_id"),
            ("chemspider", "chemspider_id"),
        ]
        by_id: Dict[int, Dict[str, Any]] = {}
        for id_key, col in _id_cols:
            val = str(ids.get(id_key) or "").strip()
            if not val:
                continue
            # Also try stripping CHEBI: prefix for the chebi_id column
            search_vals = [val]
            if id_key == "chebi" and val.upper().startswith("CHEBI:"):
                search_vals.append(val[6:].strip())
            for sval in search_vals:
                rows = self._query(
                    (
                        f"SELECT id, name, short_name, hmdb_id, kegg_id, chebi_id, pubchem_cid, cas, biocyc_id, chemspider_id, drugbank_id "
                        f"FROM compounds WHERE LOWER({col})=LOWER(%s) LIMIT 20"
                    ),
                    (sval,),
                )
                for row in rows:
                    cid = int(row.get("id") or 0)
                    if cid <= 0 or cid in by_id:
                        continue
                    mapped_ids = {
                        "hmdb": str(row.get("hmdb_id") or "").strip(),
                        "kegg": str(row.get("kegg_id") or "").strip(),
                        "chebi": (lambda v: f"CHEBI:{v}" if v and not v.upper().startswith("CHEBI:") else v)(str(row.get("chebi_id") or "").strip()),
                        "pubchem": str(row.get("pubchem_cid") or "").strip(),
                        "cas": str(row.get("cas") or "").strip(),
                        "biocyc": str(row.get("biocyc_id") or "").strip(),
                        "chemspider": str(row.get("chemspider_id") or "").strip(),
                        "drugbank": str(row.get("drugbank_id") or "").strip(),
                    }
                    mapped_ids = {k: v for k, v in mapped_ids.items() if v}
                    by_id[cid] = {
                        "pathbank_compound_id": cid,
                        "name": str(row.get("name") or ""),
                        "short_name": str(row.get("short_name") or ""),
                        "matched_on": id_key,
                        "score": 1.0,
                        "mapped_ids": mapped_ids,
                    }
        if not by_id:
            return {"status": "unmapped", "reason": "no_db_match", "candidates": [], "chosen_rule": "", "confidence": 0.0}
        candidates = list(by_id.values())
        best = candidates[0]
        merged = dict(best["mapped_ids"])
        merged["pathbank_compound_id"] = str(best["pathbank_compound_id"])
        return {
            "status": "mapped",
            "provider": "PathBankDB",
            "source": "db",
            "mapped_ids": merged,
            "pathbank_compound_id": best["pathbank_compound_id"],
            "confidence": 1.0,
            "chosen_rule": f"direct_id_match:{best['matched_on']}",
            "candidates": candidates[:10],
        }

    def map_compound_by_name(self, name: str) -> Dict[str, Any]:
        """Compound lookup by name/synonym fuzzy matching. Delegates to map_compound."""
        return self.map_compound(name)

    def _map_compound_exact_name(self, name: str) -> Dict[str, Any]:
        text = _canonical_name(name)
        if not text:
            return {"status": "unmapped", "reason": "empty_query", "provider": "PathBankDB", "source": "db", "candidates": []}
        rows = self._query(
            (
                "SELECT id, name, short_name, hmdb_id, kegg_id, chebi_id, pubchem_cid, cas, "
                "biocyc_id, chemspider_id, drugbank_id "
                "FROM compounds "
                "WHERE LOWER(name)=LOWER(%s) OR LOWER(short_name)=LOWER(%s) "
                "LIMIT 40"
            ),
            (text, text),
        )
        norm = _normalize_name(text)
        exact_rows = [
            row for row in rows
            if norm in {_normalize_name(str(row.get("name") or "")), _normalize_name(str(row.get("short_name") or ""))}
        ]
        if not exact_rows:
            return {"status": "unmapped", "reason": "no_db_match", "provider": "PathBankDB", "source": "db", "candidates": []}
        candidates = [
            self._compound_result_from_row(row, confidence=1.0, chosen_rule="exact_normalized_name")["candidates"][0]
            for row in exact_rows
        ]
        if len({c["pathbank_compound_id"] for c in candidates}) > 1:
            return {
                "status": "unmapped",
                "reason": "ambiguous",
                "provider": "PathBankDB",
                "source": "db",
                "confidence": 1.0,
                "chosen_rule": "exact_normalized_name",
                "candidates": candidates[:10],
            }
        return self._compound_result_from_row(exact_rows[0], confidence=1.0, chosen_rule="exact_normalized_name", candidates=candidates[:10])

    def _map_compound_synonym(self, name: str) -> Dict[str, Any]:
        text = _canonical_name(name)
        if not text:
            return {"status": "unmapped", "reason": "empty_query", "provider": "PathBankDB", "source": "db", "candidates": []}
        rows = self._query(
            (
                "SELECT id, name, short_name, hmdb_id, kegg_id, chebi_id, pubchem_cid, cas, "
                "biocyc_id, chemspider_id, drugbank_id, synonyms "
                "FROM compounds "
                "WHERE LOWER(synonyms) LIKE LOWER(%s) "
                "LIMIT 120"
            ),
            (f"%{text}%",),
        )
        norm = _normalize_name(text)
        synonym_rows = [
            row for row in rows
            if any(norm == _normalize_name(s) for s in _split_synonyms(str(row.get("synonyms") or ""), max_items=80))
        ]
        if not synonym_rows:
            return {"status": "unmapped", "reason": "no_db_match", "provider": "PathBankDB", "source": "db", "candidates": []}
        candidates = [
            self._compound_result_from_row(row, confidence=0.95, chosen_rule="synonym")["candidates"][0]
            for row in synonym_rows
        ]
        if len({c["pathbank_compound_id"] for c in candidates}) > 1:
            return {
                "status": "unmapped",
                "reason": "ambiguous",
                "provider": "PathBankDB",
                "source": "db",
                "confidence": 0.95,
                "chosen_rule": "synonym",
                "candidates": candidates[:10],
            }
        return self._compound_result_from_row(synonym_rows[0], confidence=0.95, chosen_rule="synonym", candidates=candidates[:10])

    def map_compound_row(self, row: Dict[str, Any]) -> Dict[str, Any]:
        """Compound resolution order: internal IDs, external IDs, exact name, synonym, fuzzy, novel."""
        name = _canonical_name(str(row.get("name") or ""))
        pathbank_id = _first_row_value(row, "pathbank_compound_id", "pw_compound_id", "pathwhiz_id")
        if pathbank_id:
            result = self._map_compound_by_pathbank_id(pathbank_id)
            if result.get("status") == "mapped":
                return _with_resolution(result, "matched", order_step="pathbank_compound_id")

        pwc_id = _first_row_value(row, "pwc_id")
        if pwc_id:
            result = self._map_compound_by_pwc_id(pwc_id)
            if result.get("status") == "mapped":
                return _with_resolution(result, "matched", order_step="pwc_id")
            if result.get("reason") == "ambiguous":
                return _with_resolution(result, "ambiguous", issue="ambiguous_pwc_id", order_step="pwc_id")

        external_ids = _row_external_ids(
            row,
            [
                ("hmdb", ("hmdb_id",)),
                ("kegg", ("kegg_id",)),
                ("chebi", ("chebi_id",)),
                ("pubchem", ("pubchem_cid", "pubchem_id")),
                ("cas", ("cas_id", "cas_number")),
            ],
        )
        if external_ids:
            result = self.map_compound_by_ids(external_ids)
            if result.get("status") == "mapped":
                return _with_resolution(result, "matched", order_step=f"external_id:{result.get('chosen_rule', '')}")
            if result.get("reason") == "ambiguous":
                return _with_resolution(result, "ambiguous", issue="ambiguous_external_id", order_step="external_id")

        exact = self._map_compound_exact_name(name)
        if exact.get("status") == "mapped":
            return _with_resolution(exact, "matched", order_step="exact_normalized_name")
        if exact.get("reason") == "ambiguous":
            return _with_resolution(exact, "ambiguous", issue="ambiguous_exact_name", order_step="exact_normalized_name")

        synonym = self._map_compound_synonym(name)
        if synonym.get("status") == "mapped":
            return _with_resolution(synonym, "matched", order_step="synonym")
        if synonym.get("reason") == "ambiguous":
            return _with_resolution(synonym, "ambiguous", issue="ambiguous_synonym", order_step="synonym")

        fuzzy = self.map_compound(name)
        if fuzzy.get("status") == "mapped":
            return _with_resolution(fuzzy, "matched", order_step="high_confidence_fuzzy")
        candidates = _safe_list(fuzzy.get("candidates"))
        if candidates:
            return _with_resolution(fuzzy, "ambiguous", issue=str(fuzzy.get("reason") or "unsafe_fuzzy_candidates"), order_step="high_confidence_fuzzy")

        novel = {
            "status": "unmapped",
            "reason": "novel_compound",
            "provider": "PathBankDB",
            "source": "db",
            "confidence": 0.0,
            "chosen_rule": "novel_compound",
            "candidates": [],
        }
        return _with_resolution(novel, "novel", issue="no_db_candidates", order_step="novel_compound")

    def map_protein_by_ids(
        self,
        ids: Dict[str, str],
        *,
        species: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Direct protein lookup by external IDs (uniprot, gene_name).

        Species is optional but narrows results when supplied.
        """
        uniprot = str(ids.get("uniprot") or ids.get("uniprot_id") or "").strip()
        gene = str(ids.get("gene") or ids.get("gene_name") or "").strip()
        if not uniprot and not gene:
            return {"status": "unmapped", "reason": "no_ids_provided", "candidates": [], "chosen_rule": "", "confidence": 0.0}

        species_ids: List[int] = []
        if species:
            species_ids = self._find_species_ids(species)
        species_lookup_failed = bool(species) and not species_ids
        if gene and not uniprot and species_lookup_failed:
            return {
                "status": "unmapped",
                "reason": f"species_not_found:{species}",
                "provider": "PathBankDB",
                "source": "db",
                "candidates": [],
                "chosen_rule": "",
                "confidence": 0.0,
            }

        by_id: Dict[int, Dict[str, Any]] = {}
        for query_val, col in [(uniprot, "uniprot_id"), (gene, "gene_name")]:
            if not query_val:
                continue
            if col == "gene_name" and species_lookup_failed:
                continue
            params_list: List[Any] = [query_val]
            sp_sql = ""
            if species_ids:
                sp_marks = ", ".join(["%s"] * len(species_ids))
                sp_sql = f" AND species_id IN ({sp_marks})"
                params_list.extend(species_ids)
            rows = self._query(
                (
                    f"SELECT id, name, uniprot_id, gene_name, species_id "
                    f"FROM proteins WHERE LOWER({col})=LOWER(%s){sp_sql} LIMIT 20"
                ),
                tuple(params_list),
            )
            for row in rows:
                pid = int(row.get("id") or 0)
                if pid <= 0 or pid in by_id:
                    continue
                row_sp = int(row.get("species_id") or 0)
                sp_bonus = 0.08 if species_ids and row_sp in species_ids else 0.0
                score = round(1.0 + sp_bonus, 4)
                by_id[pid] = {
                    "pathbank_protein_id": pid,
                    "name": str(row.get("name") or ""),
                    "uniprot": str(row.get("uniprot_id") or "").strip(),
                    "gene_name": str(row.get("gene_name") or "").strip(),
                    "species_id": row_sp,
                    "matched_on": col,
                    "score": score,
                }
        if not by_id:
            return {"status": "unmapped", "reason": "no_db_match", "candidates": [], "chosen_rule": "", "confidence": 0.0}
        # These rows would otherwise reach the identity ladder with a bare
        # ``species_id`` and no organism the species rung can read.
        self.stamp_candidate_species(list(by_id.values()), species)
        candidates = sorted(by_id.values(), key=lambda c: c["score"], reverse=True)
        best = candidates[0]
        uid = best["uniprot"]
        if not uid:
            return {
                "status": "unmapped",
                "reason": "no_uniprot_id",
                "candidates": candidates[:10],
                "chosen_rule": "",
                "confidence": float(best["score"]),
            }
        protein_mapped_ids: Dict[str, str] = {"uniprot": uid, "pathbank_protein_id": str(best["pathbank_protein_id"])}
        return {
            "status": "mapped",
            "provider": "PathBankDB",
            "source": "db",
            "mapped_ids": protein_mapped_ids,
            "pathbank_protein_id": best["pathbank_protein_id"],
            "confidence": float(best["score"]),
            "chosen_rule": f"direct_id_match:{best['matched_on']}",
            "candidates": candidates[:10],
        }

    def map_protein_by_name_species(self, name: str, species: str) -> Dict[str, Any]:
        """Protein lookup by name/gene with required species filter. Delegates to map_protein."""
        if not species:
            return _with_resolution({
                "status": "unmapped",
                "reason": "species_required",
                "candidates": [],
                "chosen_rule": "",
                "confidence": 0.0,
            }, "unresolved", issue="needs_species")
        if _protein_alias_entries(name, {"name": name}):
            return self.map_protein_row({"name": name}, species)
        return self.map_protein(name, species)

    def _map_protein_exact_name_species(self, name: str, species: str) -> Dict[str, Any]:
        text = _canonical_name(name)
        if not text:
            return {"status": "unmapped", "reason": "empty_query", "provider": "PathBankDB", "source": "db", "candidates": []}
        species_ids = self._find_species_ids(species)
        if not species_ids:
            return {
                "status": "unmapped",
                "reason": f"species_not_found:{species}",
                "provider": "PathBankDB",
                "source": "db",
                "candidates": [],
            }
        marks = ", ".join(["%s"] * len(species_ids))
        rows = self._query(
            (
                "SELECT id, name, uniprot_id, gene_name, species_id "
                "FROM proteins "
                f"WHERE LOWER(name)=LOWER(%s) AND species_id IN ({marks}) "
                "LIMIT 40"
            ),
            (text,) + tuple(species_ids),
        )
        norm = _normalize_name(text)
        exact_rows = [row for row in rows if norm == _normalize_name(str(row.get("name") or ""))]
        if not exact_rows:
            return {"status": "unmapped", "reason": "no_db_match", "provider": "PathBankDB", "source": "db", "candidates": []}
        candidates = [
            self._protein_result_from_row(row, confidence=1.0, chosen_rule="exact_protein_name_species")["candidates"][0]
            for row in exact_rows
        ]
        if len({c["pathbank_protein_id"] for c in candidates}) > 1:
            return {
                "status": "unmapped",
                "reason": "ambiguous",
                "provider": "PathBankDB",
                "source": "db",
                "confidence": 1.0,
                "chosen_rule": "exact_protein_name_species",
                "candidates": candidates[:10],
            }
        return self._protein_result_from_row(
            exact_rows[0],
            confidence=1.0,
            chosen_rule="exact_protein_name_species",
            candidates=candidates[:10],
        )

    def _map_protein_aliases_species(
        self,
        name: str,
        row: Dict[str, Any],
        species: str,
    ) -> Dict[str, Any]:
        aliases = _protein_alias_entries(name, row)
        pending_ambiguous: Optional[Dict[str, Any]] = None
        for entry in aliases:
            alias = str(entry.get("alias") or "").strip()
            source = str(entry.get("source") or "alias").strip() or "alias"
            if not alias:
                continue
            if _looks_like_gene_symbol_token(alias):
                by_gene = self.map_protein_by_ids({"gene_name": alias}, species=species)
                if by_gene.get("status") == "mapped":
                    by_gene["matched_alias"] = alias
                    by_gene["alias_source"] = source
                    return _with_resolution(by_gene, "matched", order_step="alias_gene_name_species")
                if by_gene.get("reason") == "ambiguous" and pending_ambiguous is None:
                    by_gene["matched_alias"] = alias
                    by_gene["alias_source"] = source
                    pending_ambiguous = _with_resolution(
                        by_gene,
                        "ambiguous",
                        issue="ambiguous_alias_gene_name_species",
                        order_step="alias_gene_name_species",
                    )

            exact = self._map_protein_exact_name_species(alias, species)
            if exact.get("status") == "mapped":
                exact["matched_alias"] = alias
                exact["alias_source"] = source
                exact["chosen_rule"] = "exact_protein_alias_species"
                return _with_resolution(exact, "matched", order_step="exact_protein_alias_species")
            if exact.get("reason") == "ambiguous" and pending_ambiguous is None:
                exact["matched_alias"] = alias
                exact["alias_source"] = source
                pending_ambiguous = _with_resolution(
                    exact,
                    "ambiguous",
                    issue="ambiguous_exact_protein_alias_species",
                    order_step="exact_protein_alias_species",
                )

        return pending_ambiguous or {
            "status": "unmapped",
            "reason": "no_alias_match",
            "provider": "PathBankDB",
            "source": "db",
            "confidence": 0.0,
            "chosen_rule": "",
            "candidates": [],
        }

    def map_protein_row(self, row: Dict[str, Any], species: str) -> Dict[str, Any]:
        """Protein resolution order: internal ID, UniProt, gene/species, exact name/species, fuzzy/species, novel."""
        name = _canonical_name(str(row.get("name") or ""))
        pathbank_id = _first_row_value(row, "pathbank_protein_id", "pw_protein_id", "pathwhiz_id")
        if pathbank_id:
            result = self._map_protein_by_pathbank_id(pathbank_id)
            if result.get("status") == "mapped":
                return _with_resolution(result, "matched", order_step="pathbank_protein_id")

        protein_ids = _row_external_ids(row, [("uniprot", ("uniprot_id",))])
        if protein_ids.get("uniprot"):
            result = self.map_protein_by_ids(protein_ids, species=species or None)
            if result.get("status") == "mapped":
                return _with_resolution(result, "matched", order_step="uniprot")
            if result.get("reason") == "ambiguous":
                return _with_resolution(result, "ambiguous", issue="ambiguous_uniprot", order_step="uniprot")

        if not species:
            return _with_resolution(
                {
                    "status": "unmapped",
                    "reason": "needs_species",
                    "provider": "PathBankDB",
                    "source": "db",
                    "confidence": 0.0,
                    "chosen_rule": "",
                    "candidates": [],
                },
                "unresolved",
                issue="needs_species",
            )

        if not self._find_species_ids(species):
            # FX3 (ORCH-762). PathBank names a strain "Lactococcus lactis subsp. lactis
            # (strain KF147)" where the paper writes "... subsp. lactis KF147", so the name
            # lookup misses and every later rung was skipped. Try the row's taxonomy id,
            # then PathBank's "(strain X)" spelling; every rung below then runs on the
            # species that answered, by the same SQL as before.
            for alternative in _pathbank_species_alternatives(species, row):
                if self._find_species_ids(alternative):
                    species = alternative
                    break
        if not self._find_species_ids(species):
            return _with_resolution(
                {
                    "status": "unmapped",
                    "reason": f"species_not_found:{species}",
                    "provider": "PathBankDB",
                    "source": "db",
                    "confidence": 0.0,
                    "chosen_rule": "",
                    "candidates": [],
                },
                "unresolved",
                issue="species_not_found",
            )

        gene = _first_row_value(row, "gene", "gene_name")
        if gene:
            result = self.map_protein_by_ids({"gene_name": gene}, species=species)
            if result.get("status") == "mapped":
                return _with_resolution(result, "matched", order_step="gene_name_species")
            if result.get("reason") == "ambiguous":
                return _with_resolution(result, "ambiguous", issue="ambiguous_gene_name_species", order_step="gene_name_species")

        exact = self._map_protein_exact_name_species(name, species)
        if exact.get("status") == "mapped":
            return _with_resolution(exact, "matched", order_step="exact_protein_name_species")
        pending_ambiguous: Optional[Dict[str, Any]] = None
        if exact.get("reason") == "ambiguous":
            pending_ambiguous = _with_resolution(
                exact,
                "ambiguous",
                issue="ambiguous_exact_protein_name_species",
                order_step="exact_protein_name_species",
            )

        alias_result = self._map_protein_aliases_species(name, row, species)
        if alias_result.get("status") == "mapped":
            return alias_result
        if alias_result.get("reason") == "ambiguous":
            return alias_result
        if pending_ambiguous is not None:
            return pending_ambiguous

        fuzzy = self.map_protein(name, species)
        if fuzzy.get("status") == "mapped":
            return _with_resolution(fuzzy, "matched", order_step="synonym_or_fuzzy_species")
        candidates = _safe_list(fuzzy.get("candidates"))
        if candidates:
            return _with_resolution(fuzzy, "ambiguous", issue=str(fuzzy.get("reason") or "unsafe_fuzzy_candidates"), order_step="synonym_or_fuzzy_species")

        novel = {
            "status": "unmapped",
            "reason": "novel_protein",
            "provider": "PathBankDB",
            "source": "db",
            "confidence": 0.0,
            "chosen_rule": "novel_protein",
            "candidates": [],
        }
        return _with_resolution(novel, "novel", issue="no_db_candidates", order_step="novel_protein")

    def map_protein_complex(self, name: str, species: str) -> Dict[str, Any]:
        """Find a protein complex by name with required species."""
        if not species:
            return {
                "status": "unmapped",
                "reason": "species_required",
                "provider": "PathBankDB",
                "source": "db",
                "candidates": [],
                "chosen_rule": "",
                "confidence": 0.0,
            }
        species_ids = self._find_species_ids(species)
        if not species_ids:
            return {
                "status": "unmapped",
                "reason": f"species_not_found:{species}",
                "provider": "PathBankDB",
                "source": "db",
                "candidates": [],
                "chosen_rule": "",
                "confidence": 0.0,
            }
        variants = _name_variants(name, max_variants=3)
        by_id: Dict[int, Dict[str, Any]] = {}
        sp_marks = ", ".join(["%s"] * len(species_ids))
        for variant_idx, variant in enumerate(variants):
            for term in _search_terms(variant, max_terms=4):
                rows = self._query(
                    (
                        "SELECT id, name, species_id "
                        "FROM protein_complexes "
                        f"WHERE (LOWER(name)=LOWER(%s) OR LOWER(name) LIKE LOWER(%s)) "
                        f"  AND species_id IN ({sp_marks}) "
                        "LIMIT 60"
                    ),
                    (term, f"%{term}%") + tuple(species_ids),
                )
                variant_penalty = 0.06 * variant_idx
                for row in rows:
                    cid = int(row.get("id") or 0)
                    if cid <= 0:
                        continue
                    db_name = str(row.get("name") or "")
                    row_sp = int(row.get("species_id") or 0)
                    norm_name = _normalize_name(name)
                    exact = norm_name == _normalize_name(db_name)
                    sp_bonus = 0.1 if row_sp in species_ids else 0.0
                    score = round(
                        max(0.0, min(1.0, (0.9 if exact else 0.35 + 0.55 * _jaccard(name, db_name)) + sp_bonus - variant_penalty)),
                        4,
                    )
                    existing = by_id.get(cid)
                    if not existing or score > float(existing.get("score", 0.0)):
                        by_id[cid] = {
                            "pathbank_complex_id": cid,
                            "pathbank_protein_complex_id": cid,
                            "name": db_name,
                            "species_id": row_sp,
                            "score": score,
                        }
        candidates = sorted(by_id.values(), key=lambda c: c["score"], reverse=True)
        if not candidates:
            return {
                "status": "unmapped",
                "reason": "no_db_match",
                "provider": "PathBankDB",
                "source": "db",
                "candidates": [],
                "chosen_rule": "",
                "confidence": 0.0,
            }
        best = candidates[0]
        second = float(candidates[1]["score"]) if len(candidates) > 1 else 0.0
        best_score = float(best["score"])
        if best_score >= 0.8 and best_score >= second + 0.05:
            return self._complex_result_from_row(
                {
                    "id": best["pathbank_complex_id"],
                    "name": best.get("name", ""),
                    "species_id": best.get("species_id"),
                },
                confidence=best_score,
                chosen_rule="top_unique_complex_candidate",
                candidates=candidates[:10],
            )
        return {
            "status": "unmapped",
            "reason": "ambiguous" if candidates else "no_db_match",
            "provider": "PathBankDB",
            "source": "db",
            "confidence": best_score,
            "chosen_rule": "",
            "candidates": candidates[:10],
        }

    def find_complex_by_component(self, component_name: str, species: str) -> Dict[str, Any]:
        """Find all protein complexes that contain a given protein component, filtered by species."""
        if not species:
            return {
                "status": "unmapped",
                "reason": "species_required",
                "candidates": [],
                "chosen_rule": "",
                "confidence": 0.0,
            }
        species_ids = self._find_species_ids(species)
        if not species_ids:
            return {
                "status": "unmapped",
                "reason": f"species_not_found:{species}",
                "candidates": [],
                "chosen_rule": "",
                "confidence": 0.0,
            }
        # First find the protein
        protein_result = self.map_protein_by_name_species(component_name, species)
        protein_id: Optional[int] = None
        if protein_result.get("status") == "mapped":
            protein_id = protein_result.get("pathbank_protein_id")
        if protein_id is None:
            # Fallback: fuzzy protein search to get candidate IDs
            for term in _search_terms(_canonical_name(component_name), max_terms=3):
                sp_marks = ", ".join(["%s"] * len(species_ids))
                rows = self._query(
                    (
                        "SELECT id FROM proteins "
                        f"WHERE (LOWER(name) LIKE LOWER(%s) OR LOWER(gene_name) LIKE LOWER(%s)) "
                        f"  AND species_id IN ({sp_marks}) LIMIT 5"
                    ),
                    (f"%{term}%", f"%{term}%") + tuple(species_ids),
                )
                if rows:
                    protein_id = int(rows[0].get("id") or 0) or None
                    break
        if not protein_id:
            return {
                "status": "unmapped",
                "reason": f"component_protein_not_found:{component_name}",
                "candidates": [],
                "chosen_rule": "",
                "confidence": 0.0,
            }
        sp_marks = ", ".join(["%s"] * len(species_ids))
        rows = self._query(
            (
                "SELECT pc.id, pc.name, pc.species_id "
                "FROM protein_complexes pc "
                "JOIN protein_complex_proteins pcp ON pcp.protein_complex_id = pc.id "
                f"WHERE pcp.protein_id=%s AND pc.species_id IN ({sp_marks}) "
                "LIMIT 40"
            ),
            (protein_id,) + tuple(species_ids),
        )
        if not rows:
            return {
                "status": "unmapped",
                "reason": "no_complex_found_for_component",
                "candidates": [],
                "chosen_rule": "",
                "confidence": 0.0,
            }
        candidates: List[Dict[str, Any]] = []
        for row in rows:
            cid = int(row.get("id") or 0)
            if cid <= 0:
                continue
            candidates.append({
                "pathbank_complex_id": cid,
                "name": str(row.get("name") or ""),
                "species_id": int(row.get("species_id") or 0),
                "component_protein_id": protein_id,
                "confidence": 0.9,
            })
        return {
            "status": "mapped" if candidates else "unmapped",
            "reason": "" if candidates else "no_complex_found_for_component",
            "candidates": candidates[:10],
            "chosen_rule": "component_join_lookup",
            "confidence": 0.9 if candidates else 0.0,
        }

    def _find_complexes_by_component_protein_id(self, protein_id: int, species_ids: List[int]) -> List[Dict[str, Any]]:
        if protein_id <= 0 or not species_ids:
            return []
        sp_marks = ", ".join(["%s"] * len(species_ids))
        rows = self._query(
            (
                "SELECT pc.id, pc.name, pc.species_id "
                "FROM protein_complexes pc "
                "JOIN protein_complex_proteins pcp ON pcp.protein_complex_id = pc.id "
                f"WHERE pcp.protein_id=%s AND pc.species_id IN ({sp_marks}) "
                "LIMIT 80"
            ),
            (protein_id,) + tuple(species_ids),
        )
        candidates: List[Dict[str, Any]] = []
        for row in rows:
            cid = int(row.get("id") or 0)
            if cid <= 0:
                continue
            candidates.append(
                {
                    "pathbank_complex_id": cid,
                    "pathbank_protein_complex_id": cid,
                    "name": str(row.get("name") or ""),
                    "species_id": int(row.get("species_id") or 0),
                    "component_protein_id": protein_id,
                    "score": 0.9,
                }
            )
        return candidates

    def _resolve_complex_components(self, row: Dict[str, Any], species: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        resolved: List[Dict[str, Any]] = []
        issues: List[Dict[str, Any]] = []
        for idx, raw_component in enumerate(_safe_list(row.get("components"))):
            name = _component_name(raw_component)
            if not name:
                issues.append({"issue": "component_missing_name", "component_index": idx})
                continue
            component_row = dict(raw_component) if isinstance(raw_component, dict) else {"name": name}
            component_row["name"] = name
            component_ids = _component_mapped_ids(component_row)
            if component_ids:
                component_row["mapped_ids"] = component_ids
            protein_result: Dict[str, Any]
            pathbank_id = _first_row_value(component_row, "pathbank_protein_id", "pw_protein_id", "pathwhiz_id")
            if pathbank_id:
                protein_result = self._map_protein_by_pathbank_id(pathbank_id)
            elif component_ids.get("uniprot"):
                protein_result = self.map_protein_by_ids(component_ids, species=species or None)
            elif species:
                protein_result = self.map_protein_row(component_row, species)
            else:
                protein_result = {
                    "status": "unmapped",
                    "reason": "needs_species",
                    "provider": "PathBankDB",
                    "source": "db",
                    "candidates": [],
                    "confidence": 0.0,
                    "chosen_rule": "",
                }

            hydrated: Dict[str, Any] = {
                "name": name,
                "mapping_status": str(protein_result.get("status") or "unmapped"),
                "mapping_rule": str(protein_result.get("chosen_rule") or ""),
            }
            # Carry a stated stoichiometry through; leave it absent when the source
            # never gave one rather than inventing a subunit count.
            hydrated_stoich = _component_stoichiometry(raw_component)
            if hydrated_stoich is not None:
                hydrated["stoichiometry"] = hydrated_stoich
            if protein_result.get("pathbank_protein_id"):
                hydrated["pathbank_protein_id"] = int(protein_result["pathbank_protein_id"])
            mapped_ids = _merge_mapped_ids(component_ids, _safe_dict(protein_result.get("mapped_ids")))
            if mapped_ids:
                hydrated["mapped_ids"] = mapped_ids
            if protein_result.get("status") == "mapped":
                resolved.append(hydrated)
            else:
                hydrated["reason"] = str(protein_result.get("reason") or "unmapped_component")
                issues.append(
                    {
                        "issue": "component_protein_unresolved",
                        "component": name,
                        "component_index": idx,
                        "reason": hydrated["reason"],
                    }
                )
                resolved.append(hydrated)
        return resolved, issues

    def map_protein_complex_row(self, row: Dict[str, Any], species: str) -> Dict[str, Any]:
        """Complex resolution order: direct ID, name/species, component/species, novel from resolved components."""
        name = _canonical_name(str(row.get("name") or ""))
        pathbank_id = _first_row_value(
            row,
            "pathbank_protein_complex_id",
            "pathbank_complex_id",
            "pw_complex_id",
            "pathwhiz_id",
        )
        input_components, component_issues = self._resolve_complex_components(row, species)

        if pathbank_id:
            result = self._map_complex_by_pathbank_id(pathbank_id)
            if result.get("status") == "mapped":
                if not _safe_list(result.get("components")) and input_components:
                    result["components"] = input_components
                    result["issues"] = [i for i in _safe_list(result.get("issues")) if i.get("issue") != "protein_complex_missing_components"]
                return _with_resolution(result, "matched", order_step="pathbank_protein_complex_id")

        if not species:
            return _with_resolution(
                {
                    "status": "unmapped",
                    "reason": "needs_species",
                    "provider": "PathBankDB",
                    "source": "db",
                    "confidence": 0.0,
                    "chosen_rule": "",
                    "candidates": [],
                    "components": input_components,
                    "issues": component_issues,
                },
                "unresolved",
                issue="needs_species",
            )

        species_ids = self._find_species_ids(species)
        if not species_ids:
            return _with_resolution(
                {
                    "status": "unmapped",
                    "reason": f"species_not_found:{species}",
                    "provider": "PathBankDB",
                    "source": "db",
                    "confidence": 0.0,
                    "chosen_rule": "",
                    "candidates": [],
                    "components": input_components,
                    "issues": component_issues,
                },
                "unresolved",
                issue="species_not_found",
            )

        if name:
            by_name = self.map_protein_complex(name, species)
            if by_name.get("status") == "mapped":
                if not _safe_list(by_name.get("components")) and input_components:
                    by_name["components"] = input_components
                    by_name["issues"] = [
                        i for i in _safe_list(by_name.get("issues")) if i.get("issue") != "protein_complex_missing_components"
                    ]
                by_name["issues"] = _safe_list(by_name.get("issues")) + component_issues
                return _with_resolution(by_name, "matched", order_step="complex_name_species")
            if by_name.get("reason") == "ambiguous":
                by_name["components"] = input_components
                by_name["issues"] = component_issues
                return _with_resolution(by_name, "ambiguous", issue="ambiguous_complex_name_species", order_step="complex_name_species")

        resolved_component_ids = [
            parsed
            for parsed in (_to_positive_int(component.get("pathbank_protein_id")) for component in input_components)
            if parsed
        ]
        by_complex_id: Dict[int, Dict[str, Any]] = {}
        for protein_id in resolved_component_ids:
            for candidate in self._find_complexes_by_component_protein_id(protein_id, species_ids):
                cid = int(candidate.get("pathbank_complex_id") or 0)
                if cid <= 0:
                    continue
                score = 0.82
                if name:
                    score = max(0.55, min(0.98, 0.35 + 0.55 * _jaccard(name, str(candidate.get("name") or ""))))
                    if _normalize_name(name) == _normalize_name(str(candidate.get("name") or "")):
                        score = 0.98
                candidate["score"] = round(score, 4)
                existing = by_complex_id.get(cid)
                if not existing or float(candidate["score"]) > float(existing.get("score", 0.0)):
                    by_complex_id[cid] = candidate
        component_candidates = sorted(by_complex_id.values(), key=lambda c: c["score"], reverse=True)
        if component_candidates:
            best = component_candidates[0]
            second = float(component_candidates[1].get("score", 0.0)) if len(component_candidates) > 1 else 0.0
            best_score = float(best.get("score", 0.0))
            if len(component_candidates) == 1 or (best_score >= 0.72 and best_score >= second + 0.08):
                result = self._complex_result_from_row(
                    {
                        "id": best["pathbank_complex_id"],
                        "name": best.get("name", ""),
                        "species_id": best.get("species_id"),
                    },
                    confidence=best_score,
                    chosen_rule="resolved_component_species",
                    candidates=component_candidates[:10],
                )
                if not _safe_list(result.get("components")) and input_components:
                    result["components"] = input_components
                    result["issues"] = [
                        i for i in _safe_list(result.get("issues")) if i.get("issue") != "protein_complex_missing_components"
                    ]
                result["issues"] = _safe_list(result.get("issues")) + component_issues
                return _with_resolution(result, "matched", order_step="resolved_component_species")
            return _with_resolution(
                {
                    "status": "unmapped",
                    "reason": "ambiguous",
                    "provider": "PathBankDB",
                    "source": "db",
                    "confidence": float(component_candidates[0].get("score", 0.0)),
                    "chosen_rule": "resolved_component_species",
                    "candidates": component_candidates[:10],
                    "components": input_components,
                    "issues": component_issues,
                },
                "ambiguous",
                issue="ambiguous_component_complex_species",
                order_step="resolved_component_species",
            )

        if resolved_component_ids:
            species_id = species_ids[0] if species_ids else None
            return _with_resolution(
                {
                    "status": "unmapped",
                    "reason": "novel_complex",
                    "provider": "PathBankDB",
                    "source": "db",
                    "confidence": 0.0,
                    "chosen_rule": "novel_complex_from_resolved_components",
                    "candidates": [],
                    "species_id": species_id,
                    "components": input_components,
                    "issues": component_issues,
                },
                "novel",
                issue="no_db_candidates",
                order_step="novel_complex_from_resolved_components",
            )

        issues = component_issues[:]
        if not _safe_list(row.get("components")):
            issues.append({"issue": "protein_complex_missing_components", "reason": "no_components_provided"})
        return _with_resolution(
            {
                "status": "unmapped",
                "reason": "no_components" if not _safe_list(row.get("components")) else "component_proteins_unresolved",
                "provider": "PathBankDB",
                "source": "db",
                "confidence": 0.0,
                "chosen_rule": "",
                "candidates": [],
                "components": input_components,
                "issues": issues,
            },
            "unresolved",
            issue="no_components" if not _safe_list(row.get("components")) else "component_proteins_unresolved",
        )

    def map_enzyme_protein_to_complex(self, protein_row: Dict[str, Any], species: str) -> Dict[str, Any]:
        """Resolve a reaction enzyme protein to a protein complex for the same species."""
        row = _safe_dict(protein_row)
        protein_name = _canonical_name(str(row.get("name") or row.get("protein") or row.get("entity") or ""))
        if not protein_name:
            return _with_resolution(
                {
                    "status": "unmapped",
                    "reason": "missing_protein_name",
                    "provider": "PathBankDB",
                    "source": "db",
                    "confidence": 0.0,
                    "chosen_rule": "",
                    "candidates": [],
                    "components": [],
                    "issues": [{"issue": "component_missing_name"}],
                },
                "unresolved",
                issue="missing_protein_name",
            )

        component_ids = _component_mapped_ids(row)
        protein_result: Dict[str, Any]
        pathbank_id = _first_row_value(row, "pathbank_protein_id", "pw_protein_id", "pathwhiz_id")
        if pathbank_id:
            protein_result = self._map_protein_by_pathbank_id(pathbank_id)
        elif component_ids.get("uniprot"):
            protein_result = self.map_protein_by_ids(component_ids, species=species or None)
        elif species:
            protein_result = self.map_protein_row({**row, "name": protein_name}, species)
        else:
            protein_result = {
                "status": "unmapped",
                "reason": "needs_species",
                "provider": "PathBankDB",
                "source": "db",
                "confidence": 0.0,
                "chosen_rule": "",
                "candidates": [],
            }

        protein_id = _to_positive_int(protein_result.get("pathbank_protein_id")) or _to_positive_int(pathbank_id)
        species_ids = self._find_species_ids(species) if species else []
        if protein_id and species_ids:
            candidates = self._find_complexes_by_component_protein_id(protein_id, species_ids)
            if candidates:
                best = sorted(candidates, key=lambda c: (float(c.get("score") or 0.0), str(c.get("name") or "")), reverse=True)[0]
                result = self._complex_result_from_row(
                    {
                        "id": best["pathbank_complex_id"],
                        "name": best.get("name", ""),
                        "species_id": best.get("species_id"),
                    },
                    confidence=float(best.get("score") or 0.9),
                    chosen_rule="enzyme_component_species",
                    candidates=candidates[:10],
                )
                return _with_resolution(result, "matched", order_step="enzyme_component_species")

        merged_ids = _merge_mapped_ids(component_ids, _safe_dict(protein_result.get("mapped_ids")))
        if protein_id:
            merged_ids["pathbank_protein_id"] = str(protein_id)
        component: Dict[str, Any] = {"name": protein_name, "stoichiometry": 1}
        if protein_id:
            component["pathbank_protein_id"] = protein_id
        if merged_ids:
            component["mapped_ids"] = merged_ids
        species_id = _to_positive_int(row.get("species_id")) or (species_ids[0] if species_ids else None)
        issues: List[Dict[str, Any]] = []
        component_has_external_id = bool(
            merged_ids.get("uniprot")
            or merged_ids.get("uniprot_id")
            or merged_ids.get("drugbank")
            or merged_ids.get("drugbank_id")
        )
        if protein_result.get("status") != "mapped" and not protein_id and not component_has_external_id:
            issues.append(
                {
                    "issue": "component_protein_unresolved",
                    "component": protein_name,
                    "reason": str(protein_result.get("reason") or "unmapped_component"),
                }
            )
        if not species_id:
            issues.append({"issue": "protein_complex_missing_species", "reason": "enzyme_protein_species_missing"})

        return _with_resolution(
            {
                "status": "unmapped",
                "reason": "novel_complex",
                "provider": "PathBankDB",
                "source": "db",
                "confidence": 0.0,
                "chosen_rule": "novel_enzyme_single_component_complex",
                "candidates": [],
                "name": _wrapper_complex_name(protein_name),
                "generated": True,
                "generation_reason": "single_protein_pathwhiz_wrapper",
                "species_id": species_id,
                "components": [component],
                "issues": issues,
            },
            "novel",
            issue="no_db_candidates",
            order_step="novel_enzyme_single_component_complex",
        )

    def map_compound(self, name: str) -> Dict[str, Any]:
        variants = _name_variants(name, max_variants=4)
        by_id: Dict[int, Dict[str, Any]] = {}
        for variant_idx, variant in enumerate(variants):
            for term_idx, term in enumerate(_search_terms(variant, max_terms=5)):
                rows = self._query(
                    (
                        "SELECT id, name, short_name, hmdb_id, kegg_id, chebi_id, pubchem_cid, cas, biocyc_id, chemspider_id, drugbank_id, synonyms "
                        "FROM compounds "
                        "WHERE LOWER(name)=LOWER(%s) "
                        "   OR LOWER(short_name)=LOWER(%s) "
                        "   OR LOWER(name) LIKE LOWER(%s) "
                        "   OR LOWER(short_name) LIKE LOWER(%s) "
                        "   OR LOWER(synonyms) LIKE LOWER(%s) "
                        "LIMIT 120"
                    ),
                    (term, term, f"%{term}%", f"%{term}%", f"%{term}%"),
                )
                variant_penalty = 0.06 * variant_idx
                term_penalty = 0.03 * term_idx
                for row in rows:
                    cid = int(row.get("id") or 0)
                    if cid <= 0:
                        continue
                    db_name = str(row.get("name") or "")
                    short_name = str(row.get("short_name") or "")
                    synonyms = _split_synonyms(str(row.get("synonyms") or ""), max_items=60)
                    norm_name = _normalize_name(name)
                    exact = norm_name in {
                        _normalize_name(db_name),
                        _normalize_name(short_name),
                    }
                    syn_exact = any(norm_name == _normalize_name(s) for s in synonyms)
                    contains_bonus = 0.0
                    if norm_name and (norm_name in _normalize_name(db_name) or norm_name in _normalize_name(short_name)):
                        contains_bonus = 0.08
                    jaccard = max(
                        _jaccard(name, db_name),
                        _jaccard(name, short_name),
                        _punct_jaccard(name, db_name),
                        _punct_jaccard(name, short_name),
                        max((_jaccard(name, s) for s in synonyms), default=0.0),
                    )
                    score = (0.9 if exact else 0.0) + (0.84 if syn_exact else 0.0) + contains_bonus + (0.35 + 0.55 * jaccard)
                    score = max(0.0, min(1.0, score - variant_penalty - term_penalty))
                    mapped_ids = {
                        "hmdb": str(row.get("hmdb_id") or "").strip(),
                        "kegg": str(row.get("kegg_id") or "").strip(),
                        "chebi": (lambda v: f"CHEBI:{v}" if v and not v.upper().startswith("CHEBI:") else v)(str(row.get("chebi_id") or "").strip()),
                        "pubchem": str(row.get("pubchem_cid") or "").strip(),
                        "cas": str(row.get("cas") or "").strip(),
                        "biocyc": str(row.get("biocyc_id") or "").strip(),
                        "chemspider": str(row.get("chemspider_id") or "").strip(),
                        "drugbank": str(row.get("drugbank_id") or "").strip(),
                    }
                    mapped_ids = {k: v for k, v in mapped_ids.items() if v}
                    candidate = {
                        "pathbank_compound_id": cid,
                        "name": db_name,
                        "short_name": short_name,
                        "score": round(score, 4),
                        "mapped_ids": mapped_ids,
                    }
                    existing = by_id.get(cid)
                    if not existing or float(candidate["score"]) > float(existing.get("score", 0.0)):
                        by_id[cid] = candidate

        candidates = sorted(by_id.values(), key=lambda item: float(item.get("score", 0.0)), reverse=True)
        if not candidates:
            return {"status": "unmapped", "reason": "no_db_match", "provider": "PathBankDB", "source": "db", "candidates": []}

        best = candidates[0]
        second = float(candidates[1]["score"]) if len(candidates) > 1 else 0.0
        mapped_ids = _safe_dict(best.get("mapped_ids"))
        best_score = float(best.get("score", 0.0))
        if mapped_ids and (best_score >= 0.9 or (best_score >= 0.74 and best_score >= second + 0.03)):
            merged_ids = dict(mapped_ids)
            for candidate in candidates[1:]:
                if float(candidate.get("score", 0.0)) >= 0.9:
                    merged_ids = _merge_mapped_ids(merged_ids, _safe_dict(candidate.get("mapped_ids")))
            # Carry the PathWhiz internal compound ID so json_to_sbml can use it
            best_pw_cid = best.get("pathbank_compound_id")
            if best_pw_cid:
                merged_ids["pathbank_compound_id"] = str(best_pw_cid)
            return {
                "status": "mapped",
                "provider": "PathBankDB",
                "source": "db",
                "mapped_ids": merged_ids,
                "pathbank_compound_id": best_pw_cid,
                "confidence": best_score,
                "chosen_rule": "db_top_candidate_relaxed",
                "candidates": candidates[:10],
            }

        reason = "ambiguous" if mapped_ids else "no_external_ids"
        return {
            "status": "unmapped",
            "reason": reason,
            "provider": "PathBankDB",
            "source": "db",
            "confidence": float(best.get("score", 0.0)),
            "candidates": candidates[:10],
        }

    def map_protein(self, name: str, organism: str) -> Dict[str, Any]:
        if not organism:
            return _with_resolution(
                {
                    "status": "unmapped",
                    "reason": "needs_species",
                    "provider": "PathBankDB",
                    "source": "db",
                    "confidence": 0.0,
                    "chosen_rule": "",
                    "candidates": [],
                },
                "unresolved",
                issue="needs_species",
            )
        variants = _name_variants(name, max_variants=4)
        species_ids = self._find_species_ids(organism)
        if not species_ids:
            return {
                "status": "unmapped",
                "reason": f"species_not_found:{organism}",
                "provider": "PathBankDB",
                "source": "db",
                "confidence": 0.0,
                "chosen_rule": "",
                "candidates": [],
            }
        by_id: Dict[int, Dict[str, Any]] = {}

        for variant_idx, variant in enumerate(variants):
            for term_idx, term in enumerate(_search_terms(variant, max_terms=5)):
                pass_modes = [True]
                for pass_idx, use_species_filter in enumerate(pass_modes):
                    params: List[Any] = [term, term, term, f"%{term}%", f"%{term}%", f"%{term}%"]
                    species_sql = ""
                    if use_species_filter and species_ids:
                        marks = ", ".join(["%s"] * len(species_ids))
                        species_sql = f" AND species_id IN ({marks})"
                        params.extend(species_ids)
                    rows = self._query(
                        (
                            "SELECT id, name, uniprot_id, gene_name, species_id, synonyms "
                            "FROM proteins "
                            "WHERE (LOWER(name)=LOWER(%s) "
                            "   OR LOWER(gene_name)=LOWER(%s) "
                            "   OR LOWER(uniprot_id)=LOWER(%s) "
                            "   OR LOWER(name) LIKE LOWER(%s) "
                            "   OR LOWER(gene_name) LIKE LOWER(%s) "
                            "   OR LOWER(synonyms) LIKE LOWER(%s))"
                            f"{species_sql} "
                            "LIMIT 120"
                        ),
                        tuple(params),
                    )
                    variant_penalty = 0.06 * variant_idx
                    term_penalty = 0.03 * term_idx
                    relaxed_penalty = 0.02 if (not use_species_filter and pass_idx > 0) else 0.0
                    for row in rows:
                        pid = int(row.get("id") or 0)
                        if pid <= 0:
                            continue
                        db_name = str(row.get("name") or "")
                        gene_name = str(row.get("gene_name") or "")
                        uniprot_id = str(row.get("uniprot_id") or "").strip()
                        row_species_id = int(row.get("species_id") or 0)
                        synonyms = _split_synonyms(str(row.get("synonyms") or ""), max_items=60)
                        norm_name = _normalize_name(name)
                        exact = norm_name in {_normalize_name(db_name), _normalize_name(gene_name)}
                        syn_exact = any(norm_name == _normalize_name(s) for s in synonyms)
                        contains_bonus = 0.0
                        if norm_name and (norm_name in _normalize_name(db_name) or norm_name in _normalize_name(gene_name)):
                            contains_bonus = 0.08
                        jaccard = max(
                            _jaccard(name, db_name),
                            _jaccard(name, gene_name),
                            _punct_jaccard(name, db_name),
                            _punct_jaccard(name, gene_name),
                            max((_jaccard(name, s) for s in synonyms), default=0.0),
                        )
                        species_bonus = 0.14 if species_ids and row_species_id in species_ids else 0.0
                        uniprot_bonus = 0.08 if uniprot_id else 0.0
                        score = (
                            (0.9 if exact else 0.0)
                            + (0.83 if syn_exact else 0.0)
                            + contains_bonus
                            + (0.35 + 0.52 * jaccard)
                            + species_bonus
                            + uniprot_bonus
                        )
                        score = max(0.0, min(1.0, score - variant_penalty - term_penalty - relaxed_penalty))
                        candidate = {
                            "pathbank_protein_id": pid,
                            "name": db_name,
                            "gene_name": gene_name,
                            "uniprot": uniprot_id,
                            "species_id": row_species_id,
                            "score": round(score, 4),
                        }
                        existing = by_id.get(pid)
                        if not existing or float(candidate["score"]) > float(existing.get("score", 0.0)):
                            by_id[pid] = candidate

        # Same reason as in ``map_protein_by_ids``: a bare ``species_id`` is not
        # evidence the identity ladder's species rung can read.
        self.stamp_candidate_species(list(by_id.values()), organism)
        candidates = sorted(by_id.values(), key=lambda item: float(item.get("score", 0.0)), reverse=True)
        if not candidates:
            return {"status": "unmapped", "reason": "no_db_match", "provider": "PathBankDB", "source": "db", "candidates": []}

        best = candidates[0]
        second = float(candidates[1]["score"]) if len(candidates) > 1 else 0.0
        uniprot_id = str(best.get("uniprot") or "").strip()
        best_score = float(best.get("score", 0.0))
        if uniprot_id and (
            best_score >= 0.88
            or (best_score >= 0.72 and best_score >= second + 0.03)
            or (len(candidates) == 1 and best_score >= 0.68)
        ):
            # Carry the PathWhiz internal protein ID so json_to_sbml can use it
            best_pw_pid = best.get("pathbank_protein_id")
            protein_mapped_ids: Dict[str, str] = {"uniprot": uniprot_id}
            if best_pw_pid:
                protein_mapped_ids["pathbank_protein_id"] = str(best_pw_pid)
            return {
                "status": "mapped",
                "provider": "PathBankDB",
                "source": "db",
                "mapped_ids": protein_mapped_ids,
                "pathbank_protein_id": best_pw_pid,
                "confidence": best_score,
                "chosen_rule": "db_top_candidate_relaxed",
                "candidates": candidates[:10],
            }
        reason = "ambiguous" if uniprot_id else "no_external_ids"
        return {
            "status": "unmapped",
            "reason": reason,
            "provider": "PathBankDB",
            "source": "db",
            "confidence": float(best.get("score", 0.0)),
            "candidates": candidates[:10],
        }


def _extract_global_organism(payload: Dict[str, Any]) -> str:
    entities = _safe_dict(payload.get("entities"))
    species_names = [
        (item.get("name") or "").strip()
        for item in _safe_list(entities.get("species"))
        if isinstance(item, dict) and isinstance(item.get("name"), str) and item.get("name").strip()
    ]
    if len(species_names) == 1:
        return species_names[0]
    biological_states = _safe_list(payload.get("biological_states"))
    state_species = {
        (state.get("species") or "").strip()
        for state in biological_states
        if isinstance(state, dict) and isinstance(state.get("species"), str) and state.get("species").strip()
    }
    if len(state_species) == 1:
        return sorted(state_species)[0]
    return ""


def _species_id_from_row(row: Dict[str, Any]) -> Optional[int]:
    ref = _safe_dict(row.get("species_ref") or row.get("species_reference"))
    meta = _safe_dict(row.get("mapping_meta"))
    mapped = _safe_dict(row.get("mapped_ids"))
    for container in [row, ref, meta, mapped]:
        sid = _to_positive_int(
            container.get("pathbank_species_id")
            or container.get("pw_species_id")
            or container.get("species_id")
        )
        if sid is not None:
            return sid
    return None


def _species_hint_from_row(row: Dict[str, Any]) -> Dict[str, Any]:
    ref = _safe_dict(row.get("species_ref") or row.get("species_reference"))
    species_value = row.get("species")
    if isinstance(species_value, dict):
        ref = {**species_value, **ref}
        species_value = ref.get("name")
    name = _canonical_name(
        str(
            ref.get("name")
            or ref.get("species")
            or row.get("species_name")
            or species_value
            or row.get("organism")
            or row.get("organism_name")
            or ""
        )
    )
    taxonomy_id = _canonical_name(
        str(
            ref.get("taxonomy_id")
            or ref.get("taxonomy-id")
            or row.get("taxonomy_id")
            or row.get("taxonomy-id")
            or row.get("taxon_id")
            or row.get("ncbi_taxonomy_id")
            or ""
        )
    )
    sid = _species_id_from_row({**row, "species_ref": ref})
    return {"name": name, "taxonomy_id": taxonomy_id, "pathbank_species_id": sid}


def _compact_species_ref(ref: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in [
        "name",
        "pathbank_species_id",
        "species_id",
        "taxonomy_id",
        "common_name",
        "source",
        "status",
        "confidence",
        "reason",
    ]:
        value = ref.get(key)
        if value not in (None, ""):
            out[key] = value
    return out


def _species_ref_from_candidate(candidate: Dict[str, Any], *, source: str, chosen_rule: str = "") -> Dict[str, Any]:
    sid = _to_positive_int(candidate.get("pathbank_species_id") or candidate.get("species_id"))
    name = _canonical_name(str(candidate.get("name") or candidate.get("common_name") or ""))
    ref: Dict[str, Any] = {
        "name": name,
        "source": source,
        "status": "matched",
        "confidence": float(candidate.get("confidence", 1.0) or 1.0),
        "chosen_rule": chosen_rule,
    }
    if sid is not None:
        ref["pathbank_species_id"] = sid
        ref["species_id"] = sid
    taxonomy_id = _canonical_name(str(candidate.get("taxonomy_id") or ""))
    if taxonomy_id:
        ref["taxonomy_id"] = taxonomy_id
    common_name = _canonical_name(str(candidate.get("common_name") or ""))
    if common_name:
        ref["common_name"] = common_name
    return ref


def _novel_species_ref(hint: Dict[str, Any], *, source: str, reason: str = "no_db_match") -> Dict[str, Any]:
    name = _canonical_name(str(hint.get("name") or "Unknown species")) or "Unknown species"
    ref: Dict[str, Any] = {
        "name": name,
        "source": source,
        "status": "novel",
        "reason": reason,
        "confidence": float(hint.get("confidence", 0.0) or 0.0),
    }
    sid = _to_positive_int(hint.get("pathbank_species_id") or hint.get("species_id"))
    if sid is not None:
        ref["pathbank_species_id"] = sid
        ref["species_id"] = sid
    taxonomy_id = _canonical_name(str(hint.get("taxonomy_id") or ""))
    if taxonomy_id:
        ref["taxonomy_id"] = taxonomy_id
    return ref


def _resolve_species_hint(
    hint: Dict[str, Any],
    *,
    source: str,
    db: Optional[PathBankDbResolver],
) -> Optional[Dict[str, Any]]:
    name = _canonical_name(str(hint.get("name") or ""))
    taxonomy_id = _canonical_name(str(hint.get("taxonomy_id") or ""))
    pathbank_species_id = _to_positive_int(hint.get("pathbank_species_id") or hint.get("species_id"))
    if not name and not taxonomy_id and pathbank_species_id is None:
        return None

    if pathbank_species_id is not None:
        if db and db.available():
            result = db.find_species_by_pathbank_id(pathbank_species_id)
            if result.get("status") == "mapped" and _safe_list(result.get("candidates")):
                return _species_ref_from_candidate(
                    _safe_list(result.get("candidates"))[0],
                    source=source,
                    chosen_rule=str(result.get("chosen_rule") or "pathbank_species_id"),
                )
        if name:
            ref = _novel_species_ref({**hint, "pathbank_species_id": pathbank_species_id}, source=source, reason="explicit_species_id_unverified")
            ref["status"] = "matched"
            ref["confidence"] = max(float(ref.get("confidence", 0.0)), 0.9)
            return ref

    if db and db.available() and (name or taxonomy_id):
        result = db.find_species(name, taxonomy_id=taxonomy_id or None)
        if result.get("status") == "mapped" and _safe_list(result.get("candidates")):
            return _species_ref_from_candidate(
                _safe_list(result.get("candidates"))[0],
                source=source,
                chosen_rule=str(result.get("chosen_rule") or "species_lookup"),
            )
        return _novel_species_ref(hint, source=source, reason=str(result.get("reason") or "no_db_match"))

    return _novel_species_ref(hint, source=source, reason="db_unavailable" if db is None or not db.available() else "no_db_match")


def _merge_species_record(entities: Dict[str, Any], ref: Dict[str, Any]) -> None:
    species_rows = entities.setdefault("species", [])
    if not isinstance(species_rows, list):
        species_rows = []
        entities["species"] = species_rows
    name = _canonical_name(str(ref.get("name") or ""))
    sid = _to_positive_int(ref.get("pathbank_species_id") or ref.get("species_id"))
    taxonomy_id = _canonical_name(str(ref.get("taxonomy_id") or ""))
    if not name and sid is None:
        return

    target: Optional[Dict[str, Any]] = None
    for row in species_rows:
        if not isinstance(row, dict):
            continue
        row_sid = _species_id_from_row(row)
        row_name = _canonical_name(str(row.get("name") or ""))
        if (sid is not None and row_sid == sid) or (name and _normalize_name(row_name) == _normalize_name(name)):
            target = row
            break

    if target is None:
        target = {"name": name or f"Species {sid}"}
        species_rows.append(target)
    elif name and not _canonical_name(str(target.get("name") or "")):
        target["name"] = name

    if sid is not None:
        target["pathbank_species_id"] = sid
        target["species_id"] = sid
    if taxonomy_id:
        target["taxonomy_id"] = taxonomy_id
    if ref.get("common_name") and not target.get("common_name"):
        target["common_name"] = ref.get("common_name")
    target.setdefault("mapping_meta", {})
    target["mapping_meta"]["species_resolution"] = _compact_species_ref(ref)


def _stamp_entity_species(row: Dict[str, Any], ref: Dict[str, Any]) -> None:
    compact = _compact_species_ref(ref)
    name = str(compact.get("name") or "").strip()
    if name:
        row["species"] = name
        row["species_name"] = name
        row["organism"] = name
    sid = _to_positive_int(compact.get("pathbank_species_id") or compact.get("species_id"))
    if sid is not None:
        row["pathbank_species_id"] = sid
        row["species_id"] = sid
    if compact.get("taxonomy_id"):
        row["taxonomy_id"] = compact["taxonomy_id"]
    row["species_ref"] = compact
    row.setdefault("mapping_meta", {})
    row["mapping_meta"]["species_resolution"] = compact


def _state_species_hints_for_entity(payload: Dict[str, Any], *, entity_type: str, name: str) -> List[Dict[str, Any]]:
    state_by_name = {
        _normalize_name(str(state.get("name") or "")): state
        for state in _safe_list(payload.get("biological_states"))
        if isinstance(state, dict) and str(state.get("name") or "").strip()
    }
    state_names: List[str] = []
    name_norm = _normalize_name(name)
    element_locations = _safe_dict(payload.get("element_locations"))

    if entity_type == "protein":
        for row in _safe_list(element_locations.get("protein_locations")):
            if not isinstance(row, dict):
                continue
            row_name = _canonical_name(str(row.get("protein") or row.get("name") or ""))
            if _normalize_name(row_name) == name_norm:
                state = _canonical_name(str(row.get("biological_state") or ""))
                if state:
                    state_names.append(state)

    processes = _safe_dict(payload.get("processes"))
    for reaction in _safe_list(processes.get("reactions")):
        if not isinstance(reaction, dict):
            continue
        for enzyme in _safe_list(reaction.get("enzymes")):
            if not isinstance(enzyme, dict):
                continue
            key = "protein_complex" if entity_type == "protein_complex" else "protein"
            actor_name = _canonical_name(str(enzyme.get(key) or enzyme.get("name") or ""))
            if _normalize_name(actor_name) == name_norm:
                state = _canonical_name(str(enzyme.get("biological_state") or reaction.get("biological_state") or ""))
                if state:
                    state_names.append(state)
    for transport in _safe_list(processes.get("transports")):
        if not isinstance(transport, dict):
            continue
        for transporter in _safe_list(transport.get("transporters")):
            if not isinstance(transporter, dict):
                continue
            key = "protein_complex" if entity_type == "protein_complex" else "protein"
            actor_name = _canonical_name(str(transporter.get(key) or transporter.get("name") or ""))
            if _normalize_name(actor_name) == name_norm:
                state = _canonical_name(
                    str(
                        transporter.get("biological_state")
                        or transport.get("to_biological_state")
                        or transport.get("from_biological_state")
                        or ""
                    )
                )
                if state:
                    state_names.append(state)

    hints: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for state_name in state_names:
        state = state_by_name.get(_normalize_name(state_name))
        if not state:
            continue
        hint = _species_hint_from_row(state)
        key = f"{_normalize_name(str(hint.get('name') or ''))}:{hint.get('pathbank_species_id') or ''}:{hint.get('taxonomy_id') or ''}"
        if key.strip(":") and key not in seen:
            seen.add(key)
            hints.append(hint)
    if hints:
        return hints

    all_state_hints = []
    for state in state_by_name.values():
        hint = _species_hint_from_row(state)
        if hint.get("name") or hint.get("pathbank_species_id") or hint.get("taxonomy_id"):
            all_state_hints.append(hint)
    unique = {
        f"{_normalize_name(str(h.get('name') or ''))}:{h.get('pathbank_species_id') or ''}:{h.get('taxonomy_id') or ''}": h
        for h in all_state_hints
    }
    return list(unique.values()) if len(unique) == 1 else []


def _single_pathway_species_hint(entities: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    species_rows = [row for row in _safe_list(entities.get("species")) if isinstance(row, dict)]
    meaningful = [
        row for row in species_rows
        if _species_hint_from_row(row).get("name")
        or _species_hint_from_row(row).get("taxonomy_id")
        or _species_hint_from_row(row).get("pathbank_species_id")
    ]
    if len(meaningful) != 1:
        return None
    return _species_hint_from_row(meaningful[0])


def _infer_species_with_gap_resolver(
    payload: Dict[str, Any],
    *,
    entity_type: str,
    name: str,
    use_llm: bool,
) -> Optional[Dict[str, Any]]:
    if not use_llm:
        return None
    try:
        from t2pw.curation.gap_resolver import infer_entity_species  # pylint: disable=import-outside-toplevel

        result = infer_entity_species(
            payload,
            entity_type=entity_type,
            entity_name=name,
            use_llm=True,
            temperature=0.0,
        )
    except Exception:
        return None
    if not isinstance(result, dict):
        return None
    species_name = _canonical_name(str(result.get("name") or result.get("species") or ""))
    if not species_name:
        return None
    return {
        "name": species_name,
        "taxonomy_id": _canonical_name(str(result.get("taxonomy_id") or "")),
        "confidence": float(result.get("confidence", 0.65) or 0.65),
    }


# ── NCBI taxonomy backfill ────────────────────────────────────────────────────
# When a species is not matched in the local PathBank DB and no protein
# contributed a UniProt organism taxId, the organism reaches PWML with an empty
# taxonomy-id / classification. Rails requires both to create a new species, so
# this stage resolves the organism name against NCBI Taxonomy as a last-resort
# fallback. Confined to the ID-mapping stage; the required-field gate enforces
# the resulting contract.
_NCBI_EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
_SPECIES_CLASSIFICATIONS = frozenset({"Prokaryote", "Eukaryote"})
_STRAIN_SUFFIX_RE = re.compile(
    r"\b(?:str\.?|strain|subsp\.?|serovar|pv\.?|bv\.?|var\.?|isolate|"
    r"atcc|dsm|iam|jcm|nbrc|nrrl|ncimb|ccap|cbs|kctc|mtcc|lmg)\b",
    re.IGNORECASE,
)


# NCBI E-utils allows 3 requests/sec without an API key (10/sec with one). Throttle
# proactively so a burst of species lookups never trips a 429 (which HttpClient does
# not retry, since it only retries 5xx).
_NCBI_LAST_CALL = 0.0


def _ncbi_throttle() -> None:
    global _NCBI_LAST_CALL
    interval = 0.11 if os.getenv("NCBI_API_KEY") else 0.35
    wait = interval - (time.monotonic() - _NCBI_LAST_CALL)
    if wait > 0:
        time.sleep(wait)
    _NCBI_LAST_CALL = time.monotonic()


def _ncbi_eutils_params(extra: Dict[str, Any]) -> Dict[str, Any]:
    params = dict(extra)
    tool = os.getenv("NCBI_TOOL", "Project14-T2PW")
    email = os.getenv("NCBI_EMAIL", "")
    api_key = os.getenv("NCBI_API_KEY", "")
    if tool:
        params["tool"] = tool
    if email:
        params["email"] = email
    if api_key:
        params["api_key"] = api_key
    return params


def _binomial_from_organism(name: str) -> str:
    """Reduce a strain-level organism name to its 'Genus species' binomial."""
    text = _canonical_name(name)
    if not text:
        return ""
    match = _STRAIN_SUFFIX_RE.search(text)
    if match:
        text = text[: match.start()].strip()
    tokens = text.split()
    if len(tokens) >= 2:
        return " ".join(tokens[:2])
    return text


def _classification_from_taxonomy(division: str, lineage: str) -> str:
    text = f"{division} {lineage}".casefold()
    if "bacteria" in text or "archaea" in text:
        return "Prokaryote"
    if "eukaryot" in text:
        return "Eukaryote"
    return ""


#: C-124. The three shapes one NCBI question can come back in. ``resolved`` and
#: ``no_match`` are ANSWERS from the authority; ``network_error`` is the ABSENCE
#: of an answer -- an exception, a non-200, an unreadable body -- and must never
#: be read as one. PRODUCT_CONTRACT S8 states the rule for accessions and it is
#: the same rule here: a lookup failure is not evidence that the species does
#: not exist, so a ``network_error`` is never memoized.
_NCBI_RESOLVED = "resolved"
_NCBI_NO_MATCH = "no_match"
_NCBI_NETWORK_ERROR = "network_error"


def _ncbi_esearch_taxid_result(client: HttpClient, term: str) -> Tuple[str, str]:
    """``(taxid, status)`` for one esearch. The taxid half is what
    :func:`_ncbi_esearch_taxid` has always returned; the status half is new and
    separates "NCBI says nothing matches" from "NCBI was not reached"."""
    _ncbi_throttle()
    try:
        resp = client.get(
            f"{_NCBI_EUTILS_BASE}/esearch.fcgi",
            params=_ncbi_eutils_params({"db": "taxonomy", "term": term, "retmode": "json", "retmax": 1}),
        )
    except Exception:  # noqa: BLE001
        return "", _NCBI_NETWORK_ERROR
    if resp.status_code != 200:
        # 429 included, and deliberately: HttpClient retries only 5xx, so a rate
        # limit arrives here as a bare non-200. It is a refusal to answer.
        return "", _NCBI_NETWORK_ERROR
    try:
        data = resp.json()
    except ValueError:
        return "", _NCBI_NETWORK_ERROR
    for value in _safe_list(_safe_dict(data.get("esearchresult")).get("idlist")):
        taxid = _canonical_name(str(value))
        if taxid.isdigit():
            return taxid, _NCBI_RESOLVED
    return "", _NCBI_NO_MATCH


def _ncbi_esearch_taxid(client: HttpClient, term: str) -> str:
    return _ncbi_esearch_taxid_result(client, term)[0]


def _ncbi_fetch_taxonomy_record_result(client: HttpClient, taxid: str) -> Tuple[Dict[str, str], str]:
    """``(record, status)`` for one efetch, with the same split as esearch."""
    _ncbi_throttle()
    try:
        resp = client.get(
            f"{_NCBI_EUTILS_BASE}/efetch.fcgi",
            params=_ncbi_eutils_params({"db": "taxonomy", "id": taxid, "retmode": "xml"}),
        )
    except Exception:  # noqa: BLE001
        return {}, _NCBI_NETWORK_ERROR
    if resp.status_code != 200 or not resp.text.strip():
        return {}, _NCBI_NETWORK_ERROR
    try:
        root = ElementTree.fromstring(resp.text)
    except ElementTree.ParseError:
        # Bytes arrived but could not be read. That is a failed transfer, not a
        # statement about the taxon.
        return {}, _NCBI_NETWORK_ERROR
    taxon = root.find("Taxon")
    if taxon is None:
        return {}, _NCBI_NO_MATCH
    division = (taxon.findtext("Division") or "").strip()
    lineage = (taxon.findtext("Lineage") or "").strip()
    return (
        {
            "taxonomy_id": (taxon.findtext("TaxId") or taxid).strip(),
            "classification": _classification_from_taxonomy(division, lineage),
        },
        _NCBI_RESOLVED,
    )


def _ncbi_fetch_taxonomy_record(client: HttpClient, taxid: str) -> Dict[str, str]:
    return _ncbi_fetch_taxonomy_record_result(client, taxid)[0]


def _ncbi_taxonomy_lookup(client: HttpClient, name: str) -> Dict[str, str]:
    """Resolve an organism name to ``{taxonomy_id, classification}`` via NCBI Taxonomy.

    Fail-safe: returns ``{}`` on any network/parse error or no match. Tries the
    full name first, then the 'Genus species' binomial for strain-level names
    (e.g. 'Herbaspirillum huttiense IAM 15032' -> 'Herbaspirillum huttiense').
    """
    result = _ncbi_taxonomy_lookup_result(client, name)
    if result.get("status") != _NCBI_RESOLVED:
        return {}
    return {
        "taxonomy_id": result.get("taxonomy_id", ""),
        "classification": result.get("classification", ""),
    }


def _ncbi_taxonomy_lookup_result(client: HttpClient, name: str) -> Dict[str, str]:
    """:func:`_ncbi_taxonomy_lookup` plus the reason it came back empty.

    Same ladder, same order, same fail-safe behaviour. The extra ``status`` key
    reports which of the three shapes the empty answer had, so a caller can tell
    a species NCBI does not index from a species it was never asked about
    because the transfer failed. Any transport failure anywhere in the ladder
    makes the whole lookup ``network_error``: the ladder was not completed, so
    "no match" would be a claim the run did not earn.
    """
    organism = _canonical_name(name)
    if not organism:
        return {"status": _NCBI_NO_MATCH}
    terms: List[str] = [organism]
    binomial = _binomial_from_organism(organism)
    if binomial and _normalize_name(binomial) != _normalize_name(organism):
        terms.append(binomial)
    # Prefer exact scientific-name matches (strain first, then the binomial) before
    # any loose full-text search, which can collide on shared name tokens.
    queries = [f"{term}[Scientific Name]" for term in terms] + terms
    status = _NCBI_NO_MATCH
    for query in queries:
        taxid, esearch_status = _ncbi_esearch_taxid_result(client, query)
        if esearch_status == _NCBI_NETWORK_ERROR:
            status = _NCBI_NETWORK_ERROR
            continue
        if not taxid:
            continue
        record, fetch_status = _ncbi_fetch_taxonomy_record_result(client, taxid)
        if fetch_status == _NCBI_NETWORK_ERROR:
            status = _NCBI_NETWORK_ERROR
            continue
        if record.get("taxonomy_id"):
            return {
                "taxonomy_id": record.get("taxonomy_id", ""),
                "classification": record.get("classification", ""),
                "status": _NCBI_RESOLVED,
            }
    return {"status": status}


# ── C-120: contextual alias reuse for abbreviated binomials ───────────────────
# One organism can reach the species section under both its full binomial and a
# single-letter abbreviation of it ("Bacillus subtilis" and "B. subtilis"). The
# full name resolves; the abbreviation resolves against nothing, because no
# taxonomy service indexes it -- and the PWML required-field gate then refuses
# the whole export on species_missing_taxonomy / species_missing_classification.
#
# The pass below reuses what the SAME payload already established, and is
# fail-closed at every step: only a single-letter abbreviated binomial is
# eligible, only an already-resolved donor row may lend anything, the donors
# must agree on exactly one binomial, and a taxonomy id is copied only when the
# donors agree on that too. Where they disagree (a species-rank id and a
# strain-rank id for the same binomial) nothing is copied: the abbreviation is a
# species-rank reference, so the expanded binomial goes through the existing
# NCBI lookup instead, or the row stays unresolved. Display text is never
# rewritten -- the expansion is for lookup and identity only.

#: A single letter, an optional period, whitespace, then a lowercase epithet.
#: Deliberately narrow: a multi-letter prefix, a bare genus or a strain-qualified
#: name is NOT an eligible abbreviation and is never expanded.
_ABBREVIATED_BINOMIAL_RE = re.compile(r"^([A-Za-z])\.?\s+([a-z][a-z-]*)$")


def _abbreviated_binomial_parts(name: str) -> Tuple[str, str]:
    """``('B', 'subtilis')`` for an abbreviated binomial, ``('', '')`` otherwise."""
    match = _ABBREVIATED_BINOMIAL_RE.match(_canonical_name(name))
    if not match:
        return "", ""
    return match.group(1), match.group(2)


def _species_alias_donors(rows: List[Any]) -> List[Dict[str, Any]]:
    """Rows that already carry a full binomial plus a usable taxonomy identity.

    Each donor records whether its own NAME is rank-qualified -- a strain,
    sub-species or collection-code suffix beyond the bare binomial. That flag is
    load-bearing: such a row's ``taxonomy_id`` is a **strain-rank** id, and an
    abbreviated binomial is a **species-rank** reference, so the two are not
    interchangeable however confidently the binomials match.

    **Known residual (REV-120 R1), accepted deliberately.** The flag reads the
    donor's NAME, not the rank of its id. A row whose name is the bare
    unqualified binomial but whose ``taxonomy_id`` is nonetheless strain-rank is
    therefore *not* flagged, and tier 1 will lend that id to an abbreviation of
    the same name. This fabricates nothing new: the payload already asserts, on
    its own row, that the unqualified name carries that taxon, so the pass only
    propagates an existing assertion to a synonym of that same unqualified name
    -- and if the id is wrong, the payload was already exporting it under that
    name. Detecting it would mean asking NCBI for the rank of the donor's id,
    which tier 1 is required to be fully deterministic and offline and so may
    not do.
    """
    donors: List[Dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        taxonomy_id = _canonical_name(str(row.get("taxonomy_id") or row.get("taxonomy-id") or ""))
        classification = _canonical_name(str(row.get("classification") or ""))
        if not taxonomy_id or classification not in _SPECIES_CLASSIFICATIONS:
            continue
        name = _canonical_name(str(row.get("name") or ""))
        binomial = _binomial_from_organism(name)
        parts = binomial.split(" ")
        if len(parts) != 2:
            continue
        genus, epithet = parts
        # A donor whose own genus is an abbreviation cannot expand anything.
        if len(genus.rstrip(".")) < 2 or not epithet:
            continue
        donors.append(
            {
                "name": name,
                "binomial": binomial,
                "genus": genus,
                "epithet": epithet,
                "taxonomy_id": taxonomy_id,
                "classification": classification,
                # True when the name says more than the binomial does: a rank
                # marker fired, or the binomial reduction dropped tokens.
                "rank_qualified": bool(_STRAIN_SUFFIX_RE.search(name))
                or _normalize_name(binomial) != _normalize_name(name),
            }
        )
    return donors


def _canonical_binomial_text(genus: str, epithet: str) -> str:
    """``Genus epithet`` in the conventional binomial casing, so the expansion a
    row is audited against does not echo a donor's incidental capitalisation."""
    return f"{genus[:1].upper()}{genus[1:].casefold()} {epithet.casefold()}"


def _compatible_alias_donors(
    donors: List[Dict[str, Any]], initial: str, epithet: str
) -> List[Dict[str, Any]]:
    """Donors whose genus initial and epithet both match the abbreviation."""
    folded_initial = initial.casefold()
    folded_epithet = epithet.casefold()
    return [
        donor
        for donor in donors
        if donor["genus"][:1].casefold() == folded_initial
        and donor["epithet"].casefold() == folded_epithet
    ]


def _species_alias_expansion(
    name: str,
    donors: List[Dict[str, Any]],
    *,
    client: Optional[HttpClient],
    enable_ncbi: bool,
) -> Dict[str, Any]:
    """Resolve one abbreviated species name from the payload's own donors.

    Returns ``{}`` whenever anything is ambiguous, unsupported or unavailable.
    Never invents a taxonomy and never copies a strain-rank id onto an
    unqualified species-rank name.
    """
    initial, epithet = _abbreviated_binomial_parts(name)
    if not initial or not epithet:
        return {}
    compatible = _compatible_alias_donors(donors, initial, epithet)
    if not compatible:
        return {}
    # Two different genera share the initial and the epithet -> we may not pick.
    if len({_normalize_name(donor["binomial"]) for donor in compatible}) != 1:
        return {}
    expanded = _canonical_binomial_text(compatible[0]["genus"], compatible[0]["epithet"])
    donor_names = sorted({str(donor["name"]) for donor in compatible})

    taxonomy_ids = {donor["taxonomy_id"] for donor in compatible}
    classifications = {donor["classification"] for donor in compatible}
    # A rank-qualified donor carries a STRAIN-rank id. The abbreviation is a
    # species-rank reference, so that id may not be reused however well the
    # binomials match -- doing so ships a taxon no source ever asserted for this
    # name, and the required-field gate would then pass it. Such a set routes to
    # tier 2 or stays unresolved; it never takes the offline shortcut. Keyed on
    # the DONOR'S OWN RANK, not on disagreement between donors: a single
    # strain-rank donor disagrees with nobody (REV-120 B1).
    any_rank_qualified = any(bool(donor.get("rank_qualified")) for donor in compatible)
    if not any_rank_qualified and len(taxonomy_ids) == 1 and len(classifications) == 1:
        # Tier 1 -- offline reuse. Deterministic, no network.
        return {
            "source": "pathway_alias_reuse",
            "taxonomy_id": next(iter(taxonomy_ids)),
            "classification": next(iter(classifications)),
            "expanded_from": name,
            "expanded_to": expanded,
            "donors": donor_names,
        }

    # Tier 2 -- the donors either disagree on the id or at least one of them is
    # itself rank-qualified. Either way no donor id is a safe species-rank
    # answer, so resolve the EXPANDED binomial through the existing lookup
    # rather than choosing among them. With NCBI disabled this returns {} and
    # the row stays unresolved, which is the correct fail-closed outcome.
    if not enable_ncbi or client is None:
        return {}
    record = _ncbi_taxonomy_lookup(client, expanded)
    taxonomy_id = _canonical_name(str(record.get("taxonomy_id") or ""))
    classification = _canonical_name(str(record.get("classification") or ""))
    if not taxonomy_id or classification not in _SPECIES_CLASSIFICATIONS:
        return {}
    return {
        "source": "pathway_alias_expansion_ncbi",
        "taxonomy_id": taxonomy_id,
        "classification": classification,
        "expanded_from": name,
        "expanded_to": expanded,
        "donors": donor_names,
    }


# -- C-124: creating a species the local table simply does not have ----------
# PMC13488460 (Borrelia burgdorferi, mevalonate) produced a sound one-reaction
# core and then lost the whole export at the required-field gate on
# species_missing_taxonomy / species_missing_classification. PathWhiz can create
# a species it has never seen, but only when handed a scientific name, a numeric
# taxonomy id and a Prokaryote|Eukaryote classification -- and the organism was
# absent from the local PathBank species table, so the row reached the gate with
# none of them.
#
# The NCBI ladder above is the authority that supplies those facts, and it is
# already wired into this stage -- it resolved the organism for 7 of the 8 legs
# in that same run. What this leg hit is a GENUS RECLASSIFICATION: the taxon was
# moved out of the genus the paper names it under, NCBI Taxonomy indexes it only
# under the current genus, and the literature overwhelmingly still uses the old
# one.
#
# Measured directly against NCBI Taxonomy (2026-09-10), all four query forms the
# ladder above can produce:
#
#     Borrelia burgdorferi[Scientific Name]       -> (none)
#     Borrelia burgdorferi                        -> (none)
#     Borreliella burgdorferi[Scientific Name]    -> 139
#     Borreliella burgdorferi                     -> 139
#
# So this is NOT a transport failure, NOT a rate limit, and not specific to one
# run: the authority genuinely has no answer under the paper's spelling, and the
# whole ladder -- exact scientific-name match and free-text alike -- returns
# nothing every time. The failure is DETERMINISTIC and reproduces on every paper
# using a pre-reclassification genus name, a class that includes Borreliella,
# Lactiplantibacillus, Priestia and Cutibacterium among others.
#
# The missing step is therefore not another taxonomy client and not a retry: it
# is asking the authority under the CURRENT genus. The evidence for what that
# genus is comes from the local PathBank record itself -- the DB row that matched
# this organism carries the current scientific name and names the paper's
# spelling as its own common name. No reclassification table is hardcoded here;
# the payload's own database row is what supplies the current name, which is what
# makes the pass general rather than a fix for one organism.
#
# Fail-closed at every step, copying C-120's discipline:
#   * the unresolved name must be a bare 'Genus epithet' binomial -- a
#     species-rank reference. A strain-qualified name is refused: a species-rank
#     id is not the taxon such a name states.
#   * the synonym must be asserted by a row whose OWN NAME came out of the
#     database. REV-124 F1: carrying a PathBank id is only a structural proxy
#     for that, and three routes satisfy the proxy without a lookup ever
#     happening -- a fabricated id in the caller's payload, a non-numeric id, and
#     an id an LLM gap-resolver proposed, which ``_resolve_species_hint`` stamps
#     ``status:"matched"`` under ``reason:"explicit_species_id_unverified"``.
#     The id and the classification are NCBI-only either way, but WHICH NAME is
#     asked would not be, and the card admits no LLM anywhere on this path. So
#     the row must additionally carry a ``mapping_meta.species_resolution`` that
#     reports a real lookup: ``status:"matched"``, a DB-routed ``source``, and NO
#     ``reason`` -- ``_species_ref_from_candidate`` (the only builder fed by
#     ``db.find_species*``) sets none, while every unverified route sets one;
#   * the spelling that carries the assertion must be ``common_name``, a genuine
#     PathBank column (REV-124 F2). ``raw_name`` and ``aliases`` are dormant at
#     this point today, but ``raw_name`` means "the extraction spelling that was
#     queried" elsewhere in this project and ``find_species`` matches with LIKE
#     plus a jaccard score -- so the day any stage records species provenance
#     that way, a FUZZY match would become a "database assertion";
#   * the PathBank ``Unknown`` sentinel is never a donor (REV-124 F3). It is a
#     technical placeholder, and this session's audit established it must never
#     supply a species identity. Unreachable today only because that record sets
#     no ``common_name``; the exclusion makes it true by construction;
#   * the asserting row's name is reduced to its binomial through the existing
#     ``_binomial_from_organism`` before anything is asked, because at THIS point
#     in the pipeline a DB-matched species row still carries the database's own
#     strain-qualified name ('... (strain ATCC 35210 / ... / B31)'); the pre-freeze
#     species stage has not run yet. Reducing it is what keeps the question, and
#     therefore the answer, at species rank -- the rank the unresolved name is;
#   * the two must be a GENUS RECLASSIFICATION and nothing else: the same
#     specific epithet under a different genus. That is the shape measured above
#     and the only shape a local ``common_name`` can vouch for. A shared genus
#     with a different epithet, a serovar spelling or a vernacular is refused,
#     because the answer for one would not be the taxon the other names;
#   * the donors must agree on exactly one binomial, or nothing happens;
#   * NCBI, and only NCBI, supplies the taxonomy id and the classification. The
#     donor's own id is never copied -- it is a strain-rank id as often as not,
#     which is exactly what C-120 refused to do;
#   * anything short of a numeric id AND a real classification leaves the row
#     unresolved and the gate refuses exactly as it does today.

#: 'Genus epithet', nothing else. No strain code, no sub-species marker, no
#: parenthesised qualifier, no abbreviation (C-120 owns that shape).
_BARE_BINOMIAL_RE = re.compile(r"^[A-Z][a-z-]+ [a-z][a-z-]+$")

#: Where a species row records a spelling of itself that is not its ``name``.
#: ``common_name`` ONLY -- REV-124 F2. It is a real PathBank column; ``raw_name``
#: and ``aliases`` are not, and are written by name-canonicalization stages.
_SPECIES_SYNONYM_KEYS: Tuple[str, ...] = ("common_name",)

#: PathBank identity keys a species row may carry its database id under. Presence
#: is necessary and NOT sufficient -- see ``_is_db_routed_species_row``.
_SPECIES_DB_ID_KEYS: Tuple[str, ...] = ("pathbank_species_id", "species_id", "pw_species_id")

#: ``mapping_meta.species_resolution.source`` values whose NAME was produced by an
#: actual ``PathBankDbResolver`` lookup, i.e. is a database column value.
#:
#: Deliberately NOT ``_SOURCE_SUPPORTED_SPECIES_SOURCES``, which answers a
#: different question -- "is this species evidence ABOUT THIS ROW?" -- and so
#: excludes ``single_pathway_species`` on REV-099 grounds that have nothing to do
#: with where the name came from. What matters here is only whether the database
#: produced the string, and for all three of these it did.
#:
#: ``gap_resolver_llm`` is excluded and must stay excluded: it is an LLM's choice
#: of organism, and the card admits no LLM anywhere on this path.
#: ``novel_species`` is excluded because it records the ABSENCE of a source.
_DB_ROUTED_SPECIES_SOURCES = frozenset(
    {"explicit_entity_species", "biological_state_species", "single_pathway_species"}
)

#: MappingCache section for NCBI taxonomy answers. Keyed by the organism name,
#: so one name's answer is never served for another's.
_SPECIES_TAXONOMY_CACHE_SECTION = "species_taxonomy"


def _species_taxonomy_cache_key(name: str) -> str:
    return f"ncbi-taxonomy-v1::{_normalize_name(name)}"


def _valid_species_taxonomy(record: Dict[str, Any]) -> Dict[str, str]:
    """``{taxonomy_id, classification}`` when BOTH are present and well formed."""
    taxonomy_id = _canonical_name(str(_safe_dict(record).get("taxonomy_id") or ""))
    classification = _canonical_name(str(_safe_dict(record).get("classification") or ""))
    if not taxonomy_id.isdigit() or int(taxonomy_id) <= 0:
        return {}
    # REV-124 F5. NCBI cannot emit a zero-padded taxid, so a leading zero can only
    # have come from the hand-edit channel the cache file is exposed to.
    if taxonomy_id.startswith("0"):
        return {}
    if classification not in _SPECIES_CLASSIFICATIONS:
        return {}
    return {"taxonomy_id": taxonomy_id, "classification": classification}


def _lookup_species_taxonomy(
    client: HttpClient, name: str, *, cache: Optional[MappingCache] = None
) -> Dict[str, str]:
    """The existing NCBI lookup, memoized in the EXISTING MappingCache.

    Returns exactly what :func:`_ncbi_taxonomy_lookup` returns, so every caller
    keeps its own application rules. The cache only ever holds a COMPLETE
    resolved answer: a transport failure is not stored (C-122's lesson, and
    PRODUCT_CONTRACT S8 -- one outage would otherwise become a permanent silent
    "no such species" for that organism), and neither is a ``no_match`` or a
    half answer, so a name that missed today is asked again tomorrow.
    """
    if cache is not None:
        entry = _safe_dict(
            cache.get(_SPECIES_TAXONOMY_CACHE_SECTION, _species_taxonomy_cache_key(name)) or {}
        )
        # REV-124 F4. ``data/id_mapping_cache.json`` is tracked and hand-editable,
        # so an entry is served only when it says the writer below put it there.
        # An unstamped entry is not a memo of an NCBI answer.
        if _canonical_name(str(entry.get("source") or "")) == "ncbi":
            cached = _valid_species_taxonomy(entry)
            if cached:
                return dict(cached)
    result = _ncbi_taxonomy_lookup_result(client, name)
    if result.get("status") != _NCBI_RESOLVED:
        return {}
    record = {
        "taxonomy_id": result.get("taxonomy_id", ""),
        "classification": result.get("classification", ""),
    }
    if cache is not None:
        storable = _valid_species_taxonomy(record)
        if storable:
            cache.set(
                _SPECIES_TAXONOMY_CACHE_SECTION,
                _species_taxonomy_cache_key(name),
                {"name": _canonical_name(name), "source": "ncbi", **storable},
            )
    return record


def _is_bare_binomial(name: str) -> bool:
    text = _canonical_name(name)
    if not _BARE_BINOMIAL_RE.match(text):
        return False
    return not _STRAIN_SUFFIX_RE.search(text)


def _is_db_routed_species_row(row: Dict[str, Any]) -> bool:
    """True when this row's NAME was produced by a real PathBank lookup.

    REV-124 F1. Three things must hold together, because each alone is a proxy
    something else can satisfy:

    1. a NUMERIC, positive PathBank species id (a non-numeric id is not a record);
    2. it is not the ``Unknown`` sentinel, which is a technical placeholder and
       never a species identity (REV-124 F3);
    3. its own ``mapping_meta.species_resolution`` reports a completed database
       lookup -- ``status:"matched"``, a DB-routed ``source``, and no ``reason``.
       ``_species_ref_from_candidate``, the only builder ``db.find_species*``
       feeds, sets no ``reason``; ``_novel_species_ref`` always sets one, which is
       how an id an LLM proposed (``explicit_species_id_unverified``, stamped
       ``matched`` with confidence 0.9) is told apart from one the database
       returned.
    """
    sid = _to_positive_int(
        next((row.get(key) for key in _SPECIES_DB_ID_KEYS if row.get(key) not in (None, "")), None)
    )
    if sid is None or sid == _PATHBANK_UNKNOWN_SPECIES_ID:
        return False
    resolution = _safe_dict(_safe_dict(row.get("mapping_meta")).get("species_resolution"))
    if _canonical_name(str(resolution.get("status") or "")) != "matched":
        return False
    if _canonical_name(str(resolution.get("source") or "")) not in _DB_ROUTED_SPECIES_SOURCES:
        return False
    return not _canonical_name(str(resolution.get("reason") or ""))


def _binomial_parts(name: str) -> Tuple[str, str]:
    """``('Genus', 'epithet')`` for a bare binomial, ``('', '')`` otherwise."""
    text = _canonical_name(name)
    if not _is_bare_binomial(text):
        return "", ""
    genus, epithet = text.split(" ")
    return genus, epithet


def _db_asserted_species_synonym(rows: List[Any], name: str) -> Dict[str, Any]:
    """The CURRENT-genus binomial the payload's own DATABASE rows give ``name``.

    ``name`` is a species-rank binomial NCBI does not index -- measured above, an
    organism named under the genus it was classified in before a reclassification.
    This returns the binomial a local PathBank record states for that same
    organism under its current genus, which is the name the authority can answer
    for.

    Returns ``{"term": <binomial>, "donors": [...]}`` only when exactly one such
    binomial is asserted, and ``{}`` for everything else -- no assertion, an
    assertion by a row that is not a database record, a rank-qualified
    unresolved name, an assertion that is not a genus reclassification (same
    epithet, different genus), or two database rows claiming the same spelling
    for two different organisms.
    """
    genus, epithet = _binomial_parts(name)
    if not genus:
        return {}
    target = _normalize_name(_canonical_name(name))
    terms: Dict[str, str] = {}
    donors: List[str] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        if not _is_db_routed_species_row(row):
            continue  # its own name is not a database value -- it asserts nothing
        scientific = _canonical_name(str(row.get("name") or ""))
        if not scientific:
            continue
        # The database's own name is strain-qualified at this point in the
        # pipeline. Reduce it to the species-rank binomial the unresolved name is.
        binomial = _binomial_from_organism(scientific)
        donor_genus, donor_epithet = _binomial_parts(binomial)
        if not donor_genus or _normalize_name(binomial) == target:
            continue
        # A genus-level synonym and nothing else: same epithet, different genus.
        if donor_epithet.casefold() != epithet.casefold():
            continue
        if donor_genus.casefold() == genus.casefold():
            continue
        # REV-124 F2: ``common_name`` and nothing else. ``aliases`` used to be
        # read here too and is not a database column.
        spellings = [str(row.get(key) or "") for key in _SPECIES_SYNONYM_KEYS]
        if target not in {_normalize_name(spelling) for spelling in spellings if spelling}:
            continue
        terms[_normalize_name(binomial)] = binomial
        donors.append(scientific)
    if len(terms) != 1:
        return {}
    return {"term": next(iter(terms.values())), "donors": sorted(set(donors))}


def _create_species_from_db_synonym(
    row: Dict[str, Any],
    name: str,
    species_rows: List[Any],
    *,
    client: Optional[HttpClient],
    enable_ncbi: bool,
    cache: Optional[MappingCache],
) -> Dict[str, Any]:
    """Resolve one unresolved species row under its current genus.

    Reached ONLY for a row the direct NCBI lookup above left without a taxonomy
    id, so a payload whose organism resolves normally never enters this path and
    costs no extra request.

    ``{}`` whenever anything is missing, ambiguous or unavailable. The returned
    taxonomy id is the one NCBI answered with for the current-genus binomial; no
    id is ever read off the donor row.
    """
    if not enable_ncbi or client is None:
        return {}
    if _canonical_name(str(row.get("taxonomy_id") or row.get("taxonomy-id") or "")):
        # Partly resolved: it already claims a taxon. Completing it from a
        # lookup of a different name could pair an id with a classification no
        # source ever stated together.
        return {}
    synonym = _db_asserted_species_synonym(species_rows, name)
    if not synonym:
        return {}
    record = _valid_species_taxonomy(_lookup_species_taxonomy(client, synonym["term"], cache=cache))
    if not record:
        return {}
    return {
        "source": "ncbi_db_synonym",
        "taxonomy_id": record["taxonomy_id"],
        "classification": record["classification"],
        "resolved_as": synonym["term"],
        "donors": synonym["donors"],
    }


def backfill_species_taxonomy(
    payload: Dict[str, Any],
    *,
    client: Optional[HttpClient] = None,
    enable_ncbi: bool = False,
    cache: Optional[MappingCache] = None,
) -> Dict[str, Any]:
    """Fill missing taxonomy-id / classification on species entities via NCBI.

    Runs after species references are hydrated so the required-field gate and the
    PWML writer see a numeric taxonomy id and a Prokaryote/Eukaryote
    classification for every species — including novel organisms with no PathBank
    match. Only species missing those fields are touched; resolved species are
    left untouched. Network resolution only runs when ``enable_ncbi`` is set and a
    client is available, keeping the default (and tests) fully offline.
    """
    report: Dict[str, Any] = {
        "enabled": bool(enable_ncbi and client is not None),
        "checked": 0,
        "resolved": 0,
        "unresolved": [],
    }
    entities = _safe_dict(payload.get("entities"))
    species_rows = _safe_list(entities.get("species"))
    still_unresolved: List[Tuple[str, Dict[str, Any]]] = []
    for row in species_rows:
        if not isinstance(row, dict):
            continue
        name = _canonical_name(str(row.get("name") or ""))
        taxonomy_id = _canonical_name(str(row.get("taxonomy_id") or row.get("taxonomy-id") or ""))
        classification = _canonical_name(str(row.get("classification") or ""))
        if taxonomy_id and classification in _SPECIES_CLASSIFICATIONS:
            continue
        report["checked"] += 1
        if report["enabled"] and name:
            result = _lookup_species_taxonomy(client, name, cache=cache)  # type: ignore[arg-type]
            if result.get("taxonomy_id") and not taxonomy_id:
                row["taxonomy_id"] = result["taxonomy_id"]
                taxonomy_id = result["taxonomy_id"]
            if result.get("classification") and classification not in _SPECIES_CLASSIFICATIONS:
                row["classification"] = result["classification"]
                classification = result["classification"]
        if taxonomy_id and classification in _SPECIES_CLASSIFICATIONS:
            report["resolved"] += 1
            meta = row.setdefault("mapping_meta", {})
            if isinstance(meta, dict):
                meta["taxonomy_backfill"] = {
                    "source": "ncbi",
                    "taxonomy_id": taxonomy_id,
                    "classification": classification,
                }
        else:
            report["unresolved"].append(name)
            still_unresolved.append((name, row))

    # C-120 -- one additional deterministic pass, over ONLY the rows the loop
    # above left unresolved. Inert on every row that already resolves.
    if still_unresolved:
        donors = _species_alias_donors(species_rows)
        if donors:
            for name, row in still_unresolved:
                if _canonical_name(str(row.get("taxonomy_id") or row.get("taxonomy-id") or "")):
                    # Partly-resolved: it already claims a taxon. Filling a
                    # classification from a donor with another id would invent a
                    # combination no source ever stated.
                    continue
                # C-124's taxonomy memo is deliberately NOT wired in here
                # (REV-124 F7): leaving C-120's tier-2 lookup uncached is what
                # keeps this pass byte-identical to what it was at merge.
                expansion = _species_alias_expansion(
                    name, donors, client=client, enable_ncbi=bool(enable_ncbi)
                )
                if not expansion:
                    continue
                # Display text is preserved -- row["name"] is deliberately untouched.
                row["taxonomy_id"] = expansion["taxonomy_id"]
                row["classification"] = expansion["classification"]
                meta = row.setdefault("mapping_meta", {})
                if isinstance(meta, dict):
                    meta["taxonomy_backfill"] = {
                        "source": expansion["source"],
                        "taxonomy_id": expansion["taxonomy_id"],
                        "classification": expansion["classification"],
                        "expanded_from": expansion["expanded_from"],
                        "expanded_to": expansion["expanded_to"],
                        "donors": expansion["donors"],
                    }
                report["resolved"] += 1
                # The audit block appears ONLY when this pass actually did
                # something. A report whose rows the pass left alone stays byte-
                # identical to what it was before C-120, which is what keeps the
                # pinned map_payload golden valid without moving it.
                audit = report.setdefault("alias_reuse", {"resolved": 0, "rows": []})
                audit["resolved"] += 1
                audit["rows"].append(
                    {
                        "name": name,
                        "source": expansion["source"],
                        "expanded_to": expansion["expanded_to"],
                        "taxonomy_id": expansion["taxonomy_id"],
                        "donors": expansion["donors"],
                    }
                )
                if name in report["unresolved"]:
                    report["unresolved"].remove(name)

    # C-124 -- the last pass, over ONLY what is still unresolved after both of
    # the passes above. Inert unless the payload's own database rows name this
    # organism under another spelling AND the authority answers for it.
    if still_unresolved and enable_ncbi and client is not None:
        for name, row in still_unresolved:
            if _valid_species_taxonomy(row):
                continue  # an earlier pass already resolved it
            creation = _create_species_from_db_synonym(
                row,
                name,
                species_rows,
                client=client,
                enable_ncbi=bool(enable_ncbi),
                cache=cache,
            )
            if not creation:
                continue
            # Display text is preserved -- row["name"] is deliberately untouched.
            row["taxonomy_id"] = creation["taxonomy_id"]
            row["classification"] = creation["classification"]
            meta = row.setdefault("mapping_meta", {})
            if isinstance(meta, dict):
                meta["taxonomy_backfill"] = {
                    "source": creation["source"],
                    "taxonomy_id": creation["taxonomy_id"],
                    "classification": creation["classification"],
                    "resolved_as": creation["resolved_as"],
                    "donors": creation["donors"],
                }
            report["resolved"] += 1
            # Present only when this pass actually did something, so a report it
            # left alone stays byte-identical to what it was before C-124.
            audit = report.setdefault("species_creation", {"resolved": 0, "rows": []})
            audit["resolved"] += 1
            audit["rows"].append(
                {
                    "name": name,
                    "source": creation["source"],
                    "resolved_as": creation["resolved_as"],
                    "taxonomy_id": creation["taxonomy_id"],
                    "classification": creation["classification"],
                    "donors": creation["donors"],
                }
            )
            if name in report["unresolved"]:
                report["unresolved"].remove(name)
    return report


def hydrate_species_references(
    payload: Dict[str, Any],
    *,
    db: Optional[PathBankDbResolver] = None,
    use_llm: bool = True,
    client: Optional[HttpClient] = None,
    enable_ncbi: bool = False,
    cache: Optional[MappingCache] = None,
) -> Dict[str, Any]:
    """Hydrate protein/protein-complex species before ID mapping.

    Resolution order: explicit entity species, single pathway species,
    biological-state species, LLM-inferred species, then a novel species record.
    """
    entities = _safe_dict(payload.setdefault("entities", {}))
    protein_like_sections = [("proteins", "protein"), ("protein_complexes", "protein_complex")]
    single_pathway_hint = _single_pathway_species_hint(entities)
    report: Dict[str, Any] = {
        "hydrated": 0,
        "matched": 0,
        "novel": 0,
        "unresolved": 0,
        "rows": [],
    }

    for list_key, entity_type in protein_like_sections:
        for idx, row in enumerate(_safe_list(entities.get(list_key))):
            if not isinstance(row, dict):
                continue
            name = _canonical_name(str(row.get("name") or ""))
            if not name:
                continue

            selected_ref: Optional[Dict[str, Any]] = None
            selected_source = ""
            explicit_hint = _species_hint_from_row(row)
            sources: List[Tuple[str, Optional[Dict[str, Any]]]] = [
                ("explicit_entity_species", explicit_hint if any(explicit_hint.values()) else None),
                ("single_pathway_species", single_pathway_hint),
            ]
            state_hints = _state_species_hints_for_entity(payload, entity_type=entity_type, name=name)
            if state_hints:
                sources.append(("biological_state_species", state_hints[0] if len(state_hints) == 1 else None))

            for source, hint in sources:
                if not hint:
                    continue
                selected_ref = _resolve_species_hint(hint, source=source, db=db)
                selected_source = source
                if selected_ref is not None:
                    break

            if selected_ref is None:
                inferred_hint = _infer_species_with_gap_resolver(
                    payload,
                    entity_type=entity_type,
                    name=name,
                    use_llm=use_llm,
                )
                if inferred_hint:
                    selected_ref = _resolve_species_hint(inferred_hint, source="gap_resolver_llm", db=db)
                    selected_source = "gap_resolver_llm"

            if selected_ref is None:
                selected_ref = _novel_species_ref(
                    {"name": "Unknown species", "confidence": 0.0},
                    source="novel_species",
                    reason="no_species_source",
                )
                selected_source = "novel_species"

            _merge_species_record(entities, selected_ref)
            _stamp_entity_species(row, selected_ref)
            status = str(selected_ref.get("status") or "unresolved")
            report["hydrated"] += 1
            if status == "matched":
                report["matched"] += 1
            elif status == "novel":
                report["novel"] += 1
            else:
                report["unresolved"] += 1
            report["rows"].append(
                {
                    "entity_type": entity_type,
                    "name": name,
                    "json_pointer": f"/entities/{list_key}/{idx}",
                    "source": selected_source,
                    "status": status,
                    "species": selected_ref.get("name", ""),
                    "pathbank_species_id": selected_ref.get("pathbank_species_id"),
                    "taxonomy_id": selected_ref.get("taxonomy_id", ""),
                }
            )

    report["taxonomy_backfill"] = backfill_species_taxonomy(
        payload, client=client, enable_ncbi=enable_ncbi, cache=cache
    )
    return report


def _entity_locations(payload: Dict[str, Any], location_key: str, name_key: str) -> Dict[str, List[str]]:
    states = {
        (item.get("name") or "").strip(): (item.get("subcellular_location") or "").strip()
        for item in _safe_list(payload.get("biological_states"))
        if isinstance(item, dict)
        and isinstance(item.get("name"), str)
        and item.get("name").strip()
        and isinstance(item.get("subcellular_location"), str)
    }
    out: Dict[str, List[str]] = {}
    rows = _safe_list(_safe_dict(payload.get("element_locations")).get(location_key))
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = (row.get(name_key) or "").strip() if isinstance(row.get(name_key), str) else ""
        if not name:
            continue
        state = (row.get("biological_state") or "").strip() if isinstance(row.get("biological_state"), str) else ""
        loc = states.get(state, "")
        out.setdefault(name, [])
        if loc and loc not in out[name]:
            out[name].append(loc)
    return out


#: Return fields asked of the UniProtKB search API. One definition, because the
#: same string was written out at three call sites and drifted out of reach of
#: any single edit. ``organism_id`` is the NCBI taxon id UniProt already holds
#: for every record: requesting it lets ``_extract_uniprot_candidates`` stamp
#: ``taxonomy_id`` onto an API candidate, which is the only exact-identity
#: signal a species check has. It STRENGTHENS the species safeguard and never
#: relaxes it -- ids that disagree are still a mismatch.
_UNIPROT_SEARCH_FIELDS = "accession,protein_name,gene_names,organism_name,reviewed,organism_id"


_NAME_WORD_SPLIT = re.compile(r"[\s,;/()\[\]]+")


def _spell_greek(text: str) -> str:
    """α -> alpha, δ -> delta (D-120 § 1): ``_normalize_name`` would otherwise delete the letter,
    and "PKCδ" would read as "PKC"."""

    return "".join(
        unicodedata.name(ch, "x").split()[-1].casefold() if "Ͱ" <= ch <= "Ͽ" else ch
        for ch in str(text or "")
    )


def _name_in_protein_names(query: str, protein_names: Any) -> bool:
    """ORCH-797b (D-120 § 2): ``query`` equals a protein name, or is a whole word of one.

    Words are split on spaces, commas, semicolons, slashes and brackets only, so a hyphen
    joins: "c-Jun" is a word of "Proto-oncogene c-Jun" but not of
    "C-Jun-amino-terminal kinase-interacting protein 1"; "Kir2.1" is not a word of "...Kir2.10".
    Compared under ``_normalize_name``. A multi-word query must appear as consecutive words.
    """

    want = [w for w in (_normalize_name(p) for p in _NAME_WORD_SPLIT.split(_spell_greek(query))) if w]
    if not want:
        return False
    # A plain word ("actin") names a class; only a symbol-like name (a digit, or a capital after the first
    # letter: "c-Jun", "Kir2.1", "TAK1") identifies one protein inside a longer name. ORCH-797b audit:
    # "actin" -> ACTC1 via "Alpha-cardiac actin".
    symbol_like = bool(re.search(r"\d", str(query))) or bool(re.search(r"[A-Z]", str(query).strip()[1:]))
    for name in _safe_list(protein_names):
        if not isinstance(name, str):
            continue
        words = [w for w in (_normalize_name(p) for p in _NAME_WORD_SPLIT.split(_spell_greek(name))) if w]
        head = words[: len(words) - len(want)]
        # The name must be the protein name's HEAD: its last words ("Proto-oncogene c-Jun", "Orphan
        # nuclear receptor TAK1"), not a modifier ("CaMKII inhibitory protein alpha" is an inhibitor of
        # CaMKII) and not a prepositional object ("p27Kip1-releasing factor from RhoA"). ORCH-797b audit.
        if len(words) >= len(want) and words[len(words) - len(want):] == want and (
            not head
            or (head[-1] not in _HEAD_BLOCKING_WORDS
                and (symbol_like or all(word in _NAME_GATE_GENERIC_TOKENS for word in head)))
        ):
            return True
    return False


_HEAD_BLOCKING_WORDS = frozenset({"from", "of", "for", "to", "with", "by", "in", "on", "against", "like", "and", "or"})


def _name_in_text(query: str, text: str) -> bool:
    """``query`` occurs in ``text`` as consecutive whole words (quotes naming a protein)."""

    want = [w for w in (_normalize_name(p) for p in _NAME_WORD_SPLIT.split(_spell_greek(query))) if w]
    words = [w for w in (_normalize_name(p) for p in _NAME_WORD_SPLIT.split(_spell_greek(text))) if w]
    return bool(want) and any(words[i:i + len(want)] == want for i in range(len(words) - len(want) + 1))


def _alias_identity_match(name: str, candidate: Any) -> bool:
    """D-120 § 2: the paper's name is a gene name, gene synonym or protein name of the entry."""

    norm = _normalize_name(_spell_greek(name))
    return bool(norm) and (
        norm in _candidate_gene_symbols(candidate)
        or _name_in_protein_names(name, _safe_dict(candidate).get("protein_names"))
    )


def _extract_uniprot_candidates(payload: Dict[str, Any], query_name: str, organism: str) -> List[Dict[str, Any]]:
    results = _safe_list(payload.get("results"))
    out: List[Dict[str, Any]] = []

    def full_name_value(value: Any) -> str:
        name = _safe_dict(value).get("fullName")
        text = _safe_dict(name).get("value")
        return text.strip() if isinstance(text, str) else ""

    for item in results:
        if not isinstance(item, dict):
            continue
        accession = item.get("primaryAccession")
        if not isinstance(accession, str) or not accession:
            continue
        protein_desc = _safe_dict(item.get("proteinDescription"))
        recommended = _safe_dict(protein_desc.get("recommendedName"))
        fullname = full_name_value(recommended)
        alt_names = _safe_list(protein_desc.get("alternativeNames"))
        alt_values: List[str] = []
        # ORCH-797b (D-120 § 2): UniProt's recommended, alternative and short protein names,
        # kept on the candidate. "c-Jun" is only in "Proto-oncogene c-Jun", "Kir2.1" only in
        # the alternative name "Inward rectifier K(+) channel Kir2.1".
        short_values: List[str] = []
        for named in [recommended] + [alt for alt in alt_names if isinstance(alt, dict)]:
            for short in _safe_list(named.get("shortNames")):
                text = _safe_dict(short).get("value")
                if isinstance(text, str) and text.strip():
                    short_values.append(text.strip())
        for alt in alt_names:
            if not isinstance(alt, dict):
                continue
            alt_full = full_name_value(alt)
            if alt_full:
                alt_values.append(alt_full)
        submission_values: List[str] = []
        for submission in _safe_list(protein_desc.get("submissionNames")):
            if not isinstance(submission, dict):
                continue
            submission_full = full_name_value(submission)
            if submission_full:
                submission_values.append(submission_full)
        gene_names: List[str] = []
        # The PRIMARY symbols, kept apart from the synonyms. ``gene_names`` below
        # is ``sorted(set(...))``, which destroys the distinction UniProt drew --
        # and that distinction is load-bearing: two paralogs routinely share a
        # family SYNONYM ("ORMDL" on both ORMDL1 and ORMDL2) while their primary
        # symbols differ, and only the primary symbol says which gene a record is
        # actually about. See :func:`_is_same_protein_record_duplicate`.
        primary_gene_names: List[str] = []
        for gene_obj in _safe_list(item.get("genes")):
            if not isinstance(gene_obj, dict):
                continue
            primary = _safe_dict(gene_obj.get("geneName")).get("value")
            if isinstance(primary, str) and primary.strip():
                gene_names.append(primary.strip())
                if primary.strip() not in primary_gene_names:
                    primary_gene_names.append(primary.strip())
            for synonym in _safe_list(gene_obj.get("synonyms")):
                syn = _safe_dict(synonym).get("value")
                if isinstance(syn, str) and syn.strip():
                    gene_names.append(syn.strip())
        organism_row = _safe_dict(item.get("organism"))
        organism_name = organism_row.get("scientificName", "")
        # UniProt answers with the taxon id in the same organism object. Carrying
        # it is what makes ``_candidate_species_verdict``'s exact-taxon branch
        # reachable for an API candidate at all; without it the species check has
        # only the organism *string* to work with.
        taxonomy_id = str(organism_row.get("taxonId") or "").strip()
        entry_type = str(item.get("entryType", "")).lower()
        reviewed = "reviewed" in entry_type and "unreviewed" not in entry_type

        protein_names = list(dict.fromkeys(([fullname] if fullname else []) + alt_values + short_values))
        candidate_names = [v for v in [fullname] if isinstance(v, str)] + alt_values + short_values + submission_values + gene_names
        best_name_score = max((_jaccard(query_name, c) for c in candidate_names), default=0.0)
        exact_name_match = any(_normalize_name(query_name) == _normalize_name(c) for c in candidate_names) or (
            _name_in_protein_names(query_name, protein_names)
        )
        exact_gene_match = any(_normalize_name(query_name) == _normalize_name(g) for g in gene_names)
        organism_score = 0.0
        if organism and isinstance(organism_name, str):
            norm_organism = _normalize_name(organism)
            norm_candidate_organism = _normalize_name(organism_name)
            if norm_organism == norm_candidate_organism:
                organism_score = 0.25
            elif norm_candidate_organism.startswith(f"{norm_organism} "):
                organism_score = 0.25
            elif norm_organism in norm_candidate_organism:
                organism_score = 0.15
        reviewed_score = 0.05 if reviewed else 0.0
        if exact_gene_match and _looks_like_gene_symbol_token(query_name):
            base_score = 0.72
        elif exact_name_match:
            base_score = 0.55
        else:
            base_score = 0.35 * best_name_score
        score = min(1.0, base_score + organism_score + reviewed_score)

        parsed: Dict[str, Any] = {
            "accession": accession,
            "protein_name": fullname or (submission_values[0] if submission_values else ""),
            "gene_names": sorted(set(gene_names))[:8],
            "organism": organism_name if isinstance(organism_name, str) else "",
            "reviewed": reviewed,
            "score": round(score, 4),
        }
        if taxonomy_id:
            parsed["taxonomy_id"] = taxonomy_id
        if primary_gene_names:
            parsed["primary_gene_names"] = primary_gene_names[:8]
        if protein_names:
            parsed["protein_names"] = protein_names[:12]
        out.append(parsed)
    out.sort(key=lambda item: item.get("score", 0.0), reverse=True)
    return out


def _uniprot_organism_matches(candidate: Dict[str, Any], organism: str) -> bool:
    if not organism:
        return False
    norm_requested = _normalize_name(organism)
    norm_candidate = _normalize_name(str(candidate.get("organism") or ""))
    return bool(
        norm_requested
        and norm_candidate
        and (norm_requested == norm_candidate or norm_candidate.startswith(f"{norm_requested} "))
    )


def _uniprot_exact_gene_query_match(candidate: Dict[str, Any]) -> bool:
    query = str(candidate.get("matched_query") or candidate.get("matched_alias") or "").strip()
    if not query or not _looks_like_gene_symbol_token(query):
        return False
    query_norm = _normalize_name(query)
    return any(query_norm == _normalize_name(str(gene or "")) for gene in _safe_list(candidate.get("gene_names")))


def _accepted_uniprot_candidate_result(
    candidates: List[Dict[str, Any]],
    organism: str,
    *,
    query: str = "",
    queries_tried: Optional[List[str]] = None,
    literature_aliases: Optional[List[Dict[str, str]]] = None,
) -> Optional[Dict[str, Any]]:
    ranked = sorted([dict(c) for c in candidates if isinstance(c, dict)], key=lambda item: item.get("score", 0.0), reverse=True)
    if not ranked:
        return None
    best = ranked[0]
    accession = str(best.get("accession") or "").strip()
    if not accession:
        return None
    best_score = float(best.get("score", 0.0))
    second_score = float(ranked[1].get("score", 0.0)) if len(ranked) > 1 else 0.0
    strong_unique = best_score >= 0.78 and best_score >= second_score + 0.08
    reviewed_unique = bool(best.get("reviewed")) and best_score >= 0.74 and best_score >= second_score + 0.06
    reviewed_exact_gene_match = (
        bool(best.get("reviewed"))
        and _uniprot_organism_matches(best, organism)
        and _uniprot_exact_gene_query_match(best)
        and best_score >= 0.9
    )
    if not (strong_unique or reviewed_unique or reviewed_exact_gene_match):
        return None

    matched_alias = str(best.get("matched_alias") or "").strip()
    chosen_rule = "top_unique_alias_candidate" if matched_alias else "top_unique_candidate"
    return {
        "status": "mapped",
        "query": query,
        "mapped_ids": {"uniprot": accession},
        "confidence": best_score,
        "chosen_rule": chosen_rule,
        "candidates": ranked[:8],
        "reviewed": bool(best.get("reviewed")),
        "queries_tried": queries_tried or [],
        "matched_alias": matched_alias,
        "alias_source": str(best.get("alias_source") or "").strip(),
        "resolved_name": str(best.get("protein_name") or "").strip(),
        "literature_aliases": literature_aliases or [],
    }


def _promote_cached_uniprot_result(result: Dict[str, Any], organism: str) -> Dict[str, Any]:
    out = dict(result)
    if out.get("status") == "mapped":
        return out
    promoted = _accepted_uniprot_candidate_result(
        _safe_list(out.get("candidates")),
        organism,
        query=str(out.get("query") or ""),
        queries_tried=[str(q) for q in _safe_list(out.get("queries_tried")) if str(q or "").strip()],
        literature_aliases=[
            item for item in _safe_list(out.get("literature_aliases")) if isinstance(item, dict)
        ],
    )
    if promoted is None:
        return out
    promoted.setdefault("provider", str(out.get("provider") or "UniProt"))
    promoted.setdefault("source", str(out.get("source") or "api"))
    return _with_resolution(promoted, "matched", order_step="api_uniprot_cached_candidate")


def _promote_uniprot_result_from_row_metadata(
    result: Dict[str, Any],
    protein_row: Optional[Dict[str, Any]],
    organism: str,
) -> Dict[str, Any]:
    if result.get("status") == "mapped":
        return result
    row = _safe_dict(protein_row)
    meta = _safe_dict(row.get("mapping_meta"))
    if not _safe_list(meta.get("candidates")):
        return result
    candidate_result = dict(result)
    if not _safe_list(candidate_result.get("candidates")):
        candidate_result["candidates"] = _safe_list(meta.get("candidates"))
    if not candidate_result.get("query"):
        candidate_result["query"] = meta.get("query", "")
    if not _safe_list(candidate_result.get("queries_tried")):
        candidate_result["queries_tried"] = _safe_list(meta.get("queries_tried"))
    candidate_result.setdefault("provider", str(meta.get("provider") or "UniProt"))
    candidate_result.setdefault("source", str(meta.get("source") or "api"))
    promoted = _promote_cached_uniprot_result(candidate_result, organism)
    if promoted.get("status") == "mapped":
        promoted["mapping_meta_promoted"] = True
    return promoted


def _uniprot_result_from_candidates(
    candidates: List[Dict[str, Any]],
    organism: str,
    *,
    queries_tried: List[str],
    literature_aliases: List[Dict[str, str]],
    network_errors: Optional[List[str]] = None,
    name: str = "",
) -> Dict[str, Any]:
    """The tail of :func:`map_protein_uniprot`: accept, else best effort, else ambiguous.

    ORCH-790 (D-119 § 1): a family or generic ``name`` never takes the best-effort
    guess. "PKC" took Par-3 (Q8TEW0, score 0.39) that way, and a family has no single
    protein to guess; the row stays unmapped and the family ladder builds its complex.
    """

    candidates = sorted(candidates, key=lambda item: item.get("score", 0.0), reverse=True)
    if not candidates:
        reason = f"network_error:{network_errors[0]}" if network_errors else "no_match"
        return {
            "status": "unmapped",
            "reason": reason,
            "query": " | ".join(queries_tried),
            "candidates": [],
            "literature_aliases": literature_aliases,
        }

    accepted = _accepted_uniprot_candidate_result(
        candidates,
        organism,
        query=" | ".join(queries_tried),
        queries_tried=queries_tried,
        literature_aliases=literature_aliases,
    )
    if accepted is not None:
        return accepted
    best = candidates[0]
    best_accession = str(best.get("accession") or "").strip()
    if best_accession and not is_family_or_complex_term(name):
        return {
            "status": "mapped",
            "reason": "best_effort_fallback",
            "query": " | ".join(queries_tried),
            "mapped_ids": {"uniprot": best_accession},
            "confidence": best["score"],
            "chosen_rule": "best_effort_fallback",
            "candidates": candidates[:8],
            "queries_tried": queries_tried,
            "reviewed": bool(best.get("reviewed")),
            "resolved_name": str(best.get("protein_name") or "").strip(),
            "literature_aliases": literature_aliases,
            "best_effort": True,
        }
    return {
        "status": "unmapped",
        # Not "ambiguous": that sends the candidates to single-protein verification.
        "reason": "family_name_has_no_single_protein" if best_accession else "ambiguous",
        "query": " | ".join(queries_tried),
        "confidence": best["score"],
        "candidates": candidates[:8],
        "queries_tried": queries_tried,
    }


# ── ORCH-762 / D-108: protein identity scoped by taxonomy, never across a subspecies ──
#
# ORCH-761 § 4: the UniProt tier asked ``organism_name:"<the paper's free text>"`` and,
# finding nothing, the same name with no organism at all. For "Lactococcus lactis subsp.
# lactis KF147" the first answers 0 (UniProt spells the strain "(strain KF147)" and holds 2
# entries for it) and the second answers E. coli, B. subtilis and human records, refused
# one by one as ``species_mismatch``. On the night the organism read "Lactococcus lactis",
# the free text matched *L. lactis subsp. cremoris* MG1363 and MenA shipped A2RHR6 as
# verified, although D-108 forbids an identity from across a subspecies boundary.
#
# FX1/FX2: when the payload's own species row carries an NCBI taxonomy id, the lookup is
# scoped by it: the strain itself (``organism_id``, exact) first, then -- only when the
# strain has no candidate -- its bound (``taxonomy_id``, lineage): the subspecies when the
# lineage names one, else the species. Never above the bound, and no organism-free query
# is issued under a scope. The identity verdict is not touched; it is handed the bound's
# scientific name as the organism it judges against, so a record from outside the bound
# stays a ``species_mismatch`` on the rung's own unchanged string rule. With no taxonomy
# id, or no answer from the taxonomy service, everything below is inert and the lookup is
# exactly what it was.

_UNIPROT_TAXONOMY_URL = "https://rest.uniprot.org/taxonomy/{}"
_UNIPARC_SEARCH_URL = "https://rest.uniprot.org/uniparc/search"
_UNIPARC_ENTRY_URL = "https://rest.uniprot.org/uniparc/{}"
_UNIPROT_SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"
_TAXON_CACHE_SECTION = "uniprot_taxonomy"
#: How a borrowed identity was found; recorded on the FX5 candidate and in the flag record.
IDENTITY_ROUTE_EXACT_SEQUENCE = "exact_sequence_uniparc"
IDENTITY_ROUTE_SAME_SUBSPECIES_GENE = "same_bound_gene_record"


def _uniprot_taxon_record(client: HttpClient, taxonomy_id: str, cache: Optional["MappingCache"]) -> Dict[str, Any]:
    """``{taxonId, scientificName, rank, lineage}`` from UniProt taxonomy, cached; ``{}`` when unknown.

    A failed or malformed answer is not cached (PRODUCT_CONTRACT § 8: a lookup failure is
    not evidence), so the next run asks again.
    """

    key = str(taxonomy_id or "").strip()
    if not key.isdigit():
        return {}
    if cache is not None:
        hit = _safe_dict(cache.get(_TAXON_CACHE_SECTION, key))
        if str(hit.get("taxonId") or "") == key and hit.get("rank"):
            return hit
    try:
        resp = client.get(_UNIPROT_TAXONOMY_URL.format(key), params={"format": "json"})
        data = _safe_dict(resp.json()) if resp.status_code == 200 else {}
    except Exception:  # noqa: BLE001 - no answer is no scope, never a refutation
        return {}
    if str(data.get("taxonId") or "") != key or not str(data.get("rank") or "").strip():
        return {}
    record = {
        "taxonId": key,
        "scientificName": str(data.get("scientificName") or "").strip(),
        "rank": str(data.get("rank") or "").strip().casefold(),
        "lineage": [
            {
                "taxonId": str(row.get("taxonId") or ""),
                "scientificName": str(row.get("scientificName") or "").strip(),
                "rank": str(row.get("rank") or "").strip().casefold(),
            }
            for row in _safe_list(data.get("lineage"))
            if isinstance(row, dict) and str(row.get("taxonId") or "").isdigit()
        ],
    }
    if not record["scientificName"]:
        return {}
    if cache is not None:
        cache.set(_TAXON_CACHE_SECTION, key, record)
    return record


def _uniprot_taxon_scope(client: HttpClient, taxonomy_id: str, cache: Optional["MappingCache"]) -> Optional[Dict[str, Any]]:
    """The query ladder for one requested organism and its D-108 bound, or None (no scope).

    * species or subspecies requested: one tier, ``taxonomy_id:<it>`` -- the request names
      no narrower boundary, so every record inside it is the requested organism's own.
    * anything below species (strain, serotype, ...): ``organism_id:<it>`` first, then the
      bound -- the subspecies in its lineage, else the species. Without a known subspecies
      the climbed tier also drops subspecies-qualified records (:func:`_outside_unknown_subspecies`).
    * genus or above (no species in the lineage): None, and the caller keeps its free-text query.
    * no taxonomy answer, or a lineage naming several species or subspecies (repair round 1,
      B1): a DEGRADED scope -- one tier, ``taxonomy_id:<requested>`` itself, no climb, so
      nothing borrowed and nothing from outside the requested taxon. It is marked
      ``degraded`` and never memoized, so the next lookup asks the service again. A taxonomy
      id never falls back to a free-text query.
    """

    if not str(taxonomy_id or "").strip().isdigit():
        return None
    record = _uniprot_taxon_record(client, taxonomy_id, cache)
    rank = str(record.get("rank") or "")
    bound: Optional[Dict[str, Any]] = record if rank in ("species", "subspecies") else None
    if record and bound is None:
        lineage = _safe_list(record.get("lineage"))
        subspecies = [row for row in lineage if row.get("rank") == "subspecies"]
        species = [row for row in lineage if row.get("rank") == "species"]
        if not subspecies and not species:
            return None
        if len(subspecies) <= 1 and len(species) == 1:
            bound = (subspecies or species)[0]
    if bound is None:
        return {
            "requested_taxonomy_id": str(taxonomy_id),
            "requested_name": str(record.get("scientificName") or ""),
            "requested_rank": rank or "unknown",
            "bound_taxonomy_id": str(taxonomy_id),
            "bound_name": "",  # unknown: the caller judges against its own organism text
            "bound_rank": rank or "unknown",
            "tiers": [{"clause": f"taxonomy_id:{taxonomy_id}", "level": "requested"}],
            "degraded": True,
        }
    tiers: List[Dict[str, str]] = []
    if bound is not record:
        tiers.append({"clause": f"organism_id:{record['taxonId']}", "level": "strain"})
    tiers.append({"clause": f"taxonomy_id:{bound['taxonId']}", "level": bound["rank"]})
    return {
        "requested_taxonomy_id": record["taxonId"],
        "requested_name": record["scientificName"],
        "requested_rank": rank,
        "bound_taxonomy_id": bound["taxonId"],
        "bound_name": bound["scientificName"],
        "bound_rank": bound["rank"],
        "tiers": tiers,
    }


def _memo_taxon_scope(context: Optional[Dict[str, Any]], client: HttpClient, cache: Optional["MappingCache"]) -> Optional[Dict[str, Any]]:
    """The scope for ``context['taxonomy_id']``, looked up at most once per mapping pass."""

    ctx = _safe_dict(context)
    taxonomy_id = str(ctx.get("taxonomy_id") or "").strip()
    if not taxonomy_id:
        return None
    memo = ctx.get("taxon_memo")
    if isinstance(memo, dict) and taxonomy_id in memo:
        return memo[taxonomy_id]
    scope = _uniprot_taxon_scope(client, taxonomy_id, cache)
    if isinstance(memo, dict) and not _safe_dict(scope).get("degraded"):
        memo[taxonomy_id] = scope  # a failure is asked again, never remembered
    return scope


def _outside_unknown_subspecies(candidate: Dict[str, Any], scope: Dict[str, Any]) -> bool:
    """True for a subspecies-qualified record when the requested strain's subspecies is unknown.

    D-108: never across a subspecies boundary. A strain whose lineage names no subspecies
    climbs to its species, and a record filed under one of that species' subspecies may be
    on the far side of a boundary nobody can see, so it is not taken.
    # ponytail: reads UniProt's "subsp." naming, not the record's lineage; a lineage call per
    # candidate taxon would make it exact if a subspecies is ever named some other way.
    """

    bound = _normalize_name(str(scope.get("bound_name") or ""))
    organism = _normalize_name(str(candidate.get("organism") or ""))
    rest = organism[len(bound):] if bound and organism.startswith(bound) else organism
    return "subsp" in rest.split()


def _requested_taxonomy_id(row: Any, entities: Dict[str, Any], organism: str) -> str:
    """FX2: the NCBI taxonomy id of the organism a protein row is resolved for, else ``""``.

    The row's own species reference first; else the payload's species row whose name, raw
    name or alias is the row's organism (species hydration backfills the id on species rows
    only, ``backfill_species_taxonomy``). Two species rows that disagree give no id.
    """

    data = _safe_dict(row)
    for value in (data.get("taxonomy_id"), _safe_dict(data.get("species_ref")).get("taxonomy_id")):
        text = str(value or "").strip()
        if text.isdigit():
            return text
    wanted = {
        _normalize_name(str(value or ""))
        for value in (
            organism,
            data.get("organism"),
            data.get("species") if isinstance(data.get("species"), str) else "",
            _safe_dict(data.get("species_ref")).get("name"),
        )
        if _normalize_name(str(value or ""))
    }
    found: Set[str] = set()
    for species_row in _safe_list(_safe_dict(entities).get("species")):
        if not isinstance(species_row, dict):
            continue
        names = [species_row.get("name"), species_row.get("raw_name"), *_safe_list(species_row.get("aliases"))]
        if wanted & {_normalize_name(str(value or "")) for value in names}:
            text = str(species_row.get("taxonomy_id") or species_row.get("taxonomy-id") or "").strip()
            if text.isdigit():
                found.add(text)
    return found.pop() if len(found) == 1 else ""


def _exact_sequence_candidates(
    client: HttpClient, name: str, scope: Dict[str, Any], queries_tried: List[str]
) -> List[Dict[str, Any]]:
    """FX5 (NEW capability): the active UniProtKB record of the strain's IDENTICAL sequence.

    For a strain UniProtKB does not cover: UniParc ``taxonomy_id:<strain> AND gene:<symbol>``
    must name exactly ONE sequence (several are paralogs nobody can choose between); its
    active UniProtKB cross-references are fetched with the bound as a query clause, so a
    record from outside the subspecies is never returned. The rows go to the unchanged
    verdict like any other candidate.
    """

    tiers = _safe_list(scope.get("tiers"))
    symbol = _canonical_name(name)
    if len(tiers) < 2 or not re.fullmatch(r"[A-Za-z0-9_.-]{2,24}", symbol):
        return []
    query = f"taxonomy_id:{scope['requested_taxonomy_id']} AND gene:{symbol}"
    try:
        resp = client.get(_UNIPARC_SEARCH_URL, params={"query": query, "format": "json", "size": 10})
        results = _safe_list(_safe_dict(resp.json()).get("results")) if resp.status_code == 200 else []
    except Exception:  # noqa: BLE001
        return []
    queries_tried.append(f"uniparc:{query}")
    upis = sorted({str(_safe_dict(row).get("uniParcId") or "") for row in results} - {""})
    if len(upis) != 1:
        return []
    try:
        resp = client.get(_UNIPARC_ENTRY_URL.format(upis[0]), params={"format": "json"})
        entry = _safe_dict(resp.json()) if resp.status_code == 200 else {}
    except Exception:  # noqa: BLE001
        return []
    accessions = sorted(
        {
            str(xref.get("id") or "").strip()
            for xref in map(_safe_dict, _safe_list(entry.get("uniParcCrossReferences")))
            if str(xref.get("database") or "").startswith("UniProtKB") and xref.get("active") is True
        }
        - {""}
    )
    if not accessions:
        return []
    record_query = "(" + " OR ".join(f"accession:{acc}" for acc in accessions[:10]) + ")"
    record_query += f" AND taxonomy_id:{scope['bound_taxonomy_id']}"
    try:
        resp = client.get(
            _UNIPROT_SEARCH_URL,
            params={"query": record_query, "format": "json", "size": 10, "fields": _UNIPROT_SEARCH_FIELDS},
        )
        payload = _safe_dict(resp.json()) if resp.status_code == 200 else {}
    except Exception:  # noqa: BLE001
        return []
    queries_tried.append(record_query)
    out = []
    for candidate in _extract_uniprot_candidates(payload, query_name=symbol, organism=scope["bound_name"]):
        candidate.update(
            {
                "matched_query": symbol,
                "alias_source": "primary_name",
                # The clause the record itself was fetched under (the bound).
                "matched_scope": f"taxonomy_id:{scope['bound_taxonomy_id']}",
                "identity_route": IDENTITY_ROUTE_EXACT_SEQUENCE,
                "uniparc_id": upis[0],
            }
        )
        out.append(candidate)
    return out


def _map_protein_uniprot_in_scope(
    client: HttpClient,
    name: str,
    aliases: Optional[List[Dict[str, str]]],
    *,
    cache: Optional["MappingCache"],
    scope: Dict[str, Any],
    organism: str = "",
) -> Dict[str, Any]:
    """FX1: the strain tier, then FX5, then the bound -- the first that yields a candidate.

    ``organism`` is judged against only when the scope carries no bound name (a degraded scope).
    """

    organism = str(scope["bound_name"] or organism)
    tiers = _safe_list(scope.get("tiers"))
    # D-108 without a known subspecies: a climbed tier, FX5 included, takes no subspecies record.
    unknown_subspecies = scope.get("bound_rank") != "subspecies" and scope.get("requested_rank") not in ("species", "subspecies")
    queries_tried: List[str] = []
    result: Dict[str, Any] = {}
    for position, tier in enumerate(tiers):
        climbed = position > 0
        if climbed:
            exact = [
                row for row in _exact_sequence_candidates(client, name, scope, queries_tried)
                if not (unknown_subspecies and _outside_unknown_subspecies(row, scope))
            ]
            if exact:
                accepted = _uniprot_result_from_candidates(
                    exact, organism, queries_tried=list(queries_tried), literature_aliases=[], name=name
                )
                if accepted.get("status") == "mapped" and not accepted.get("best_effort"):
                    accepted["queries_tried"] = list(queries_tried)
                    return accepted
        result = map_protein_uniprot(
            client,
            name,
            organism,
            aliases=aliases,
            cache=cache,
            organism_clause=str(tier["clause"]),
            literature_tier=position == len(tiers) - 1,
        )
        tier_queries = _safe_list(result.get("queries_tried")) or str(result.get("query") or "").split(" | ")
        queries_tried.extend(query for query in map(str, tier_queries) if query.strip())
        candidates = [row for row in _safe_list(result.get("candidates")) if isinstance(row, dict)]
        if climbed and unknown_subspecies:
            kept = [row for row in candidates if not _outside_unknown_subspecies(row, scope)]
            if len(kept) != len(candidates):
                result = _uniprot_result_from_candidates(
                    kept,
                    organism,
                    queries_tried=list(queries_tried),
                    literature_aliases=[e for e in _safe_list(result.get("literature_aliases")) if isinstance(e, dict)],
                    name=name,
                )
                candidates = kept
        if candidates:
            break
    result["queries_tried"] = queries_tried
    result["query"] = " | ".join(queries_tried)
    return result


def _with_taxon_clause_candidates(protein_row: Optional[Dict[str, Any]], scope: Dict[str, Any]) -> Dict[str, Any]:
    """The row with only the candidates an earlier pass found under THIS scope.

    A candidate list recorded by a free-text lookup (an earlier run, or a payload mapped
    before ORCH-762) may hold a record from across the bound; under a scope it is not
    promoted back into a match.
    """

    row = dict(_safe_dict(protein_row))
    meta = dict(_safe_dict(row.get("mapping_meta")))
    clauses = {str(tier.get("clause") or "") for tier in _safe_list(scope.get("tiers"))}
    meta["candidates"] = [
        candidate
        for candidate in _safe_list(meta.get("candidates"))
        if isinstance(candidate, dict)
        and str(candidate.get("matched_scope") or "") in clauses
    ]
    row["mapping_meta"] = meta
    return row


def _break_gene_synonym_collision(
    result: Dict[str, Any],
    name: str,
    foreign_symbols: Any,
    organism: str,
) -> Dict[str, Any]:
    """FX4: a synonym-only symbol hit that names ANOTHER enzyme of this payload is set aside.

    "MenH" in *L. lactis* answers two records through the shared synonym ``menH``: Q9CHK1
    (primary ``menX``, SHCHC synthase) and P49016 (primary ``menG``, the demethylmenaquinone
    methyltransferase). The payload itself says which is which: its protein ``MenG``
    catalyses a different reaction (DMK -> MK) from ``MenH`` (SEPHCHC -> SHCHC), so the
    record whose own gene is ``menG`` describes that enzyme's function, not this one's.
    ``foreign_symbols`` holds the normalized names of the payload's other enzymes whose
    reactions share none of this protein's. The collision must be real (two or more
    records carry the queried symbol) and at least one record must survive; the survivor
    still faces the unchanged verdict, rivals and all.
    """

    foreign = {value for value in (foreign_symbols or ()) if value}
    if not foreign or not isinstance(result, dict):
        return result
    query = _normalize_name(name)
    candidates = [row for row in _safe_list(result.get("candidates")) if isinstance(row, dict)]
    hits = [row for row in candidates if query and query in _candidate_gene_symbols(row)]
    if len(hits) < 2:
        return result
    drop = {
        str(row.get("accession") or row.get("uniprot") or "").strip()
        for row in hits
        if query not in _candidate_primary_gene_symbols(row) and _candidate_primary_gene_symbols(row) & foreign
    } - {""}
    if not drop or len(drop) >= len(hits):
        return result
    kept = [row for row in candidates if str(row.get("accession") or row.get("uniprot") or "").strip() not in drop]
    out = _uniprot_result_from_candidates(
        kept,
        organism,
        queries_tried=[str(q) for q in _safe_list(result.get("queries_tried")) if str(q or "").strip()],
        literature_aliases=[e for e in _safe_list(result.get("literature_aliases")) if isinstance(e, dict)],
        name=name,
    )
    out.setdefault("provider", str(result.get("provider") or "UniProt"))
    out.setdefault("source", str(result.get("source") or "api"))
    out["gene_synonym_collision"] = {
        "query": name,
        "set_aside": sorted(drop),
        "reason": "synonym-only hit whose primary gene is another enzyme of this payload with a different reaction",
    }
    if out.get("status") == "mapped":
        _with_resolution(out, "matched", order_step="gene_synonym_collision")
    return out


def _payload_evidence_quotes(payload: Any) -> List[str]:
    """Every ``evidence`` string anywhere in the payload: the paper's own quoted sentences."""

    out: List[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "evidence" and isinstance(value, str) and value.strip():
                    out.append(value.strip())
                else:
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(payload)
    return list(dict.fromkeys(out))


def _wording_words(text: str) -> Set[str]:
    """Content words of a protein name or a quote. Verb forms never count (lead ruling, ORCH-797b):
    a word of 6+ letters ending in -ed or -ing ("activated", "interacting", "binding") is dropped;
    short nouns such as "ring" stay."""

    words = re.split(r"[^a-z0-9]+", _canonical_name(str(text or "")).casefold())
    return {
        word for word in words
        if len(word) >= 3 and not word.isdigit()
        and word not in _NAME_GATE_STOPWORDS and word not in _NAME_GATE_GENERIC_TOKENS
        and not (len(word) >= 6 and word.endswith(("ed", "ing")))
    }


def _break_alias_tie_by_paper_wording(
    result: Dict[str, Any],
    name: str,
    paper_quotes: Any,
    organism: str,
) -> Dict[str, Any]:
    """ORCH-797b (D-120 § 2): two curated genes carry the paper's name; the paper's wording picks one.

    "NARF" is the primary gene of Q9UHQ1 (nuclear prelamin A recognition factor) and a synonym
    of Q8WVD3 (RNF138, "NLK-associated RING finger protein"). "Primary gene wins" picks Q9UHQ1,
    the wrong protein (ORCH-793 § 4), so neither gene field decides. The paper's own definition
    of the name does: "NLK-associated RING finger protein (NARF)" holds words of Q8WVD3's
    protein names and none of Q9UHQ1's. A gene wins only when its DISTINCTIVE protein-name words
    (shared by no other matching gene; no stopword, generic word, verb form or the name itself)
    occur in the paper's "LONG FORM (NAME)" definitions and no other matching gene's do; its rivals are then set aside, exactly as
    FX4 sets them aside, and the survivor still faces the unchanged verdict. Anything else (no
    wording, both supported) leaves the result as it was, so the margin rung refuses (KI-001).
    Never for a family name.
    """

    quotes = [str(q) for q in _safe_list(paper_quotes) if str(q or "").strip()]
    if not isinstance(result, dict) or not quotes or is_family_or_complex_term(name):
        return result
    candidates = [row for row in _safe_list(result.get("candidates")) if isinstance(row, dict)]

    def accession(row: Dict[str, Any]) -> str:
        return str(row.get("accession") or row.get("uniprot") or "").strip()

    def gene(row: Dict[str, Any]) -> frozenset:
        return frozenset(_candidate_primary_gene_symbols(row)) or frozenset({accession(row).casefold()})

    matches = [
        row for row in candidates
        if accession(row) and _alias_identity_match(name, row) and _candidate_species_verdict(row, organism) == "ok"
    ]
    reviewed_genes = sorted({gene(row) for row in matches if row.get("reviewed") is True}, key=sorted)
    if len(reviewed_genes) < 2:
        return result
    own: Dict[frozenset, Set[str]] = {key: set() for key in reviewed_genes}
    for row in matches:
        if gene(row) in own and row.get("reviewed") is True:
            for protein_name in _safe_list(row.get("protein_names")) or [row.get("protein_name")]:
                own[gene(row)] |= _wording_words(str(protein_name or ""))
    # Only the paper's own DEFINITION of the name counts: the words just before "(NAME)" -- "NLK-associated
    # RING finger protein (NARF)", "TGF-beta-activated protein kinase 1 (TAK1)". Any other sentence word
    # supported the wrong gene by coincidence in the ORCH-797b audit (RhoA -> LAMTOR1 via "factor").
    defined = re.compile(r"([^()]{1,160})\(\s*" + re.escape(str(name).strip()) + r"\s*\)", re.IGNORECASE)
    long_forms = [" ".join(m.group(1).split()[-6:]) for quote in quotes for m in defined.finditer(quote)]
    said = set().union(*(_wording_words(text) for text in long_forms)) - _wording_words(name)
    support = {
        key: sorted((words - set().union(*(own[other] for other in own if other != key))) & said)
        for key, words in own.items()
    }
    supported = [key for key in reviewed_genes if support[key]]
    tie = {"query": name, "genes": [sorted(key) for key in reviewed_genes],
           "supporting_words": {"/".join(sorted(key)): support[key] for key in reviewed_genes}}
    if len(supported) != 1:
        out = dict(result)
        out["alias_tie_unresolved"] = tie
        return out
    winner = supported[0]
    drop = {accession(row) for row in matches if gene(row) != winner}
    kept = [row for row in candidates if accession(row) not in drop]
    out = _uniprot_result_from_candidates(
        kept,
        organism,
        queries_tried=[str(q) for q in _safe_list(result.get("queries_tried")) if str(q or "").strip()],
        literature_aliases=[e for e in _safe_list(result.get("literature_aliases")) if isinstance(e, dict)],
        name=name,
    )
    out.setdefault("provider", str(result.get("provider") or "UniProt"))
    out.setdefault("source", str(result.get("source") or "api"))
    out["alias_tie_break"] = {**tie, "chosen_gene": sorted(winner), "set_aside": sorted(drop)}
    if out.get("status") == "mapped":
        _with_resolution(out, "matched", order_step="alias_tie_break")
    return out


def map_protein_uniprot(
    client: HttpClient,
    name: str,
    organism: str,
    aliases: Optional[List[Dict[str, str]]] = None,
    *,
    cache: Optional["MappingCache"] = None,
    taxon_scope: Optional[Dict[str, Any]] = None,
    organism_clause: str = "",
    literature_tier: bool = True,
) -> Dict[str, Any]:
    """UniProtKB lookup for one protein name.

    ORCH-762: ``taxon_scope`` (from :func:`_uniprot_taxon_scope`) runs the scoped ladder
    instead. ``organism_clause`` is one tier of it -- that clause replaces
    ``organism_name:"<organism>"``, no organism-free query is issued, and the model alias
    tier is not consulted (its aliases are uncorroborated by construction, and under a scope
    it would add model calls a base run never made). With neither argument the lookup is
    byte-for-byte what it was.
    """

    if taxon_scope and not organism_clause:
        return _map_protein_uniprot_in_scope(client, name, aliases, cache=cache, scope=taxon_scope, organism=organism)
    alias_entries = _protein_alias_entries(name, None)
    for entry in aliases or []:
        alias = _canonical_name(str(_safe_dict(entry).get("alias") or ""))
        source = _canonical_name(str(_safe_dict(entry).get("source") or "row_alias"))
        if alias:
            alias_entries.append({"alias": alias, "source": source or "row_alias"})

    seen_aliases: set = set()
    deduped_aliases: List[Dict[str, str]] = []
    for entry in alias_entries:
        alias_text = str(entry.get("alias") or "")
        norm = _normalize_name(alias_text)
        if not norm or norm in seen_aliases:
            continue
        # A row/name-derived alias that is only generic biology words ('operon',
        # 'protein', 'complex') identifies nothing -- see the pmrHFIJKLM ->
        # P03023 (LacI) failure of run 2026-07-28_0919 -- so it is dropped before
        # it can enter the ladder or the audit trail.
        if _is_generic_query_name(alias_text):
            continue
        seen_aliases.add(norm)
        deduped_aliases.append(entry)

    query_plan: List[Tuple[str, str, bool, str, str]] = []

    def add_query_plan(
        query_name: str,
        used_organism: bool,
        alias_source: str,
        matched_alias: str,
        *,
        broad: bool = False,
    ) -> None:
        # Generic-alias degradation guard. Run 2026-07-28_0919 resolved the entity
        # 'pmrHFIJKLM' by walking its ladder down to the literature alias 'operon'
        # and issuing '(protein_name:"operon" OR gene:"operon")'; UniProt answered
        # with every operon regulator in E. coli K12 (LacI, AcrR, ChbR, AraC ...),
        # all scored an identical 0.4167, and the arbitrary winner -- the lactose
        # operon repressor P03023 -- shipped as the identity of an LPS-modification
        # operon. A query term made only of stopwords and generic biology words
        # ('operon', 'gene', 'protein', 'complex', 'enzyme', 'transferase', ...)
        # cannot identify anything, so it is never issued at all.
        if _is_generic_query_name(query_name):
            return
        if organism_clause:
            # ORCH-762 / D-108: under a taxon scope there is no organism-free query.
            if not used_organism:
                return
            term = f'"{query_name}"' if broad else f'(protein_name:"{query_name}" OR gene:"{query_name}")'
            query_plan.append((query_name, f"{term} AND {organism_clause}", True, alias_source, matched_alias))
            return
        if broad:
            query = f'"{query_name}"'
            if used_organism and organism:
                query = f'{query} AND organism_name:"{organism}"'
        else:
            query_parts = [f'(protein_name:"{query_name}" OR gene:"{query_name}")']
            if organism:
                query_parts.append(f'organism_name:"{organism}"')
            if used_organism:
                query = " AND ".join(query_parts)
            else:
                query = f'(protein_name:"{query_name}" OR gene:"{query_name}")'
        query_plan.append((query_name, query, used_organism, alias_source, matched_alias))

    variants = _name_variants(name, max_variants=4)
    for variant in variants:
        add_query_plan(variant, True, "primary_name", "")
    if organism:
        for variant in variants[:2]:
            add_query_plan(variant, False, "primary_name", "")

    for entry in deduped_aliases:
        alias = str(entry.get("alias") or "").strip()
        source = str(entry.get("source") or "alias").strip() or "alias"
        for variant in _name_variants(alias, max_variants=2):
            add_query_plan(variant, True, source, alias)
            if organism:
                add_query_plan(variant, False, source, alias)
            add_query_plan(variant, True, source, alias, broad=True)
            if organism:
                add_query_plan(variant, False, source, alias, broad=True)

    aggregated: Dict[str, Dict[str, Any]] = {}
    queries_tried: List[str] = []
    network_errors: List[str] = []

    for variant, query, used_organism, alias_source, matched_alias in query_plan:
        params = {
            "query": query,
            "format": "json",
            "size": 10,
            "fields": _UNIPROT_SEARCH_FIELDS,
        }
        try:
            resp = client.get("https://rest.uniprot.org/uniprotkb/search", params=params)
        except Exception as exc:  # noqa: BLE001
            network_errors.append(str(exc))
            continue
        queries_tried.append(query)
        if resp.status_code != 200:
            continue
        payload = resp.json()
        candidates = _extract_uniprot_candidates(payload, query_name=variant, organism=organism if used_organism else "")
        for candidate in candidates:
            accession = str(candidate.get("accession") or "").strip()
            if not accession:
                continue
            adjusted = dict(candidate)
            if not used_organism:
                adjusted["score"] = round(float(adjusted.get("score", 0.0)) - 0.04, 4)
            adjusted["matched_query"] = variant
            if organism_clause:
                adjusted["matched_scope"] = organism_clause
            adjusted["alias_source"] = alias_source
            if matched_alias:
                adjusted["matched_alias"] = matched_alias
            existing = aggregated.get(accession)
            if not existing or float(adjusted.get("score", 0.0)) > float(existing.get("score", 0.0)):
                aggregated[accession] = adjusted

        ranked = sorted(aggregated.values(), key=lambda item: item.get("score", 0.0), reverse=True)
        if ranked:
            best_score = float(ranked[0].get("score", 0.0))
            second_score = float(ranked[1].get("score", 0.0)) if len(ranked) > 1 else 0.0
            if best_score >= 0.9 and best_score >= second_score + 0.12:
                break

    literature_aliases_used: List[Dict[str, str]] = []
    if not aggregated and literature_tier:
        literature_result = lookup_literature_protein_aliases(client, name, organism)
        literature_aliases = _safe_list(literature_result.get("aliases"))
        if not literature_aliases and organism:
            literature_result = lookup_literature_protein_aliases(client, name, "")
            literature_aliases = _safe_list(literature_result.get("aliases"))

        start_idx = len(query_plan)
        for entry in literature_aliases:
            if not isinstance(entry, dict):
                continue
            alias = _canonical_name(str(entry.get("alias") or ""))
            if not alias:
                continue
            source = _canonical_name(str(entry.get("source") or "literature_alias")) or "literature_alias"
            # 'operon' is exactly the alias EuropePMC handed back for pmrHFIJKLM in
            # run 2026-07-28_0919; a bare generic word is never a usable synonym.
            if _is_generic_query_name(alias):
                continue
            norm = _normalize_name(alias)
            if not norm or norm in seen_aliases:
                continue
            seen_aliases.add(norm)
            literature_aliases_used.append({"alias": alias, "source": source})
            for variant in _name_variants(alias, max_variants=2):
                add_query_plan(variant, True, source, alias)
                if organism:
                    add_query_plan(variant, False, source, alias)
                add_query_plan(variant, True, source, alias, broad=True)
                if organism:
                    add_query_plan(variant, False, source, alias, broad=True)

        for variant, query, used_organism, alias_source, matched_alias in query_plan[start_idx:]:
            params = {
                "query": query,
                "format": "json",
                "size": 10,
                "fields": _UNIPROT_SEARCH_FIELDS,
            }
            try:
                resp = client.get("https://rest.uniprot.org/uniprotkb/search", params=params)
            except Exception as exc:  # noqa: BLE001
                network_errors.append(str(exc))
                continue
            queries_tried.append(query)
            if resp.status_code != 200:
                continue
            payload = resp.json()
            candidates = _extract_uniprot_candidates(payload, query_name=variant, organism=organism if used_organism else "")
            for candidate in candidates:
                accession = str(candidate.get("accession") or "").strip()
                if not accession:
                    continue
                adjusted = dict(candidate)
                if not used_organism:
                    adjusted["score"] = round(float(adjusted.get("score", 0.0)) - 0.04, 4)
                adjusted["matched_query"] = variant
                if organism_clause:
                    adjusted["matched_scope"] = organism_clause
                adjusted["alias_source"] = alias_source
                if matched_alias:
                    adjusted["matched_alias"] = matched_alias
                existing = aggregated.get(accession)
                if not existing or float(adjusted.get("score", 0.0)) > float(existing.get("score", 0.0)):
                    aggregated[accession] = adjusted

    # Third-tier fallback: ask the LLM for alternate names/gene symbols when both
    # the direct UniProt search and the EuropePMC literature lookup found nothing.
    if not aggregated and not organism_clause:
        # ONE call per resolution. The organism-less retry that used to follow
        # this line asked the same model the same question with the species
        # deleted -- the one piece of context that keeps the answer on the right
        # organism -- and doubled the tier's cost to do it.
        ai_aliases = _ai_protein_synonym_lookup(name, organism, cache=cache)

        start_idx = len(query_plan)
        for entry in ai_aliases:
            alias = _canonical_name(str(entry.get("alias") or ""))
            if not alias:
                continue
            source = _canonical_name(str(entry.get("source") or "ai_synonym")) or "ai_synonym"
            # Same guard as the literature tier: the LLM synonym list is free text
            # and a suggestion like 'operon' or 'transferase' would restart the
            # degradation that produced pmrHFIJKLM -> LacI in run 2026-07-28_0919.
            if _is_generic_query_name(alias):
                continue
            norm = _normalize_name(alias)
            if not norm or norm in seen_aliases:
                continue
            seen_aliases.add(norm)
            literature_aliases_used.append({"alias": alias, "source": source})
            for variant in _name_variants(alias, max_variants=2):
                add_query_plan(variant, True, source, alias)
                if organism:
                    add_query_plan(variant, False, source, alias)
                add_query_plan(variant, True, source, alias, broad=True)
                if organism:
                    add_query_plan(variant, False, source, alias, broad=True)

        for variant, query, used_organism, alias_source, matched_alias in query_plan[start_idx:]:
            params = {
                "query": query,
                "format": "json",
                "size": 10,
                "fields": _UNIPROT_SEARCH_FIELDS,
            }
            try:
                resp = client.get("https://rest.uniprot.org/uniprotkb/search", params=params)
            except Exception as exc:  # noqa: BLE001
                network_errors.append(str(exc))
                continue
            queries_tried.append(query)
            if resp.status_code != 200:
                continue
            payload = resp.json()
            candidates_batch = _extract_uniprot_candidates(
                payload, query_name=variant, organism=organism if used_organism else ""
            )
            for candidate in candidates_batch:
                accession = str(candidate.get("accession") or "").strip()
                if not accession:
                    continue
                adjusted = dict(candidate)
                if not used_organism:
                    adjusted["score"] = round(float(adjusted.get("score", 0.0)) - 0.04, 4)
                adjusted["matched_query"] = variant
                if organism_clause:
                    adjusted["matched_scope"] = organism_clause
                adjusted["alias_source"] = alias_source
                if matched_alias:
                    adjusted["matched_alias"] = matched_alias
                existing = aggregated.get(accession)
                if not existing or float(adjusted.get("score", 0.0)) > float(existing.get("score", 0.0)):
                    aggregated[accession] = adjusted

    return _uniprot_result_from_candidates(
        list(aggregated.values()),
        organism,
        queries_tried=queries_tried,
        literature_aliases=literature_aliases_used,
        network_errors=network_errors,
        name=name,
    )


def _score_compound_candidate(query: str, candidate_name: str) -> float:
    norm_q = _normalize_name(query)
    norm_c = _normalize_name(candidate_name)
    if norm_q == norm_c:
        return 0.95
    jac = _jaccard(query, candidate_name)
    return round(0.35 + 0.6 * jac, 4)


def _query_chebi(client: HttpClient, name: str) -> List[Dict[str, Any]]:
    url = "https://www.ebi.ac.uk/webservices/chebi/2.0/test/getLiteEntity"
    params = {"search": name, "searchCategory": "ALL NAMES", "maximumResults": 10, "stars": "ALL"}
    try:
        resp = client.get(url, params=params)
    except Exception:  # noqa: BLE001
        return []
    if resp.status_code != 200:
        return []
    try:
        root = ElementTree.fromstring(resp.text)
    except ElementTree.ParseError:
        return []

    # Namespace agnostic parsing
    results: List[Dict[str, Any]] = []
    for node in root.iter():
        if node.tag.lower().endswith("liteentity"):
            chebi_id = ""
            chebi_name = ""
            for child in node:
                tag = child.tag.split("}")[-1]
                text = (child.text or "").strip()
                if tag == "chebiId":
                    chebi_id = f"CHEBI:{text}"
                elif tag == "chebiAsciiName":
                    chebi_name = text
            if chebi_id:
                results.append(
                    {
                        "database": "chebi",
                        "id": chebi_id,
                        "name": chebi_name,
                        "score": _score_compound_candidate(name, chebi_name or chebi_id),
                    }
                )
    results.sort(key=lambda item: item["score"], reverse=True)
    return results[:10]


def _query_kegg(client: HttpClient, name: str) -> List[Dict[str, Any]]:
    encoded = quote_plus(name)
    url = f"https://rest.kegg.jp/find/compound/{encoded}"
    try:
        resp = client.get(url)
    except Exception:  # noqa: BLE001
        return []
    if resp.status_code != 200 or not resp.text.strip():
        return []
    out: List[Dict[str, Any]] = []
    for line in resp.text.splitlines():
        if "\t" not in line:
            continue
        left, right = line.split("\t", 1)
        kid = left.replace("cpd:", "").strip()
        names = [n.strip() for n in right.split(";") if n.strip()]
        best_name = names[0] if names else right.strip()
        score = max((_score_compound_candidate(name, n) for n in names), default=_score_compound_candidate(name, best_name))
        out.append({"database": "kegg", "id": kid, "name": best_name, "score": score})
    out.sort(key=lambda item: item["score"], reverse=True)
    return out[:10]


def _query_hmdb(client: HttpClient, name: str) -> List[Dict[str, Any]]:
    # HMDB has no guaranteed public search API; prefer configured API endpoint, fallback to HTML extraction.
    api_url = str(os.getenv("HMDB_API_URL", "")).strip()
    api_key = str(os.getenv("HMDB_API_KEY", "")).strip()
    if api_url:
        api_params = {
            "query": name,
            "q": name,
            "term": name,
            "search": name,
            "limit": int(os.getenv("HMDB_API_LIMIT", "12") or "12"),
        }
        api_headers: Dict[str, str] = {"Accept": "application/json"}
        if api_key:
            auth_header = str(os.getenv("HMDB_API_AUTH_HEADER", "X-API-Key") or "X-API-Key").strip()
            if auth_header:
                api_headers[auth_header] = api_key
        try:
            api_resp = client.get(api_url, params=api_params, headers=api_headers)
            if api_resp.status_code == 200:
                payload = api_resp.json()
                rows: List[Dict[str, Any]] = []
                if isinstance(payload, dict):
                    for key in ["results", "data", "items", "metabolites"]:
                        value = payload.get(key)
                        if isinstance(value, list):
                            rows = [item for item in value if isinstance(item, dict)]
                            break
                    if not rows:
                        rows = [payload]
                elif isinstance(payload, list):
                    rows = [item for item in payload if isinstance(item, dict)]

                out_api: List[Dict[str, Any]] = []
                seen_api: set = set()
                for row in rows:
                    hid = _canonical_name(
                        str(
                            row.get("hmdb_id")
                            or row.get("accession")
                            or row.get("id")
                            or row.get("identifier")
                            or ""
                        )
                    ).upper()
                    if not hid.startswith("HMDB"):
                        continue
                    if hid in seen_api:
                        continue
                    seen_api.add(hid)
                    cname = _canonical_name(str(row.get("name") or row.get("metabolite_name") or ""))
                    out_api.append(
                        {
                            "database": "hmdb",
                            "id": hid,
                            "name": cname,
                            "score": _score_compound_candidate(name, cname or hid),
                        }
                    )
                    if len(out_api) >= 12:
                        break
                if out_api:
                    out_api.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)
                    return out_api[:10]
        except Exception:  # noqa: BLE001
            pass

    url = "https://hmdb.ca/unearth/q"
    params = {"query": name, "searcher": "metabolites"}
    try:
        resp = client.get(url, params=params)
    except Exception:  # noqa: BLE001
        return []
    if resp.status_code != 200:
        return []
    text = resp.text
    ids = re.findall(r"/metabolites/(HMDB\d{5,})", text, flags=re.IGNORECASE)
    seen = set()
    out: List[Dict[str, Any]] = []
    for hid in ids:
        hid_norm = hid.upper()
        if hid_norm in seen:
            continue
        seen.add(hid_norm)
        out.append({"database": "hmdb", "id": hid_norm, "name": "", "score": 0.6})
        if len(out) >= 10:
            break
    return out


def lookup_hmdb_background(client: HttpClient, name: str, *, max_results: int = 6) -> Dict[str, Any]:
    rows = _query_hmdb(client, name)
    limit = max(1, min(20, int(max_results)))
    candidates: List[Dict[str, Any]] = []
    for row in rows[:limit]:
        hid = _canonical_name(str(row.get("id", ""))).upper()
        if not hid:
            continue
        candidates.append(
            {
                "hmdb_id": hid,
                "name": _canonical_name(str(row.get("name", ""))),
                "score": float(row.get("score", 0.0)),
            }
        )
    return {
        "query": _canonical_name(name),
        "provider": "hmdb",
        "candidate_count": len(candidates),
        "candidates": candidates,
    }


def lookup_compound_api_background(client: HttpClient, name: str, *, max_results: int = 8) -> Dict[str, Any]:
    result = map_compound_all(client, name)
    limit = max(1, min(20, int(max_results)))
    rows = _safe_list(result.get("candidates"))[:limit]
    candidates: List[Dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        db = _canonical_name(str(row.get("database", ""))).lower()
        cid = _canonical_name(str(row.get("id", "")))
        if not db or not cid:
            continue
        candidates.append(
            {
                "database": db,
                "id": cid,
                "name": _canonical_name(str(row.get("name", ""))),
                "score": float(row.get("score", 0.0) or 0.0),
            }
        )
    return {
        "query": _canonical_name(name),
        "provider": "compound_api_bundle",
        "status": str(result.get("status", "")).strip().lower(),
        "reason": str(result.get("reason", "")).strip(),
        "candidate_count": len(candidates),
        "mapped_ids": _safe_dict(result.get("mapped_ids")),
        "candidates": candidates,
    }


def lookup_protein_api_background(
    client: HttpClient,
    name: str,
    organism: str,
    *,
    max_results: int = 8,
) -> Dict[str, Any]:
    result = map_protein_uniprot(client, name, organism)
    limit = max(1, min(20, int(max_results)))
    rows = _safe_list(result.get("candidates"))[:limit]
    candidates: List[Dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        accession = _canonical_name(str(row.get("accession", "")))
        if not accession:
            continue
        candidates.append(
            {
                "accession": accession,
                "protein_name": _canonical_name(str(row.get("protein_name", ""))),
                "organism": _canonical_name(str(row.get("organism", ""))),
                "reviewed": bool(row.get("reviewed", False)),
                "score": float(row.get("score", 0.0) or 0.0),
            }
        )
    return {
        "query": _canonical_name(name),
        "organism": _canonical_name(organism),
        "provider": "uniprot",
        "status": str(result.get("status", "")).strip().lower(),
        "reason": str(result.get("reason", "")).strip(),
        "candidate_count": len(candidates),
        "mapped_ids": _safe_dict(result.get("mapped_ids")),
        "queries_tried": _safe_list(result.get("queries_tried")),
        "candidates": candidates,
    }


def map_compound_all(client: HttpClient, name: str) -> Dict[str, Any]:
    variants = _name_variants(name, max_variants=3)
    by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for variant_index, variant in enumerate(variants):
        variant_weight = max(0.8, 1.0 - (0.08 * variant_index))
        chebi_candidates = _query_chebi(client, variant)
        kegg_candidates = _query_kegg(client, variant)
        hmdb_candidates = _query_hmdb(client, variant)
        for candidate in chebi_candidates + kegg_candidates + hmdb_candidates:
            db = str(candidate.get("database") or "").strip()
            cid = str(candidate.get("id") or "").strip()
            if not db or not cid:
                continue
            adjusted = dict(candidate)
            adjusted["score"] = round(float(candidate.get("score", 0.0)) * variant_weight, 4)
            key = (db, cid)
            existing = by_key.get(key)
            if not existing or float(adjusted.get("score", 0.0)) > float(existing.get("score", 0.0)):
                by_key[key] = adjusted

        ranked = sorted(by_key.values(), key=lambda item: item["score"], reverse=True)
        if ranked:
            best = ranked[0]
            second = ranked[1]["score"] if len(ranked) > 1 else 0.0
            if best["score"] >= 0.92 and best["score"] >= second + 0.12:
                break

    all_candidates = sorted(by_key.values(), key=lambda item: item["score"], reverse=True)
    if not all_candidates:
        return {"status": "unmapped", "reason": "no_match", "candidates": []}

    best = all_candidates[0]
    second = all_candidates[1]["score"] if len(all_candidates) > 1 else 0.0
    if best["score"] >= 0.78 and best["score"] >= second + 0.08:
        mapped_ids = {best["database"]: best["id"]}
        # Keep additional high-confidence IDs from other databases.
        for cand in all_candidates[1:]:
            if cand["database"] in mapped_ids:
                continue
            if cand["score"] >= 0.9:
                mapped_ids[cand["database"]] = cand["id"]
        return {
            "status": "mapped",
            "mapped_ids": mapped_ids,
            "confidence": best["score"],
            "chosen_rule": "top_unique_candidate",
            "candidates": all_candidates[:12],
        }

    return {
        "status": "unmapped",
        "reason": "ambiguous",
        "confidence": best["score"],
        "candidates": all_candidates[:12],
    }


def _collect_protein_like_names(payload: Dict[str, Any]) -> Set[str]:
    # ORCH-797c (D-120 § 1): folded with the reference key, the key ``entity_identity`` reads this set with. Only
    # ``route_entity_for_mapping`` reads it; ``_normalize_name`` (cache keys, query strings, token scores) is untouched.
    entities = _safe_dict(payload.get("entities"))
    processes = _safe_dict(payload.get("processes"))
    element_locations = _safe_dict(payload.get("element_locations"))

    out: Set[str] = set()
    for row in _safe_list(entities.get("proteins")):
        if isinstance(row, dict) and isinstance(row.get("name"), str) and row.get("name").strip():
            out.add(reference_key(row["name"]))
    for row in _safe_list(entities.get("protein_complexes")):
        if not isinstance(row, dict):
            continue
        name = str(row.get("name") or "").strip()
        if name:
            out.add(reference_key(name))
        for component in _safe_list(row.get("components")):
            if isinstance(component, str) and component.strip():
                out.add(reference_key(component))
    # FX6 (ORCH-762, ORCH-761 761-B). A location row is not a kind declaration. The
    # normaliser files a dangling protein-location token it does not read as a protein
    # (``holo-EntB``) as a COMPOUND row; counting the location here made the compound
    # loop resolve that compound through the protein route, where a literature alias
    # handed it EntB's P0ADI4 and identity admission then withheld the accession from the
    # grounded protein EntB too. A name the payload files as a compound, and as no
    # protein or complex, keeps its compound route; every other located name is
    # protein-like exactly as before.
    declared_compounds = {
        reference_key(str(row.get("name") or ""))
        for row in _safe_list(entities.get("compounds"))
        if isinstance(row, dict) and str(row.get("name") or "").strip()
    } - out
    for row in _safe_list(element_locations.get("protein_locations")):
        if isinstance(row, dict) and isinstance(row.get("protein"), str) and row.get("protein").strip():
            if reference_key(row["protein"]) not in declared_compounds:
                out.add(reference_key(row["protein"]))
    for reaction in _safe_list(processes.get("reactions")):
        if not isinstance(reaction, dict):
            continue
        for enzyme in _safe_list(reaction.get("enzymes")):
            if not isinstance(enzyme, dict):
                continue
            for key in ["protein", "protein_complex", "name"]:
                value = str(enzyme.get(key) or "").strip()
                if value:
                    out.add(reference_key(value))
                    break
    for transport in _safe_list(processes.get("transports")):
        if not isinstance(transport, dict):
            continue
        for transporter in _safe_list(transport.get("transporters")):
            if not isinstance(transporter, dict):
                continue
            for key in ["protein", "protein_complex", "name"]:
                value = str(transporter.get(key) or "").strip()
                if value:
                    out.add(reference_key(value))
                    break
    return {value for value in out if value}


def _enzyme_reaction_signatures(payload: Dict[str, Any]) -> Dict[str, Set[Tuple[Tuple[str, ...], Tuple[str, ...]]]]:
    """FX4: normalized enzyme name -> the chemistry (inputs, outputs) of every reaction it catalyses.

    A complex enzyme also credits its components, so a wrapper named after its protein
    (Stage 6) and the bare protein (Stage 2) read the same.
    """

    entities = _safe_dict(payload.get("entities"))
    components: Dict[str, List[str]] = {}
    for row in _safe_list(entities.get("protein_complexes")):
        if isinstance(row, dict) and str(row.get("name") or "").strip():
            components[_normalize_name(str(row["name"]))] = [
                _normalize_name(_component_name(component)) for component in _safe_list(row.get("components"))
            ]
    out: Dict[str, Set[Tuple[Tuple[str, ...], Tuple[str, ...]]]] = {}
    for reaction in _safe_list(_safe_dict(payload.get("processes")).get("reactions")):
        if not isinstance(reaction, dict):
            continue
        signature = tuple(
            tuple(sorted(_normalize_name(_participant_name(item)) for item in _safe_list(reaction.get(side))))
            for side in ("inputs", "outputs")
        )
        for enzyme in _safe_list(reaction.get("enzymes")):
            enzyme_row = _safe_dict(enzyme)
            enzyme_name = next(
                (str(enzyme_row.get(key) or "").strip() for key in ("protein", "protein_complex", "entity", "name") if str(enzyme_row.get(key) or "").strip()),
                "",
            )
            norm = _normalize_name(enzyme_name)
            for key in [norm, *components.get(norm, [])]:
                if key:
                    out.setdefault(key, set()).add(signature)  # type: ignore[arg-type]
    return out


def _foreign_enzyme_symbols(name: str, enzyme_reactions: Dict[str, Set[Any]]) -> Set[str]:
    """The payload's other enzymes whose reactions share none of ``name``'s (FX4).

    Empty unless ``name`` itself catalyses something: without its own reaction there is
    no function to compare, and nothing is set aside.
    """

    own = enzyme_reactions.get(_normalize_name(name)) or set()
    if not own:
        return set()
    return {other for other, reactions in enzyme_reactions.items() if other != _normalize_name(name) and reactions and not (reactions & own)}


def _participant_name(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("name") or item.get("entity") or item.get("compound") or "")
    return str(item or "")


def _strain_label(organism: str) -> str:
    match = re.search(r"\(strain ([^)]+)\)", str(organism or ""))
    return match.group(1).strip() if match else ""


def _borrowed_protein_identities(mapped: Dict[str, Any], taxon_memo: Dict[str, Any]) -> List[Dict[str, Any]]:
    """D-108 § 3: every identity a row ships from ANOTHER strain, with that strain.

    Read off what the rows actually ship after every pass of this mapping (admission, the
    fold, rule 3), so a withheld or moved accession is never flagged and a surviving one
    always is: the row's shipped UniProt, the verdict's judged record for it, and the
    scope its lookup ran under. A strain-level request answered by a record of another
    strain (the climbed tier, or FX5's identical sequence) is borrowed; a species- or
    subspecies-level request is answered inside the organism it names and is not.
    """

    records: List[Dict[str, Any]] = []
    entities = _safe_dict(mapped.get("entities"))
    rows = [("proteins", idx, row) for idx, row in enumerate(_safe_list(entities.get("proteins")))]
    # Repair round 1, B3: a compound row the compound loop resolved on the protein route.
    rows += [("compounds", idx, row) for idx, row in enumerate(_safe_list(entities.get("compounds")))]
    for bucket, idx, row in rows:
        meta = _safe_dict(_safe_dict(row).get("mapping_meta"))
        requested = str(_safe_dict(meta.get("query")).get("taxonomy_id") or "").strip()
        scope = _safe_dict(taxon_memo.get(requested)) if requested else {}
        accession = str(_safe_dict(row.get("mapped_ids")).get("uniprot") or "").strip() if scope else ""
        judged = _safe_dict(_safe_dict(meta.get("identity_verdict")).get("judged_candidate"))
        source_taxon = str(judged.get("taxonomy_id") or "").strip()
        if (
            len(_safe_list(scope.get("tiers"))) < 2  # a species/subspecies request borrows nothing
            or not _is_real_protein_identifier(accession)
            or meta.get("identity_status") != IDENTITY_VERIFIED
            or str(judged.get("accession") or judged.get("uniprot") or "").strip().casefold() != accession.casefold()
            or not source_taxon
            or source_taxon == requested
        ):
            continue
        source_organism = str(judged.get("organism") or "").strip()
        strain = _strain_label(source_organism)
        records.append(
            {
                "json_pointer": f"/entities/{bucket}/{idx}",
                "name": str(row.get("name") or ""),
                "uniprot": accession,
                "source_strain": strain,
                "source_organism": source_organism,
                "source_taxonomy_id": source_taxon,
                "requested_organism": str(scope.get("requested_name") or ""),
                "requested_taxonomy_id": requested,
                "bound_name": str(scope.get("bound_name") or ""),
                "bound_taxonomy_id": str(scope.get("bound_taxonomy_id") or ""),
                "bound_rank": str(scope.get("bound_rank") or ""),
                "route": str(judged.get("identity_route") or IDENTITY_ROUTE_SAME_SUBSPECIES_GENE),
                "flag": f"UniProt {accession}, from strain {strain}" if strain else f"UniProt {accession}, from {source_organism}",
            }
        )
    return records


_NAME_GATE_ORDER_STEP = "name_plausibility_gate"
_NAME_GATE_ISSUE = "implausible_name_match"

# Alias sources that cannot corroborate a match, because they *are* the guess.
# These are exactly the four ``source`` values _ai_protein_synonym_lookup can
# emit; that tier only runs after both UniProt and EuropePMC found nothing, and
# in run 2026-07-28_0919 it answered the query 'mcr genes' with the aliases
# 'methyl-coenzyme M reductase', 'mcrA', 'mcrB', 'mcrC', 'mcrD' -- an entirely
# different gene family. Each of those aliases then matched a real E. coli entry
# by gene symbol, so "the alias equals a gene name of the entry" is true and
# means nothing: it only proves the LLM invented a name that exists. Aliases that
# come from the entity's own name (parenthetical gene symbols, row fields) or
# from a literature co-mention ("ObiH (ObaG)") are genuine outside evidence and
# are still allowed to rescue a match.
_NAME_GATE_UNCORROBORATED_ALIAS_SOURCES = frozenset(
    {"gene_name", "synonym", "alternate_abbreviation", "ai_synonym"}
)


def _candidate_display_names(candidate: Any) -> List[str]:
    """Every name a resolver candidate offers for the molecule it identifies.

    ``short_name`` and the BioCyc mnemonic are included because PathBank keeps the
    community abbreviation there and nowhere else. Run 2026-07-28_0919 matched the
    entity 'UDP-GlcNAc' to PathBank compound 196 whose display name is "Uridine
    diphosphate-N-acetylglucosamine" -- they share no word -- but the same row
    carries short_name "UDP-GN" and biocyc "UDP-N-ACETYL-D-GLUCOSAMINE", both of
    which share 'udp'. Likewise 'Kdo' -> compound 57926 "3-deoxy-D-manno-2-
    octulosonate" is only recognisable through its biocyc id "KDO". Both of those
    are correct matches and the gate must not reject them.
    """
    row = _safe_dict(candidate)
    out: List[str] = []
    for key in ("protein_name", "name", "short_name", "resolved_name"):
        value = str(row.get(key) or "").strip()
        if value:
            out.append(value)
    biocyc = str(_safe_dict(row.get("mapped_ids")).get("biocyc") or "").strip()
    if biocyc:
        out.append(biocyc)
    return out


def _candidate_symbol_names(candidate: Any) -> List[str]:
    """Gene symbols a candidate carries (UniProt gene names, PathBank gene_name)."""
    row = _safe_dict(candidate)
    out: List[str] = []

    def add(value: Any) -> None:
        if isinstance(value, str) and value.strip():
            out.append(value.strip())
        elif isinstance(value, list):
            for item in value:
                add(item)

    for key in ("gene_name", "gene", "gene_names", "genes"):
        add(row.get(key))
    return out


def _candidate_matches_shipped_ids(candidate: Any, mapped_ids: Dict[str, Any], kind: str) -> bool:
    row = _safe_dict(candidate)
    ids = _safe_dict(mapped_ids)
    if kind == "protein":
        shipped = str(ids.get("uniprot") or "").strip().casefold()
        accession = str(row.get("accession") or row.get("uniprot") or "").strip().casefold()
        if shipped and accession:
            return shipped == accession
        shipped_pid = str(ids.get("pathbank_protein_id") or "").strip()
        candidate_pid = str(row.get("pathbank_protein_id") or "").strip()
        return bool(shipped_pid and candidate_pid and shipped_pid == candidate_pid)
    candidate_ids = _safe_dict(row.get("mapped_ids"))
    for key, value in ids.items():
        text = str(value or "").strip().casefold()
        other = str(candidate_ids.get(key) or "").strip().casefold()
        if text and other and text == other:
            return True
    shipped_cid = str(ids.get("pathbank_compound_id") or "").strip()
    candidate_cid = str(row.get("pathbank_compound_id") or "").strip()
    return bool(shipped_cid and candidate_cid and shipped_cid == candidate_cid)


def _candidate_for_shipped_ids(
    candidates: List[Any],
    mapped_ids: Dict[str, Any],
    kind: str,
) -> Optional[Dict[str, Any]]:
    """The candidate row that describes the identifier we are actually shipping.

    This is the whole point of the honesty half of the fix. In run 2026-07-28_0919
    the entity 'mcr genes' shipped UniProt P08235 while its mapping_meta reported
    resolved_name "Type IV methyl-directed restriction enzyme EcoKMcrA", which is
    P24200 -- a different protein. The audit trail described a match that was not
    the one in mapped_ids, so nobody reading the report could see that a human
    mineralocorticoid receptor had been attached to 10 E. coli reactions. Judging
    (and reporting) the candidate that carries the shipped accession removes that
    blind spot.
    """
    for candidate in _safe_list(candidates):
        if isinstance(candidate, dict) and _candidate_matches_shipped_ids(candidate, mapped_ids, kind):
            return candidate
    return None


def _is_pathbank_protein_identity(candidate: Any, source: str) -> bool:
    """True when the shipped protein identity is a curated PathBank protein row.

    This used to grant a blanket exemption from the name gate, on the argument
    that PathBank names a protein by what it does and stores the legacy gene
    symbol -- so 'LpxL' -> P0ACV0 "Lipid A biosynthesis lauroyl acyltransferase"
    (gene ``htrB``) shares no word with either field and is still correct.

    The argument is true and the exemption was still wrong, because it was
    applied *before* any other evidence was weighed and returned "nothing to
    judge" rather than "judged and passed". Under a fail-closed ladder those are
    the same value, so provenance alone was shipping accessions. What survives
    is the narrow, honest part: PathBank supplies no score, so a PathBank row
    may pass the score rung unscored -- after clearing name and species on its
    own evidence like everything else. Three matches of the LpxL shape now route
    to the Unknown-backed placeholder instead of shipping unverified.
    """
    row = _safe_dict(candidate)
    if _to_positive_int(row.get("pathbank_protein_id")):
        return True
    return not row and str(source or "").strip().casefold() == "db"


def _gene_symbol_family_match(left: str, right: str) -> bool:
    """True when two NORMALIZED symbols differ only by a trailing run of digits.

    A paper routinely names an enzyme by the gene-symbol *family stem* while the
    database row carries the numbered family member. The two strings share no
    meaningful token and are not equal, so neither the token rung nor the exact
    symbol rescue can see the identity that is plainly there.

    Fail-closed by construction:

    * one string must be the other plus a suffix that is **entirely digits**, so
      two different numbered members of the same family (neither a prefix of the
      other) never match;
    * the shorter string must end in a **letter**, so a stem that is itself
      already numbered cannot absorb another digit;
    * the shorter stem must be at least 3 characters, so a one- or two-letter
      fragment cannot claim a family.
    """
    if not left or not right or left == right:
        return False
    shorter, longer = (left, right) if len(left) < len(right) else (right, left)
    if len(shorter) < 3 or not shorter[-1].isalpha() or not longer.startswith(shorter):
        return False
    suffix = longer[len(shorter):]
    return bool(suffix) and suffix.isdigit()


def _name_gate_verdict(
    entity_name: str,
    *,
    candidates: List[Any],
    mapped_ids: Dict[str, Any],
    kind: str,
    organism: str = "",
    fallback_name: str = "",
    source: str = "",
) -> Dict[str, Any]:
    """Decide whether ``mapped_ids`` may be shipped as the identity of ``entity_name``.

    Verdicts are ``keep`` / ``reject`` / ``skip``. ``skip`` means "no evidence to
    judge on" (unmapped result, no candidate name anywhere) and always keeps the
    match: a gate that rejects on missing evidence is worse than the defect it is
    meant to fix.

    Three rescues exist for matches that are lexically unrecognisable yet
    genuinely correct, all taken from real payloads:

    * exact symbol identity -- 'YejM' resolves to UniProt "Inner membrane protein
      PbgA" (the protein was renamed); the entity name is exactly one of the
      entry's gene symbols, which is proof of identity even though the display
      names have nothing in common.
    * corroborated alias -- 'ObaG' resolves to "Threonine aldolase" via the
      literature alias 'ObiH', and 'ObiH' is exactly a gene symbol of that entry
      in the same organism (tests/test_map_ids.py::
      test_uniprot_mapping_uses_literature_alias_for_obag). The alias must not be
      generic and the organism must agree, which is what stops the same rescue
      from re-admitting 'mcr genes' -> P08235: its alias 'mcr' does equal the
      human gene symbol MCR, but P08235's organism is Homo sapiens while the
      entity's organism is Escherichia coli.
    * gene-symbol family identity (C-120) -- a paper names an enzyme by the
      gene-symbol family stem while the database row carries the numbered family
      member, so the display names share nothing and the exact-symbol rescue
      cannot fire either. Kept only when the two normalized symbols differ by a
      trailing run of digits (see :func:`_gene_symbol_family_match`) and the
      organisms agree; two different numbered members of one family are still
      refused, because neither is a prefix of the other.
    """
    gate: Dict[str, Any] = {
        "verdict": "skip",
        "reason": "no_mapped_ids",
        "entity_name": str(entity_name or ""),
        "kind": kind,
        "resolved_name": "",
        "identity": "",
    }
    ids = {key: value for key, value in _safe_dict(mapped_ids).items() if str(value or "").strip()}
    if not ids:
        return gate

    query_tokens = _name_gate_tokens(entity_name)
    if not query_tokens:
        gate["reason"] = "entity_name_has_no_meaningful_tokens"
        return gate

    candidate = _candidate_for_shipped_ids(candidates, ids, kind)
    # NO blanket exemption for PathBank rows. It used to return ``skip`` here,
    # which under a fail-closed ladder is indistinguishable from a pass and let
    # any curated row ship on provenance alone. A PathBank candidate now proves
    # itself the same way as any other -- shared name token, exact gene symbol,
    # or an audited alias. What it still gets is the *score* waiver in
    # verify_real_protein_identity, because PathBank supplies no score; that is
    # a missing field, not missing identity evidence.

    names: List[str] = []
    if candidate is not None:
        names.extend(_candidate_display_names(candidate))
    else:
        # No candidate row describes the shipped identifier, so the caller's own
        # resolved_name is the only description we have of what we are shipping.
        resolved = str(fallback_name or "").strip()
        if resolved:
            names.append(resolved)
    names = [value for value in names if value.strip()]
    if not names:
        gate["reason"] = "no_resolved_name"
        return gate

    accession = str(ids.get("uniprot") or "").strip()
    if kind == "protein" and accession:
        gate["identity"] = f"uniprot:{accession}"
    else:
        gate["identity"] = ", ".join(f"{key}:{value}" for key, value in sorted(ids.items()))
    gate["resolved_name"] = names[0]
    gate["compared_names"] = names[:6]

    for value in names:
        if _names_share_meaningful_token(entity_name, value):
            gate["verdict"] = "keep"
            gate["reason"] = "shared_meaningful_token"
            return gate

    symbols = _candidate_symbol_names(candidate) if candidate is not None else []
    normalized_entity = _normalize_name(entity_name)
    for symbol in symbols:
        if normalized_entity and normalized_entity == _normalize_name(symbol):
            gate["verdict"] = "keep"
            gate["reason"] = "exact_symbol_identity"
            gate["matched_symbol"] = symbol
            return gate

    # ORCH-797b (D-120 § 2): the name is one of UniProt's own protein names of the entry, or a
    # whole word of one ("Kir2.1" in "Inward rectifier K(+) channel Kir2.1"), same species.
    # Never for a family name: a family does not become one of its members.
    if (
        kind == "protein"
        and candidate is not None
        and not is_family_or_complex_term(entity_name)
        and _name_in_protein_names(entity_name, _safe_dict(candidate).get("protein_names"))
        and (not organism or _candidate_species_verdict(candidate, organism) == "ok")
    ):
        gate["verdict"] = "keep"
        gate["reason"] = "uniprot_protein_name_identity"
        return gate

    # C-120 -- gene-symbol family identity. Sits beside the exact-symbol rescue,
    # changes no other rung, threshold or ordering, and carries the same organism
    # guard the alias rescue uses. Multiplicity stays fail-closed downstream: if
    # this admits two candidates with different accessions,
    # _resolve_ambiguous_protein_candidates still refuses the pair.
    if kind == "protein" and normalized_entity:
        candidate_row = _safe_dict(candidate)
        candidate_organism = str(candidate_row.get("organism") or "").strip()
        organism_agrees = True
        if organism and candidate_organism:
            organism_agrees = _uniprot_organism_matches(candidate_row, organism)
        if organism_agrees:
            for symbol in symbols:
                if _gene_symbol_family_match(normalized_entity, _normalize_name(symbol)):
                    gate["verdict"] = "keep"
                    gate["reason"] = "gene_symbol_family_identity"
                    gate["matched_symbol"] = symbol
                    return gate

    alias = str(_safe_dict(candidate).get("matched_alias") or "").strip()
    alias_source = str(_safe_dict(candidate).get("alias_source") or "").strip().casefold()
    if (
        alias
        and not _is_generic_query_name(alias)
        and alias_source not in _NAME_GATE_UNCORROBORATED_ALIAS_SOURCES
    ):
        organism_agrees = True
        candidate_organism = str(_safe_dict(candidate).get("organism") or "").strip()
        if organism and candidate_organism:
            organism_agrees = _uniprot_organism_matches(_safe_dict(candidate), organism)
        alias_norm = _normalize_name(alias)
        corroborated = any(alias_norm == _normalize_name(value) for value in list(symbols) + names)
        if organism_agrees and corroborated:
            gate["verdict"] = "keep"
            gate["reason"] = "alias_corroborated_by_identity"
            gate["matched_alias"] = alias
            return gate

    # ORCH-803 -- the paper itself defines the two names as one abbreviation pair
    # ("deoxyuridine monophosphate (dUMP)" against PathBank's "dUMP"), in either direction.
    # Last, so it only ever turns a reject into a keep; only the paper of THIS run, and only
    # when its Stage 1 pooled (stage_one_ensemble.paper_defined_pair). Not for proteins.
    if kind != "protein":
        from t2pw.pipeline.paper_lexicon import spelling_key  # function-local: layering
        from t2pw.pipeline.stage_one_ensemble import paper_defined_pair

        # Review F1: a record matched through the paper's SHORT form must carry it as its own
        # primary name (PathBank 1087 is named "dUMP"); a short_name or BioCyc mnemonic that
        # merely equals "PA" does not make the record the paper's phosphatidic acid.
        primary = str(_safe_dict(candidate).get("name") or "").strip() if candidate is not None else names[0]
        for value in names:
            pair = paper_defined_pair(entity_name, value)
            if pair and spelling_key(value) == spelling_key(pair[0]) and value != primary:
                continue
            if pair:
                gate["verdict"] = "keep"
                gate["reason"] = "paper_abbreviation_identity"
                gate["paper_pair"] = [pair[0], pair[1]]
                return gate

    gate["verdict"] = "reject"
    gate["reason"] = "no_shared_meaningful_token"
    return gate


def _novel_result_from_name_gate(result: Dict[str, Any], *, kind: str, gate: Dict[str, Any]) -> Dict[str, Any]:
    """Turn a name-gate rejection into the resolver's existing ``novel`` shape.

    Deliberately reuses the exact reason/chosen_rule/resolution triple that
    PathBankDbResolver.map_compound_row and map_protein_by_name_species already
    emit for "the databases have never heard of this", because that path is
    already wired end to end: in the same run, 'phosphorylated PhoP' and
    'pmrHFIJKLM operon' resolved as novel compounds and exported cleanly. No new
    resolution state is invented.

    ``candidates`` is emptied on purpose. Both _promote_cached_uniprot_result and
    the ambiguous-first-candidate branch of map_payload mine that list to promote
    an accession back to "mapped"; leaving the rejected candidate there would let
    the identifier we just refused walk straight back in on the next pass. The
    rows are preserved under ``rejected_candidates`` instead, which nothing
    promotes but map_payload still reads when it has to decide whether an
    identifier an earlier pass already wrote onto the entity row must be pulled
    back out.
    """
    novel: Dict[str, Any] = {
        "status": "unmapped",
        "reason": "novel_protein" if kind == "protein" else "novel_compound",
        "provider": str(result.get("provider") or ("UniProt" if kind == "protein" else "PathBankDB")),
        "source": str(result.get("source") or ""),
        "confidence": 0.0,
        "chosen_rule": "novel_protein" if kind == "protein" else "novel_compound",
        "candidates": [],
        "name_gate": gate,
        "rejected_mapped_ids": _safe_dict(result.get("mapped_ids")),
        "rejected_chosen_rule": str(result.get("chosen_rule") or ""),
        "rejected_candidates": [
            candidate for candidate in _safe_list(result.get("candidates")) if isinstance(candidate, dict)
        ][:8],
    }
    for key in ("query", "queries_tried", "literature_aliases"):
        if result.get(key):
            novel[key] = result.get(key)
    return _with_resolution(novel, "novel", issue=_NAME_GATE_ISSUE, order_step=_NAME_GATE_ORDER_STEP)


# ── the real-protein-identity ladder ────────────────────────────────────────
#
# One authority for "may this identifier be shipped as the identity of this
# entity?". Every route that can write a real accession onto a protein row goes
# through it: the DB resolver, the UniProt API resolver, a cache hit, an
# identifier an earlier mapping pass already wrote, the second pass's
# promotion-from-row-metadata, the Phase-2 API fallback, and the ambiguous
# candidate list. Failing it is not an error -- it routes a legitimate actor to
# the Unknown-backed functional complex instead, which is the whole point: a
# real enzyme without a verified accession still ships, honestly labelled.

#: Below this, a *scored* candidate is not a verified identity. Calibrated
#: against the resolver's own scale: ``_score_compound_candidate`` and the
#: UniProt ladder emit 1.0 for an exact name/accession hit and drop into the low
#: 0.3-0.5 band for a partial token overlap.
_REAL_PROTEIN_MIN_SCORE = 0.5
#: How far the winner must beat the runner-up before "the top candidate" is an
#: answer rather than a coin flip. Two candidates inside this band are ambiguous.
_REAL_PROTEIN_MIN_MARGIN = 0.1
_REAL_PROTEIN_ID_SENTINELS = frozenset({"", "unknown", "n/a", "na", "none", "null", "-"})
#: The ladder fails closed. This is what it returns when there is nothing to
#: judge on -- no candidate row for the shipped accession, no organism on either
#: side, no resolved name, no score outside a curated PathBank row. It is not a
#: refutation, and the caller must route it to the Unknown-backed placeholder
#: rather than dropping the actor: "we cannot confirm this" and "this is wrong"
#: have the same effect on the identifier and opposite effects on the biology.
_IDENTITY_EVIDENCE_MISSING = "identity_evidence_missing"


def _is_real_protein_identifier(value: Any) -> bool:
    """Whether a value is a usable accession rather than a sentinel."""

    text = str(value or "").strip()
    return bool(text) and text.casefold() not in _REAL_PROTEIN_ID_SENTINELS


def _real_protein_ids(mapped_ids: Dict[str, Any]) -> Dict[str, str]:
    ids = _safe_dict(mapped_ids)
    out: Dict[str, str] = {}
    for key in ("uniprot", "drugbank"):
        if _is_real_protein_identifier(ids.get(key)):
            out[key] = str(ids[key]).strip()
    if _to_positive_int(ids.get("pathbank_protein_id")):
        out["pathbank_protein_id"] = str(_to_positive_int(ids.get("pathbank_protein_id")))
    return out


def _candidate_is_protein_shaped(candidate: Any) -> bool:
    """Entity-type compatibility: does this candidate row describe a protein?

    A candidate with no protein-side field at all (no accession, no gene, no
    pathbank_protein_id, no protein_name) is a compound row that reached the
    protein route -- the 'PhoP' -> PathBank compound 721 "NAD" shape.
    """

    row = _safe_dict(candidate)
    if not row:
        # No candidate row to judge; the identifier itself is the only evidence.
        return True
    for key in ("accession", "uniprot", "uniprot_id", "protein_name", "gene_name", "gene", "gene_names"):
        if str(row.get(key) or "").strip() or _safe_list(row.get(key)):
            return True
    if _to_positive_int(row.get("pathbank_protein_id")):
        return True
    # Positively compound-shaped rows are rejected; an unrecognised shape is not.
    return not any(
        str(row.get(key) or "").strip()
        for key in ("pathbank_compound_id", "chebi", "kegg", "hmdb", "pubchem", "cas")
    )


def _is_genus_level_scope(organism: str) -> bool:
    """True when the requested organism names a genus rather than a species.

    A single meaningful token ("Escherichia", "Bacillus") is a genus-level
    request. A binomial is not, and neither is a strain-qualified name.
    """

    tokens = [token for token in _normalize_name(organism).split(" ") if token]
    return len(tokens) == 1


def _candidate_species_verdict(candidate: Any, organism: str) -> str:
    """Species/taxon compatibility: ``ok`` / ``genus_level`` / ``mismatch`` / ``unknown``.

    ``ok`` requires affirmative agreement:

    * the same NCBI taxonomy id, or
    * the same normalized binomial, or
    * strain / subspecies qualification of that binomial -- UniProt writes
      "Escherichia coli K-12" where the payload says "Escherichia coli", and
      the qualified name must extend the requested one *at a word boundary*.

    ``genus_level`` is returned only when the caller asked for a genus and the
    candidate sits in it. It is a weaker relation than ``ok`` and is recorded as
    such, because "same genus" once accepted *Escherichia coli* for
    *Escherichia fergusonii* -- two different organisms whose proteins are not
    interchangeable.

    ``unknown`` means one side is silent. It is no longer a pass: an identity
    with no species evidence is unverified and routes to the placeholder, which
    is the honest outcome for "we cannot tell".
    """

    row = _safe_dict(candidate)
    requested = _canonical_name(organism)
    if not requested:
        return "unknown"
    declared = _canonical_name(str(row.get("organism") or row.get("species") or ""))
    requested_taxon = str(row.get("requested_taxonomy_id") or "").strip()
    declared_taxon = str(row.get("taxonomy_id") or row.get("taxon_id") or "").strip()
    if requested_taxon and declared_taxon:
        return "ok" if requested_taxon == declared_taxon else "mismatch"
    if not declared:
        return "unknown"
    requested_norm = _normalize_name(requested)
    declared_norm = _normalize_name(declared)
    if not requested_norm or not declared_norm:
        return "unknown"
    if requested_norm == declared_norm:
        return "ok"
    if _is_genus_level_scope(requested):
        # "Escherichia" was asked for; "Escherichia coli" answers it, but the
        # relation is genus-level and the record must not call it exact.
        return "genus_level" if declared_norm.startswith(f"{requested_norm} ") else "mismatch"
    # Strain / subspecies qualification, at a word boundary so that
    # "Escherichia coli" never matches "Escherichia colicinogenes".
    if declared_norm.startswith(f"{requested_norm} ") or requested_norm.startswith(f"{declared_norm} "):
        return "ok"
    return "mismatch"


def _candidate_gene_symbols(candidate: Any) -> Set[str]:
    """Normalized gene symbols a candidate row carries, as a set."""

    return {
        norm
        for norm in (_normalize_name(symbol) for symbol in _candidate_symbol_names(candidate))
        if norm
    }


def _candidate_primary_gene_symbols(candidate: Any) -> Set[str]:
    """Normalized PRIMARY gene symbols of a candidate row.

    ``_extract_uniprot_candidates`` stamps ``primary_gene_names`` for exactly
    this reason -- its ``gene_names`` is ``sorted(set(...))`` and no longer says
    which symbol UniProt listed as the gene's own name. For a row from any other
    provider, "primary" is the first symbol the row declares, which is the same
    convention PathBank's single ``gene_name`` already follows.
    """

    row = _safe_dict(candidate)
    declared = [
        value
        for value in _safe_list(row.get("primary_gene_names"))
        if isinstance(value, str) and value.strip()
    ]
    if not declared:
        symbols = _candidate_symbol_names(candidate)
        declared = symbols[:1]
    return {norm for norm in (_normalize_name(value) for value in declared) if norm}


def _same_gene_record_in_species(judged: Any, other: Any, organism: str) -> bool:
    """ORCH-793 (D-119 s2): two curated records of ONE gene in the pathway species.

    *E. coli* Fur is P0A9A9 (K-12), P0A9B0 (CFT073) and P0A9B1 (O157:H7): all reviewed, one
    primary gene ``fur``, one protein name, each a strain of the requested species (with
    unreviewed strain records such as B7MFV0 beside them). Asked for "Fur" in *Escherichia
    coli*, they are one answer, not rivals. Required: review status as below, a shared PRIMARY
    gene symbol, the same recommended protein name, and both ``ok`` (never
    ``genus_level``) against the requested organism -- so nothing crosses a species boundary.
    The caller only asks when the paper's name is that primary gene name.
    """

    a, b = _safe_dict(judged), _safe_dict(other)
    # The judged record is curated; the other is curated or uncurated (the same Swiss-Prot
    # superset direction _is_same_protein_record_duplicate allows). Silence on review status
    # licenses nothing, and two uncurated records never collapse.
    if a.get("reviewed") is not True or b.get("reviewed") not in (True, False):
        return False
    if not (_candidate_primary_gene_symbols(a) & _candidate_primary_gene_symbols(b)):
        return False
    name_a = _normalize_name(str(a.get("protein_name") or a.get("name") or ""))
    if not name_a or name_a != _normalize_name(str(b.get("protein_name") or b.get("name") or "")):
        return False
    # Two STRAINS: one organism written twice is two claims to one protein, which the
    # ladder keeps refusing (test_c122 EnzX, WDG1); this is never that case.
    org_a = _normalize_name(str(a.get("organism") or a.get("species") or ""))
    if not org_a or org_a == _normalize_name(str(b.get("organism") or b.get("species") or "")):
        return False
    return _candidate_species_verdict(a, organism) == "ok" and _candidate_species_verdict(b, organism) == "ok"


def _is_same_protein_record_duplicate(judged: Any, other: Any) -> bool:
    """Whether ``other`` is a redundant UniProt RECORD of the protein ``judged`` names.

    UniProt stores one gene in one organism more than once: a curated
    Swiss-Prot entry plus one or more unreviewed TrEMBL entries carrying the same
    gene. Query ``OPCL1`` in *Arabidopsis thaliana* and it answers with Q84P21
    (reviewed), F4HST9 and A0A1P8AUM2 (both unreviewed) -- three accessions, one
    protein. Counted as three independent candidates they drive the rung-6 margin
    to 0.03 and a REVIEWED identity is thrown out as ambiguous. ORCH-725 measured
    12 such "margin rejects of reviewed entries".

    FOUR conditions, all required. The first two are what keeps this from being a
    "highest score wins" adjudicator wearing a different hat:

    1. **The Swiss-Prot superset relation.** ``judged`` must be
       ``reviewed is True`` and ``other`` must be ``reviewed is False``. Only the
       curated record may absorb an uncurated one, and only ever in that
       direction. Two records that are BOTH curated are two curated claims and
       the ladder must refuse both; two records that are both uncurated -- or a
       pair that never declared review status at all -- assert nothing that lets
       one stand in for the other. This is the condition that keeps
       ``tests/test_rag_typed_resolution_integrity.py``'s EnzX pair (P12345 and
       Q99999, both claiming to BE EnzX in *Pseudomonas putida*, 0.02 apart,
       neither reviewed) refused, which it must be: that fixture exists to pin
       the case "a 'highest score wins' adjudicator would have resolved, wrongly
       and confidently."

    2. **A shared PRIMARY gene symbol.** The two symbol sets must intersect AND
       the intersection must contain a *primary* symbol of at least one side.
       A shared symbol alone is not enough, because ``gene_names`` is built from
       UniProt gene SYNONYMS as well as gene names: ORMDL1 and ORMDL2 both carry
       the family synonym "ORMDL" and are different proteins. Requiring a primary
       symbol in the intersection is what separates "the same gene under two
       accessions" from "two genes of one family". The subset rule considered
       instead -- collapsed symbols must be a subset of the judged row's -- was
       rejected on evidence: on the live OPCL1 records F4HST9 carries the
       submission name "OPC-8:0 CoA ligase1" as a gene synonym and Q84P21 does
       not, so subset is false for the very case this exists to fix.
       An empty symbol list on either side is silence, not agreement.

    3. **The same organism**, decided by the existing
       :func:`_candidate_species_verdict` and only on its strongest verdict.
       ``genus_level`` and ``unknown`` are refused: "same genus" once accepted
       *Escherichia coli* for *Escherichia fergusonii*.

    4. **No disagreeing taxon ids.** When both rows carry an NCBI taxon id and
       the ids differ, the collapse is vetoed even if the organism strings read
       alike. This can only ever keep two rows apart.

    This narrows what counts as a *rival*. It never admits a candidate, never
    reaches across organisms, and never touches a threshold.
    """

    judged_row = _safe_dict(judged)
    other_row = _safe_dict(other)

    # 1. Swiss-Prot superset. ``is True`` / ``is False`` on purpose: a row that
    #    never declared its review status is not an uncurated duplicate, it is a
    #    row that said nothing, and silence may not license a collapse.
    if judged_row.get("reviewed") is not True or other_row.get("reviewed") is not False:
        return False

    judged_symbols = _candidate_gene_symbols(judged)
    other_symbols = _candidate_gene_symbols(other)
    shared = judged_symbols & other_symbols
    if not shared:
        return False

    # 2. The shared symbol has to be a primary one somewhere, not a family
    #    synonym both paralogs happen to list.
    if not (shared & (_candidate_primary_gene_symbols(judged) | _candidate_primary_gene_symbols(other))):
        return False

    # 3. Same organism, on the strongest verdict only.
    judged_organism = _canonical_name(
        str(judged_row.get("organism") or judged_row.get("species") or "")
    )
    if not judged_organism:
        return False
    if _candidate_species_verdict(other, judged_organism) != "ok":
        return False

    # 4. Taxon ids, when both sides carry one, must agree.
    judged_taxon = str(judged_row.get("taxonomy_id") or judged_row.get("taxon_id") or "").strip()
    other_taxon = str(other_row.get("taxonomy_id") or other_row.get("taxon_id") or "").strip()
    if judged_taxon and other_taxon and judged_taxon != other_taxon:
        return False
    return True


def _candidate_identifies_result_choice(candidate: Any, result: Dict[str, Any]) -> bool:
    """Whether ``result``'s own ``mapped_ids`` name this exact candidate.

    Result-level ``confidence`` describes the accession the resolver *chose*
    this pass. When the row is shipping a different accession -- which is the
    normal case on the second mapping pass, since ``_merge_mapped_ids`` keeps
    whatever arrived first -- that confidence belongs to somebody else and
    reading it would let a weak identity borrow a strong one's score.
    """

    chosen = _safe_dict(result).get("mapped_ids")
    if not isinstance(chosen, dict) or not chosen:
        return False
    return _candidate_matches_shipped_ids(candidate, chosen, "protein")


def _candidate_score(candidate: Any, result: Dict[str, Any]) -> float:
    """Score for the shipped identity, or -1.0 when it has none of its own.

    Candidate-local first, always. The result-level confidence is consulted only
    when the result's own ``mapped_ids`` identify this same candidate.
    """

    values: List[float] = []
    row = _safe_dict(candidate)
    for key in ("score", "confidence"):
        raw = row.get(key)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            values.append(float(raw))
    if row and _candidate_identifies_result_choice(row, result):
        raw = _safe_dict(result).get("confidence")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            values.append(float(raw))
    positive = [value for value in values if value > 0.0]
    return max(positive) if positive else -1.0


def verify_real_protein_identity(
    entity_name: str,
    *,
    candidates: List[Any],
    mapped_ids: Dict[str, Any],
    organism: str = "",
    source: str = "",
    resolved_name: str = "",
    result: Optional[Dict[str, Any]] = None,
    evidence_source: Any = None,
) -> Dict[str, Any]:
    """Decide whether ``mapped_ids`` is a *verified real* identity for ``entity_name``.

    **The ladder fails closed**: every rung must pass *affirmatively*. Missing
    evidence is not a pass, and it is not a rejection either -- it returns
    :data:`_IDENTITY_EVIDENCE_MISSING`, and the caller routes the actor to the
    Unknown-backed functional complex. The export keeps the biology; what it
    loses is the false claim that the accession was confirmed.

    ``verification_status`` (D-003) says *why* an unverified verdict is
    unverified, in three states that must never be collapsed into one another:
    ``rejected`` (a rung refuted it), ``unavailable`` (a lookup could not be
    completed) and ``not_evaluated`` (nothing was looked up, or the ladder had
    nothing to judge on). A dead network reads as ``unavailable``; it may not
    read as "this accession is false".

    ``evidence_source`` hydrates rung 2 and nothing else. When the candidate
    pool holds no row describing the shipped accession, the bounded cached
    source (:mod:`t2pw.mapping.uniprot_evidence`) is asked for one before the
    ladder gives up. **Rungs 3-6 are unchanged and judge the hydrated row
    exactly as they judge a resolver row** -- this supplies evidence to the
    gates, it does not relax them, and an accession with no record still fails.

    The rungs, in order, each recorded in ``checks``:

    1. ``identifier_resolution`` -- a non-sentinel UniProt/DrugBank/PathBank id.
    2. ``entity_type`` -- the entity name is not one the compound rules own
       (``coenzyme A``), a candidate row describing the *shipped* identifier
       exists (from the pool, or hydrated by ``evidence_source``), and it is
       protein-shaped.
    3. ``species`` -- ``ok`` (same taxon id, same binomial, or a strain
       qualification of it) or ``genus_level`` when the request was genus-level.
       ``unknown`` is missing evidence.
    4. ``name`` -- :func:`_name_gate_verdict` must return ``keep``: canonical
       name, recognised/audited alias, or exact gene/locus symbol. A ``skip``
       verdict means the gate had nothing to judge on, which is missing
       evidence.
    5. ``score`` -- at least :data:`_REAL_PROTEIN_MIN_SCORE`. Only a curated
       PathBank row may be unscored, because that provider supplies no score;
       it has already had to pass name and species on its own evidence.
    6. ``margin`` -- at least :data:`_REAL_PROTEIN_MIN_MARGIN` over the best
       rival candidate that also passed 2-4 and names a *different* accession.
       Further UniProt *records of the same protein* -- same gene symbol, same
       organism -- are not rivals and are excluded from the margin, listed in
       ``collapsed_duplicate_accessions``. See
       :func:`_is_same_protein_record_duplicate`.
    """

    # Imported at call time on purpose. This function and
    # _enforce_shipped_identity_names are the only surface of map_ids.py this
    # change owns, so the diff stays inside them; and uniprot_evidence defers
    # its own enrich_entities import because enrich_entities imports HttpClient
    # from this module (`enrich_entities.py:125`), which a module-level import
    # chain would close into a cycle.
    from t2pw.mapping.uniprot_evidence import evidence_candidate, identity_evidence_for
    from t2pw.pipeline.entity_identity import (
        VERIFICATION_NOT_EVALUATED,
        VERIFICATION_REJECTED,
        VERIFICATION_VERIFIED,
    )

    payload_result = _safe_dict(result)
    verdict: Dict[str, Any] = {
        "verified": False,
        "reason": "",
        "entity_name": str(entity_name or ""),
        "organism": str(organism or ""),
        "checks": {},
        "score": -1.0,
        "margin": -1.0,
        # Starts at "nothing established". Only a rung that actually refutes the
        # identity narrows it to ``rejected``; an absent record leaves it at
        # ``not_evaluated`` and a failed lookup sets ``unavailable``.
        "verification_status": VERIFICATION_NOT_EVALUATED,
    }
    checks: Dict[str, Any] = verdict["checks"]

    real_ids = _real_protein_ids(mapped_ids)
    checks["identifier_resolution"] = "ok" if real_ids else "no_real_identifier"
    if not real_ids:
        # There is no claim here to refute -- nothing was submitted.
        verdict["reason"] = "no_real_identifier"
        return verdict
    verdict["identity"] = ", ".join(f"{key}:{value}" for key, value in sorted(real_ids.items()))

    blocked_rule = compound_name_block_rule(entity_name)
    if blocked_rule:
        checks["entity_type"] = f"entity_name_is_a_compound:{blocked_rule}"
        verdict["reason"] = "entity_type_incompatible"
        verdict["verification_status"] = VERIFICATION_REJECTED
        return verdict

    candidate = _candidate_for_shipped_ids(candidates, _safe_dict(mapped_ids), "protein")
    # INSTRUMENTATION ONLY -- decides nothing, and every rung below reads the
    # same values it did before.
    #
    # The audit trail could not explain its own rejections. Of the 24
    # ``identity_evidence_missing`` protein rows in run 2026-08-02_2130, 21 carry
    # an empty ``rejected_candidates``: ``map_payload`` maps more than once, and
    # the second pass finds ``meta["candidates"]`` already emptied by the first
    # (``:5350``), so the row the ladder actually judged is not retained
    # anywhere. Recording it on the VERDICT rather than at each enforcement site
    # is what makes it survive -- the verdict is already copied to both, by
    # ``_novel_result_from_identity_verdict`` and by the row-level sweep, so the
    # two cannot drift apart.
    #
    # Both the judged row and the list are kept. One row is enough to replay
    # rungs 3 and 5, but rung 4 takes the whole ``candidates`` list and rung 6
    # scans it for rivals -- replaying either from a single row would find no
    # competitor, pass the margin check for free, and overstate how many rows a
    # species fix would actually rescue.
    verdict["judged_candidate"] = _safe_dict(candidate) if candidate is not None else {}
    verdict["judged_candidates"] = [
        row for row in _safe_list(candidates) if isinstance(row, dict)
    ][:8]
    if candidate is None:
        # Nothing in the pool describes the accession we are about to ship. That
        # is the ``Fur`` -> P0A9A9 shape of runs_verify/2026-08-04_1306: a
        # CORRECT accession, judged against ten iron-sulfur proteins that were
        # not it, discarded for want of a row that could speak to it.
        #
        # So fetch one first (D-003), from a bounded, cached, pre-freeze source.
        # It hands back a candidate and decides nothing: every rung below reads
        # the hydrated row exactly as it reads a resolver row, and a row that
        # names another organism or another molecule is refused there as before.
        evidence = identity_evidence_for(
            real_ids.get("uniprot") or real_ids.get("drugbank") or "",
            organism=organism,
            source=evidence_source,
        )
        verdict["identity_evidence"] = {
            key: value for key, value in evidence.items() if key != "candidate"
        }
        candidate = evidence_candidate(evidence)
    if candidate is None:
        # Still nothing. Fail closed, as before: "no evidence" is not a pass.
        # The caller routes this to the Unknown-backed placeholder, so the actor
        # still exports; what it may not do is claim a real mapping. The status
        # is whatever the lookup reported -- ``unavailable`` or
        # ``not_evaluated`` -- and it is never ``rejected``, because a pool that
        # said nothing and a lookup that could not answer have refuted nothing.
        checks["candidate_evidence"] = "no_candidate_describes_the_shipped_identifier"
        verdict["verification_status"] = str(
            _safe_dict(verdict.get("identity_evidence")).get("status") or VERIFICATION_NOT_EVALUATED
        )
        verdict["reason"] = _IDENTITY_EVIDENCE_MISSING
        return verdict
    if "identity_evidence" in verdict:
        checks["candidate_evidence"] = "identity_evidence_candidate"
        verdict["identity_evidence_candidate"] = deepcopy(candidate)
        verdict["judged_candidate"] = deepcopy(candidate)
        # Rung 4 re-finds the row carrying the shipped accession from the whole
        # list, and rung 6 scans the same list for rivals, so the hydrated row
        # has to be in it. Prepended to a LOCAL list: the caller's ``candidates``
        # is the resolver's own object and is not ours to grow.
        candidates = [candidate] + [row for row in _safe_list(candidates) if isinstance(row, dict)]
        verdict["judged_candidates"] = [deepcopy(candidate)] + verdict["judged_candidates"][:7]
    else:
        checks["candidate_evidence"] = "ok"
    is_pathbank_row = _to_positive_int(_safe_dict(candidate).get("pathbank_protein_id")) is not None

    if not _candidate_is_protein_shaped(candidate):
        checks["entity_type"] = "candidate_is_not_protein_shaped"
        verdict["reason"] = "entity_type_incompatible"
        verdict["verification_status"] = VERIFICATION_REJECTED
        return verdict
    checks["entity_type"] = "ok"

    species = _candidate_species_verdict(candidate, organism)
    checks["species"] = species
    if species == "mismatch":
        verdict["reason"] = "species_mismatch"
        verdict["verification_status"] = VERIFICATION_REJECTED
        return verdict
    if species == "unknown":
        # One side is silent about the organism. A protein identity that cannot
        # be tied to a taxon is not verified, whichever side the silence is on.
        verdict["reason"] = _IDENTITY_EVIDENCE_MISSING
        return verdict
    verdict["species_compatibility"] = species

    gate = _name_gate_verdict(
        entity_name,
        candidates=candidates,
        mapped_ids=_safe_dict(mapped_ids),
        kind="protein",
        organism=organism,
        fallback_name=resolved_name,
        source=source,
    )
    verdict["name_gate"] = gate
    checks["name"] = str(gate.get("verdict") or "")
    if gate.get("verdict") == "reject":
        verdict["reason"] = _NAME_GATE_ISSUE
        verdict["verification_status"] = VERIFICATION_REJECTED
        return verdict
    if gate.get("verdict") != "keep":
        # ``skip`` means the gate found nothing to judge on -- no resolved name,
        # no comparable tokens. Affirmative name evidence is required, so this
        # is missing evidence rather than a refutation.
        checks["name"] = f"skip:{gate.get('reason') or 'no_name_evidence'}"
        verdict["reason"] = _IDENTITY_EVIDENCE_MISSING
        return verdict

    score = _candidate_score(candidate, payload_result)
    verdict["score"] = score
    if score < 0.0:
        # Unscored is tolerated only for a curated PathBank row, whose provider
        # supplies no score at all -- and it has already had to pass name and
        # species on its own evidence to get here.
        if not is_pathbank_row:
            checks["score"] = "unscored_non_pathbank_candidate"
            verdict["reason"] = _IDENTITY_EVIDENCE_MISSING
            return verdict
        checks["score"] = "skipped_unscored_pathbank_row"
    elif score < _REAL_PROTEIN_MIN_SCORE:
        checks["score"] = f"below_minimum:{score:.2f}<{_REAL_PROTEIN_MIN_SCORE}"
        verdict["reason"] = "score_below_minimum"
        verdict["verification_status"] = VERIFICATION_REJECTED
        return verdict
    else:
        checks["score"] = "ok"

    rivals: List[Tuple[float, str]] = []
    entity_norm = _normalize_name(entity_name)
    judged_names_primary_gene = bool(entity_norm) and entity_norm in _candidate_primary_gene_symbols(candidate)
    #: Rows set aside as further UniProt records of the protein the judged
    #: candidate already names -- same gene symbol, same organism. Recorded, not
    #: discarded: the reader of a verdict must be able to see which accessions
    #: were collapsed and therefore why the margin is what it is.
    collapsed_duplicates: List[str] = []
    shipped_accession = str(real_ids.get("uniprot") or real_ids.get("drugbank") or "").casefold()
    for other in _safe_list(candidates):
        if not isinstance(other, dict) or other is candidate:
            continue
        accession = str(other.get("accession") or other.get("uniprot") or "").strip().casefold()
        if not accession or (shipped_accession and accession == shipped_accession):
            continue
        if not _candidate_is_protein_shaped(other):
            continue
        if _candidate_species_verdict(other, organism) == "mismatch":
            continue
        if not any(
            _names_share_meaningful_token(entity_name, value) for value in _candidate_display_names(other)
        ) and not any(
            _normalize_name(entity_name) == _normalize_name(symbol)
            for symbol in _candidate_symbol_names(other)
        ) and not _name_in_protein_names(entity_name, other.get("protein_names")):
            continue
        if _is_same_protein_record_duplicate(candidate, other):
            # One gene, one organism, several accessions. Not a biological
            # rival, so it may not contest the margin -- see
            # _is_same_protein_record_duplicate for what "same record" requires.
            collapsed_duplicates.append(accession)
            continue
        if (
            judged_names_primary_gene
            and entity_norm in _candidate_primary_gene_symbols(other)
            and _same_gene_record_in_species(candidate, other, organism)
        ):
            # ORCH-793 (D-119 s2). The paper's name is the PRIMARY gene name of both, and they
            # are curated strain records of that one gene in the pathway species (Fur).
            # Deliberately NOT done: letting a primary gene name outrank another entry's
            # synonym. It recovers PIF1 (vs CLF's synonym) but on wnt_ca hands NARF to
            # Q9UHQ1 (nuclear prelamin A recognition factor) over RNF138, whose synonym NARF
            # the paper means (ORCH-793-RESULT.md, dead ends).
            collapsed_duplicates.append(accession)
            continue
        rivals.append((_candidate_score(other, {}), accession))

    if collapsed_duplicates:
        verdict["collapsed_duplicate_accessions"] = sorted(set(collapsed_duplicates))[:8]

    if rivals:
        best_rival = max(score_value for score_value, _ in rivals)
        margin = (score if score >= 0.0 else 0.0) - (best_rival if best_rival >= 0.0 else 0.0)
        verdict["margin"] = margin
        verdict["competing_accessions"] = sorted({accession for _, accession in rivals})[:8]
        if margin < _REAL_PROTEIN_MIN_MARGIN:
            checks["margin"] = f"insufficient:{margin:.2f}<{_REAL_PROTEIN_MIN_MARGIN}"
            verdict["reason"] = "ambiguous_insufficient_margin"
            verdict["verification_status"] = VERIFICATION_REJECTED
            return verdict
        checks["margin"] = "ok"
    else:
        checks["margin"] = "no_competing_candidate"

    verdict["verified"] = True
    verdict["reason"] = "verified_real_protein"
    verdict["verification_status"] = VERIFICATION_VERIFIED
    return verdict


#: Widest evidence excerpt copied into mapping_meta. ``enzyme_cues`` measures
#: the genuine model-emitted evidence sentences of the reference runs at 22-157
#: characters, with the next value up at 4,636 -- a retrieved corpus, not a
#: sentence. 200 clears the longest real sentence and truncates every blob, so a
#: placeholder's metadata stays readable instead of carrying a paper inside it.
_EVIDENCE_EXCERPT_CHARS = 200


def _bounded_evidence_digest(value: Any) -> Dict[str, Any]:
    """A citable, bounded stand-in for evidence the actor already carries.

    The full text is never copied: `rag/conform.py` flattens retrieved evidence
    into one string, and one reference payload's reaction #14 is 139,576
    characters made of the same 4,812-character passage 29 times. The excerpt
    identifies the claim to a reader, the hash identifies it to a diff, and the
    length says how much was left behind.
    """

    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str)
    text = text.strip()
    digest: Dict[str, Any] = {
        "chars": len(text),
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "excerpt": text[:_EVIDENCE_EXCERPT_CHARS],
    }
    digest["truncated"] = len(text) > _EVIDENCE_EXCERPT_CHARS
    return digest


def _first_present(*sources: Any) -> Any:
    """First non-empty value of ``key`` across the given rows.

    Called as ``_first_present(actor, protein_row, "evidence")``; the trailing
    argument is the key. Returns ``None`` when no row carries it, which is what
    lets the caller record "absent" instead of an empty string that reads like
    a present-but-blank field.
    """

    *rows, key = sources
    for row in rows:
        value = _safe_dict(row).get(key)
        if value not in (None, "", [], {}):
            return value
    return None


def _resolve_ambiguous_protein_candidates(
    entity_name: str,
    *,
    organism: str,
    result: Dict[str, Any],
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Pick the one candidate that survives the identity ladder, or none.

    Returns ``(chosen, ambiguity)``. ``chosen`` is ``None`` whenever zero or two
    or more candidates verify, or when the survivors disagree about the
    accession -- list order is never a tie-break. ``ambiguity`` records the
    census so the report can say what was refused and why.
    """

    candidates = [row for row in _safe_list(result.get("candidates")) if isinstance(row, dict)]
    source = str(result.get("source") or "")
    verified: List[Dict[str, Any]] = []
    rejections: List[Dict[str, str]] = []

    for candidate in candidates:
        accession = str(candidate.get("uniprot") or candidate.get("accession") or "").strip()
        pathbank_id = _to_positive_int(candidate.get("pathbank_protein_id"))
        if not _is_real_protein_identifier(accession) and not pathbank_id:
            rejections.append({"accession": accession, "reason": "no_real_identifier"})
            continue
        mapped_ids: Dict[str, Any] = {}
        if _is_real_protein_identifier(accession):
            mapped_ids["uniprot"] = accession
        if pathbank_id:
            mapped_ids["pathbank_protein_id"] = str(pathbank_id)
        verdict = verify_real_protein_identity(
            entity_name,
            # Judged against the full list, so the margin rung sees its rivals.
            candidates=candidates,
            mapped_ids=mapped_ids,
            organism=organism,
            source=source,
            resolved_name=str(candidate.get("protein_name") or candidate.get("name") or ""),
            result={"confidence": candidate.get("score", candidate.get("confidence"))},
        )
        if verdict.get("verified"):
            verified.append(
                {
                    "mapped_ids": mapped_ids,
                    "pathbank_protein_id": pathbank_id,
                    "accession": accession,
                    "identity_verdict": verdict,
                    "_candidate": candidate,
                }
            )
        else:
            rejections.append({"accession": accession, "reason": str(verdict.get("reason") or "")})

    distinct = {row["accession"].casefold() for row in verified if row["accession"]}
    ambiguity: Dict[str, Any] = {
        "candidate_count": len(candidates),
        "verified_count": len(verified),
        "verified_accessions": sorted(distinct)[:8],
        "rejections": rejections[:8],
    }
    survivors = [row.pop("_candidate") for row in verified]
    if not verified:
        ambiguity["reason"] = "no_candidate_passed_identity_verification"
        return None, ambiguity
    if len(distinct) > 1:
        # ORCH-793 (D-119 s2): survivors that are all curated records of the one gene the
        # paper names, in the pathway species (Fur: P0A9A9/P0A9B0/P0A9B1), are one answer.
        # The pick is a stable order -- best score, then accession -- never list order.
        entity_norm = _normalize_name(entity_name)
        anchor = next((row for row in survivors if row.get("reviewed") is True), None)
        if entity_norm and anchor is not None and all(
            entity_norm in _candidate_primary_gene_symbols(row)
            and (row is anchor or _same_gene_record_in_species(anchor, row, organism))
            for row in survivors
        ):
            ranked = sorted(
                zip(survivors, verified),
                key=lambda pair: (pair[0].get("reviewed") is not True,
                                  -float(pair[1]["identity_verdict"].get("score") or 0.0),
                                  pair[1]["accession"].casefold()),
            )
            chosen = ranked[0][1]
            ambiguity["reason"] = "same_gene_records_in_species_resolved_by_stable_order"
            return chosen, ambiguity
        ambiguity["reason"] = "multiple_candidates_passed_identity_verification"
        return None, ambiguity
    ambiguity["reason"] = "single_candidate_passed_identity_verification"
    return verified[0], ambiguity


def _novel_result_from_identity_verdict(result: Dict[str, Any], verdict: Dict[str, Any]) -> Dict[str, Any]:
    """Turn a failed identity verdict into the resolver's existing ``novel`` shape."""

    gate = _safe_dict(verdict.get("name_gate")) or {
        "verdict": "reject",
        "reason": str(verdict.get("reason") or ""),
        "entity_name": str(verdict.get("entity_name") or ""),
        "kind": "protein",
        "identity": str(verdict.get("identity") or ""),
    }
    novel = _novel_result_from_name_gate(result, kind="protein", gate=gate)
    novel["identity_verdict"] = verdict
    # ``resolution.issue`` stays the shared name-gate code so nothing downstream
    # has to learn a second vocabulary. ``failed_check`` names the rung that
    # actually caught it, and is omitted when it would only repeat the issue.
    failed_check = str(verdict.get("reason") or "")
    if failed_check and failed_check != _NAME_GATE_ISSUE:
        _safe_dict(novel.get("resolution"))["failed_check"] = failed_check
    return novel


def _apply_name_plausibility_gate(
    result: Dict[str, Any],
    entity_name: str,
    *,
    kind: str,
    organism: str = "",
) -> Dict[str, Any]:
    """Identity gate for one resolver result.

    Run 2026-07-28_0919 shipped PhoP as NAD+, pmrHFIJKLM as the lactose operon
    repressor and 'mcr genes' as the human mineralocorticoid receptor, all with
    resolution status "matched" and 0 gate errors. Nothing downstream can catch
    that: every gate we own checks that an identifier is *present* and *well
    formed*, never that it names the same molecule. This is the check that does.

    For ``kind="protein"`` this is the full six-rung ladder
    (:func:`verify_real_protein_identity`); compounds keep the name-only gate,
    which is the only one their route has ever had.
    """
    if not isinstance(result, dict) or result.get("status") != "mapped":
        return result
    if kind == "protein":
        # The sentinel is a declared placeholder, not a real-identity claim, and
        # must not be judged as one.
        if str(result.get("chosen_rule") or "") == _PATHBANK_UNKNOWN_FALLBACK_RULE:
            return result
        verdict = verify_real_protein_identity(
            entity_name,
            candidates=_safe_list(result.get("candidates")),
            mapped_ids=_safe_dict(result.get("mapped_ids")),
            organism=organism,
            source=str(result.get("source") or ""),
            resolved_name=str(result.get("resolved_name") or ""),
            result=result,
        )
        if verdict.get("verified"):
            result.setdefault("identity_verdict", verdict)
            if _safe_dict(verdict.get("name_gate")).get("verdict") == "keep":
                result.setdefault("name_gate", verdict["name_gate"])
            return result
        return _novel_result_from_identity_verdict(result, verdict)
    gate = _refuse_class_term_identity(_name_gate_verdict(
        entity_name,
        candidates=_safe_list(result.get("candidates")),
        mapped_ids=_safe_dict(result.get("mapped_ids")),
        kind=kind,
        organism=organism,
        fallback_name=str(result.get("resolved_name") or ""),
        source=str(result.get("source") or ""),
    ), entity_name)
    if gate.get("verdict") != "reject":
        if gate.get("verdict") == "keep":
            result.setdefault("name_gate", gate)
        return result
    return _novel_result_from_name_gate(result, kind=kind, gate=gate)


def _refuse_class_term_identity(gate: Dict[str, Any], entity_name: str) -> Dict[str, Any]:
    """D-109 § 2 (ORCH-764): a compound named as a class never ships one member's identity.

    Only a verdict that would let an identifier through becomes a refusal, so every rejection the
    name gate already makes keeps its own reason byte for byte; with no identifier there is nothing
    to refuse. The class test is ``compound_resolution``'s, shared with the pre-freeze gate.
    """
    if gate.get("verdict") == "reject" or gate.get("reason") == "no_mapped_ids":
        return gate
    if not is_class_participant_term(entity_name):
        return gate
    return {**gate, "verdict": "reject", "reason": CLASS_TERM_NEVER_NARROWED}


def _strip_rejected_identifiers(
    row: Dict[str, Any],
    rejected_ids: Dict[str, Any],
    *,
    kind: str,
) -> Dict[str, str]:
    """Remove from an entity row exactly the identifiers the name gate refused.

    Necessary because map_payload runs more than once over the same payload with
    gap resolution in between: in run 2026-07-28_0919 the compound row for 'PhoP'
    reached the second mapping pass already carrying KEGG C00003 and PathBank
    compound 721 (NAD+) written by the first pass, and _merge_mapped_ids keeps the
    value that is already on the row. Returning "novel" from the resolver on the
    second pass is therefore not enough on its own -- the wrong identifiers have
    to be taken back off the row, or the payload ships them anyway.

    Only values that are identical to the rejected identity are removed, so an
    identifier that came from anywhere else survives untouched.
    """
    removed: Dict[str, str] = {}
    ids = _safe_dict(row.get("mapped_ids"))
    for key, value in list(ids.items()):
        rejected = str(_safe_dict(rejected_ids).get(key) or "").strip()
        if rejected and rejected.casefold() == str(value or "").strip().casefold():
            removed[key] = str(value)
            ids.pop(key, None)
    row["mapped_ids"] = ids
    scalar_key = "pathbank_protein_id" if kind == "protein" else "pathbank_compound_id"
    rejected_scalar = str(_safe_dict(rejected_ids).get(scalar_key) or "").strip()
    if rejected_scalar and str(row.get(scalar_key) or "").strip() == rejected_scalar:
        removed[scalar_key] = str(row.get(scalar_key))
        row.pop(scalar_key, None)
    return removed


def _enforce_shipped_identity_names(
    row: Dict[str, Any],
    result: Dict[str, Any],
    *,
    kind: str,
    entity_name: str,
    organism: str = "",
    evidence_source: Any = None,
) -> Dict[str, Any]:
    """Make the entity row's identity and its audit trail agree, then gate it.

    Two separate defects of run 2026-07-28_0919 meet here:

    1. Divergent audit trail. The protein 'mcr genes' shipped mapped_ids
       {"uniprot": "P08235"} with mapping_meta.resolved_name "Type IV
       methyl-directed restriction enzyme EcoKMcrA" -- the name of P24200. The
       first mapping pass wrote P08235 onto the row (via the Phase-2 UniProt
       fallback), the second pass chose P24200, and _merge_mapped_ids kept the
       older value while the metadata recorded the newer one. resolved_name is
       therefore re-derived here from whichever candidate actually carries the
       shipped accession, and the divergence is recorded rather than hidden.
    2. Confidently wrong identity. Once resolved_name describes the shipped
       accession, the name gate is applied to *that* -- so 'mcr genes' is judged
       against "Mineralocorticoid receptor" (Homo sapiens), which is what it is
       really shipping, instead of against the E. coli restriction enzyme it only
       claimed to ship.

    ``evidence_source`` is handed straight to the ladder, which uses it only to
    hydrate rung 2 (D-003). This is the site the ``Fur`` -> P0A9A9 strip of
    runs_verify/2026-08-04_1306 happened at: an accession an earlier pass wrote
    onto the row, judged against a pool that never contained it.

    An identity the ladder could not verify is degraded here exactly as before
    -- the identifiers come off the row and the actor routes to the
    Unknown-backed placeholder. What is new is that a degradation caused by
    ``unavailable`` / ``not_evaluated`` also preserves the submitted accession
    under ``mapping_meta.unverified_identity_claim``: not promoted, not erased,
    and explicitly not filed as a refutation.
    """
    from t2pw.pipeline.entity_identity import (  # see verify_real_protein_identity
        VERIFICATION_NOT_EVALUATED,
        VERIFICATION_UNAVAILABLE,
    )

    report: Dict[str, Any] = {"rejected": False, "removed_ids": {}, "gate": {}, "conflict": {}}
    meta = row.get("mapping_meta")
    if not isinstance(meta, dict):
        meta = {}
        row["mapping_meta"] = meta
    shipped = {
        key: value
        for key, value in _safe_dict(row.get("mapped_ids")).items()
        if str(value or "").strip()
    }
    if not shipped:
        return report

    # A result the resolver already rejected keeps its candidate rows under
    # ``rejected_candidates`` so the shipped identifier can still be named here.
    pool = _safe_list(result.get("candidates")) or _safe_list(result.get("rejected_candidates"))
    candidate = _candidate_for_shipped_ids(pool, shipped, kind)

    if candidate is not None:
        shipped_names = [value for value in _candidate_display_names(candidate) if value.strip()]
        chosen_ids = _safe_dict(result.get("mapped_ids")) or _safe_dict(result.get("rejected_mapped_ids"))
        id_key = "uniprot" if kind == "protein" else "pathbank_compound_id"
        chosen_id = str(chosen_ids.get(id_key) or "").strip()
        shipped_id = str(shipped.get(id_key) or "").strip()
        if shipped_names:
            previous = str(meta.get("resolved_name") or "").strip()
            meta["resolved_name"] = shipped_names[0]
            if previous and _normalize_name(previous) != _normalize_name(shipped_names[0]):
                report["conflict"] = {
                    "shipped_id": shipped_id,
                    "shipped_name": shipped_names[0],
                    "previous_resolved_name": previous,
                    "resolver_chosen_id": chosen_id,
                }
                meta["resolved_name_conflict"] = report["conflict"]
        if chosen_id and shipped_id and chosen_id.casefold() != shipped_id.casefold():
            meta["mapped_id_conflict"] = {
                "shipped": shipped_id,
                "resolver_chosen": chosen_id,
                "note": "entity row already carried an identifier from an earlier mapping pass",
            }

    fallback_name = str(meta.get("resolved_name") or result.get("resolved_name") or "")
    source_text = str(result.get("source") or meta.get("source") or "")
    if kind == "protein":
        # The pre-existing-identifier route. An accession an *earlier* pass wrote
        # onto the row has never been through the ladder in this pass, and
        # _merge_mapped_ids keeps whichever value arrived first -- which is how
        # 'mcr genes' shipped P08235 while the audit trail described P24200.
        if is_pathbank_unknown_protein(row):
            report["identity_status"] = IDENTITY_PLACEHOLDER
            return report
        verdict = verify_real_protein_identity(
            entity_name,
            candidates=pool,
            mapped_ids=shipped,
            organism=organism,
            source=source_text,
            resolved_name=fallback_name,
            result=result,
            evidence_source=evidence_source,
        )
        report["identity_verdict"] = verdict
        gate = _safe_dict(verdict.get("name_gate"))
        report["gate"] = gate
        meta["identity_verdict"] = verdict
        verification_status = str(verdict.get("verification_status") or VERIFICATION_NOT_EVALUATED)
        report["verification_status"] = verification_status
        evidence = _safe_dict(verdict.get("identity_evidence"))
        if evidence:
            meta["identity_evidence"] = evidence
        hydrated = _safe_dict(verdict.get("identity_evidence_candidate"))
        if hydrated and candidate is None:
            # The pool could not name what the row ships, so the audit trail
            # still described somebody else. Name it after the record that was
            # actually judged -- that is this function's first job.
            hydrated_names = [value for value in _candidate_display_names(hydrated) if value.strip()]
            if hydrated_names:
                meta["resolved_name"] = hydrated_names[0]
        if verdict.get("verified"):
            report["identity_status"] = IDENTITY_VERIFIED
            meta["identity_status"] = IDENTITY_VERIFIED
            return report
        if verification_status in (VERIFICATION_UNAVAILABLE, VERIFICATION_NOT_EVALUATED):
            # D-003: preserve the submitted accession as an unverified claim.
            # It still comes off ``mapped_ids`` below -- that would be promoting
            # it -- and it is deliberately not filed only under
            # ``rejected_mapped_ids``, which would read as a refutation nobody
            # made. A reader can now tell "we could not check this" from "we
            # checked this and it is wrong".
            claim = {
                "identifiers": dict(shipped),
                "verification_status": verification_status,
                "failed_check": str(verdict.get("reason") or ""),
                "note": "submitted identifier; verification could not be completed",
            }
            if evidence:
                claim["evidence"] = evidence
            meta["unverified_identity_claim"] = claim
            report["unverified_identity_claim"] = claim
        rejected_ids = dict(shipped)
        if candidate is not None:
            rejected_ids.update(
                {
                    key: value
                    for key, value in _safe_dict(candidate.get("mapped_ids")).items()
                    if str(value or "").strip()
                }
            )
        removed = _strip_rejected_identifiers(row, rejected_ids, kind=kind)
        report["rejected"] = True
        report["removed_ids"] = removed
        report["identity_status"] = IDENTITY_UNRESOLVED
        meta["identity_status"] = IDENTITY_UNRESOLVED
        meta["name_gate"] = gate
        # OQ-19: merge, do not overwrite -- ids an earlier step refused (OQ-14 reject(), an OQ-16 fold) stay refused.
        meta["rejected_mapped_ids"] = {**_safe_dict(meta.get("rejected_mapped_ids")), **removed}
        meta["chosen_rule"] = "novel_protein"
        meta["confidence"] = 0.0
        # One issue code for "this identifier does not name this entity",
        # whichever rung caught it -- downstream consumers key off this string.
        # Which rung it was lives in ``failed_check`` and ``identity_verdict``.
        meta["resolution"] = {
            "status": "novel",
            "issue": _NAME_GATE_ISSUE,
            "order_step": _NAME_GATE_ORDER_STEP,
        }
        failed_check = str(verdict.get("reason") or "")
        if failed_check and failed_check != _NAME_GATE_ISSUE:
            meta["resolution"]["failed_check"] = failed_check
        if _safe_list(meta.get("candidates")):
            meta["rejected_candidates"] = _safe_list(meta.get("candidates"))[:8]
        meta["candidates"] = []
        return report

    gate = _refuse_class_term_identity(_name_gate_verdict(
        entity_name,
        candidates=pool,
        mapped_ids=shipped,
        kind=kind,
        organism=organism,
        fallback_name=fallback_name,
        source=source_text,
    ), entity_name)
    report["gate"] = gate
    if gate.get("verdict") != "reject":
        return report

    rejected_ids = dict(shipped)
    if candidate is not None:
        rejected_ids.update(
            {
                key: value
                for key, value in _safe_dict(candidate.get("mapped_ids")).items()
                if str(value or "").strip()
            }
        )
    removed = _strip_rejected_identifiers(row, rejected_ids, kind=kind)
    report["rejected"] = True
    report["removed_ids"] = removed
    meta["name_gate"] = gate
    meta["rejected_mapped_ids"] = {**_safe_dict(meta.get("rejected_mapped_ids")), **removed}  # OQ-19: merge, see above
    meta["chosen_rule"] = "novel_protein" if kind == "protein" else "novel_compound"
    meta["confidence"] = 0.0
    # A fresh dict: mapping_meta["resolution"] is the very object the resolver
    # result carries (and that object may live in the mapping cache), so it must
    # be replaced rather than mutated.
    meta["resolution"] = {
        "status": "novel",
        "issue": _NAME_GATE_ISSUE,
        "order_step": _NAME_GATE_ORDER_STEP,
    }
    # Candidates are moved aside for the same reason they are dropped from the
    # resolver result: _promote_uniprot_result_from_row_metadata promotes
    # mapping_meta.candidates back to a match on the next pass.
    if _safe_list(meta.get("candidates")):
        meta["rejected_candidates"] = _safe_list(meta.get("candidates"))[:8]
    meta["candidates"] = []
    return report


def _map_protein_with_strategy(
    *,
    id_source: str,
    db: Optional[PathBankDbResolver],
    client: HttpClient,
    cache: MappingCache,
    name: str,
    organism: str,
    protein_row: Optional[Dict[str, Any]] = None,
    identity_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """One protein through PathBank, then UniProt.

    ``identity_context`` (ORCH-762, from ``map_payload``; ``None`` keeps every byte of the
    old behaviour): ``taxonomy_id`` is the requested organism's NCBI id (FX2), which lets
    the PathBank tier find a species its name does not match (FX3) and scopes the UniProt
    tier by taxonomy (FX1, FX5); ``foreign_symbols`` feeds the gene-synonym tie-break
    (FX4); ``taxon_memo`` holds this pass's taxonomy answers. A scoped UniProt result
    carries ``identity_scope`` with the organism its verdict was judged against, which the
    caller must judge the row against too.
    """
    context = _safe_dict(identity_context)
    taxonomy_id = str(context.get("taxonomy_id") or "").strip()
    if is_pathbank_unknown_protein(protein_row):
        return _with_resolution(
            {
                "status": "mapped",
                "reason": "explicit_pathbank_unknown_sentinel",
                "provider": "PathBankDB",
                "source": "db",
                "mapped_ids": {
                    "uniprot": _PATHBANK_UNKNOWN_PROTEIN_UNIPROT,
                    "pathbank_protein_id": _PATHBANK_UNKNOWN_PROTEIN_ID,
                },
                "pathbank_protein_id": _PATHBANK_UNKNOWN_PROTEIN_ID,
                "confidence": 0.0,
                "chosen_rule": _PATHBANK_UNKNOWN_FALLBACK_RULE,
                "candidates": [],
                "cross_species_placeholder": True,
            },
            "fallback",
            issue="pathbank_unknown_sentinel",
            order_step=_PATHBANK_UNKNOWN_FALLBACK_RULE,
        )
    row_ids = _row_external_ids(
        _safe_dict(protein_row),
        [("uniprot", ("uniprot_id",)), ("gene_name", ("gene",))],
    )
    pathbank_id = _first_row_value(_safe_dict(protein_row), "pathbank_protein_id", "pw_protein_id", "pathwhiz_id")
    protein_aliases = _protein_alias_entries(name, _safe_dict(protein_row))
    base_key = f"{_normalize_name(name)}::{_normalize_name(organism)}::{pathbank_id}::{json.dumps(row_ids, sort_keys=True)}"
    db_key = f"db::{base_key}"
    alias_key = json.dumps(protein_aliases, sort_keys=True)
    # v8: the PARSED CANDIDATE SHAPE changed. ``_extract_uniprot_candidates`` now
    # stamps ``taxonomy_id`` and ``primary_gene_names``, and a row written under
    # v7 carries neither -- so ``_is_same_protein_record_duplicate`` falls back to
    # the alphabetically-first entry of ``gene_names`` and cannot see the shared
    # PRIMARY symbol. Measured on the live cache: 1325 protein entries, 557 with
    # two or more candidates, ZERO carrying ``primary_gene_names``; the card's own
    # OPCL1 case still refused with ``ambiguous_insufficient_margin`` when served
    # from a v7 row. Bumping the version is this module's established answer to a
    # changed candidate shape -- v2, v4, v5, v6 and v7 are all already below --
    # and nothing is deleted: a v7 entry is still READ when no v8 entry exists,
    # then rewritten forward under the new key by the existing legacy path.
    api_key = f"api-v8::{base_key}::{alias_key}"
    legacy_api_keys = [
        f"api-v7::{base_key}::{alias_key}",
        f"api-v6::{base_key}::{alias_key}",
        base_key,
    ]

    if not organism and not row_ids.get("uniprot") and not pathbank_id:
        return _with_resolution(
            {
                "status": "unmapped",
                "reason": "needs_species",
                "provider": "PathBankDB",
                "source": "db",
                "confidence": 0.0,
                "chosen_rule": "",
                "candidates": [],
            },
            "unresolved",
            issue="needs_species",
        )

    if id_source in {"db", "hybrid"}:
        db_result = cache.get("proteins", db_key)
        if db_result is not None and taxonomy_id and str(db_result.get("reason") or "").startswith("species_not_found"):
            # FX3: a PathBank miss on the species NAME is asked again with the taxonomy id;
            # every other cached answer replays exactly as before.
            db_result = None
        if db_result is None:
            if db and db.available():
                db_row = dict(_safe_dict(protein_row) or {"name": name})
                if taxonomy_id and not str(db_row.get("taxonomy_id") or "").strip():
                    db_row["taxonomy_id"] = taxonomy_id
                db_result = db.map_protein_row(db_row, organism)
            else:
                db_reason = db.last_error if db else "db_not_configured"
                db_result = {
                    "status": "unmapped",
                    "reason": f"db_unavailable:{db_reason}",
                    "provider": "PathBankDB",
                    "source": "db",
                    "candidates": [],
                }
                _with_resolution(db_result, "unresolved", issue="db_unavailable")
            cache.set("proteins", db_key, db_result)
        db_resolution = _safe_dict(db_result.get("resolution")).get("status")
        if db_result.get("status") == "mapped" or id_source == "db" or db_resolution == "ambiguous":
            # Read-time hydration, and it has to happen here rather than only in
            # the builders. ``db_key`` carries no builder version, so a stored
            # result is replayed exactly as it was written -- 314 of the cached
            # protein candidates carry ``species_id`` and no organism, and a
            # builder-only change would reach none of them. Bumping the key
            # instead would force live re-resolution of every db:: entry. Doing
            # it at this seam also covers the row-shaped builders
            # (``_protein_result_from_row``) that were not stamped individually.
            if db is not None:
                db.stamp_candidate_species(_safe_list(db_result.get("candidates")), organism)
            if taxonomy_id:
                # The species rung compares taxon ids first when both sides carry one.
                # A PathBank row of the requested taxon itself says so; a row of any
                # other taxon is left to the rung's name rule, exactly as before.
                for candidate in _safe_list(db_result.get("candidates")):
                    if isinstance(candidate, dict) and str(candidate.get("taxonomy_id") or "").strip() == taxonomy_id:
                        candidate["requested_taxonomy_id"] = taxonomy_id
            # The gate is applied to the cache's *return value*, never to what is
            # stored, so the raw resolver answer stays inspectable in the cache
            # file and the verdict is recomputed on every read.
            return _apply_name_plausibility_gate(db_result, name, kind="protein", organism=organism)

    if id_source in {"api", "hybrid"}:
        scope = _memo_taxon_scope(context, client, cache) if taxonomy_id else None
        if scope is not None:
            # FX1. A scoped answer is keyed by the scope, and no free-text entry is read
            # back: those were answers to a different question (ORCH-761 § 4.1 item 5).
            organism = str(scope["bound_name"] or organism)
            # v10 (ORCH-797b): the parsed candidate now carries ``protein_names``; a v9 entry has none,
            # so it could never show the D-120 § 2 protein-name identity. No v9 entry is read back.
            api_key = (
                f"api-v10::{_normalize_name(name)}::tax:{scope['requested_taxonomy_id']}>{scope['bound_taxonomy_id']}"
                f"::{pathbank_id}::{json.dumps(row_ids, sort_keys=True)}::{alias_key}"
            )
            legacy_api_keys = []
            protein_row = _with_taxon_clause_candidates(protein_row, scope)
        api_result = cache.get("proteins", api_key)
        if api_result is None:
            # Backward-compatible cache keys from earlier resolver semantics.
            legacy = None
            for legacy_key in legacy_api_keys:
                legacy = cache.get("proteins", legacy_key)
                if legacy is not None:
                    break
            if legacy is not None:
                api_result = _promote_cached_uniprot_result(legacy, organism)
            elif scope is not None:
                api_result = map_protein_uniprot(
                    client, name, organism, aliases=protein_aliases, cache=cache, taxon_scope=scope
                )
            else:
                api_result = map_protein_uniprot(client, name, organism, aliases=protein_aliases, cache=cache)
            api_result.setdefault("provider", "UniProt")
            api_result.setdefault("source", "api")
            if api_result.get("status") == "mapped":
                _with_resolution(api_result, "matched", order_step="api_uniprot")
            elif api_result.get("reason") == "ambiguous":
                _with_resolution(api_result, "ambiguous", issue="api_ambiguous", order_step="api_uniprot")
            else:
                _with_resolution(api_result, "unresolved", issue=str(api_result.get("reason") or "api_unmapped"), order_step="api_uniprot")
            api_result = _promote_uniprot_result_from_row_metadata(api_result, protein_row, organism)
            if api_result.get("status") == "mapped":
                _with_resolution(api_result, "matched", order_step="api_uniprot")
            cache.set("proteins", api_key, api_result)
        else:
            promoted = _promote_cached_uniprot_result(api_result, organism)
            if promoted.get("status") == "mapped" and api_result.get("status") != "mapped":
                api_result = promoted
                cache.set("proteins", api_key, api_result)
            api_result = _promote_uniprot_result_from_row_metadata(api_result, protein_row, organism)
            if api_result.get("status") == "mapped":
                _with_resolution(api_result, "matched", order_step="api_uniprot")
                cache.set("proteins", api_key, api_result)
        # FX4, on the value read, never on what is stored (same rule as the gate below).
        api_result = _break_gene_synonym_collision(api_result, name, context.get("foreign_symbols"), organism)
        api_result = _break_alias_tie_by_paper_wording(api_result, name, context.get("paper_quotes"), organism)
        gated = _apply_name_plausibility_gate(api_result, name, kind="protein", organism=organism)
        if scope is not None:
            gated = dict(gated)
            gated["identity_scope"] = {
                key: scope[key]
                for key in ("requested_taxonomy_id", "requested_name", "requested_rank", "bound_taxonomy_id", "bound_name", "bound_rank")
            }
            gated["identity_scope"]["verdict_organism"] = organism
        return gated

    return _with_resolution(
        {"status": "unmapped", "reason": "invalid_id_source", "provider": "none", "source": "none", "candidates": []},
        "unresolved",
        issue="invalid_id_source",
    )


# VIS-19 (PO ruling 3, 2026-11-30): identity is decided by database ids, and an abbreviation is matched on the full name
# the paper gives it ("glucose (Glu)"); the row's display name stays short.
_FULL_NAME_CLAUSE = re.compile(
    r"\b(?:is|are|was|were|been|yield(?:s|ed|ing)?|produc(?:e|es|ed|ing)|convert(?:s|ed|ing)?)\b", re.IGNORECASE
)


def _paper_full_name(name: str, lexicon: Any) -> str:
    """VIS-19: the full name the paper defines for the abbreviation ``name``: its Schwartz-Hearst "long (ABBR)" pair,
    only when the paper gives the abbreviation one meaning (``PaperLexicon.pairs``), PDF hyphen spacing closed
    ("L- O -phosphoserine"). "" when there is none, or the long form is not a name: a clause fragment ("MPT is initially
    adenylated yielding adenylated MPT"), a cut-off one (")-2-succinyl-..."), over 6 words, or no lower-case word in it
    ("CoA-SH"). Only an abbreviation-shaped ``name`` is expanded (4 characters at most, or a capital or digit after its
    first character: Glu, Moco, cPMP, alpha-KG, ManNAc): Schwartz-Hearst also pairs words ("pantetheine (pantethine)"
    would make pantethine, a different compound, read as pantetheine). A deoxy-prefix pair ("adenosine (dA)": the long
    form names the nucleoside, the abbreviation its deoxy form) is not a full name."""
    if lexicon is None or (len(name.strip()) > 4 and not re.search(r"[A-Z0-9]", name.strip()[1:])):
        return ""
    from t2pw.pipeline.paper_lexicon import PATTERN_DEOXY_PREFIX, spelling_key  # function-local: layering

    pair = lexicon.pairs.get(spelling_key(name))
    if not pair or pair[2] == PATTERN_DEOXY_PREFIX:
        return ""
    full = re.sub(r"\s+", " ", re.sub(r"\s*-\s*", "-", pair[1])).strip(" ,;:")
    if (not full or full[0] in "()" or len(full.split()) > 6 or _FULL_NAME_CLAUSE.search(full)
            or not re.search(r"[a-z]{4}", full)):
        return ""
    # OQ-17: a real full name has about one word per letter of the abbreviation (Schwartz-Hearst pairs them so: "flavin
    # adenine dinucleotide (FAD)", 3 = 3). More words than letters is a sentence fragment ("phosphatase releases inorganic
    # phosphate (Pi)"), not a name, and judging ids by it would refuse a correct hit. word = whitespace token of ``full``
    # (a hyphenated compound is one); letter = alphanumeric character of ``name`` (digits and Greek count, "+" "-" "." do not).
    if len(full.split()) > sum(ch.isalnum() for ch in name):
        return ""
    return full


_ROW_ID_FIELDS = {
    "hmdb": ("hmdb_id",), "kegg": ("kegg_id",), "chebi": ("chebi_id",), "pubchem": ("pubchem_cid", "pubchem_id"),
    "cas": ("cas", "cas_id", "cas_number"), "biocyc": ("biocyc_id",), "chemspider": ("chemspider_id",),
    "drugbank": ("drugbank_id",), "pwc_id": ("pwc_id",), "short_name": ("short_name",),
    "pathbank_compound_id": ("pathbank_compound_id", "pw_compound_id", "pathwhiz_id", "db_id"),
}


def _clear_row_ids(row: Dict[str, Any], ids: Dict[str, Any], *, keep_equal: bool) -> None:
    """VIS-19: take one PathBank row's identity off a compound row, in ``mapped_ids`` and the top-level id fields
    (``hmdb_id``, ``short_name``, ...; the writer reads those first). ``keep_equal=False``: remove the values equal to
    ``ids`` (a refused row's). ``keep_equal=True``: remove the values of ``ids``' types that differ from them (they
    disagree with the row the full name chose; enrichment looked the abbreviation up)."""
    def norm(value: Any) -> str:
        return re.sub(r"^chebi:", "", str(value or "").strip().casefold())

    def drop(kind: str, value: Any) -> bool:
        want, have = norm(ids.get(kind)), norm(value)
        return bool(want and have) and ((have != want) if keep_equal else (have == want))

    row["mapped_ids"] = {k: v for k, v in _safe_dict(row.get("mapped_ids")).items() if not drop(k, v)}
    for kind, fields in _ROW_ID_FIELDS.items():
        for field in fields:
            if field in row and drop(kind, row[field]):
                row.pop(field)


def _apply_full_name(
    row: Dict[str, Any],
    result: Dict[str, Any],
    full_name: str,
    db: "PathBankDbResolver",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """VIS-19: judge an abbreviation's PathBank result by the full name the paper gives it. Returns the result to use
    and a note for ``mapping_meta.full_name``. Decisions:
    - ``confirmed``: the full name confirms the mapped id (``compound_confirm``): the result is unchanged;
    - ``kept``: the abbreviation is the mapped row's own name or a reviewed row (``compound_confirm.abbreviation_strength`` 2,
      NADPH 146): the result is unchanged, whatever the full name says (review round 1, F1: Schwartz-Hearst keeps the
      shortest long form, so "reduced nicotinamide adenine dinucleotide phosphate (NADPH)" gives NADP's name). A known gap
      (OQ-14 review 1): a row named by a bare symbol ("Pi", 109260) stays even when the full name names another row;
    - ``added`` / ``changed``: the full name names one PathBank row (``compound_confirm.full_name_choice`` over the
      abbreviation's own candidates and the full name's exact / synonym rows, or its fuzzy rows when those confirm none):
      that row is mapped ("glucose (Glu)" -> 77 D-Glucose, never 95 L-glutamate; "acyl carrier protein (ACP)" -> 104621);
    - ``refused``: the full name confirms OTHER rows but cannot choose one (a tie), and not the weak mapped id: no id,
      and only the candidates the full name confirms stay (the abbreviation's own agreement no longer counts);
    - ``none``: nothing to judge (no id was mapped), or the full name confirms no row at all and no id was mapped
      (review round 1, F2: a long form that names nothing never gives an id): the result is unchanged. A mapped id the
      full name does not confirm and the abbreviation does not name strongly is refused (OQ-14: "dihydroartemisinic acid
      (DHAA)" never keeps dehydroascorbic acid, a PathBank synonym of DHAA): the note holds ``refused_candidate`` and why.
      An API (ChEBI / KEGG / HMDB) result is judged on the names its own candidates carry (OQ-14), the same way.
      An id this pass cannot see (a database id whose row is not among the candidates) is left as it is (``not_checked``).
    A refused or changed id comes off the row as well (an earlier pass or the enrichment may have written it there), and
    so do ids that disagree with the chosen row (``_clear_row_ids``). A refused id is also filed under
    ``mapping_meta.rejected_mapped_ids`` (OQ-14), where pre-freeze resolution's C-078 veto reads it."""
    from t2pw.mapping.compound_confirm import (
        abbreviation_strength,
        confirm_candidate,
        full_name_choice,
        has_database_id,
    )

    record = {"name": full_name}

    def reject(ids: Dict[str, Any]) -> None:
        # OQ-14: file the refused ids where pre-freeze resolution looks (``_restored_refused_namespaces``, the name gate's
        # own key), so a later lookup of the bare abbreviation cannot stamp the refused record back on the row
        meta = row.setdefault("mapping_meta", {})
        meta["rejected_mapped_ids"] = {**_safe_dict(meta.get("rejected_mapped_ids")),
                                       **{str(k): str(v) for k, v in ids.items() if str(v or "").strip()}}
        drop_meta_id(ids.get("pathbank_compound_id"))

    def drop_meta_id(pid: Any) -> None:
        # OQ-14 review 2: an earlier mapped pass left the id in ``mapping_meta`` too; pre-freeze ``_first_nonempty`` reads it
        # there and its legacy-id branch ignores ``rejected_mapped_ids``
        meta = _safe_dict(row.get("mapping_meta"))
        if pid and str(meta.get("pathbank_compound_id") or "") == str(pid):
            meta.pop("pathbank_compound_id")
    cands = [c for c in _safe_list(result.get("candidates")) if isinstance(c, dict)]
    note: Dict[str, Any] = {
        "name": full_name,
        "source": "paper_abbreviation_pair",
        "abbreviation_pathbank_ids": [c.get("pathbank_compound_id") for c in cands][:10],
    }
    mapped = result.get("status") == "mapped"
    w_id = _to_positive_int(result.get("pathbank_compound_id")) if mapped else None
    w = next((c for c in cands if _to_positive_int(c.get("pathbank_compound_id")) == w_id), None) if w_id else None
    if mapped and str(result.get("source") or "") != "db":
        # OQ-14: an API result is judged like a database row, on the names its own candidates carry (it has no PathBank id)
        got = _safe_dict(result.get("mapped_ids"))
        named = [c for c in cands if str(got.get(c.get("database")) or "") == str(c.get("id") or "")]
        if any(confirm_candidate(record, {"name": c.get("name")}) for c in named):
            return result, {**note, "decision": "confirmed"}
        new = {"status": "unmapped", "reason": "full_name_refused", "provider": result.get("provider"),
               "source": result.get("source"), "confidence": 0.0, "chosen_rule": "", "candidates": []}
        _with_resolution(new, "unresolved", issue="full_name_refused", order_step="full_name")
        _clear_row_ids(row, got, keep_equal=False)
        reject(got)
        refused = {"ids": got, "names": [c.get("name") for c in named],
                   "reason": f"full name '{full_name}' does not confirm the API match for the abbreviation"}
        return new, {**note, "decision": "refused", "refused_candidate": refused}
    if mapped and w is None:
        return result, {**note, "decision": "not_checked"}
    if w is not None and confirm_candidate(record, w):
        return result, {**note, "decision": "confirmed"}
    strength = abbreviation_strength(str(row.get("name") or ""), w) if w is not None else 0
    if strength == 2:
        return result, {**note, "decision": "kept"}
    pool = list(cands)
    for lookup in (db._map_compound_exact_name, db._map_compound_synonym):
        pool += [c for c in _safe_list(lookup(full_name).get("candidates")) if isinstance(c, dict)]
    if not any(confirm_candidate(record, c) for c in pool):
        pool += [c for c in _safe_list(db.map_compound(full_name).get("candidates")) if isinstance(c, dict)]
    chosen = full_name_choice(full_name, pool)
    if chosen is not None and not has_database_id(chosen):
        # VIS-22 (N1): an id-less row (a duplicate) is taken only when no row of the same name or a confirmed synonym
        # has database ids (preferring curated): widen the pool with the fuzzy rows and choose again.
        fuzzy = [c for c in _safe_list(db.map_compound(full_name).get("candidates")) if isinstance(c, dict)]
        better = full_name_choice(full_name, pool + fuzzy)
        if better is not None and has_database_id(better):
            chosen = better
    kept = [c for c in cands if confirm_candidate(record, c)]
    if chosen is not None:
        pid = int(chosen["pathbank_compound_id"])
        new = {
            "status": "mapped",
            "provider": "PathBankDB",
            "source": "db",
            "mapped_ids": {**_safe_dict(chosen.get("mapped_ids")), "pathbank_compound_id": str(pid)},
            "pathbank_compound_id": pid,
            "confidence": 1.0,
            "chosen_rule": "full_name",
            "candidates": [chosen],
        }
        _with_resolution(new, "matched", order_step="full_name")
        decision = "changed" if w_id else "added"
    elif w is None and not any(confirm_candidate(record, c) for c in pool):
        return result, {**note, "decision": "none"}  # OQ-14: only a result with no mapped id; a mapped id nothing confirms is refused below
    elif w_id or len(kept) < len(cands):
        new = {
            "status": "unmapped",
            "reason": "ambiguous" if kept else "full_name_refused",
            "provider": "PathBankDB",
            "source": "db",
            "confidence": 0.0,
            "chosen_rule": "",
            "candidates": kept,
        }
        _with_resolution(new, "ambiguous" if kept else "unresolved", issue="full_name_refused", order_step="full_name")
        decision = "refused"
    else:
        return result, {**note, "decision": "none"}
    if w is not None:
        _clear_row_ids(row, {**_safe_dict(w.get("mapped_ids")), "pathbank_compound_id": w_id, "short_name": w.get("short_name")},
                       keep_equal=False)
        drop_meta_id(w_id)  # a changed id as well as a refused one
    if chosen is not None:
        _clear_row_ids(row, {**_safe_dict(chosen.get("mapped_ids")), "pathbank_compound_id": chosen["pathbank_compound_id"],
                             "short_name": chosen.get("short_name")}, keep_equal=True)
    if decision == "refused" and w is not None:
        reject({**_safe_dict(w.get("mapped_ids")), "pathbank_compound_id": w_id})
        why = confirm_candidate({"name": str(row.get("name") or "")}, w) or "no match"
        note["refused_candidate"] = {
            "pathbank_compound_id": w_id, "name": w.get("name"), "short_name": w.get("short_name"),
            "reason": f"the abbreviation matched it ({why}); the full name '{full_name}' does not confirm it",
        }
    return new, {**note, "decision": decision}


def _map_compound_with_strategy(
    *,
    id_source: str,
    db: Optional[PathBankDbResolver],
    client: HttpClient,
    cache: MappingCache,
    name: str,
    compound_row: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    row_ids = _row_external_ids(
        _safe_dict(compound_row),
        [
            ("hmdb", ("hmdb_id",)),
            ("kegg", ("kegg_id",)),
            ("chebi", ("chebi_id",)),
            ("pubchem", ("pubchem_cid", "pubchem_id")),
            ("cas", ("cas_id", "cas_number")),
            ("pwc_id", ()),
        ],
    )
    pathbank_id = _first_row_value(_safe_dict(compound_row), "pathbank_compound_id", "pw_compound_id", "pathwhiz_id")
    base_key = f"{_normalize_name(name)}::{pathbank_id}::{json.dumps(row_ids, sort_keys=True)}"
    db_key = f"db::{base_key}"
    api_key = f"api::{base_key}"

    if id_source in {"db", "hybrid"}:
        db_result = cache.get("compounds", db_key)
        if db_result is None:
            if db and db.available():
                db_result = db.map_compound_row(_safe_dict(compound_row) or {"name": name})
            else:
                db_reason = db.last_error if db else "db_not_configured"
                db_result = {
                    "status": "unmapped",
                    "reason": f"db_unavailable:{db_reason}",
                    "provider": "PathBankDB",
                    "source": "db",
                    "candidates": [],
                }
                _with_resolution(db_result, "unresolved", issue="db_unavailable")
            cache.set("compounds", db_key, db_result)
        db_resolution = _safe_dict(db_result.get("resolution")).get("status")
        if db_result.get("status") == "mapped" or id_source == "db" or db_resolution in {"ambiguous", "novel"}:
            # This is the seam that catches PhoP -> NAD. The compound row reached
            # map_payload already carrying KEGG C00003 (Stage 3 promoted an
            # unnamed HMDB scrape hit for the query "PhoP"), so the DB honestly
            # resolved that identifier to PathBank compound 721 "NAD" with
            # chosen_rule direct_id_match:kegg and confidence 1.0. The identifier
            # lookup is correct; the identity is not, and only a name check can
            # tell the difference.
            return _apply_name_plausibility_gate(db_result, name, kind="compound")

    if id_source in {"api", "hybrid"}:
        api_result = cache.get("compounds", api_key)
        if api_result is None:
            legacy = cache.get("compounds", base_key)
            if legacy is not None and id_source == "api":
                api_result = legacy
            else:
                api_result = map_compound_all(client, name)
            api_result.setdefault("provider", "ChEBI/KEGG/HMDB")
            api_result.setdefault("source", "api")
            if api_result.get("status") == "mapped":
                _with_resolution(api_result, "matched", order_step="api_external_id")
            elif api_result.get("reason") == "ambiguous":
                _with_resolution(api_result, "ambiguous", issue="api_ambiguous", order_step="api_external_id")
            else:
                _with_resolution(api_result, "unresolved", issue=str(api_result.get("reason") or "api_unmapped"), order_step="api_external_id")
            cache.set("compounds", api_key, api_result)
        return _apply_name_plausibility_gate(api_result, name, kind="compound")

    return _with_resolution(
        {"status": "unmapped", "reason": "invalid_id_source", "provider": "none", "source": "none", "candidates": []},
        "unresolved",
        issue="invalid_id_source",
    )


def _map_complex_with_strategy(
    *,
    id_source: str,
    db: Optional[PathBankDbResolver],
    cache: MappingCache,
    name: str,
    organism: str,
    complex_row: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    row = _safe_dict(complex_row)
    pathbank_id = _first_row_value(row, "pathbank_protein_complex_id", "pathbank_complex_id", "pw_complex_id", "pathwhiz_id")
    component_key = json.dumps(
        [
            {
                "name": _component_name(component),
                "stoichiometry": _component_stoichiometry(component),
                "ids": _component_mapped_ids(component),
            }
            for component in _safe_list(row.get("components"))
        ],
        sort_keys=True,
    )
    base_key = f"{_normalize_name(name)}::{_normalize_name(organism)}::{pathbank_id}::{component_key}"
    db_key = f"db::{base_key}"

    if id_source in {"db", "hybrid"}:
        db_result = cache.get("complexes", db_key)
        if db_result is None:
            if db and db.available():
                db_result = db.map_protein_complex_row(row or {"name": name}, organism)
            else:
                db_reason = db.last_error if db else "db_not_configured"
                db_result = {
                    "status": "unmapped",
                    "reason": f"db_unavailable:{db_reason}",
                    "provider": "PathBankDB",
                    "source": "db",
                    "confidence": 0.0,
                    "chosen_rule": "",
                    "candidates": [],
                    "components": _safe_list(row.get("components")),
                    "issues": [],
                }
                _with_resolution(db_result, "unresolved", issue="db_unavailable")
            cache.set("complexes", db_key, db_result)
        return db_result

    return _with_resolution(
        {
            "status": "unmapped",
            "reason": "complex_db_mapping_disabled",
            "provider": "none",
            "source": "none",
            "confidence": 0.0,
            "chosen_rule": "",
            "candidates": [],
            "components": _safe_list(row.get("components")),
            "issues": [],
        },
        "unresolved",
        issue="complex_db_mapping_disabled",
    )


def _reaction_actor_name_and_type(row: Any, default_role: str = "catalyst") -> Tuple[str, str, str]:
    # ``default_role`` is what an actor with no stated role is taken to be: a reaction
    # enzyme is a catalyst, a transport's transporter is a transporter (OQ-10).
    if isinstance(row, str):
        return _canonical_name(row), "protein", default_role
    if not isinstance(row, dict):
        return "", "", ""
    role = _canonical_name(str(row.get("role") or default_role)).lower() or default_role
    for field, implied_type in [
        ("protein_complex", "protein_complex"),
        ("protein-complex", "protein_complex"),
        ("protein", "protein"),
        ("entity", str(row.get("entity_type") or "")),
        ("name", str(row.get("entity_type") or "")),
    ]:
        value = _canonical_name(str(row.get(field) or ""))
        if value:
            return value, _canonical_name(implied_type).lower(), role
    return "", "", role


def _is_reusable_complex_cache_row(row: Any) -> bool:
    """Whether a cached ``enzyme_complexes`` row can be reused verbatim.

    The wrapper-integrity gates (``validate_post_remap`` in ``stage_contracts.py``
    lines 226-273 and the ``generated_wrapper_component_*`` /
    ``generated_complex_component_*`` checks in ``pwml/ir.py`` lines 2246-2336)
    fire only for generated-complex wrappers, and only when a component's declared
    protein lacks species context or a UniProt/DrugBank external identity.

    This predicate is deliberately **conservative**: it reuses a cache hit only
    when the row is provably one the gates would accept, and treats every other
    wrapper-shaped row as a miss so the resolution path re-derives and self-heals
    it (a safe upstream re-resolution instead of a downstream gate abort). Concretely:

    * A row that is not a generated-complex wrapper is a real DB-resolved complex
      and is always reused as-is.
    * A generated-wrapper-shaped row is reusable only when it carries the
      authoritative ``generated`` flag, has species context
      (:func:`protein_species_context`), and every component carries the exact
      UniProt/DrugBank identity the gates require
      (:func:`has_protein_external_identity`, matching the gate — NOT gene-only).

    Note this checks identity/species on the cache row's own component, whereas the
    gates resolve each component to a declared payload protein and check it there.
    That difference can only make the predicate *stricter* than the gates (a legacy
    row whose bare-name component would resolve to a good declared protein is
    re-resolved rather than reused) — never looser, so it never lets a
    gate-failing wrapper be reused. Re-resolution is idempotent and self-healing;
    after the one-time cache purge no such row exists anyway.
    """

    if not isinstance(row, dict):
        return False
    if not is_generated_complex_wrapper(row):
        return True
    if row.get("generated") is not True:
        return False
    if not protein_species_context(row):
        return False
    components = _safe_list(row.get("components"))
    if not components:
        return False
    return all(has_protein_external_identity(component) for component in components)


def _merge_complex_resolution_into_row(
    complex_row: Dict[str, Any],
    result: Dict[str, Any],
    *,
    species_name: str = "",
) -> None:
    complex_row.setdefault("mapping_meta", {})
    if result.get("generated") is not None:
        complex_row["generated"] = bool(result.get("generated"))
    if result.get("generation_reason"):
        complex_row["generation_reason"] = str(result.get("generation_reason"))
    if result.get("pathbank_complex_id"):
        complex_row["pathbank_complex_id"] = int(result["pathbank_complex_id"])
        complex_row["mapping_meta"]["pathbank_complex_id"] = int(result["pathbank_complex_id"])
    if result.get("pathbank_protein_complex_id"):
        complex_row["pathbank_protein_complex_id"] = int(result["pathbank_protein_complex_id"])
        complex_row["mapping_meta"]["pathbank_protein_complex_id"] = int(result["pathbank_protein_complex_id"])
    if result.get("species_id"):
        complex_row["species_id"] = int(result["species_id"])
        complex_row["mapping_meta"]["species_id"] = int(result["species_id"])
    if species_name and not _canonical_name(str(complex_row.get("species") or complex_row.get("organism") or "")):
        complex_row["species"] = species_name
    if _safe_list(result.get("components")):
        complex_row["components"] = result["components"]
    complex_row["mapping_meta"]["provider"] = str(result.get("provider") or "PathBankDB")
    complex_row["mapping_meta"]["source"] = str(result.get("source") or "db")
    complex_row["mapping_meta"]["chosen_rule"] = str(result.get("chosen_rule") or "")
    complex_row["mapping_meta"]["confidence"] = float(result.get("confidence") or 0.0)
    complex_row["mapping_meta"]["candidates"] = _safe_list(result.get("candidates"))
    complex_row["mapping_meta"]["resolution"] = _safe_dict(result.get("resolution"))
    if _safe_list(result.get("issues")):
        complex_row["mapping_meta"]["issues"] = _safe_list(result.get("issues"))


def _protein_has_species_context(protein_row: Dict[str, Any], species_name: str = "") -> bool:
    """Return True if a protein row has species context usable for PathWhiz records."""
    hint = _species_hint_from_row(protein_row)
    return bool(
        _canonical_name(species_name)
        or hint.get("name")
        or hint.get("taxonomy_id")
        or hint.get("pathbank_species_id")
        or protein_row.get("species_id")
        or protein_row.get("pathbank_species_id")
    )


def _protein_component_from_row(protein_row: Dict[str, Any], protein_name: str) -> Dict[str, Any]:
    component: Dict[str, Any] = {"name": protein_name, "stoichiometry": 1}
    protein_id = _to_positive_int(protein_row.get("pathbank_protein_id"))
    if protein_id:
        component["pathbank_protein_id"] = protein_id
    mapped_ids = dict(_safe_dict(protein_row.get("mapped_ids")))
    meta_ids = _safe_dict(protein_row.get("mapping_meta"))
    for direct_key, mapped_key in [
        ("uniprot", "uniprot"),
        ("uniprot_id", "uniprot"),
        ("drugbank", "drugbank"),
        ("drugbank_id", "drugbank"),
    ]:
        value = str(protein_row.get(direct_key) or meta_ids.get(direct_key) or "").strip()
        if value and not mapped_ids.get(mapped_key):
            mapped_ids[mapped_key] = value
    if mapped_ids:
        component["mapped_ids"] = dict(mapped_ids)
    return component


def _reconcile_components_against_local_proteins(
    components: List[Dict[str, Any]],
    local_proteins: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    def _casefold_id(*values: Any) -> str:
        for value in values:
            text = str(value or "").strip()
            if text:
                return text.casefold()
        return ""

    def _local_name_aliases(protein: Dict[str, Any]) -> List[str]:
        values: List[str] = []
        name = _canonical_name(str(protein.get("name") or ""))
        if name:
            values.append(name)
        for field in ["aliases", "alias", "synonyms", "synonym"]:
            raw = protein.get(field)
            if isinstance(raw, str):
                values.extend(_split_synonyms(raw))
            elif isinstance(raw, list):
                for item in raw:
                    canonical = _canonical_name(str(item or ""))
                    if canonical:
                        values.append(canonical)
        return values

    local_by_uniprot: Dict[str, Dict[str, Any]] = {}
    local_by_pathbank_id: Dict[int, Dict[str, Any]] = {}
    local_by_name: Dict[str, Dict[str, Any]] = {}
    for protein in local_proteins:
        if not isinstance(protein, dict):
            continue
        mapped_ids = _safe_dict(protein.get("mapped_ids"))
        mapping_meta = _safe_dict(protein.get("mapping_meta"))
        uniprot = _casefold_id(
            protein.get("uniprot"),
            protein.get("uniprot_id"),
            mapped_ids.get("uniprot"),
            mapped_ids.get("uniprot_id"),
        )
        if uniprot:
            local_by_uniprot.setdefault(uniprot, protein)
        pathbank_id = _to_positive_int(
            protein.get("pathbank_protein_id")
            or mapped_ids.get("pathbank_protein_id")
            or mapping_meta.get("pathbank_protein_id")
        )
        if pathbank_id:
            local_by_pathbank_id.setdefault(pathbank_id, protein)
        for local_name in _local_name_aliases(protein):
            name_norm = _normalize_name(local_name)
            if name_norm:
                local_by_name.setdefault(name_norm, protein)

    reconciled: List[Dict[str, Any]] = []
    for component in components:
        if not isinstance(component, dict):
            reconciled.append(component)
            continue
        updated = dict(component)
        mapped_ids = _safe_dict(component.get("mapped_ids"))
        match: Optional[Dict[str, Any]] = None

        component_uniprot = _casefold_id(
            component.get("uniprot"),
            component.get("uniprot_id"),
            mapped_ids.get("uniprot"),
        )
        if component_uniprot:
            match = local_by_uniprot.get(component_uniprot)

        if match is None:
            component_pathbank_id = _to_positive_int(
                component.get("pathbank_protein_id")
                or mapped_ids.get("pathbank_protein_id")
            )
            if component_pathbank_id:
                match = local_by_pathbank_id.get(component_pathbank_id)

        if match is None:
            component_name = _normalize_name(_component_name(component))
            if component_name:
                match = local_by_name.get(component_name)

        if match is not None:
            local_name = _canonical_name(str(match.get("name") or ""))
            if local_name:
                updated["name"] = local_name
            protein_key = str(match.get("key") or "").strip()
            if protein_key:
                updated["protein_key"] = protein_key
        reconciled.append(updated)
    return reconciled


# ── F-116: a component match must not promote one enzyme to a superset complex ──
#
# ``map_enzyme_protein_to_complex`` resolves an enzyme by asking PathBank which
# complexes list that protein as a *component*
# (``_find_complexes_by_component_protein_id``). Being a component is not being
# the complex: on ``PMC12096016/strict`` EntE is a component of complex 3623
# (EntB, EntD, EntF, EntE), so the 2,3-DHB adenylation step -- EC 6.2.1.71, EntE
# alone -- was rewritten to carry three catalysts that do not perform it, and
# the separate EntF step collapsed onto the same actor.
#
# The rule these three helpers implement: a component match may stand only when
# the reaction that names the enzyme also accounts for **every other component**
# of the matched complex. A reaction that genuinely names the whole assembly
# keeps its DB complex; a reaction that names one subunit gets a wrapper around
# that subunit, which is the same shape the resolver already emits when PathBank
# has no candidate at all. The wrapper exists because the PathWhiz importer
# refuses a bare protein as a reaction enzyme -- that rationale is untouched.


def _enzyme_actor_identity_tokens(row: Any) -> Set[str]:
    """Tokens by which a reaction actor and a complex component are one protein.

    Identity first -- a UniProt/DrugBank accession or a PathBank protein id is
    proof of sameness. Normalized name and gene symbol are the fallback, and are
    the same keys :func:`_reconcile_components_against_local_proteins` already
    matches payload rows on, so the two seams cannot disagree about who is who.
    """

    if isinstance(row, str):
        row = {"name": row}
    if not isinstance(row, dict):
        return set()
    tokens: Set[str] = set()
    mapped_ids = _safe_dict(row.get("mapped_ids"))
    meta = _safe_dict(row.get("mapping_meta"))
    for container in (row, mapped_ids, _safe_dict(row.get("ids")), meta):
        for key, kind in (
            ("uniprot", "uniprot"),
            ("uniprot_id", "uniprot"),
            ("drugbank", "drugbank"),
            ("drugbank_id", "drugbank"),
        ):
            value = str(container.get(key) or "").strip().casefold()
            if value:
                tokens.add(f"{kind}::{value}")
    pathbank_id = _to_positive_int(
        row.get("pathbank_protein_id")
        or mapped_ids.get("pathbank_protein_id")
        or meta.get("pathbank_protein_id")
    )
    if pathbank_id:
        tokens.add(f"pathbank_protein_id::{pathbank_id}")
    for name_value in (
        row.get("name"),
        row.get("protein"),
        row.get("entity"),
        row.get("component"),
        row.get("gene_name"),
        row.get("gene"),
    ):
        norm = _normalize_name(str(name_value or ""))
        if norm:
            tokens.add(f"name::{norm}")
    return tokens


def _reaction_actor_identity_scope(
    reaction: Dict[str, Any],
    proteins_by_norm: Dict[str, Dict[str, Any]],
) -> Set[str]:
    """Every protein identity this reaction names as an enzyme or modifier.

    Computed ONCE per reaction, before either actor list is rewritten, so the
    ``modifiers`` pass and the ``enzymes`` pass judge the same reaction. Reading
    it per list would let the first pass' own rewrites change the second pass'
    answer.
    """

    scope: Set[str] = set()
    for key in ("enzymes", "modifiers"):
        for actor in _safe_list(reaction.get(key)):
            actor_dict = actor if isinstance(actor, dict) else {"entity": actor}
            if not isinstance(actor_dict, dict):
                continue
            actor_name, _actor_type, _role = _reaction_actor_name_and_type(actor_dict)
            if not actor_name:
                continue
            scope |= _enzyme_actor_identity_tokens({"name": actor_name})
            payload_row = proteins_by_norm.get(_normalize_name(actor_name))
            if payload_row is not None:
                scope |= _enzyme_actor_identity_tokens(payload_row)
    return scope


def _superset_complex_promotion_refusal(
    result: Dict[str, Any],
    protein_name: str,
    protein_row: Dict[str, Any],
    actor_scope: Set[str],
) -> Dict[str, Any]:
    """``{}`` when the promotion is legitimate; a refusal record when it is not.

    Legitimate, and deliberately left alone:

    * a one-component complex whose component IS this enzyme (EntC->1143,
      EntB->1189, EntA->1190, ALAS2->ALAS2 complex, CYP51A1->442);
    * a multi-component complex whose every component is named by this same
      reaction -- the reaction really does use the whole assembly;
    * a result carrying no components at all, which injects no catalyst and is
      handled by the existing missing-component path.
    """

    components = [
        component
        for component in _safe_list(result.get("components"))
        if isinstance(component, (dict, str))
    ]
    if not components:
        return {}
    scope = (
        set(actor_scope)
        | _enzyme_actor_identity_tokens(protein_row)
        | _enzyme_actor_identity_tokens({"name": protein_name})
    )
    uncovered = [
        _component_name(component) or "<unnamed>"
        for component in components
        if not (_enzyme_actor_identity_tokens(component) & scope)
    ]
    if not uncovered:
        return {}
    return {
        "protein": _canonical_name(protein_name),
        "protein_complex": _canonical_name(str(result.get("name") or "")),
        "pathbank_protein_complex_id": _to_positive_int(
            result.get("pathbank_protein_complex_id") or result.get("pathbank_complex_id")
        ),
        "component_count": len(components),
        "uncovered_components": uncovered,
    }


def _single_component_wrapper_result(
    protein_name: str,
    protein_row: Dict[str, Any],
    species: str,
    refused: Dict[str, Any],
    refusal: Dict[str, Any],
) -> Dict[str, Any]:
    """The wrapper a refused superset promotion falls back to.

    Byte-for-byte the shape ``map_enzyme_protein_to_complex`` already returns
    when PathBank has no candidate (``novel_enzyme_single_component_complex``),
    so nothing downstream meets a new kind of row: same ``generated`` flag, same
    ``generation_reason``, same single component built from the payload protein.
    ``provider``/``source`` are carried from the refused result because the
    database WAS consulted -- claiming otherwise would be a dishonest audit
    trail. Only the refusal reason is new.
    """

    species_id = (
        _to_positive_int(protein_row.get("species_id"))
        or _to_positive_int(_species_hint_from_row(protein_row).get("pathbank_species_id"))
        or _to_positive_int(refused.get("species_id"))
    )
    return _with_resolution(
        {
            "status": "unmapped",
            "reason": "component_match_superset_complex_refused",
            "provider": str(refused.get("provider") or "PathBankDB"),
            "source": str(refused.get("source") or "db"),
            "confidence": 0.0,
            "chosen_rule": "novel_enzyme_single_component_complex",
            "candidates": [],
            "name": _wrapper_complex_name(protein_name),
            "generated": True,
            "generation_reason": "single_protein_pathwhiz_wrapper",
            "species_id": species_id,
            "components": [_protein_component_from_row(protein_row, protein_name)],
            "issues": (
                []
                if (species_id or species)
                else [
                    {
                        "issue": "protein_complex_missing_species",
                        "reason": "component_match_superset_complex_refused",
                    }
                ]
            ),
            "refused_superset_complex": dict(refusal),
        },
        "novel",
        issue="component_match_superset_complex_refused",
        order_step="novel_enzyme_single_component_complex",
    )


# ── F-133: a GENERATED wrapper must not be re-resolved onto a superset complex ──
#
# C-086 closed the component-match path inside
# ``_rewrite_reaction_protein_enzymes_to_complexes``. The same attachment
# survived one stage later: the generic complex-mapping loop in ``map_payload``
# re-resolves EVERY protein_complex row, the generated wrappers included, and
# ``map_protein_complex_row``'s ``resolved_component_species`` rule accepts a
# single component candidate as ``matched`` without checking that the candidate's
# membership matches the row's. On ``PMC12096016/strict`` that gave ``EntF
# complex`` and ``EntD complex`` -- one-protein technical wrappers -- PathBank
# complex 3623 and all four of its components (F-133).
#
# A generated wrapper exists because the PathWhiz importer refuses a bare protein
# as a reaction enzyme. It represents ONE protein; it is not a biological claim
# about an assembly, so it has no standing to inherit an assembly's identity. A
# DECLARED complex row is a different object: it may still be enriched from
# partial components to the full database complex, which is correct grounding and
# is deliberately left alone.


def _declared_membership_identity_scope(
    complex_row: Dict[str, Any],
    local_proteins: List[Dict[str, Any]],
) -> Set[str]:
    """Every protein identity the complex row itself declares as a member.

    A row's own component list is the only membership claim it makes, so it is
    the scope a database candidate has to be covered by.

    **The declared components are reconciled first, with the same call the loop
    already applied to the result's components.** That is load-bearing and an
    earlier version of this function got it wrong.
    :func:`_reconcile_components_against_local_proteins` matches on uniprot,
    ``pathbank_protein_id``, canonical name **and alias/synonym lists**, and then
    RENAMES the component to the payload's canonical name. Judging reconciled
    result components against unreconciled declared ones therefore let the two
    sides spell the same protein differently -- a declared ``EntE`` whose payload
    row is canonically ``2,3-dihydroxybenzoate-AMP ligase`` with ``EntE`` as a
    synonym read as an uncovered stranger, i.e. the wrapper failed to cover
    itself. Reconciling both sides with one function is what makes the two seams
    agree by construction rather than by a claim in a docstring; the payload
    lookup below then only has to add the accession keys, because the name is
    already the payload's own.
    """

    by_uniprot: Dict[str, Dict[str, Any]] = {}
    by_pathbank_id: Dict[int, Dict[str, Any]] = {}
    by_norm: Dict[str, Dict[str, Any]] = {}
    for protein in local_proteins:
        if not isinstance(protein, dict):
            continue
        mapped_ids = _safe_dict(protein.get("mapped_ids"))
        meta = _safe_dict(protein.get("mapping_meta"))
        uniprot = str(
            protein.get("uniprot")
            or protein.get("uniprot_id")
            or mapped_ids.get("uniprot")
            or mapped_ids.get("uniprot_id")
            or ""
        ).strip().casefold()
        if uniprot:
            by_uniprot.setdefault(uniprot, protein)
        pathbank_id = _to_positive_int(
            protein.get("pathbank_protein_id")
            or mapped_ids.get("pathbank_protein_id")
            or meta.get("pathbank_protein_id")
        )
        if pathbank_id:
            by_pathbank_id.setdefault(pathbank_id, protein)
        norm = _normalize_name(str(protein.get("name") or ""))
        if norm:
            by_norm.setdefault(norm, protein)

    scope: Set[str] = set()
    for component in _reconcile_components_against_local_proteins(
        _safe_list(complex_row.get("components")),
        local_proteins,
    ):
        scope |= _enzyme_actor_identity_tokens(component)
        component_ids = _safe_dict(_safe_dict(component).get("mapped_ids"))
        payload_row = None
        uniprot = str(
            _safe_dict(component).get("uniprot")
            or _safe_dict(component).get("uniprot_id")
            or component_ids.get("uniprot")
            or ""
        ).strip().casefold()
        if uniprot:
            payload_row = by_uniprot.get(uniprot)
        if payload_row is None:
            pathbank_id = _to_positive_int(
                _safe_dict(component).get("pathbank_protein_id")
                or component_ids.get("pathbank_protein_id")
            )
            if pathbank_id:
                payload_row = by_pathbank_id.get(pathbank_id)
        if payload_row is None:
            payload_row = by_norm.get(_normalize_name(_component_name(component)))
        if payload_row is not None:
            scope |= _enzyme_actor_identity_tokens(payload_row)
    return scope


def _result_confers_complex_identity(result: Dict[str, Any]) -> bool:
    """Whether this result would actually give the row a database identity.

    F1. The refusal is about an identity being CONFERRED, so it may only be
    evaluated where one would be. Every non-``mapped`` return in
    :meth:`PathBankDbResolver.map_protein_complex_row` (``needs_species``,
    ``species_not_found``, the two ``ambiguous`` returns, ``novel_complex``) and
    ``db_unavailable`` in :func:`_map_complex_with_strategy` carry
    ``components = input_components`` -- the ROW'S OWN components -- and no
    complex id. Judging those refused the row against itself and, worse, wrote a
    refusal record naming ``candidates[0]`` of a lookup the resolver had
    explicitly declined to choose. A row that is offered nothing cannot be
    refused anything.

    The id test is kept alongside the status test rather than replaced by it: a
    result carrying an id is conferring one whatever it calls its status, and the
    component write is reachable from a non-``mapped`` result through the third
    assignment branch.
    """

    if str(result.get("status") or "") == "mapped":
        return True
    return bool(
        _to_positive_int(result.get("pathbank_complex_id"))
        or _to_positive_int(result.get("pathbank_protein_complex_id"))
    )


def _generated_wrapper_superset_identity_refusal(
    complex_row: Dict[str, Any],
    result: Dict[str, Any],
    local_proteins: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """``{}`` when this row may take this result's identity; a refusal when not.

    The judgement is C-086's :func:`_superset_complex_promotion_refusal`, reused
    rather than restated so one definition of "superset" governs both seams: a
    match stands only when every component the candidate carries is already an
    identity the row claims. What differs is only WHOSE claim is the yardstick --
    there the reaction that named the enzyme, here the wrapper's own declared
    membership.

    Deliberately left alone, and each is measured on ``PMC12096016/strict``:

    * any row that is not a generated wrapper (``Isochorismate synthase`` -> 1143,
      ``isochorismatase`` -> 1189, ``oxidoreductase (entA)`` -> 1190);
    * a wrapper whose candidate membership matches it exactly -- one component,
      that component being this very protein;
    * a result carrying no components, which injects no catalyst and is left to
      the existing missing-component path.
    """

    if not is_generated_complex_wrapper(complex_row):
        return {}

    # REV-C095 F2. The charter keys this on ``generation_reason:
    # single_protein_pathwhiz_wrapper`` specifically, and
    # ``is_generated_complex_wrapper`` is broader -- it is True for ANY
    # ``generated`` row. The other kind in the tree,
    # ``complex_named_source_entity_wrapper``
    # (``process_normalizer.py:4999-5005``), is created BECAUSE THE SOURCE TEXT
    # NAMED A COMPLEX. That is a biological claim about an assembly, which is the
    # declared row section 5 says must still be enriched, not the technical
    # artifact this card refuses. It is also emitted with ``components: []``, the
    # very shape that routes to the third assignment branch, so refusing it would
    # leave a source-named complex with neither components nor an id.
    #
    # A row with no reason at all is still in scope: that is the legacy-cache
    # marker ``is_generated_complex_wrapper`` recognises by
    # ``novel_enzyme_single_component_complex``, which IS the single-protein
    # wrapper rule.
    wrapper_meta = _safe_dict(complex_row.get("mapping_meta"))
    wrapper_reason = _normalize_name(
        str(complex_row.get("generation_reason") or wrapper_meta.get("generation_reason") or "")
    )
    if wrapper_reason and wrapper_reason != _normalize_name("single_protein_pathwhiz_wrapper"):
        return {}

    declared = _safe_list(complex_row.get("components"))
    anchor = declared[0] if len(declared) == 1 else None
    refusal = _superset_complex_promotion_refusal(
        result,
        _component_name(anchor) if anchor is not None else "",
        anchor if isinstance(anchor, dict) else {},
        _declared_membership_identity_scope(complex_row, local_proteins),
    )
    if not refusal:
        return {}

    refusal = dict(refusal)
    refusal["protein_complex_row"] = _canonical_name(str(complex_row.get("name") or ""))
    if not refusal.get("protein_complex"):
        # ``_complex_result_from_row`` carries the matched name on its candidate
        # rather than at the top level, so the record would otherwise name the
        # complex it refused as "".
        candidates = _safe_list(result.get("candidates"))
        head = candidates[0] if candidates and isinstance(candidates[0], dict) else {}
        refusal["protein_complex"] = _canonical_name(str(head.get("name") or ""))
    refusal["declared_component_count"] = len(declared)
    return refusal


def _wrapper_identity_refused_result(
    complex_row: Dict[str, Any],
    refused: Dict[str, Any],
    refusal: Dict[str, Any],
    local_proteins: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """The result a refused wrapper row falls back to: its OWN declared membership.

    The same shape :func:`_single_component_wrapper_result` already returns, so
    nothing downstream meets a new kind of row -- ``novel`` resolution, the
    ``novel_enzyme_single_component_complex`` rule
    :func:`is_generated_complex_wrapper` already recognises, no complex id, and
    the refusal recorded rather than hidden. It differs in one respect and for one
    reason: the components are the row's own instead of being rebuilt from a
    protein row, because at this seam the wrapper already carries them. A row that
    declares nothing therefore gains nothing -- inventing an unnamed component
    would be worse than leaving the list as found.

    ``provider``/``source`` are carried from the refused result because the
    database WAS consulted; claiming otherwise would be a dishonest audit trail.
    """

    species_id = _to_positive_int(complex_row.get("species_id")) or _to_positive_int(
        refused.get("species_id")
    )
    species = _canonical_name(
        str(complex_row.get("species") or complex_row.get("organism") or "")
    )
    issues = [
        issue
        for issue in _safe_list(refused.get("issues"))
        if _safe_dict(issue).get("issue") != "protein_complex_missing_components"
    ]
    if not species_id and not species:
        issues.append(
            {
                "issue": "protein_complex_missing_species",
                "reason": "generated_wrapper_superset_complex_identity_refused",
            }
        )
    return _with_resolution(
        {
            "status": "unmapped",
            "reason": "generated_wrapper_superset_complex_identity_refused",
            "provider": str(refused.get("provider") or "PathBankDB"),
            "source": str(refused.get("source") or "db"),
            "confidence": 0.0,
            "chosen_rule": "novel_enzyme_single_component_complex",
            "candidates": [],
            "generated": True,
            "generation_reason": "single_protein_pathwhiz_wrapper",
            "species_id": species_id,
            "components": _reconcile_components_against_local_proteins(
                _safe_list(complex_row.get("components")),
                local_proteins,
            ),
            "issues": issues,
            "refused_superset_complex": dict(refusal),
        },
        "novel",
        issue="generated_wrapper_superset_complex_identity_refused",
        order_step="novel_enzyme_single_component_complex",
    )


def _rewrite_reaction_protein_enzymes_to_complexes(
    mapped: Dict[str, Any],
    *,
    db: Optional[PathBankDbResolver],
    cache: MappingCache,
    global_organism: str,
    only_proteins: Optional[Set[str]] = None,
    pre_rewrite_actors: Optional[Dict[int, Any]] = None,
) -> Dict[str, Any]:
    """Rewrite protein enzyme/modifier references to protein_complex references.

    Also the protein endpoints of exportable interactions (ORCH-754b, D-104; L4 every PathWhiz type): PathWhiz
    has no bare-protein interaction member either, and they take the same wrapper.

    ``only_proteins`` (normalized names, ORCH-759e) limits the pass to the actor lists
    and interactions naming one of those proteins, and to those proteins' own actor
    rows; every other row is passed through as it stands. ``None`` is the whole pass.
    ``pre_rewrite_actors`` (one dict shared by both calls): the whole pass records there each
    reaction's scope and actor lists before rewriting them; the ``only_proteins`` pass judges
    F-116 against that record, re-read with today's identities, not against the rewritten lists.

    The rewrite exists because the PathWhiz importer refuses a bare protein as a
    reaction enzyme. It is **not** licence to change who catalyses the step: a
    PathBank complex may stand in for an enzyme only when this reaction accounts
    for every component of that complex (F-116). Anything else falls back to a
    single-component wrapper around the enzyme the reaction actually named.
    """
    entities = _safe_dict(mapped.setdefault("entities", {}))
    proteins = _safe_list(entities.setdefault("proteins", []))
    complexes = _safe_list(entities.setdefault("protein_complexes", []))
    processes = _safe_dict(mapped.setdefault("processes", {}))
    reactions = _safe_list(processes.get("reactions"))

    proteins_by_norm = {
        _normalize_name(str(row.get("name") or "")): row
        for row in proteins
        if isinstance(row, dict) and _canonical_name(str(row.get("name") or ""))
    }
    complexes_by_norm = {
        _normalize_name(str(row.get("name") or "")): row
        for row in complexes
        if isinstance(row, dict) and _canonical_name(str(row.get("name") or ""))
    }
    #: ``{(enzyme cache key, promotion was refused): wrapper display name}``.
    #: The refusal flag is part of the key because the SAME enzyme can be a
    #: legitimate whole-assembly match in one reaction and a refused superset
    #: promotion in another; a key without it would let the first reaction
    #: decide for every later one.
    cache_key_to_name: Dict[Tuple[str, bool], str] = {}
    #: ``{enzyme cache key: resolved row}`` -- the resolver/cache lookup memo the
    #: old single-key ``cache_key_to_name`` used to double as. Split out so the
    #: per-reaction refusal decision above cannot cost an extra database call.
    resolved_enzyme_complex_rows: Dict[str, Any] = {}
    dropped_protein_norms: set = set()
    #: Display name of each dropped protein, for the repair's audit trail. A
    #: normalized key ("alas2") is not something a reviewer can paste back.
    dropped_protein_names: Dict[str, str] = {}
    #: ``{dropped protein norm: wrapper display name}``. ``""`` means "no single
    #: wrapper" -- either none was found or two actor lists disagreed -- and the
    #: repair then leaves the references alone rather than guessing which complex
    #: inherited the function.
    dropped_protein_wrappers: Dict[str, str] = {}
    summary = {
        "reaction_protein_enzymes_rewritten_to_complexes": 0,
        "reaction_enzyme_complexes_db_matched": 0,
        "reaction_enzyme_complexes_novel": 0,
        "reaction_enzyme_complexes_unresolved": 0,
        "reaction_enzyme_proteins_dropped_no_external_id": 0,
        "reaction_enzyme_complexes_skipped_invalid_component": 0,
    }
    actions: List[Dict[str, Any]] = []

    def _species_for(protein_row: Dict[str, Any], actor: Dict[str, Any], reaction: Dict[str, Any]) -> str:
        for source in [actor, protein_row]:
            hint = _species_hint_from_row(source)
            if hint.get("name"):
                return str(hint["name"])
        return _canonical_name(str(global_organism or reaction.get("species") or reaction.get("organism") or ""))

    def _resolve_complex_name(
        protein_name: str,
        protein_row: Dict[str, Any],
        actor: Dict[str, Any],
        reaction: Dict[str, Any],
        actor_scope: Set[str],
        json_pointer: str,
        record: bool = True,
    ) -> Tuple[str, Dict[str, Any]]:
        species = _species_for(protein_row, actor, reaction)
        protein_id = _to_positive_int(protein_row.get("pathbank_protein_id"))
        cache_key = f"{_normalize_name(protein_name)}::{protein_id or ''}::{_normalize_name(species)}"
        cached = resolved_enzyme_complex_rows.get(cache_key)
        if cached is None:
            cached = cache.get("enzyme_complexes", cache_key)
        if cached is not None and not _is_reusable_complex_cache_row(cached):
            cached = None  # stale/legacy malformed wrapper row -> re-resolve & self-heal
        if cached is None:
            if db and db.available():
                cached = db.map_enzyme_protein_to_complex({**protein_row, "name": protein_name}, species)
            else:
                component = _protein_component_from_row(protein_row, protein_name)
                species_id = _to_positive_int(protein_row.get("species_id"))
                cached = _with_resolution(
                    {
                        "status": "unmapped",
                        "reason": "novel_complex",
                        "provider": "none",
                        "source": "none",
                        "confidence": 0.0,
                        "chosen_rule": "novel_enzyme_single_component_complex",
                        "candidates": [],
                        "name": _wrapper_complex_name(protein_name),
                        "generated": True,
                        "generation_reason": "single_protein_pathwhiz_wrapper",
                        "species_id": species_id,
                        "components": [component],
                        "issues": (
                            []
                            if (species_id or species)
                            else [{"issue": "protein_complex_missing_species", "reason": "db_unavailable"}]
                        ),
                    },
                    "novel",
                    issue="db_unavailable",
                    order_step="novel_enzyme_single_component_complex",
                )
            cache.set("enzyme_complexes", cache_key, cached)
        resolved_enzyme_complex_rows[cache_key] = cached

        result = _safe_dict(cached)
        result["components"] = _reconcile_components_against_local_proteins(
            _safe_list(result.get("components")),
            proteins,
        )
        # F-116. Judged on the reconciled components, so a component that is this
        # very protein under a database name (hexokinase -> "Hexokinase-3",
        # P52790) is recognised as itself rather than counted as an injected
        # stranger. The cache keeps the unrefused database row: the refusal is a
        # property of THIS reaction, not of the protein.
        refusal = _superset_complex_promotion_refusal(
            result, protein_name, protein_row, actor_scope
        )
        if refusal:
            result = _single_component_wrapper_result(
                protein_name, protein_row, species, result, refusal
            )
        if refusal and record:
            summary["reaction_enzyme_complex_superset_promotions_refused"] = (
                summary.get("reaction_enzyme_complex_superset_promotions_refused", 0) + 1
            )
            actions.append(
                {
                    "type": "reaction_enzyme_complex_superset_promotion_refused",
                    "json_pointer": json_pointer,
                    **refusal,
                    "protein_complex_used": _wrapper_complex_name(protein_name),
                    "reason": (
                        "a component match may not promote one enzyme onto a complex "
                        "whose other components this reaction does not name"
                    ),
                }
            )
        if (cache_key, bool(refusal)) in cache_key_to_name:
            return cache_key_to_name[(cache_key, bool(refusal))], {}

        complex_name = _canonical_name(str(result.get("name") or ""))
        if not complex_name:
            candidates = _safe_list(result.get("candidates"))
            if candidates and isinstance(candidates[0], dict):
                complex_name = _canonical_name(str(candidates[0].get("name") or ""))
        if not complex_name:
            complex_name = _wrapper_complex_name(protein_name)

        norm = _normalize_name(complex_name)
        complex_row = complexes_by_norm.get(norm)
        if complex_row is None:
            complex_row = {"name": complex_name}
            if species:
                complex_row["species"] = species
            complexes.append(complex_row)
            complexes_by_norm[norm] = complex_row
        if not _safe_list(result.get("components")) and not _safe_list(complex_row.get("components")):
            result["components"] = [_protein_component_from_row(protein_row, protein_name)]
        _merge_complex_resolution_into_row(complex_row, result, species_name=species)
        cache_key_to_name[(cache_key, bool(refusal))] = complex_name
        return complex_name, result

    def _rewrite_rows(
        rows: List[Any],
        pointer_prefix: str,
        reaction: Dict[str, Any],
        actor_scope: Set[str],
    ) -> List[Dict[str, Any]]:
        rewritten: List[Dict[str, Any]] = []
        # Pre-scan: count how many proteins in this list have external IDs so we
        # know if it's safe to drop unresolved ones (only drop if others remain).
        resolved_protein_count = 0
        for actor in rows:
            actor_dict = actor if isinstance(actor, dict) else {"entity": actor}
            if not isinstance(actor_dict, dict):
                continue
            aname, atype, _ = _reaction_actor_name_and_type(actor_dict)
            if not aname:
                continue
            aname_norm = _normalize_name(aname)
            if atype == "protein_complex" or aname_norm in complexes_by_norm:
                resolved_protein_count += 1
            elif atype in {"protein", ""} and aname_norm in proteins_by_norm:
                if has_protein_external_identity(proteins_by_norm[aname_norm]):
                    resolved_protein_count += 1

        for idx, actor in enumerate(rows):
            actor_dict = actor if isinstance(actor, dict) else {"entity": actor}
            if not isinstance(actor_dict, dict):
                continue
            name, actor_type, role = _reaction_actor_name_and_type(actor_dict)
            if only_proteins is not None and _normalize_name(name) not in only_proteins:
                rewritten.append(actor)
                continue
            if not name:
                continue
            name_norm = _normalize_name(name)
            if actor_type == "protein_complex" or name_norm in complexes_by_norm:
                canonical_row = {
                    "entity": complexes_by_norm.get(name_norm, {}).get("name", name),
                    "entity_type": "protein_complex",
                    "role": role or "catalyst",
                }
                # Carry the actor's supporting metadata across the rename, as the
                # protein->complex branch below does. Dropping it here discarded the
                # evidence behind every already-typed protein_complex actor.
                for keep_key in ["evidence", "confidence", "provenance", "biological_state"]:
                    if keep_key in actor_dict:
                        canonical_row[keep_key] = actor_dict[keep_key]
                rewritten.append(canonical_row)
                continue
            protein_row = proteins_by_norm.get(name_norm)
            if name_norm in dropped_protein_norms:
                # ORCH-792: folded into its wrapper in another actor list. Here the wrapper
                # takes its place (once); before, this list silently lost the enzyme.
                wrapper = dropped_protein_wrappers.get(name_norm, "")
                row_norms = {
                    _normalize_name(_reaction_actor_name_and_type(
                        other if isinstance(other, dict) else {"entity": other}
                    )[0])
                    for other in rows
                } | {_normalize_name(str(_safe_dict(done).get("entity") or "")) for done in rewritten}
                if wrapper and _normalize_name(wrapper) not in row_norms:
                    folded = {"entity": wrapper, "entity_type": "protein_complex", "role": role or "catalyst"}
                    for keep_key in ["evidence", "confidence", "provenance", "biological_state"]:
                        if keep_key in actor_dict:
                            folded[keep_key] = actor_dict[keep_key]
                    rewritten.append(folded)
                continue
            if actor_type not in {"protein", ""} or protein_row is None:
                rewritten.append(dict(actor_dict))
                continue
            # Drop proteins that have no external ID when other resolved
            # proteins exist in the same enzyme/modifier list. ORCH-792: the ROW is removed
            # only when a complex in this same list carries the protein as a component (the
            # wrapper below: it is redundant there); otherwise only the actor goes (next block).
            wrapper = ""
            if not has_protein_external_identity(protein_row) and resolved_protein_count > 0:
                wrappers = {
                    _canonical_name(str(complexes_by_norm[actor_norm].get("name") or ""))
                    for actor_norm in (
                        _normalize_name(_reaction_actor_name_and_type(
                            other if isinstance(other, dict) else {"entity": other}
                        )[0])
                        for other in rows
                    )
                    if actor_norm in complexes_by_norm
                    and any(
                        _normalize_name(_component_name(component)) == name_norm
                        for component in _safe_list(
                            complexes_by_norm[actor_norm].get("components")
                        )
                    )
                }
                wrapper = wrappers.pop() if len(wrappers) == 1 else ""
            if wrapper:
                if protein_row in proteins:
                    proteins.remove(protein_row)
                    # ORCH-792: the removal is recorded, as every other Stage-6 removal is.
                    _bucket = mapped.get("quarantined_proteins")
                    if not isinstance(_bucket, list):
                        _bucket = []
                        mapped["quarantined_proteins"] = _bucket
                    _bucket.append(
                        {
                            "name": _canonical_name(name),
                            "reason": "reaction_enzyme_protein_dropped_no_external_id",
                            "pass": "map_payload.enzyme_complex_rewrite",
                            "action": "folded_into_wrapper_complex",
                            "functional_replacement": wrapper,
                            "had_external_identity": False,
                            "original_row": deepcopy(protein_row),
                        }
                    )
                proteins_by_norm.pop(name_norm, None)
                dropped_protein_norms.add(name_norm)
                dropped_protein_names.setdefault(name_norm, name)
                # WHERE THIS PROTEIN'S FUNCTION WENT. This is the drop that
                # orphaned PMC12856317's four ``entity_2: ALAS2`` interactions:
                # the reaction listed both ``ALAS2`` (no accession) and the
                # complex ``ALAS2 homodimer``, so the protein was removed here as
                # redundant -- and nothing outside this actor list was told.
                #
                # The replacement is decided STRUCTURALLY, never by name
                # similarity: the wrapper is the complex in this same actor list
                # that carries the dropped protein as a component. Exactly one
                # such complex is a replacement; zero or several is a question
                # this frame cannot answer, and it records "" so the repair
                # leaves those references for strict validation to reject
                # clearly rather than reattributing the claim to a guess.
                # (ORCH-792: zero or several now keeps the row; only the actor leaves, below.)
                if name_norm in dropped_protein_wrappers:
                    if dropped_protein_wrappers[name_norm] != wrapper:
                        # Two actor lists put the same protein into different
                        # wrappers. Ambiguous -- do not guess.
                        dropped_protein_wrappers[name_norm] = ""
                else:
                    dropped_protein_wrappers[name_norm] = wrapper
                summary["reaction_enzyme_proteins_dropped_no_external_id"] += 1
                actions.append(
                    {
                        "type": "reaction_enzyme_protein_dropped_no_external_id",
                        "json_pointer": f"{pointer_prefix}/{idx}",
                        "protein": name,
                        "reason": "no UniProt or DrugBank identifier; other enzymes remain",
                    }
                )
                continue
            if not has_protein_external_identity(protein_row) and resolved_protein_count > 0:
                # ORCH-792 (KI-007, D-115 s3): no wrapper carries it, so it leaves THIS actor
                # list only (the reaction keeps the enzymes that resolved) and the ROW STAYS:
                # its interactions, its other reactions (lone there: D-070 Unknown-backed
                # complex) and the family conversion (PKC) still see it, and strict quarantine
                # records whatever becomes of it. Before, the row was deleted here unrecorded.
                _bucket = mapped.get("quarantined_proteins")
                if not isinstance(_bucket, list):
                    _bucket = []
                    mapped["quarantined_proteins"] = _bucket
                _bucket.append(
                    {
                        "name": _canonical_name(name),
                        "reason": "reaction_enzyme_protein_dropped_no_external_id",
                        "pass": "map_payload.enzyme_complex_rewrite",
                        "action": "dropped_from_reaction_actor_list",
                        "process": str(reaction.get("name") or ""),
                        "json_pointer": f"{pointer_prefix}/{idx}",
                        "row_kept": True,
                        "had_external_identity": False,
                    }
                )
                summary["reaction_enzyme_proteins_dropped_no_external_id"] += 1
                actions.append(
                    {
                        "type": "reaction_enzyme_protein_dropped_no_external_id",
                        "json_pointer": f"{pointer_prefix}/{idx}",
                        "protein": name,
                        "reason": "no UniProt or DrugBank identifier; other enzymes remain",
                        "row_kept": True,
                    }
                )
                continue
            species = _species_for(protein_row, actor_dict, reaction)
            if not has_protein_external_identity(protein_row) or not _protein_has_species_context(protein_row, species):
                rewritten.append(dict(actor_dict))
                summary["reaction_enzyme_complexes_skipped_invalid_component"] += 1
                missing: List[str] = []
                if not _protein_has_species_context(protein_row, species):
                    missing.append("species")
                if not has_protein_external_identity(protein_row):
                    missing.append("uniprot_or_drugbank")
                actions.append(
                    {
                        "type": "reaction_enzyme_complex_wrapper_skipped_invalid_component",
                        "json_pointer": f"{pointer_prefix}/{idx}",
                        "protein": name,
                        "missing": missing,
                        "reason": "single-protein PathWhiz complex wrapper requires a mapped protein component",
                    }
                )
                continue
            complex_name, result = _resolve_complex_name(
                name,
                protein_row,
                actor_dict,
                reaction,
                actor_scope,
                f"{pointer_prefix}/{idx}",
            )
            updated = {
                "entity": complex_name,
                "entity_type": "protein_complex",
                "role": role or "catalyst",
            }
            for keep_key in ["evidence", "confidence", "provenance", "biological_state"]:
                if keep_key in actor_dict:
                    updated[keep_key] = actor_dict[keep_key]
            rewritten.append(updated)
            summary["reaction_protein_enzymes_rewritten_to_complexes"] += 1
            resolution_status = str(_safe_dict(result.get("resolution")).get("status") or "")
            if result.get("status") == "mapped":
                summary["reaction_enzyme_complexes_db_matched"] += 1
            elif resolution_status == "novel":
                summary["reaction_enzyme_complexes_novel"] += 1
            else:
                summary["reaction_enzyme_complexes_unresolved"] += 1
            actions.append(
                {
                    "type": "reaction_enzyme_protein_rewritten_to_complex",
                    "json_pointer": f"{pointer_prefix}/{idx}",
                    "protein": name,
                    "protein_complex": complex_name,
                    "resolution_status": resolution_status or str(result.get("status") or ""),
                }
            )
        return rewritten

    def _merge_actor_row(target: Dict[str, Any], other: Dict[str, Any]) -> None:
        """Fold ``other`` into ``target``, keeping the richer evidence of the two."""
        for field in ("evidence", "source_refs"):
            incoming = other.get(field)
            if not incoming:
                continue
            existing = target.get(field)
            if not existing:
                target[field] = incoming
            elif isinstance(existing, list) and isinstance(incoming, list):
                target[field] = existing + [row for row in incoming if row not in existing]
            elif isinstance(existing, str) and isinstance(incoming, str) and incoming not in existing:
                target[field] = f"{existing} {incoming}".strip()
        for value in (other.get("confidence"),):
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                current = target.get("confidence")
                if not isinstance(current, (int, float)) or isinstance(current, bool) or value > current:
                    target["confidence"] = value
        # An observed actor outranks an inferred one.
        rank = {"extracted": 3, "curated": 2, "enriched": 1, "inferred": 0}
        if rank.get(str(other.get("provenance") or ""), -1) > rank.get(str(target.get("provenance") or ""), -1):
            target["provenance"] = other["provenance"]

    def _dedupe_actor_rows(rows: List[Any], pointer_prefix: str) -> List[Any]:
        """Collapse actor rows that only became identical during complex rewriting.

        Two genuinely different protein names can resolve to one PathWhiz complex —
        a catalyst promoted from a reaction's inputs and the enzyme the paper named,
        for instance — and this is the single point where that collision becomes
        visible. Left in place, the export gate rejects the reaction with
        ``duplicate_reaction_enzyme_complex``, once per collection since it tracks
        ``enzymes`` and ``modifiers`` separately. Rows are merged rather than
        discarded so no evidence is lost.
        """
        deduped: List[Any] = []
        index_by_key: Dict[Tuple[str, str, str, str], int] = {}
        for idx, row in enumerate(rows):
            if not isinstance(row, dict):
                deduped.append(row)
                continue
            name = _normalize_name(
                str(row.get("entity") or row.get("protein_complex") or row.get("protein") or "")
            )
            if not name:
                deduped.append(row)
                continue
            key = (
                name,
                str(row.get("entity_type") or ""),
                str(row.get("role") or ""),
                str(row.get("biological_state") or ""),
            )
            target_idx = index_by_key.get(key)
            if target_idx is None:
                index_by_key[key] = len(deduped)
                deduped.append(row)
                continue
            _merge_actor_row(deduped[target_idx], row)
            summary["reaction_enzyme_duplicate_actors_merged"] = (
                summary.get("reaction_enzyme_duplicate_actors_merged", 0) + 1
            )
            actions.append(
                {
                    "type": "reaction_enzyme_duplicate_actor_merged",
                    "json_pointer": f"{pointer_prefix}/{idx}",
                    "entity": row.get("entity"),
                    "reason": "distinct source names resolved to the same protein complex",
                }
            )
        return deduped

    for ridx, reaction in enumerate(reactions):
        if not isinstance(reaction, dict):
            continue
        # F-116. Taken before either list is rewritten: this is the set of
        # protein identities the reaction itself puts forward as acting on the
        # step, and it is what decides whether a PathBank complex may stand in
        # for one of them.
        actor_scope = _reaction_actor_identity_scope(reaction, proteins_by_norm)
        if pre_rewrite_actors is not None and only_proteins is None:
            pre_rewrite_actors[id(reaction)] = (
                actor_scope, {key: list(_safe_list(reaction.get(key))) for key in ("enzymes", "modifiers")}
            )
        elif pre_rewrite_actors is not None and id(reaction) in pre_rewrite_actors:
            # ORCH-759e repair 1: the reaction as written, not as already rewritten (a
            # sibling now reads "X complex"), with the identities Phase 2 has since added.
            recorded_scope, recorded_actors = pre_rewrite_actors[id(reaction)]
            actor_scope = recorded_scope | _reaction_actor_identity_scope(recorded_actors, proteins_by_norm)
        for key in ["modifiers", "enzymes"]:
            rows = _safe_list(reaction.get(key))
            if not rows or (only_proteins is not None and not any(
                _normalize_name(_reaction_actor_name_and_type(row)[0]) in only_proteins for row in rows
            )):
                continue
            pointer = f"/processes/reactions/{ridx}/{key}"
            reaction[key] = _dedupe_actor_rows(
                _rewrite_rows(rows, pointer, reaction, actor_scope), pointer
            )

    # ── Interaction endpoints (ORCH-754b, D-104) ─────────────────────────────
    #
    # PathWhiz has no bare-protein interaction member: an interaction element is a
    # Compound, ElementCollection, NucleicAcid, ProteinComplex or Bound, and
    # PathBank draws protein regulation between single-protein complexes
    # (reference/PW687775.pwml, interaction 15843). So a protein endpoint gets the
    # enzyme wrapper -- the same ``_resolve_complex_name``, cache and F-116 superset
    # refusal -- built here, before the freeze, never by the exporter (merge rule 8).
    # Only a row the PWML can carry is wrapped: its word must have a PathWhiz type (L4: the
    # signed types and, since D-W26, Binding / Regulation / Catalysis / Modification /
    # Unspecified -- ``pwml_export_interaction_type``), and every
    # protein endpoint must have the species and UniProt/DrugBank identity the
    # generated-complex gates require (``ir.validate_required_pwml_contract``), so a
    # wrapper never turns a withheld row into a broken complex. Anything else is left
    # as written; the exporter withholds it and its own record names the reason.
    # NOTHING about these rows is written to this report -- no counter, no action, no
    # superset-refusal record: the report reaches the interactive curator's prompt
    # (``interactive_curator.compact_mapping_misses``, which copies the summary dict
    # whole), and D-104's 2026-10-20 ruling keeps every LLM input as the base produced
    # it. The rewrite is recorded where it happens: the endpoint now names a wrapper row
    # carrying ``generated`` / ``generation_reason``, and the IR's verdict says the rest.
    # Runs before the dropped-protein repair below, so it only sees declared proteins.

    def _alias_key(value: Any) -> str:
        return " ".join(str(value or "").casefold().split())

    # The exporter also resolves an endpoint through a protein's other names
    # (``ir.build_pwml_ir`` registers name, raw_name, short_name, common_name and
    # synonyms). Matched here only exactly (case and spacing aside), which is
    # narrower than the exporter's own normalization, and only when ONE protein
    # carries the name -- so this never picks a protein the exporter would not.
    proteins_by_alias: Dict[str, List[Dict[str, Any]]] = {}
    for row in proteins_by_norm.values():
        names = [row.get(f) for f in ("name", "raw_name", "short_name", "common_name")]
        for alias in {_alias_key(a) for a in [*names, *_safe_list(row.get("synonyms"))] if _alias_key(a)}:
            proteins_by_alias.setdefault(alias, []).append(row)
    # Fail closed (round 2): an endpoint whose name -- or the alias it matched -- also
    # names a nucleic acid, compound or element collection is not known to be the
    # protein (an sRNA's ``entC`` mRNA target), so no endpoint of that row is wrapped
    # and the exporter withholds it as ``ambiguous_protein_endpoint``. Compared with
    # this stage's own normalization, which is looser than the exporter's, so it
    # refuses at least everything the exporter would call ambiguous.
    #
    # ORCH-791 (ORCH-789 C1): a gene and a protein sharing a bare symbol ("CHLH") are
    # split by ORCH-782's ``_split_gene_protein_names`` in quarantine, after this stage.
    # Read here unsplit, "HY5 activates CHLH (expression)" named a clash, so its
    # identified regulator HY5 was left bare and withheld. The split's own decision is
    # taken on a name-only copy, and the endpoints are judged as quarantine will see
    # them: a gene-role target is the gene (not wrapped), the bare symbol left over is
    # the protein's alone, and a row the split cannot decide is skipped as before. The
    # split itself still runs, and records its omissions, in quarantine.
    from t2pw.pipeline.strict_quarantine import _split_gene_protein_names

    interactions = _safe_list(processes.get("interactions"))
    split_view: Dict[str, Any] = {
        "entities": {
            bucket: [{"name": row.get("name")} for row in _safe_list(entities.get(bucket)) if isinstance(row, dict)]
            for bucket in ("proteins", "nucleic_acids")
        },
        "processes": {"interactions": deepcopy(interactions)},
    }
    split_undecided = {index for _bucket, index in _split_gene_protein_names(split_view)}
    split_genes = {_normalize_name(str(row.get("name") or "")) for row in _safe_list(entities.get("nucleic_acids"))
                   if isinstance(row, dict)} - {
        _normalize_name(str(row.get("name") or "")) for row in split_view["entities"]["nucleic_acids"]
    }
    other_kind_names = {
        _normalize_name(str(alias))
        for bucket in ("compounds", "nucleic_acids", "element_collections")
        for row in _safe_list(entities.get(bucket))
        if isinstance(row, dict)
        for alias in [*(row.get(f) for f in ("name", "raw_name", "short_name", "common_name")),
                      *_safe_list(row.get("synonyms"))]
        if _normalize_name(str(alias or ""))
        and not (bucket == "nucleic_acids" and alias == row.get("name") and _normalize_name(str(alias)) in split_genes)
    }

    for iidx, interaction in enumerate(interactions):
        if not isinstance(interaction, dict) or iidx in split_undecided or not pwml_export_interaction_type(
            interaction_relationship_word(interaction)
        ):
            continue
        # L4 ruling: a row with no relationship word and no evidence stays withheld; no wrapper.
        if not relationship_stated(interaction) and not str(interaction.get("evidence") or "").strip():
            continue
        endpoints: List[Tuple[str, str, Dict[str, Any]]] = []
        shared_name = False
        as_split = _safe_dict(split_view["processes"]["interactions"][iidx])
        # The exporter's own field precedence for each side.
        for fields in (("left", "entity_1", "source"), ("right", "entity_2", "target")):
            field = next((f for f in fields if interaction.get(f)), "")
            written = _canonical_name(str(as_split.get(field) or "")) if field else ""
            norm = _normalize_name(written)
            if not norm or norm in complexes_by_norm:
                continue
            row = proteins_by_norm.get(norm)
            if row is None and len(proteins_by_alias.get(_alias_key(written), [])) == 1:
                row = proteins_by_alias[_alias_key(written)][0]
            if row is not None:
                shared_name = shared_name or norm in other_kind_names
                # The wrapper is named after, and holds, the declared protein.
                endpoints.append((field, _canonical_name(str(row.get("name") or written)), row))
        if not endpoints or shared_name or (only_proteins is not None and not any(
            _normalize_name(name) in only_proteins for _field, name, _row in endpoints
        )):
            continue
        # A complex already named like this protein's wrapper. Its own one-protein
        # wrapper (built for it as an enzyme, or on an earlier pass) is reused as it
        # stands; any other complex is never borrowed, because pointing the endpoint
        # at a declared assembly would add its other members to the interaction.
        named = {
            name: complexes_by_norm.get(_normalize_name(_wrapper_complex_name(name)))
            for _field, name, _row in endpoints
        }
        # L4: the one component may carry another name of the same protein (idx 7: the
        # "GluTR1 complex" wrapper holds "HEMA1", UniProt P42804 like the protein GluTR1);
        # the same UniProt/DrugBank identity makes it this protein's own wrapper too.
        protein_rows = {name: prow for _field, name, prow in endpoints}
        own_wrapper = {
            name: row is not None
            and is_generated_complex_wrapper(row)
            and len(_safe_list(row.get("components"))) == 1
            and (
                _normalize_name(_component_name(_safe_list(row.get("components"))[0])) == _normalize_name(name)
                or bool(protein_external_identity(protein_rows[name]))
                and protein_external_identity(_safe_list(row.get("components"))[0])
                == protein_external_identity(protein_rows[name])
            )
            for name, row in named.items()
        }
        if not all(
            protein_species_context(row)
            and has_protein_external_identity(row)
            and not is_pathbank_unknown_protein(row)  # the sentinel's accession names no protein
            and (named[name] is None or own_wrapper[name])
            for _field, name, row in endpoints
        ):
            continue
        for field, name, row in endpoints:
            pointer = f"/processes/interactions/{iidx}/{field}"
            if own_wrapper[name]:
                complex_name = _canonical_name(str(named[name].get("name") or ""))
            else:
                complex_name, _result = _resolve_complex_name(
                    name, row, {}, interaction, set(), pointer, record=False
                )
            interaction[field] = complex_name

    # ── The references the drops above orphaned ──────────────────────────────
    #
    # Run once, after every actor list has been rewritten, so the wrapper each
    # dropped protein was folded into is final. Interactions, reaction
    # inputs/outputs and transport cargo all name entities by string and none of
    # them are touched by the loop above -- which is why PMC12856317 shipped four
    # interactions pointing at a protein no bucket declared, and failed the
    # strict gate on all four.
    if dropped_protein_norms:
        repair = repair_entity_references(
            mapped,
            [
                ReplacementRecord(
                    old_name=dropped_protein_names.get(norm, norm),
                    sentinel_name=_PATHBANK_UNKNOWN_PROTEIN_NAME,
                    functional_replacement=dropped_protein_wrappers.get(norm, ""),
                    reason="reaction_enzyme_protein_dropped_no_external_id",
                )
                for norm in sorted(dropped_protein_norms)
            ],
        )
        for rewrite in _safe_list(repair.get("rewrites")):
            actions.append(
                {
                    "type": "dropped_protein_process_reference_repaired",
                    **_safe_dict(rewrite),
                }
            )
        summary["dropped_protein_process_references_repaired"] = int(
            _safe_dict(repair.get("summary")).get("references_rewritten", 0)
        )

    return {"summary": summary, "actions": actions}


_PATHBANK_UNKNOWN_PROTEIN_ID = PATHBANK_UNKNOWN_PROTEIN_ID
_PATHBANK_UNKNOWN_PROTEIN_NAME = PATHBANK_UNKNOWN_PROTEIN_NAME
_PATHBANK_UNKNOWN_PROTEIN_UNIPROT = PATHBANK_UNKNOWN_PROTEIN_UNIPROT
_PATHBANK_UNKNOWN_SPECIES_NAME = "Arabidopsis thaliana"
_PATHBANK_UNKNOWN_SPECIES_ID = 4
_PATHBANK_UNKNOWN_TAXONOMY_ID = "3702"
_PATHBANK_UNKNOWN_FALLBACK_RULE = PATHBANK_UNKNOWN_FALLBACK_RULE

# Species sources that are EVIDENCE ABOUT THIS ROW. Both members are entity-
# scoped: ``explicit_entity_species`` is what the entity itself stated, and
# ``biological_state_species`` comes from the row's own biological state.
# Everything else is inference and stays out:
#
# * ``gap_resolver_llm`` -- an LLM's guess; preserving it would launder a guess
#   into a confident answer.
# * ``novel_species`` -- records the ABSENCE of a source ("Unknown species",
#   confidence 0.0). The TRAP-3 population (D-070 § O-1b).
# * ``single_pathway_species`` -- ``_single_pathway_species_hint`` fires only
#   when the payload declares exactly one species, then applies it to a row that
#   never stated its own: payload-scoped inference, not entity evidence, and the
#   only candidate here that is not about the row. THE CHARTER LISTS IT, at
#   ``docs/pwml_recovery_sprint/prompts/C-099.md`` § 4. Ruled out 2026-08-27
#   (REV-099 Finding 1) and the charter amended to match at ``e45bfdb``; the
#   argument, the counter-argument and the measured 4/2 split live there.
#   Reverse in one line -- add the string back -- if the product owner ever
#   rules that pathway-scoped species is evidence.
_SOURCE_SUPPORTED_SPECIES_SOURCES = frozenset(
    {"explicit_entity_species", "biological_state_species"})
_PATHBANK_UNKNOWN_SPECIES_FIELDS: Dict[str, Any] = {
    "species": _PATHBANK_UNKNOWN_SPECIES_NAME,
    "organism": _PATHBANK_UNKNOWN_SPECIES_NAME,
    "species_id": _PATHBANK_UNKNOWN_SPECIES_ID,
    "pathbank_species_id": _PATHBANK_UNKNOWN_SPECIES_ID,
}


def _wrapper_species_fields(complex_row: Dict[str, Any]) -> Dict[str, Any]:
    """Species fields the PathBank ``Unknown`` wrapper build may write.

    ``hydrate_species_references`` resolves species per row long before this
    fallback builds its one-protein functional wrapper. Where that resolution
    was source-supported, ``{}`` is returned so it stands untouched: a later
    stage may not undo a valid earlier resolution (D-070 § O-1). Otherwise the
    sentinel record's own species applies exactly as before, so wrappers with
    nothing resolved keep TRAP-3 protection (D-070 § O-1b).

    THE EXCEPTION TO THAT HEADLINE: where the row's own visible species fields
    contradict its resolution record, this refuses to arbitrate -- the sentinel
    species applies as today and both sides are recorded. So a wrapper that DOES
    carry a source-supported species can still ship Arabidopsis. Deliberate and
    never silent, but not what the one-line summary of this card suggests.

    A note lands under ``mapping_meta.species_preservation`` only when it says
    something: a species preserved, or a contradiction to surface.
    """

    ref = _safe_dict(complex_row.get("species_ref")) or _safe_dict(
        _safe_dict(complex_row.get("mapping_meta")).get("species_resolution"))
    resolved = _canonical_name(str(ref.get("name") or ""))
    source = _canonical_name(str(ref.get("source") or ""))
    note: Dict[str, Any] = {
        "resolution_source": source,
        "resolved_species": resolved,
        "placeholder_record": {"name": _PATHBANK_UNKNOWN_SPECIES_NAME, "species_id": _PATHBANK_UNKNOWN_SPECIES_ID},
        "contradictions": [],
    }

    def _attach() -> None:
        complex_row.setdefault("mapping_meta", {})["species_preservation"] = note

    def _placeholder(reason: str) -> Dict[str, Any]:
        note["decision"] = "placeholder_species_applied"
        note["reason"] = reason
        if note["contradictions"]:
            _attach()
        return dict(_PATHBANK_UNKNOWN_SPECIES_FIELDS)

    if not resolved or _normalize_name(resolved) == _normalize_name("Unknown species"):
        return _placeholder("no_resolved_species")
    if source not in _SOURCE_SUPPORTED_SPECIES_SOURCES:
        return _placeholder("species_source_is_inference_not_evidence")

    ref_sid = _to_positive_int(ref.get("pathbank_species_id") or ref.get("species_id"))
    ref_tax = _canonical_name(str(ref.get("taxonomy_id") or ""))
    disagree: Dict[str, Any] = {}
    for key in ("species", "species_name", "organism"):
        value = _canonical_name(str(complex_row.get(key) or ""))
        if value and _normalize_name(value) != _normalize_name(resolved):
            disagree[key] = value
    for key in ("species_id", "pathbank_species_id"):
        sid = _to_positive_int(complex_row.get(key))
        if ref_sid is not None and sid is not None and sid != ref_sid:
            disagree[key] = sid
    row_tax = _canonical_name(str(complex_row.get("taxonomy_id") or ""))
    if row_tax and ref_tax and row_tax != ref_tax:
        disagree["taxonomy_id"] = row_tax
    if disagree:
        note["contradictions"].append(
            {"kind": "row_species_fields_disagree_with_resolution", "fields": disagree})
        return _placeholder("row_species_fields_disagree_with_resolution")

    if _normalize_name(resolved) != _normalize_name(_PATHBANK_UNKNOWN_SPECIES_NAME):
        note["contradictions"].append(
            {"kind": "preserved_species_differs_from_placeholder_record", "entity_species": resolved})
    note["decision"] = "resolved_species_preserved"
    _attach()
    return {}


def _apply_pathbank_unknown_enzyme_fallback(mapped: Dict[str, Any]) -> Dict[str, Any]:
    """Use PathBank's Unknown protein only for still-unresolved reaction enzymes.

    This is deliberately a Stage 6 structural fallback.  It runs after normal
    protein and complex mapping, retains the functional enzyme name on the
    complex, and uses the known PathBank sentinel only as its component.
    """

    entities = _safe_dict(mapped.setdefault("entities", {}))
    proteins = _safe_list(entities.setdefault("proteins", []))
    complexes = _safe_list(entities.setdefault("protein_complexes", []))
    processes = _safe_dict(mapped.setdefault("processes", {}))
    reactions = _safe_list(processes.get("reactions"))
    pathway_organism = _extract_global_organism(mapped)
    compound_names = {  # ORCH-797c: the reference key, as compound_name_block_rule reads it (D-120 § 1)
        reference_key(str(row.get("name") or ""))
        for row in _safe_list(entities.get("compounds"))
        if isinstance(row, dict) and reference_key(str(row.get("name") or ""))
    }
    summary = {
        "reaction_enzyme_unknown_fallbacks": 0,
        "transporter_unknown_fallbacks": 0,
        "unknown_sentinel_proteins_added": 0,
        "unknown_sentinel_proteins_reused": 0,
        "unknown_fallback_complexes_created": 0,
        "unknown_fallback_complexes_reused": 0,
        "unknown_fallbacks_skipped_non_enzyme_reference": 0,
        "unknown_fallbacks_skipped_unusable_name": 0,
        "unknown_fallbacks_skipped_real_mapping": 0,
        "unknown_fallbacks_skipped_no_role_evidence": 0,
        "unsupported_process_claims_quarantined": 0,
    }
    actions: List[Dict[str, Any]] = []

    def _row_pathbank_protein_id(row: Dict[str, Any]) -> Optional[int]:
        return _to_positive_int(
            row.get("pathbank_protein_id")
            or _safe_dict(row.get("mapped_ids")).get("pathbank_protein_id")
            or _safe_dict(row.get("mapping_meta")).get("pathbank_protein_id")
        )

    def _is_unknown_sentinel(row: Dict[str, Any]) -> bool:
        return is_pathbank_unknown_protein(row)

    def _has_real_protein_identity(row: Dict[str, Any]) -> bool:
        return has_protein_external_identity(row) and not _is_unknown_sentinel(row)

    def _usable_functional_name(name: str) -> bool:
        norm = _normalize_name(name)
        if not norm:
            return False
        reduced = re.sub(r"\b(protein|enzyme|complex|catalyst)\b", " ", norm)
        reduced = re.sub(r"\s+", " ", reduced).strip()
        return reduced not in {
            "",
            "unknown",
            "uncharacterized",
            "uncharacterised",
            "hypothetical",
            "unnamed",
            "putative unknown",
        }

    def _participant_name(value: Any) -> str:
        if isinstance(value, str):
            return _canonical_name(value)
        row = _safe_dict(value)
        for key in ("entity", "name", "protein", "protein_complex", "compound", "element"):
            name = _canonical_name(str(row.get(key) or ""))
            if name:
                return name
        return ""

    def _has_disqualifying_reference(name_norm: str, *, allowed_role: str) -> bool:
        """Return True if ``name_norm`` appears anywhere outside its allowed fallback role.

        ``allowed_role`` is either "enzyme" (reaction catalyst/enzyme) or
        "transporter" (transport transporter). Any other appearance -- a
        reaction input/output, a modifier that isn't the allowed role, the
        *other* allowed role, transport cargo, an interaction participant, or
        a complex component -- disqualifies the protein from that role's
        Unknown-sentinel fallback, since the fallback is only for proteins
        that are otherwise nowhere else in the payload.
        """
        if not name_norm:
            return False
        for reaction in reactions:
            if not isinstance(reaction, dict):
                continue
            for field in ("inputs", "outputs"):
                if any(_normalize_name(_participant_name(item)) == name_norm for item in _safe_list(reaction.get(field))):
                    return True
            if allowed_role != "enzyme" and any(
                _normalize_name(_participant_name(item)) == name_norm
                for item in _safe_list(reaction.get("enzymes"))
            ):
                return True
            for modifier in _safe_list(reaction.get("modifiers")):
                modifier_row = _safe_dict(modifier)
                role = _canonical_name(str(modifier_row.get("role") or "")).casefold()
                if _normalize_name(_participant_name(modifier)) != name_norm:
                    continue
                if allowed_role == "enzyme" and role in {"catalyst", "enzyme"}:
                    continue
                return True
        for transport in _safe_list(processes.get("transports")):
            if not isinstance(transport, dict):
                continue
            if _normalize_name(_participant_name(transport.get("cargo"))) == name_norm:
                return True
            transporter_match = any(
                _normalize_name(_participant_name(item)) == name_norm
                for item in _safe_list(transport.get("transporters"))
            )
            if transporter_match and allowed_role != "transporter":
                return True
        for interaction in _safe_list(processes.get("interactions")):
            if not isinstance(interaction, dict):
                continue
            for field in ("entity_1", "entity_2"):
                if _normalize_name(_participant_name(interaction.get(field))) == name_norm:
                    return True
            if any(
                _normalize_name(_participant_name(item)) == name_norm
                for item in _safe_list(interaction.get("participants"))
            ):
                return True
        for complex_row in complexes:
            if not isinstance(complex_row, dict):
                continue
            if any(
                _normalize_name(_component_name(item)) == name_norm
                for item in _safe_list(complex_row.get("components"))
            ):
                return True
        return False

    def _has_non_enzyme_reference(name_norm: str) -> bool:
        return _has_disqualifying_reference(name_norm, allowed_role="enzyme")

    def _has_non_transporter_reference(name_norm: str) -> bool:
        return _has_disqualifying_reference(name_norm, allowed_role="transporter")

    def _role_evidence(
        actor_dict: Dict[str, Any],
        source_row: Optional[Dict[str, Any]],
        *,
        name: str,
        role: str,
        allowed_role: str,
    ) -> Dict[str, Any]:
        """What authorizes the fallback for this actor, stated for what it is.

        Canonical membership in ``reactions[].enzymes`` or
        ``transports[].transporters`` is enough to authorize the placeholder --
        the payload asserts the role there and nowhere else does it mean
        anything. But membership is a *structural* assertion, not a sourced one,
        so it is recorded as ``role_basis="canonical_actor_membership"`` and
        ``direct_evidence_present`` says separately whether the actor or its
        protein row actually carries evidence/provenance/source_refs. Calling
        the collection itself "direct evidence" would be the same dishonest
        audit trail this policy exists to remove.

        Two things withdraw the authorization outright:

        * the declared role is not the one the collection means -- an inhibitor
          or a substrate parked in ``enzymes`` is not a catalysis claim; and
        * the actor names a compound, which cannot hold a catalytic role at all
          (the ``coenzyme A`` class of misfiling).

        In both cases the process claim is quarantined instead. Wrapping an
        unsupported claim in a functional complex would manufacture an enzyme
        the paper never stated, which is worse than a missing identifier.
        """

        vocabulary = (
            {"", "catalyst", "enzyme", "catalyses", "catalyzes", "biocatalyst"}
            if allowed_role == "enzyme"
            else {"", "transporter", "carrier", "pump", "translocator", "permease", "transport"}
        )
        declared = _canonical_name(str(role or "")).casefold()
        detail: Dict[str, Any] = {"declared_role": declared, "allowed_role": allowed_role}
        blocked = compound_name_block_rule(name, compound_names=compound_names)
        if blocked:
            detail["reason"] = f"actor_names_a_compound:{blocked}"
            detail["ok"] = False
            return detail
        if declared not in vocabulary:
            detail["reason"] = f"declared_role_is_not_a_{allowed_role}_claim"
            detail["ok"] = False
            return detail

        row = _safe_dict(source_row)
        detail["role_basis"] = "canonical_actor_membership"
        detail["reason"] = "canonical_actor_membership"
        detail["ok"] = True
        provenance = _first_present(actor_dict, row, "provenance")
        source_refs = _first_present(actor_dict, row, "source_refs")
        evidence = _first_present(actor_dict, row, "evidence")
        if provenance is not None:
            detail["provenance"] = provenance
        if source_refs is not None:
            detail["source_refs"] = source_refs
        if evidence is not None:
            detail["evidence_digest"] = _bounded_evidence_digest(evidence)
        detail["direct_evidence_present"] = bool(
            provenance is not None or source_refs is not None or evidence is not None
        )
        return detail

    def _quarantine_process_claim(
        pointer: str,
        actor_dict: Dict[str, Any],
        *,
        name: str,
        role: str,
        evidence: Dict[str, Any],
    ) -> None:
        bucket = mapped.get("quarantined_process_claims")
        if not isinstance(bucket, list):
            bucket = []
            mapped["quarantined_process_claims"] = bucket
        bucket.append(
            {
                "json_pointer": pointer,
                "actor": name,
                "role": role,
                "action": "quarantined_from_process_actors",
                "reason": str(evidence.get("reason") or "no_direct_role_evidence"),
                "role_evidence": evidence,
                "original_actor": deepcopy(actor_dict),
            }
        )
        summary["unsupported_process_claims_quarantined"] += 1
        actions.append(
            {
                "type": "unsupported_process_claim_quarantined",
                "json_pointer": pointer,
                "actor": name,
                "reason": str(evidence.get("reason") or "no_direct_role_evidence"),
            }
        )

    def _placeholder_failure_reason(source_row: Optional[Dict[str, Any]]) -> str:
        """Why real mapping failed for this actor, taken from its own audit trail."""

        meta = _safe_dict(_safe_dict(source_row).get("mapping_meta"))
        resolution = _safe_dict(meta.get("resolution"))
        verdict = _safe_dict(meta.get("identity_verdict"))
        for value in (
            verdict.get("reason"),
            resolution.get("failed_check"),
            resolution.get("issue"),
            meta.get("chosen_rule"),
        ):
            text = str(value or "").strip()
            if text and text not in {"novel_protein", "matched"}:
                return text
        return "all_normal_protein_identity_strategies_failed"

    def _ensure_unknown_species() -> bool:
        species_rows = _safe_list(entities.setdefault("species", []))
        for row in species_rows:
            if not isinstance(row, dict):
                continue
            sid = _to_positive_int(row.get("pathbank_species_id") or row.get("species_id"))
            row_norm = _normalize_name(str(row.get("name") or ""))
            if sid == _PATHBANK_UNKNOWN_SPECIES_ID and row_norm not in {
                "",
                _normalize_name(_PATHBANK_UNKNOWN_SPECIES_NAME),
            }:
                return False
            if sid == _PATHBANK_UNKNOWN_SPECIES_ID or row_norm == _normalize_name(_PATHBANK_UNKNOWN_SPECIES_NAME):
                row.setdefault("name", _PATHBANK_UNKNOWN_SPECIES_NAME)
                row.setdefault("taxonomy_id", _PATHBANK_UNKNOWN_TAXONOMY_ID)
                row.setdefault("pathbank_species_id", _PATHBANK_UNKNOWN_SPECIES_ID)
                row.setdefault("species_id", _PATHBANK_UNKNOWN_SPECIES_ID)
                row.setdefault("mapping_meta", {}).setdefault(
                    "species_resolution",
                    {
                        "name": _PATHBANK_UNKNOWN_SPECIES_NAME,
                        "taxonomy_id": _PATHBANK_UNKNOWN_TAXONOMY_ID,
                        "pathbank_species_id": _PATHBANK_UNKNOWN_SPECIES_ID,
                    },
                )
                return True
        species_rows.append(
            {
                "name": _PATHBANK_UNKNOWN_SPECIES_NAME,
                "taxonomy_id": _PATHBANK_UNKNOWN_TAXONOMY_ID,
                "pathbank_species_id": _PATHBANK_UNKNOWN_SPECIES_ID,
                "species_id": _PATHBANK_UNKNOWN_SPECIES_ID,
                "mapping_meta": {
                    "species_resolution": {
                        "name": _PATHBANK_UNKNOWN_SPECIES_NAME,
                        "taxonomy_id": _PATHBANK_UNKNOWN_TAXONOMY_ID,
                        "pathbank_species_id": _PATHBANK_UNKNOWN_SPECIES_ID,
                    }
                },
            }
        )
        return True

    unknown_row: Optional[Dict[str, Any]] = None

    def _ensure_unknown_protein() -> Optional[Dict[str, Any]]:
        nonlocal unknown_row
        if unknown_row is not None:
            summary["unknown_sentinel_proteins_reused"] += 1
            return unknown_row
        by_id = next(
            (
                row
                for row in proteins
                if isinstance(row, dict) and _row_pathbank_protein_id(row) == _PATHBANK_UNKNOWN_PROTEIN_ID
            ),
            None,
        )
        by_name = next(
            (
                row
                for row in proteins
                if isinstance(row, dict)
                and _normalize_name(str(row.get("name") or ""))
                == _normalize_name(_PATHBANK_UNKNOWN_PROTEIN_NAME)
            ),
            None,
        )
        candidate = by_id or by_name
        if candidate is not None and not _is_unknown_sentinel(candidate):
            if _row_pathbank_protein_id(candidate) or has_protein_external_identity(candidate):
                return None
        if not _ensure_unknown_species():
            return None
        created = candidate is None
        if candidate is None:
            candidate = {"name": _PATHBANK_UNKNOWN_PROTEIN_NAME}
            proteins.append(candidate)
        candidate.update(
            {
                "name": _PATHBANK_UNKNOWN_PROTEIN_NAME,
                "species": _PATHBANK_UNKNOWN_SPECIES_NAME,
                "organism": _PATHBANK_UNKNOWN_SPECIES_NAME,
                "species_id": _PATHBANK_UNKNOWN_SPECIES_ID,
                "pathbank_species_id": _PATHBANK_UNKNOWN_SPECIES_ID,
                "taxonomy_id": _PATHBANK_UNKNOWN_TAXONOMY_ID,
                "pathbank_protein_id": _PATHBANK_UNKNOWN_PROTEIN_ID,
                "pw_protein_id": _PATHBANK_UNKNOWN_PROTEIN_ID,
                "uniprot_id": _PATHBANK_UNKNOWN_PROTEIN_UNIPROT,
                "mapped_ids": {
                    **_safe_dict(candidate.get("mapped_ids")),
                    "uniprot": _PATHBANK_UNKNOWN_PROTEIN_UNIPROT,
                    "pathbank_protein_id": _PATHBANK_UNKNOWN_PROTEIN_ID,
                },
            }
        )
        candidate["identity_status"] = IDENTITY_PLACEHOLDER
        candidate.setdefault("mapping_meta", {}).update(
            {
                "provider": "PathBankDB",
                "source": "db",
                "chosen_rule": _PATHBANK_UNKNOWN_FALLBACK_RULE,
                "confidence": 0.0,
                "identity_status": IDENTITY_PLACEHOLDER,
                "pathbank_protein_id": _PATHBANK_UNKNOWN_PROTEIN_ID,
                "fallback_used": True,
                "fallback_reason": "all_normal_protein_identity_strategies_failed",
                "cross_species_placeholder": True,
                "resolution": {
                    "status": "fallback",
                    "issue": "pathbank_unknown_sentinel",
                    "order_step": _PATHBANK_UNKNOWN_FALLBACK_RULE,
                },
            }
        )
        unknown_row = candidate
        summary["unknown_sentinel_proteins_added" if created else "unknown_sentinel_proteins_reused"] += 1
        return candidate

    proteins_by_norm = {
        _normalize_name(str(row.get("name") or "")): row
        for row in proteins
        if isinstance(row, dict) and _canonical_name(str(row.get("name") or ""))
    }
    complexes_by_norm = {
        _normalize_name(str(row.get("name") or "")): row
        for row in complexes
        if isinstance(row, dict) and _canonical_name(str(row.get("name") or ""))
    }
    proteins_to_remove: Set[str] = set()
    # Records, for a protein removed because it was *directly* wrapped into a
    # generated complex, which single role ("enzyme" or "transporter") it
    # occupied -- so the final cleanup pass can re-check it with the matching
    # self-role exemption instead of always using the enzyme-only check.
    # Orphaned old complex components (never given an entry here) fall back to
    # the strictest "no exemption" check via ``.get(norm, "")``.
    proteins_to_remove_roles: Dict[str, str] = {}
    # WHICH WRAPPER each removed protein's function moved into, keyed by the same
    # normalized name. This is what a process reference to the removed protein
    # must be repointed at -- never at the sentinel, which is one shared row and
    # therefore names no particular actor.
    #
    # The direct-wrap case records a wrapper with the protein's OWN name, so a
    # reference to it still resolves and the repair correctly finds nothing to
    # do. Only the reuse case renames, and only it can orphan a reference.
    #
    # NOT the seam that produced PMC12856317: that protein was already gone by
    # the time this pass ran, dropped by
    # _rewrite_reaction_protein_enzymes_to_complexes. This is the same class of
    # defect at a second site, closed the same way.
    proteins_to_remove_wrappers: Dict[str, str] = {}

    for ridx, reaction in enumerate(reactions):
        if not isinstance(reaction, dict):
            continue
        rewritten: List[Dict[str, Any]] = []
        for eidx, actor in enumerate(_safe_list(reaction.get("enzymes"))):
            actor_dict = actor if isinstance(actor, dict) else {"entity": actor}
            name, actor_type, role = _reaction_actor_name_and_type(actor_dict)
            pointer = f"/processes/reactions/{ridx}/enzymes/{eidx}"
            name_norm = _normalize_name(name)
            if not _usable_functional_name(name):
                rewritten.append(dict(actor_dict))
                summary["unknown_fallbacks_skipped_unusable_name"] += 1
                continue

            source_protein = proteins_by_norm.get(name_norm)
            source_complex = complexes_by_norm.get(name_norm)
            target_organism = _canonical_name(
                str(
                    _species_hint_from_row(source_protein or source_complex or actor_dict).get("name")
                    or pathway_organism
                    or ""
                )
            )
            if actor_type == "protein_complex" or (source_complex is not None and source_protein is None):
                if source_complex is None:
                    rewritten.append(dict(actor_dict))
                    continue
                complex_ids = _safe_dict(source_complex.get("mapping_meta"))
                if (
                    complex_ids.get("chosen_rule") == _PATHBANK_UNKNOWN_FALLBACK_RULE
                    and any(
                        _is_unknown_sentinel(
                            proteins_by_norm.get(_normalize_name(_component_name(component)), {})
                        )
                        for component in _safe_list(source_complex.get("components"))
                    )
                ):
                    rewritten.append(
                        {
                            **dict(actor_dict),
                            "entity": name,
                            "entity_type": "protein_complex",
                            "role": role or "catalyst",
                        }
                    )
                    continue
                if _to_positive_int(
                    source_complex.get("pathbank_complex_id")
                    or source_complex.get("pathbank_protein_complex_id")
                    or complex_ids.get("pathbank_complex_id")
                    or complex_ids.get("pathbank_protein_complex_id")
                ):
                    rewritten.append(dict(actor_dict))
                    summary["unknown_fallbacks_skipped_real_mapping"] += 1
                    continue
                component_rows = [
                    proteins_by_norm.get(_normalize_name(_component_name(component)))
                    for component in _safe_list(source_complex.get("components"))
                ]
                if any(row is not None and _has_real_protein_identity(row) for row in component_rows):
                    rewritten.append(dict(actor_dict))
                    summary["unknown_fallbacks_skipped_real_mapping"] += 1
                    continue
                role_evidence = _role_evidence(
                    actor_dict, source_complex, name=name, role=role, allowed_role="enzyme"
                )
            else:
                if source_protein is None:
                    rewritten.append(dict(actor_dict))
                    continue
                if _is_unknown_sentinel(source_protein) or _has_real_protein_identity(source_protein):
                    rewritten.append(dict(actor_dict))
                    summary["unknown_fallbacks_skipped_real_mapping"] += 1
                    continue
                if _has_non_enzyme_reference(name_norm):
                    rewritten.append(dict(actor_dict))
                    summary["unknown_fallbacks_skipped_non_enzyme_reference"] += 1
                    continue
                role_evidence = _role_evidence(
                    actor_dict, source_protein, name=name, role=role, allowed_role="enzyme"
                )

            if not role_evidence.get("ok"):
                # Referenced, but with no evidence for the role it claims: the
                # claim is quarantined instead of being dressed up as a
                # functional complex.
                summary["unknown_fallbacks_skipped_no_role_evidence"] += 1
                _quarantine_process_claim(
                    pointer, actor_dict, name=name, role=role, evidence=role_evidence
                )
                continue

            sentinel = _ensure_unknown_protein()
            if sentinel is None:
                rewritten.append(dict(actor_dict))
                continue
            sentinel_meta = sentinel.setdefault("mapping_meta", {})
            target_organisms = {
                _canonical_name(str(value or ""))
                for value in _safe_list(sentinel_meta.get("placeholder_target_organisms"))
                if _canonical_name(str(value or ""))
            }
            if target_organism:
                target_organisms.add(target_organism)
            sentinel_meta["placeholder_target_organisms"] = sorted(target_organisms, key=str.casefold)
            component = {
                "name": _PATHBANK_UNKNOWN_PROTEIN_NAME,
                "stoichiometry": 1,
                "pathbank_protein_id": _PATHBANK_UNKNOWN_PROTEIN_ID,
                "mapped_ids": {
                    "uniprot": _PATHBANK_UNKNOWN_PROTEIN_UNIPROT,
                    "pathbank_protein_id": _PATHBANK_UNKNOWN_PROTEIN_ID,
                },
            }
            complex_row = source_complex
            if complex_row is None:
                complex_row = {"name": name}
                complexes.append(complex_row)
                complexes_by_norm[name_norm] = complex_row
                summary["unknown_fallback_complexes_created"] += 1
            else:
                summary["unknown_fallback_complexes_reused"] += 1
                for old_component in _safe_list(complex_row.get("components")):
                    old_norm = _normalize_name(_component_name(old_component))
                    old_row = proteins_by_norm.get(old_norm)
                    if old_row is not None and not _has_real_protein_identity(old_row):
                        proteins_to_remove.add(old_norm)
                        # The superseded component's function now lives in this
                        # wrapper, under a DIFFERENT name. Recorded here because
                        # this is the only frame that knows both halves.
                        proteins_to_remove_wrappers[old_norm] = name
            complex_row.update(
                {
                    "name": name,
                    # D-070 § O-1: the sentinel record's own species applies
                    # only where no source-supported species was resolved here.
                    **_wrapper_species_fields(complex_row),
                    "generated": True,
                    "generation_reason": "single_protein_pathwhiz_wrapper",
                    "components": [component],
                }
            )
            complex_row["identity_status"] = IDENTITY_PLACEHOLDER
            complex_row.setdefault("mapping_meta", {}).update(
                {
                    "provider": "PathBankDB",
                    "source": "db",
                    "chosen_rule": _PATHBANK_UNKNOWN_FALLBACK_RULE,
                    "confidence": 0.0,
                    # Never reported as a real UniProt mapping: the status says
                    # placeholder, the reason says why real mapping failed, and
                    # the role evidence says why the actor was kept at all.
                    "identity_status": IDENTITY_PLACEHOLDER,
                    "fallback_used": True,
                    "fallback_reason": "all_normal_protein_identity_strategies_failed",
                    "real_mapping_failure_reason": _placeholder_failure_reason(source_protein),
                    "role_evidence": role_evidence,
                    "cross_species_placeholder": True,
                    "target_organism": target_organism,
                    "functional_enzyme_name": name,
                    "sentinel_pathbank_protein_id": _PATHBANK_UNKNOWN_PROTEIN_ID,
                    "resolution": {
                        "status": "fallback",
                        "issue": "pathbank_unknown_sentinel_component",
                        "order_step": _PATHBANK_UNKNOWN_FALLBACK_RULE,
                    },
                }
            )
            # Provenance and source_refs are citations and copy cheaply; the
            # evidence text does not, so only a bounded excerpt + hash rides
            # along. ``role_evidence`` above already carries the same digest.
            for keep_key in ("provenance", "source_refs"):
                value = _first_present(actor_dict, source_protein, keep_key)
                if value is not None:
                    complex_row["mapping_meta"].setdefault(keep_key, value)
            evidence_value = _first_present(actor_dict, source_protein, "evidence")
            if evidence_value is not None:
                complex_row["mapping_meta"].setdefault(
                    "evidence_digest", _bounded_evidence_digest(evidence_value)
                )
            updated_actor = {
                "entity": name,
                "entity_type": "protein_complex",
                "role": role or "catalyst",
            }
            for keep_key in ("evidence", "confidence", "provenance", "biological_state", "source_refs"):
                if keep_key in actor_dict:
                    updated_actor[keep_key] = actor_dict[keep_key]
            rewritten.append(updated_actor)
            rewritten_modifiers: List[Any] = []
            for modifier in _safe_list(reaction.get("modifiers")):
                modifier_row = _safe_dict(modifier)
                modifier_name = _participant_name(modifier)
                modifier_role = _canonical_name(str(modifier_row.get("role") or "")).casefold()
                if (
                    _normalize_name(modifier_name) == name_norm
                    and modifier_role in {"catalyst", "enzyme"}
                ):
                    synchronized = dict(modifier_row)
                    synchronized.update(
                        {
                            "entity": name,
                            "entity_type": "protein_complex",
                            "role": "catalyst",
                        }
                    )
                    synchronized.pop("protein", None)
                    synchronized.pop("protein_complex", None)
                    synchronized.pop("name", None)
                    rewritten_modifiers.append(synchronized)
                else:
                    rewritten_modifiers.append(modifier)
            if "modifiers" in reaction:
                reaction["modifiers"] = rewritten_modifiers
            if source_protein is not None:
                proteins_to_remove.add(name_norm)
                proteins_to_remove_roles[name_norm] = "enzyme"
                # Same display name as the protein it replaces, so nothing
                # referencing it dangles. Recorded anyway: the repair decides
                # that for itself rather than trusting this invariant to hold.
                proteins_to_remove_wrappers.setdefault(name_norm, name)
            summary["reaction_enzyme_unknown_fallbacks"] += 1
            actions.append(
                {
                    "type": "reaction_enzyme_pathbank_unknown_fallback",
                    "json_pointer": pointer,
                    "functional_enzyme_name": name,
                    "protein_complex": name,
                    "component_protein": _PATHBANK_UNKNOWN_PROTEIN_NAME,
                    "pathbank_protein_id": _PATHBANK_UNKNOWN_PROTEIN_ID,
                    "reason": "all normal UniProt/DrugBank mapping strategies failed",
                }
            )
        reaction["enzymes"] = rewritten

    for tidx, transport in enumerate(_safe_list(processes.get("transports"))):
        if not isinstance(transport, dict):
            continue
        rewritten_transporters: List[Dict[str, Any]] = []
        for xidx, actor in enumerate(_safe_list(transport.get("transporters"))):
            actor_dict = actor if isinstance(actor, dict) else {"entity": actor}
            name, actor_type, role = _reaction_actor_name_and_type(actor_dict, "transporter")
            pointer = f"/processes/transports/{tidx}/transporters/{xidx}"
            name_norm = _normalize_name(name)
            if not _usable_functional_name(name):
                rewritten_transporters.append(dict(actor_dict))
                summary["unknown_fallbacks_skipped_unusable_name"] += 1
                continue

            source_protein = proteins_by_norm.get(name_norm)
            source_complex = complexes_by_norm.get(name_norm)
            target_organism = _canonical_name(
                str(
                    _species_hint_from_row(source_protein or source_complex or actor_dict).get("name")
                    or pathway_organism
                    or ""
                )
            )
            if actor_type == "protein_complex" or (source_complex is not None and source_protein is None):
                if source_complex is None:
                    rewritten_transporters.append(dict(actor_dict))
                    continue
                complex_ids = _safe_dict(source_complex.get("mapping_meta"))
                if (
                    complex_ids.get("chosen_rule") == _PATHBANK_UNKNOWN_FALLBACK_RULE
                    and any(
                        _is_unknown_sentinel(
                            proteins_by_norm.get(_normalize_name(_component_name(component)), {})
                        )
                        for component in _safe_list(source_complex.get("components"))
                    )
                ):
                    rewritten_transporters.append(
                        {
                            **dict(actor_dict),
                            "entity": name,
                            "entity_type": "protein_complex",
                            "role": role or "transporter",
                        }
                    )
                    continue
                if _to_positive_int(
                    source_complex.get("pathbank_complex_id")
                    or source_complex.get("pathbank_protein_complex_id")
                    or complex_ids.get("pathbank_complex_id")
                    or complex_ids.get("pathbank_protein_complex_id")
                ):
                    rewritten_transporters.append(dict(actor_dict))
                    summary["unknown_fallbacks_skipped_real_mapping"] += 1
                    continue
                component_rows = [
                    proteins_by_norm.get(_normalize_name(_component_name(component)))
                    for component in _safe_list(source_complex.get("components"))
                ]
                if any(row is not None and _has_real_protein_identity(row) for row in component_rows):
                    rewritten_transporters.append(dict(actor_dict))
                    summary["unknown_fallbacks_skipped_real_mapping"] += 1
                    continue
                role_evidence = _role_evidence(
                    actor_dict, source_complex, name=name, role=role, allowed_role="transporter"
                )
            else:
                if source_protein is None:
                    rewritten_transporters.append(dict(actor_dict))
                    continue
                if _is_unknown_sentinel(source_protein) or _has_real_protein_identity(source_protein):
                    rewritten_transporters.append(dict(actor_dict))
                    summary["unknown_fallbacks_skipped_real_mapping"] += 1
                    continue
                if _has_non_transporter_reference(name_norm):
                    rewritten_transporters.append(dict(actor_dict))
                    summary["unknown_fallbacks_skipped_non_enzyme_reference"] += 1
                    continue
                role_evidence = _role_evidence(
                    actor_dict, source_protein, name=name, role=role, allowed_role="transporter"
                )

            if not role_evidence.get("ok"):
                summary["unknown_fallbacks_skipped_no_role_evidence"] += 1
                _quarantine_process_claim(
                    pointer, actor_dict, name=name, role=role, evidence=role_evidence
                )
                continue

            sentinel = _ensure_unknown_protein()
            if sentinel is None:
                rewritten_transporters.append(dict(actor_dict))
                continue
            sentinel_meta = sentinel.setdefault("mapping_meta", {})
            target_organisms = {
                _canonical_name(str(value or ""))
                for value in _safe_list(sentinel_meta.get("placeholder_target_organisms"))
                if _canonical_name(str(value or ""))
            }
            if target_organism:
                target_organisms.add(target_organism)
            sentinel_meta["placeholder_target_organisms"] = sorted(target_organisms, key=str.casefold)
            component = {
                "name": _PATHBANK_UNKNOWN_PROTEIN_NAME,
                "stoichiometry": 1,
                "pathbank_protein_id": _PATHBANK_UNKNOWN_PROTEIN_ID,
                "mapped_ids": {
                    "uniprot": _PATHBANK_UNKNOWN_PROTEIN_UNIPROT,
                    "pathbank_protein_id": _PATHBANK_UNKNOWN_PROTEIN_ID,
                },
            }
            complex_row = source_complex
            if complex_row is None:
                complex_row = {"name": name}
                complexes.append(complex_row)
                complexes_by_norm[name_norm] = complex_row
                summary["unknown_fallback_complexes_created"] += 1
            else:
                summary["unknown_fallback_complexes_reused"] += 1
                for old_component in _safe_list(complex_row.get("components")):
                    old_norm = _normalize_name(_component_name(old_component))
                    old_row = proteins_by_norm.get(old_norm)
                    if old_row is not None and not _has_real_protein_identity(old_row):
                        proteins_to_remove.add(old_norm)
                        # The superseded component's function now lives in this
                        # wrapper, under a DIFFERENT name. Recorded here because
                        # this is the only frame that knows both halves.
                        proteins_to_remove_wrappers[old_norm] = name
            complex_row.update(
                {
                    "name": name,
                    # D-070 § O-1: the sentinel record's own species applies
                    # only where no source-supported species was resolved here.
                    **_wrapper_species_fields(complex_row),
                    "generated": True,
                    "generation_reason": "single_protein_pathwhiz_wrapper",
                    "components": [component],
                }
            )
            complex_row["identity_status"] = IDENTITY_PLACEHOLDER
            complex_row.setdefault("mapping_meta", {}).update(
                {
                    "provider": "PathBankDB",
                    "source": "db",
                    "chosen_rule": _PATHBANK_UNKNOWN_FALLBACK_RULE,
                    "confidence": 0.0,
                    "identity_status": IDENTITY_PLACEHOLDER,
                    "fallback_used": True,
                    "fallback_reason": "all_normal_protein_identity_strategies_failed",
                    "real_mapping_failure_reason": _placeholder_failure_reason(source_protein),
                    "role_evidence": role_evidence,
                    "cross_species_placeholder": True,
                    "target_organism": target_organism,
                    "functional_enzyme_name": name,
                    "sentinel_pathbank_protein_id": _PATHBANK_UNKNOWN_PROTEIN_ID,
                    "resolution": {
                        "status": "fallback",
                        "issue": "pathbank_unknown_sentinel_component",
                        "order_step": _PATHBANK_UNKNOWN_FALLBACK_RULE,
                    },
                }
            )
            # Provenance and source_refs are citations and copy cheaply; the
            # evidence text does not, so only a bounded excerpt + hash rides
            # along. ``role_evidence`` above already carries the same digest.
            for keep_key in ("provenance", "source_refs"):
                value = _first_present(actor_dict, source_protein, keep_key)
                if value is not None:
                    complex_row["mapping_meta"].setdefault(keep_key, value)
            evidence_value = _first_present(actor_dict, source_protein, "evidence")
            if evidence_value is not None:
                complex_row["mapping_meta"].setdefault(
                    "evidence_digest", _bounded_evidence_digest(evidence_value)
                )
            updated_actor = {
                "entity": name,
                "entity_type": "protein_complex",
                "role": role or "transporter",
            }
            for keep_key in ("evidence", "confidence", "provenance", "biological_state", "source_refs"):
                if keep_key in actor_dict:
                    updated_actor[keep_key] = actor_dict[keep_key]
            rewritten_transporters.append(updated_actor)
            if source_protein is not None:
                proteins_to_remove.add(name_norm)
                proteins_to_remove_roles[name_norm] = "transporter"
                proteins_to_remove_wrappers.setdefault(name_norm, name)
            summary["transporter_unknown_fallbacks"] += 1
            actions.append(
                {
                    "type": "transport_transporter_pathbank_unknown_fallback",
                    "json_pointer": pointer,
                    "functional_transporter_name": name,
                    "protein_complex": name,
                    "component_protein": _PATHBANK_UNKNOWN_PROTEIN_NAME,
                    "pathbank_protein_id": _PATHBANK_UNKNOWN_PROTEIN_ID,
                    "reason": "all normal UniProt/DrugBank mapping strategies failed",
                }
            )
        transport["transporters"] = rewritten_transporters

    if proteins_to_remove:
        retained: List[Dict[str, Any]] = []
        removed_norms: Set[str] = set()
        # The removed rows' DISPLAY names, captured on the way out. The repair
        # below reports what it rewrote, and a normalized key ("alas2") is not
        # something a reviewer can paste back into the payload.
        norm_to_display: Dict[str, str] = {}
        for protein in proteins:
            if not isinstance(protein, dict):
                retained.append(protein)
                continue
            display_name = _canonical_name(str(protein.get("name") or ""))
            norm = _normalize_name(str(protein.get("name") or ""))
            if (
                norm in proteins_to_remove
                and not _is_unknown_sentinel(protein)
                and not _has_disqualifying_reference(norm, allowed_role=proteins_to_remove_roles.get(norm, ""))
            ):
                removed_norms.add(norm)
                norm_to_display[norm] = display_name
                continue
            retained.append(protein)
        entities["proteins"] = retained
        protein_locations = _safe_list(
            _safe_dict(mapped.get("element_locations")).get("protein_locations")
        )
        if removed_norms and protein_locations:
            _safe_dict(mapped.get("element_locations"))["protein_locations"] = [
                row
                for row in protein_locations
                if _normalize_name(_participant_name(row)) not in removed_norms
            ]
        # A superseded protein must not survive as a dangling component of some
        # *other* complex: the strict gate reads components against the declared
        # protein list, so a stale reference would fail the payload for a row
        # this pass deliberately removed. The wrapped complex itself already
        # holds the sentinel; anywhere else the reference is dropped, and a
        # complex left with nothing gets the sentinel so it stays exportable.
        for complex_row in complexes:
            if not isinstance(complex_row, dict):
                continue
            components = _safe_list(complex_row.get("components"))
            if not components:
                continue
            kept_components = [
                component
                for component in components
                if _normalize_name(_component_name(component)) not in removed_norms
            ]
            if len(kept_components) == len(components):
                continue
            if not kept_components and _ensure_unknown_protein() is not None:
                kept_components = [
                    {
                        "name": _PATHBANK_UNKNOWN_PROTEIN_NAME,
                        "stoichiometry": 1,
                        "pathbank_protein_id": _PATHBANK_UNKNOWN_PROTEIN_ID,
                        "mapped_ids": {
                            "uniprot": _PATHBANK_UNKNOWN_PROTEIN_UNIPROT,
                            "pathbank_protein_id": _PATHBANK_UNKNOWN_PROTEIN_ID,
                        },
                    }
                ]
            complex_row["components"] = kept_components
            actions.append(
                {
                    "type": "superseded_protein_component_reference_repaired",
                    "protein_complex": str(complex_row.get("name") or ""),
                    "removed_components": sorted(
                        _normalize_name(_component_name(component))
                        for component in components
                        if _normalize_name(_component_name(component)) in removed_norms
                    ),
                }
            )

        # ── FUNCTIONAL references, the half that was never repaired ─────────
        #
        # Complex components have had a repair pass since the block above;
        # interactions, reaction actors and transport cargo were only ever
        # *read* -- ``_has_non_enzyme_reference`` consults them to decide whether
        # the fallback is allowed and then nothing rewrites them.
        #
        # Each removed protein's references go to its WRAPPER, never to the
        # sentinel: ``heme inhibits ALAS2`` must become ``heme inhibits ALAS2
        # homodimer``, because several unresolved actors can share one
        # ``Unknown`` row and repointing there would merge distinct claims.
        # A removed protein with no wrapper is left alone on purpose -- see
        # :mod:`t2pw.pipeline.reference_repair`.
        replacement_records = [
            ReplacementRecord(
                old_name=norm_to_display.get(norm, norm),
                sentinel_name=_PATHBANK_UNKNOWN_PROTEIN_NAME,
                functional_replacement=proteins_to_remove_wrappers.get(norm, ""),
                reason=_PATHBANK_UNKNOWN_FALLBACK_RULE,
            )
            for norm in sorted(removed_norms)
        ]
        if replacement_records:
            repair = repair_entity_references(mapped, replacement_records)
            for rewrite in _safe_list(repair.get("rewrites")):
                actions.append(
                    {
                        "type": "superseded_protein_process_reference_repaired",
                        **_safe_dict(rewrite),
                    }
                )
            summary["superseded_protein_process_references_repaired"] = int(
                _safe_dict(repair.get("summary")).get("references_rewritten", 0)
            )

    return {"summary": summary, "actions": actions}


def _apply_pathbank_unknown_complex_fallback(mapped: Dict[str, Any]) -> Dict[str, Any]:
    """Use PathBank's Unknown protein for any protein_complexes[] row still empty.

    This is the entity-driven counterpart to ``_apply_pathbank_unknown_enzyme_fallback``.
    That function only wraps complexes reachable by walking reaction enzyme /
    transport transporter actors; a complex that is never referenced as a
    single actor by exact name (e.g. a paper-named complex whose subunits
    were never enumerated, and which isn't tied to one reaction actor) can
    still have ``components: []`` after normal mapping and gap-resolution.
    This pass scans ``entities.protein_complexes[]`` directly and closes
    that gap so every complex reaches a valid exportable state.
    """

    entities = _safe_dict(mapped.setdefault("entities", {}))
    proteins = _safe_list(entities.setdefault("proteins", []))
    complexes = _safe_list(entities.setdefault("protein_complexes", []))
    summary = {"complex_missing_components_unknown_fallbacks": 0}
    actions: List[Dict[str, Any]] = []

    def _has_real_complex_identity(row: Dict[str, Any]) -> bool:
        meta = _safe_dict(row.get("mapping_meta"))
        return bool(
            _to_positive_int(row.get("pathbank_complex_id"))
            or _to_positive_int(row.get("pathbank_protein_complex_id"))
            or _to_positive_int(meta.get("pathbank_complex_id"))
            or _to_positive_int(meta.get("pathbank_protein_complex_id"))
        )

    def _ensure_unknown_species() -> bool:
        species_rows = _safe_list(entities.setdefault("species", []))
        for row in species_rows:
            if not isinstance(row, dict):
                continue
            sid = _to_positive_int(row.get("pathbank_species_id") or row.get("species_id"))
            row_norm = _normalize_name(str(row.get("name") or ""))
            if sid == _PATHBANK_UNKNOWN_SPECIES_ID and row_norm not in {
                "",
                _normalize_name(_PATHBANK_UNKNOWN_SPECIES_NAME),
            }:
                return False
            if sid == _PATHBANK_UNKNOWN_SPECIES_ID or row_norm == _normalize_name(_PATHBANK_UNKNOWN_SPECIES_NAME):
                row.setdefault("name", _PATHBANK_UNKNOWN_SPECIES_NAME)
                row.setdefault("taxonomy_id", _PATHBANK_UNKNOWN_TAXONOMY_ID)
                row.setdefault("pathbank_species_id", _PATHBANK_UNKNOWN_SPECIES_ID)
                row.setdefault("species_id", _PATHBANK_UNKNOWN_SPECIES_ID)
                return True
        species_rows.append(
            {
                "name": _PATHBANK_UNKNOWN_SPECIES_NAME,
                "taxonomy_id": _PATHBANK_UNKNOWN_TAXONOMY_ID,
                "pathbank_species_id": _PATHBANK_UNKNOWN_SPECIES_ID,
                "species_id": _PATHBANK_UNKNOWN_SPECIES_ID,
            }
        )
        return True

    unknown_row: Optional[Dict[str, Any]] = None

    def _ensure_unknown_protein() -> Optional[Dict[str, Any]]:
        nonlocal unknown_row
        if unknown_row is not None:
            return unknown_row
        by_id = next(
            (
                row
                for row in proteins
                if isinstance(row, dict)
                and _to_positive_int(
                    row.get("pathbank_protein_id")
                    or _safe_dict(row.get("mapped_ids")).get("pathbank_protein_id")
                    or _safe_dict(row.get("mapping_meta")).get("pathbank_protein_id")
                )
                == _PATHBANK_UNKNOWN_PROTEIN_ID
            ),
            None,
        )
        by_name = next(
            (
                row
                for row in proteins
                if isinstance(row, dict)
                and _normalize_name(str(row.get("name") or ""))
                == _normalize_name(_PATHBANK_UNKNOWN_PROTEIN_NAME)
            ),
            None,
        )
        candidate = by_id or by_name
        if candidate is not None and not is_pathbank_unknown_protein(candidate):
            if _to_positive_int(candidate.get("pathbank_protein_id")) or has_protein_external_identity(candidate):
                return None
        if not _ensure_unknown_species():
            return None
        if candidate is None:
            candidate = {"name": _PATHBANK_UNKNOWN_PROTEIN_NAME}
            proteins.append(candidate)
        candidate.update(
            {
                "name": _PATHBANK_UNKNOWN_PROTEIN_NAME,
                "species": _PATHBANK_UNKNOWN_SPECIES_NAME,
                "organism": _PATHBANK_UNKNOWN_SPECIES_NAME,
                "species_id": _PATHBANK_UNKNOWN_SPECIES_ID,
                "pathbank_species_id": _PATHBANK_UNKNOWN_SPECIES_ID,
                "taxonomy_id": _PATHBANK_UNKNOWN_TAXONOMY_ID,
                "pathbank_protein_id": _PATHBANK_UNKNOWN_PROTEIN_ID,
                "pw_protein_id": _PATHBANK_UNKNOWN_PROTEIN_ID,
                "uniprot_id": _PATHBANK_UNKNOWN_PROTEIN_UNIPROT,
                "mapped_ids": {
                    **_safe_dict(candidate.get("mapped_ids")),
                    "uniprot": _PATHBANK_UNKNOWN_PROTEIN_UNIPROT,
                    "pathbank_protein_id": _PATHBANK_UNKNOWN_PROTEIN_ID,
                },
            }
        )
        candidate.setdefault("mapping_meta", {}).update(
            {
                "provider": "PathBankDB",
                "source": "db",
                "chosen_rule": _PATHBANK_UNKNOWN_FALLBACK_RULE,
                "confidence": 0.0,
                "pathbank_protein_id": _PATHBANK_UNKNOWN_PROTEIN_ID,
                "fallback_used": True,
                "fallback_reason": "all_normal_protein_identity_strategies_failed",
                "cross_species_placeholder": True,
            }
        )
        unknown_row = candidate
        return candidate

    for idx, complex_row in enumerate(complexes):
        if not isinstance(complex_row, dict):
            continue
        if _safe_list(complex_row.get("components")):
            continue
        if _has_real_complex_identity(complex_row):
            continue
        sentinel = _ensure_unknown_protein()
        if sentinel is None:
            continue
        complex_row["components"] = [
            {
                "name": _PATHBANK_UNKNOWN_PROTEIN_NAME,
                "stoichiometry": 1,
                "pathbank_protein_id": _PATHBANK_UNKNOWN_PROTEIN_ID,
                "mapped_ids": {
                    "uniprot": _PATHBANK_UNKNOWN_PROTEIN_UNIPROT,
                    "pathbank_protein_id": _PATHBANK_UNKNOWN_PROTEIN_ID,
                },
            }
        ]
        complex_row.setdefault("species", _PATHBANK_UNKNOWN_SPECIES_NAME)
        complex_row.setdefault("organism", _PATHBANK_UNKNOWN_SPECIES_NAME)
        complex_row.setdefault("species_id", _PATHBANK_UNKNOWN_SPECIES_ID)
        complex_row.setdefault("pathbank_species_id", _PATHBANK_UNKNOWN_SPECIES_ID)
        complex_row.setdefault("mapping_meta", {}).update(
            {
                "provider": "PathBankDB",
                "source": "db",
                "chosen_rule": _PATHBANK_UNKNOWN_FALLBACK_RULE,
                "confidence": 0.0,
                "fallback_used": True,
                "fallback_reason": "complex_has_no_resolvable_components",
                "cross_species_placeholder": True,
            }
        )
        summary["complex_missing_components_unknown_fallbacks"] += 1
        actions.append(
            {
                "type": "protein_complex_missing_components_unknown_fallback",
                "json_pointer": f"/entities/protein_complexes/{idx}",
                "protein_complex": complex_row.get("name"),
                "component_protein": _PATHBANK_UNKNOWN_PROTEIN_NAME,
                "pathbank_protein_id": _PATHBANK_UNKNOWN_PROTEIN_ID,
                "reason": "complex has no resolvable components after normal mapping/gap-resolution",
            }
        )

    return {"summary": summary, "actions": actions}


# ORCH-783 (KI-001, family/complex subset). A paper naming a protein FAMILY
# ("PKC", "Orai family proteins", "STIM1/2") has no single UniProt id, so the row
# failed identity and every process naming it was omitted.
def _family_key(name: str) -> str:
    """ORCH-790 (D-119 § 1): letters and digits only, one plural ``s`` dropped.

    ``"5-HT 3 receptors"`` and ``"5-HT3 receptor"`` share a key, as do ``"PIFs"`` and
    ``"PIF"``; ``"PIF1"`` does not.
    """

    # ORCH-797b: a Greek letter is spelled, not deleted ("PKCδ" is PRKCD, not the PKC family).
    key = re.sub(r"[^a-z0-9]+", "", _spell_greek(str(name or "")).casefold())
    return key[:-1] if key.endswith("s") and len(key) > 3 else key


def _natural_key(text: str) -> List[Any]:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", str(text or "").upper())]


_FAMILY_TERMS = frozenset(
    _family_key(term)
    for term in (
        "PKC", "protein kinase C", "PLC", "phospholipase C", "G protein",
        "heterotrimeric G protein", "calcineurin", "NFAT", "VGCC",
        "voltage-gated calcium channel", "P2X receptor", "5-HT3 receptor",
        # D-119 § 1
        "JNK", "ROCK", "GDI", "RhoGDI", "DELLA", "DELLA protein", "PIF", "Orai",
        # D-120 § 3 (ORCH-797b). Not here: DIA1 (mDia1 = DIAPH1) and GBP (GluTR-binding
        # protein) are single proteins.
        "InsP3R", "IP3R", "IP3 receptor", "InsP3 receptor", "inositol 1,4,5-trisphosphate receptor",
        "SERCA", "calmodulin", "Dvl", "Dishevelled", "Smurf", "Par6", "MRLC", "profilin", "Wnt",
    )
)
_FAMILY_WORDS = re.compile(r"\b(family|subfamily|isoforms?|isozymes?|subunits|paralogs)\b")
_FAMILY_QUERY_STRIP = re.compile(
    r"\b(family|subfamily|proteins?|members?|isoforms?|isozymes?|subunits?|paralogs?)\b", re.IGNORECASE
)
# UniProt files RhoGDI as "Rho GDI family"; bare "GDI family" also names the Rab GDIs.
_FAMILY_QUERY_CORE = {
    _family_key(term): core
    for terms, core in (
        (("GDI", "RhoGDI"), "Rho GDI"),
        # ORCH-797b (D-120 § 3): UniProt's own family names.
        (("InsP3R", "IP3R", "IP3 receptor", "InsP3 receptor", "inositol 1,4,5-trisphosphate receptor"), "InsP3 receptor"),
        (("Dvl", "Dishevelled"), "DSH"),
    )
    for term in terms
}
# ORCH-797b (D-120 § 3): families UniProt files under no family name of their own. Members are
# asked for one by one (``gene_exact``, reviewed, same taxon), as paper-named members are.
_FAMILY_GENE_MEMBERS = {
    _family_key("SERCA"): ("ATP2A1", "ATP2A2", "ATP2A3"),
    _family_key("Smurf"): ("SMURF1", "SMURF2"),
    _family_key("MRLC"): ("MYL9", "MYL12A", "MYL12B"),
}
# ORCH-797b (D-120 § 3, generic detection): a plural of one symbol-like word ("Wnts", "Smads").
# Converted only when UniProt's exact family match ("<stem> family") yields members.
_PLURAL_FAMILY = re.compile(r"^([A-Za-z][A-Za-z0-9-]{2,})s$")
_SLASH_MEMBER = re.compile(r"^([A-Za-z][A-Za-z0-9-]*?)(\d+[A-Za-z]?)$")
_FAMILY_MEMBER_CAP = 3
_FAMILY_UNIPROT_CACHE_SECTION = "family_complex_uniprot"
FAMILY_COMPLEX_PROVENANCE_KEY = "family_complex_provenance"


def _paper_named_members(name: str) -> List[str]:
    """``"STIM1/2"`` -> ``["STIM1", "STIM2"]``, ``"P2X2/P2X3"`` -> both; else ``[]``.

    Every part after the first is a bare number suffix or repeats the first part's
    prefix, so ``"PI3K/AKT"`` (two different proteins) and ``"Ca2+/calmodulin"`` are
    not member lists.
    """

    parts = [part.strip() for part in str(name or "").split("/")]
    head = _SLASH_MEMBER.match(parts[0]) if len(parts) >= 2 else None
    if not head:
        return []
    prefix = head.group(1)
    members = [parts[0]]
    for part in parts[1:]:
        if re.fullmatch(r"\d+[A-Za-z]?", part):
            members.append(prefix + part)
        elif part.casefold().startswith(prefix.casefold()) and _SLASH_MEMBER.match(part):
            members.append(part)
        else:
            return []
    return members


def is_family_or_complex_term(name: str) -> bool:
    """Does ``name`` name a protein FAMILY or multi-subunit complex, not one protein?

    Deliberately narrow and lexical, so a single named protein whose lookup merely
    failed (``NLK``, ``Cdc42``, ``TCF4``, ``PIF1``) is never caught. True only when:

    1. the name is a slash member list (:func:`_paper_named_members`), or
    2. it carries family wording: family, subfamily, isoform(s), isozyme(s),
       subunits, paralogs (``"Orai family proteins"``), or
    3. it is one of :data:`_FAMILY_TERMS`, the family names seen in the sprint
       corpus (PKC, PLC, G protein, calcineurin, NFAT, VGCC, P2X / 5-HT3 receptor;
       D-119 adds JNK, ROCK, GDI/RhoGDI, DELLA, PIFs, Orai), matched on
       :func:`_family_key` so spacing, hyphens and a plural do not matter.

    UniProt is NOT asked to confirm a family: ``family:"Cdc42"`` matches the CDC42
    subfamily and would turn a single protein into a family.
    """

    norm = _normalize_name(str(name or ""))
    return bool(norm) and (
        _family_term_part(name) is not None or bool(_FAMILY_WORDS.search(norm)) or bool(_paper_named_members(name))
    )


def _family_term_part(name: str) -> Optional[str]:
    """The part of ``name`` that is a :data:`_FAMILY_TERMS` term, or ``None``.

    ORCH-797b: a paper's "long (SHORT)" form names one thing twice -- "inositol-1,4,5-trisphosphate
    receptor (InsP3R)", "protein kinase C (PKC)" -- so either half being a family term is enough.
    """

    text = str(name or "").strip()
    parts = [text]
    paren = re.fullmatch(r"(.+?)\s*\(([^()]+)\)", text)
    if paren:
        parts += [paren.group(1), paren.group(2)]
    return next((part for part in parts if _family_key(part) in _FAMILY_TERMS), None)


def _uniprot_reviewed_hits(
    client: Any, cache: Optional[MappingCache], query: str, taxonomy_id: str
) -> List[Dict[str, str]]:
    """Reviewed UniProt hits for ``query`` in one taxon, cached; ``[]`` on any failure.

    A failed request is not cached (a lookup failure is not evidence); a 200 answer is,
    empty or not.
    """

    full = f"{query} AND organism_id:{taxonomy_id} AND reviewed:true"
    fields = "accession,gene_primary,organism_id,protein_families"
    cache_key = f"{full} | fields:{fields}"  # ORCH-790: hits now carry their family text
    hit = cache.get(_FAMILY_UNIPROT_CACHE_SECTION, cache_key) if cache is not None else None
    if hit is not None:
        return [dict(row) for row in _safe_list(hit.get("hits")) if isinstance(row, dict)]
    try:
        resp = client.get(
            _UNIPROT_SEARCH_URL,
            params={"query": full, "fields": fields, "format": "tsv", "size": 25},
        )
        if resp.status_code != 200:
            return []
        lines = str(resp.text or "").splitlines()
    except Exception:  # noqa: BLE001 - no answer is no members, never a refutation
        return []
    hits = []
    for line in lines[1:]:
        cols = [col.strip() for col in line.split("\t")]
        if len(cols) >= 3 and cols[0]:
            hits.append({"accession": cols[0], "gene": cols[1], "taxonomy_id": cols[2],
                         "families": cols[3] if len(cols) > 3 else ""})
    if cache is not None:
        cache.set(_FAMILY_UNIPROT_CACHE_SECTION, cache_key, {"hits": hits})
    return hits


def _apply_family_complexes(
    mapped: Dict[str, Any],
    *,
    client: Any = None,
    cache: Optional[MappingCache] = None,
    db: Any = None,
) -> Dict[str, Any]:
    """Turn an unresolved family-named protein into a protein complex named after it.

    PO ruling for ORCH-783. Members come from the FIRST source that yields any:
    1. the members the paper names (``"STIM1/2"``);
    2. a PathBank complex with exactly that name in the pathway species;
    3. UniProt family search, ``family:"<core> family"`` then ``"<core> subfamily"``,
       reviewed, in the pathway taxon, keeping only the most common 3-letter gene
       prefix (drops PKN1-3 from the PKC subfamily).
    At most :data:`_FAMILY_MEMBER_CAP` members, each with a UniProt accession whose
    taxon is the pathway's. With none, the complex is left with no components and
    the existing Unknown-backed fallbacks (D-070) fill it, for whatever role the
    family plays. The protein-identity requirement is untouched (D-106): every member
    carries a real accession, and the complex is ``generated`` so the strict gates
    check each one. The source is recorded in ``mapping_meta.family_complex.note``.
    """

    entities = _safe_dict(mapped.setdefault("entities", {}))
    proteins = _safe_list(entities.setdefault("proteins", []))
    complexes = _safe_list(entities.setdefault("protein_complexes", []))
    processes = _safe_dict(mapped.get("processes"))
    summary = {"family_complexes_with_members": 0, "family_complexes_unknown_fallback": 0}
    actions: List[Dict[str, Any]] = []
    organism = _extract_global_organism(mapped)
    if not organism:
        return {"summary": summary, "actions": actions}
    species_row = next(
        (
            row
            for row in _safe_list(entities.get("species"))
            if isinstance(row, dict) and _normalize_name(str(row.get("name") or "")) == _normalize_name(organism)
        ),
        {},
    )
    taxonomy_id = str(species_row.get("taxonomy_id") or "").strip()
    species_fields: Dict[str, Any] = {"species": organism, "organism": organism}
    if taxonomy_id:
        species_fields["taxonomy_id"] = taxonomy_id
    for key in ("species_id", "pathbank_species_id"):
        if _to_positive_int(species_row.get(key)):
            species_fields[key] = species_row[key]

    complex_norms = {_normalize_name(str(row.get("name") or "")) for row in complexes if isinstance(row, dict)}
    component_norms = {
        _normalize_name(_component_name(item))
        for row in complexes
        if isinstance(row, dict)
        for item in _safe_list(row.get("components"))
    }

    def _real(row: Any) -> bool:
        return has_protein_external_identity(row) and not is_pathbank_unknown_protein(row)

    def _matched_outright(row: Dict[str, Any]) -> bool:
        # ORCH-790 (ORCH-789 C3/D3): a family name keeps a single-protein accession only
        # when this pass MATCHED it. The gap resolver wrote Par-3 (Q8TEW0) onto "PKC" as a
        # best_effort_fallback guess, and that accession used to stop the conversion.
        meta = _safe_dict(row.get("mapping_meta"))
        rule = str(meta.get("chosen_rule") or meta.get("reason") or "")
        # ORCH-797b (D-120 § 3 precision guard): a family name matched by a UniProt name search to one
        # member ("inositol-1,4,5-trisphosphate receptor" -> ITPR1 alone) is narrowed, not matched. Only a
        # curated PathBank row of that name keeps it single (test_orch790 PLC preservation).
        if str(meta.get("provider") or "") == "UniProt" and not _to_positive_int(row.get("pathbank_protein_id")):
            return False
        return not (
            meta.get("best_effort") or row.get("best_effort")
            or rule == "best_effort_fallback" or rule.startswith("stage3_")
            or _safe_dict(meta.get("resolution")).get("status") != "matched"
        )

    def _uniprot(row: Dict[str, Any]) -> str:
        return str(row.get("uniprot_id") or _safe_dict(row.get("mapped_ids")).get("uniprot") or "").strip()

    def _same_species(row: Dict[str, Any]) -> bool:
        return _normalize_name(str(row.get("species") or row.get("organism") or "")) == _normalize_name(organism)

    def _paper_members(name: str) -> List[Dict[str, Any]]:
        out = []
        for member in _paper_named_members(name)[:_FAMILY_MEMBER_CAP]:
            existing = next(
                (
                    row
                    for row in proteins
                    if isinstance(row, dict)
                    and _normalize_name(str(row.get("name") or "")) == _normalize_name(member)
                    and _real(row)
                    and _same_species(row)
                ),
                None,
            )
            if existing is not None:
                out.append({"name": existing["name"], "accession": _uniprot(existing), "row": existing})
                continue
            if client is None or not taxonomy_id:
                continue
            hits = [h for h in _uniprot_reviewed_hits(client, cache, f"gene_exact:{member}", taxonomy_id)
                    if h["taxonomy_id"] == taxonomy_id]
            if len(hits) == 1:
                out.append({"name": member, "accession": hits[0]["accession"]})
        return out

    def _pathbank_members(name: str) -> Tuple[List[Dict[str, Any]], str]:
        if db is None:
            return [], ""
        try:
            result = db.map_protein_complex(name, organism)
            candidates = _safe_list(result.get("candidates"))
            if result.get("status") != "mapped" or not candidates:
                return [], ""
            if _normalize_name(str(_safe_dict(candidates[0]).get("name") or "")) != _normalize_name(name):
                return [], ""
            db._find_species_ids(organism)
            species_meta = _safe_dict(getattr(db, "_species_meta", {}))
        except Exception:  # noqa: BLE001 - an unreachable DB yields no members
            return [], ""
        out = []
        for component in _safe_list(result.get("components")):
            meta = _safe_dict(species_meta.get(_to_positive_int(_safe_dict(component).get("species_id"))))
            taxon_ok = (
                str(meta.get("taxonomy_id") or "") == taxonomy_id
                if taxonomy_id
                else _normalize_name(str(meta.get("name") or "")) == _normalize_name(organism)
            )
            accession = str(component.get("uniprot") or "").strip()
            if accession and taxon_ok:
                out.append({
                    "name": str(component.get("gene_name") or component.get("name") or accession),
                    "accession": accession,
                    "pathbank_protein_id": component.get("pathbank_protein_id"),
                })
        return out[:_FAMILY_MEMBER_CAP], f"PathBank complex {result.get('pathbank_complex_id')} '{candidates[0].get('name')}'"

    def _uniprot_family_members(name: str, core: str = "") -> Tuple[List[Dict[str, Any]], str]:
        if client is None or not taxonomy_id:
            return [], ""
        name = _family_term_part(name) or name  # "inositol-1,4,5-trisphosphate receptor (InsP3R)" -> one half
        genes = _FAMILY_GENE_MEMBERS.get(_family_key(name), ())
        if genes:
            members = []
            for gene in genes[:_FAMILY_MEMBER_CAP]:
                hits = [h for h in _uniprot_reviewed_hits(client, cache, f"gene_exact:{gene}", taxonomy_id)
                        if h["taxonomy_id"] == taxonomy_id]
                if len(hits) == 1:
                    members.append({"name": hits[0]["gene"] or gene, "accession": hits[0]["accession"]})
            return members, (f"UniProt gene search {'/'.join(genes)} (D-120 family table), "
                             f"{len(members)} reviewed same-taxon hits") if members else ""
        if not core:
            core = _FAMILY_QUERY_STRIP.sub(" ", name.replace('"', " "))
            core = re.sub(r"\b(receptor|channel|kinase)s\b", r"\1", core, flags=re.IGNORECASE)
            core = re.sub(r"\b([A-Z][A-Za-z0-9]*[A-Z0-9])s\b", r"\1", core)  # "PIFs" -> "PIF"
            core = re.sub(r"\s+", " ", core).strip(" -,")
            core = _FAMILY_QUERY_CORE.get(_family_key(core), core)
        if not core:
            return [], ""
        for label in ("family", "subfamily"):
            query = f'family:"{core} {label}"'
            # ORCH-790 (D-119 § 1, ORCH-789 D1): UniProt matches the phrase anywhere in
            # the family text, so "G protein" -> family:"G family" returned EIF3G
            # ("eIF-3 subunit G family"). A hit counts only when one of its family
            # levels IS the queried family, exactly.
            wanted = _normalize_name(f"{core} {label}")
            hits = [h for h in _uniprot_reviewed_hits(client, cache, query, taxonomy_id)
                    if h["taxonomy_id"] == taxonomy_id and h["gene"]
                    and wanted in {_normalize_name(level) for level in str(h.get("families") or "").split(",")}]
            if not hits:
                continue
            # ponytail: majority 3-letter gene prefix stands in for "exact family"
            # (drops PKN1-3, which UniProt files under the PKC subfamily too).
            # Ties and order are broken by name, so the same answer gives the same members.
            # ORCH-797b: a pseudogene record named after a member (DVL1P1 = DVL1 + "P1") is not a member.
            genes_upper = {h["gene"].upper() for h in hits}
            hits = [h for h in hits
                    if not any(re.fullmatch(re.escape(g) + r"P\d+", h["gene"].upper()) for g in genes_upper)]
            prefixes = Counter(h["gene"][:3].upper() for h in hits)
            top = min(prefixes, key=lambda prefix: (-prefixes[prefix], prefix))
            # Natural order (ORCH-797b): WNT1, WNT2, WNT2B ... rather than WNT1, WNT10A, WNT10B.
            kept = sorted((h for h in hits if h["gene"][:3].upper() == top),
                          key=lambda h: (_natural_key(h["gene"]), h["accession"]))
            members = [{"name": h["gene"], "accession": h["accession"]} for h in kept[:_FAMILY_MEMBER_CAP]]
            return members, f"UniProt family search {query}, first {len(members)} of {len(kept)} reviewed same-taxon hits"
        return [], ""

    for idx in range(len(proteins) - 1, -1, -1):
        row = proteins[idx]
        if not isinstance(row, dict):
            continue
        name = _canonical_name(str(row.get("name") or ""))
        norm = _normalize_name(name)
        generic_core = ""
        if not is_family_or_complex_term(name):
            plural = _PLURAL_FAMILY.match(name)
            if plural is not None:
                generic_core = plural.group(1)
            elif re.search(r"[Ͱ-Ͽ]$", name) and _family_key(re.sub(r"[Ͱ-Ͽ]+$", "", name)) in _FAMILY_TERMS:
                # "PLCβ", "PKCδ": a family only if UniProt files a family under that exact name (lead ruling).
                generic_core = _spell_greek(name)
        if (
            (not is_family_or_complex_term(name) and not generic_core)
            or (_real(row) and _matched_outright(row))
            or is_pathbank_unknown_protein(row)
            or norm in complex_norms
            or norm in component_norms
        ):
            continue
        if generic_core:
            # Generic detection: UniProt's exact family match is the only evidence it is a family;
            # with no members the row is left exactly as it was.
            members, source = _uniprot_family_members(name, core=generic_core)
            if not members:
                continue
            source = f"members from {source}, not the paper"
        else:
            members = _paper_members(name)
            source = "members named by the paper" if members else ""
        if not members:
            members, source = _pathbank_members(name)
            source = f"members from {source}, not the paper" if members else ""
        if not members:
            members, source = _uniprot_family_members(name)
            source = f"members from {source}, not the paper" if members else ""

        complex_row: Dict[str, Any] = {"name": name}
        # ``synonyms`` (ORCH-790, ORCH-789 C8-i): a process naming the family by its
        # synonym ("NF-ATp" for NFAT) must still find the complex.
        for key in ("provenance", "provenance_lineage", "evidence", "source_refs", "species_ref", "synonyms"):
            if key in row:
                complex_row[key] = deepcopy(row[key])
        components = []
        for member in members:
            existing = member.get("row") or next(
                # Never the family row itself (deleted below), even when it carried a member's accession.
                (r for r in proteins
                 if isinstance(r, dict) and r is not row and _real(r) and _uniprot(r) == member["accession"]),
                None,
            )
            if existing is None:
                existing = {
                    "name": member["name"],
                    "uniprot_id": member["accession"],
                    "mapped_ids": {"uniprot": member["accession"]},
                    **species_fields,
                    FAMILY_COMPLEX_PROVENANCE_KEY: {"family": name, "source": source},
                    "mapping_meta": {
                        "provider": "PathBankDB" if member.get("pathbank_protein_id") else "UniProt",
                        "chosen_rule": "family_complex_member",
                        "resolution": {"status": "matched", "order_step": "family_complex_member"},
                    },
                }
                if member.get("pathbank_protein_id"):
                    existing["pathbank_protein_id"] = member["pathbank_protein_id"]
                    existing["mapped_ids"]["pathbank_protein_id"] = str(member["pathbank_protein_id"])
                proteins.append(existing)
            components.append({"name": existing["name"], "stoichiometry": 1, "uniprot": member["accession"]})
        if components:
            complex_row.update(species_fields)
            note = source
            summary["family_complexes_with_members"] += 1
        else:
            # D-070 fallback, now for any role: the Unknown-backed fallbacks fill this
            # empty generated complex, with the sentinel's species unless this row's
            # species was source-supported (``_wrapper_species_fields``).
            for key in ("species", "organism", "taxonomy_id", "species_id", "pathbank_species_id"):
                if key in row:
                    complex_row[key] = row[key]
            resolution = _safe_dict(row.get("mapping_meta")).get("species_resolution")
            if resolution:
                complex_row["mapping_meta"] = {"species_resolution": deepcopy(resolution)}
            complex_row.update(_wrapper_species_fields(complex_row))
            note = "no members found in the paper, PathBank or UniProt; PathBank Unknown placeholder member"
            summary["family_complexes_unknown_fallback"] += 1
        complex_row.update({
            "generated": True,
            "generation_reason": "single_protein_pathwhiz_wrapper",
            "components": components,
        })
        complex_row.setdefault("mapping_meta", {})["family_complex"] = {
            "family": name,
            "members": [c["name"] for c in components],
            "note": note,
        }
        del proteins[idx]
        complexes.append(complex_row)
        complex_norms.add(norm)
        for bucket, field in (("reactions", "enzymes"), ("reactions", "modifiers"), ("transports", "transporters")):
            for process in _safe_list(processes.get(bucket)):
                for actor in _safe_list(_safe_dict(process).get(field)):
                    if (
                        isinstance(actor, dict)
                        and actor.get("entity_type") == "protein"
                        and _normalize_name(str(actor.get("entity") or "")) == norm
                    ):
                        actor["entity_type"] = "protein_complex"
        actions.append({
            "type": "family_protein_converted_to_complex",
            "protein": name,
            "members": [c["name"] for c in components],
            "note": note,
        })
    return {"summary": summary, "actions": actions}


def _drop_unidentified_family_members(mapped: Dict[str, Any], report: Dict[str, Any]) -> None:
    """ORCH-786: a family-complex member with no UniProt/DrugBank id is dropped.

    Runs after identity admission, which may withhold a reused member's accession.
    Members are resolved the way ``validate_post_remap`` resolves them (normalized
    name, last row wins). A complex left with no member falls back to the
    Unknown-backed complex (D-070, D-117 § 2 step 4), species via
    ``_wrapper_species_fields`` exactly as a family that never had members. Each drop
    is noted on ``mapping_meta.family_complex.note`` (printed in the text record) with
    KI-001. If even the fallback is refused, the complex stays empty and post_remap
    still stops -- see ORCH-786-RESULT.md, open question 1.
    """

    entities = _safe_dict(mapped.get("entities"))
    by_name = {
        " ".join(str(row.get("name") or "").casefold().split()): row
        for row in _safe_list(entities.get("proteins"))
        if isinstance(row, dict) and str(row.get("name") or "").strip()
    }
    emptied = False
    for complex_row in _safe_list(entities.get("protein_complexes")):
        family = _safe_dict(_safe_dict(_safe_dict(complex_row).get("mapping_meta")).get("family_complex"))
        if not family or not complex_row.get("generated"):
            continue
        kept, dropped = [], []
        for component in _safe_list(complex_row.get("components")):
            name = _component_name(component)
            row = by_name.get(" ".join(name.casefold().split()))
            if row is not None and not has_protein_external_identity(row):
                dropped.append(name)
            else:
                kept.append(component)
        if not dropped:
            continue
        complex_row["components"] = kept
        family["members"] = [_component_name(c) for c in kept]
        family["note"] = (
            f"{family.get('note') or ''}; members dropped (KI-001, no UniProt/DrugBank id "
            f"after identity admission): {', '.join(dropped)}"
        ).lstrip("; ")
        if not kept:
            for key in ("species", "organism", "taxonomy_id", "species_id", "pathbank_species_id"):
                complex_row.pop(key, None)
            complex_row.update(_wrapper_species_fields(complex_row))
            family["note"] += "; PathBank Unknown placeholder member"
            emptied = True
        report.setdefault("actions", []).append({
            "type": "family_complex_member_dropped",
            "protein_complex": complex_row.get("name"),
            "dropped": dropped,
            "known_issue": "KI-001",
        })
        summary = report.setdefault("summary", {})
        summary["family_complex_members_dropped"] = summary.get("family_complex_members_dropped", 0) + len(dropped)
    if emptied:
        fallback = _apply_pathbank_unknown_complex_fallback(mapped)
        report["actions"].extend(_safe_list(fallback.get("actions")))
        summary = report["summary"]
        for key, value in _safe_dict(fallback.get("summary")).items():
            summary[key] = summary.get(key, 0) + value


def _invalidate_cache_entries(cache: MappingCache, invalidate_cache_keys: Any = None) -> int:
    if not invalidate_cache_keys:
        return 0
    removed = 0
    if isinstance(invalidate_cache_keys, dict):
        for section, keys in invalidate_cache_keys.items():
            for key in _safe_list(keys):
                if isinstance(section, str) and isinstance(key, str) and cache.invalidate(section, key):
                    removed += 1
        return removed
    for item in _safe_list(invalidate_cache_keys):
        if isinstance(item, (list, tuple)) and len(item) == 2:
            section, key = item
            if isinstance(section, str) and isinstance(key, str) and cache.invalidate(section, key):
                removed += 1
            continue
        if isinstance(item, str):
            for section in list(cache.data.keys()):
                if cache.invalidate(section, item):
                    removed += 1
    return removed


_DIRECTLY_MAPPED_ENTITY_BUCKETS = frozenset({"compounds", "proteins", "protein_complexes"})


# ── identifier-mapping provenance lineage (PRODUCT_CONTRACT § 3) ─────────────
# This is the stage that turns a name into a database-grounded identity, so it
# is the answer § 3 wants to "which stage put this identifier here?". The pass
# below is DERIVED and terminal: it reads the resolution this mapper already
# stamped on ``mapping_meta`` and writes ``provenance_lineage``. It resolves
# nothing, opens no connection, consults no cache and changes no gate -- adding
# an attribution must never change which identifier ships.

#: This stage's name in ``lineage.STAGES``, which is never appended to or
#: reordered here: ``_entry_key`` sorts by ``STAGES.index``.
_MAPPING_LINEAGE_STAGE = "identifier_mapping"

#: Stage 2 resolves names against databases and never reads the paper, so
#: paper-explicitness is a question it does not evaluate -- and § 3's
#: ``not_evaluated`` is never ``not_explicit``.
_MAPPING_LINEAGE_PAPER_EXPLICIT = "not_evaluated"

#: Identifier fields a resolved row carries outside ``mapped_ids``.
_MAPPING_LINEAGE_SCALAR_ID_KEYS: Tuple[str, ...] = (
    "pathbank_protein_id", "pathbank_compound_id", "pathbank_protein_complex_id",
    "pathbank_complex_id", "pathbank_species_id", "taxonomy_id",
)

#: Resolution routes that reach a record by implication rather than by stating
#: it: the record was found through a synonym, an alias or a fuzzy score, so it
#: supports the identity ``indirect``ly. Everything else got there by
#: identifier or exact name, which is ``direct``.
_MAPPING_LINEAGE_INDIRECT_ROUTES: Tuple[str, ...] = ("fuzzy", "synonym", "alias")


def _mapping_lineage_sources(ids: Any, *, locator: str) -> Tuple[LineageSource, ...]:
    """One :class:`LineageSource` per identifier, each naming the record it points at.

    ``source_id`` is a retrieved record's id, never a string that merely parses:
    ``PRODUCT_CONTRACT`` § 8 forbids accepting an identifier because its format
    is valid, and :class:`LineageSource` checks ``source_id`` only for
    non-emptiness, so the discipline has to hold here. A sentinel ("Unknown",
    "-", "n/a") names no record and yields no source, which is what makes a
    sourceless ``database_grounded`` impossible to assemble by accident rather
    than merely unlikely.
    """
    out: List[LineageSource] = []
    for key, value in sorted(_safe_dict(ids).items(), key=lambda item: str(item[0])):
        text = str(value or "").strip()
        # A generic sentinel check despite the protein-shaped name: it rejects
        # exactly the placeholder spellings, for any entity kind.
        if not _is_real_protein_identifier(text):
            continue
        out.append(LineageSource(source_id=text, source_type=str(key), locator=locator))
    return tuple(out)


def _mapping_lineage_row_ids(row: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
    """Every identifier the row actually ships, from ``mapped_ids`` and the scalars."""
    ids = {
        key: value
        for key, value in _safe_dict(row.get("mapped_ids")).items()
        if str(value or "").strip()
    }
    for key in _MAPPING_LINEAGE_SCALAR_ID_KEYS:
        value = row.get(key)
        if not str(value or "").strip():
            value = meta.get(key)
        if str(value or "").strip():
            ids.setdefault(key, value)
    return ids


def _mapping_lineage_facts(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """What this stage did to ``row``'s identity, as § 3 facts -- or ``None``.

    ``None`` means this stage claims nothing: the row is in a bucket it does not
    resolve identifiers for (``not_applicable``), or it never reached the
    resolution stamp at all. Silence is the honest record there; an entry would
    assert an attribution nobody made.

    The branches are ordered by § 8, and the identity model it draws is kept
    intact: ``verification_status`` is not collapsed into ``identity_status``,
    and only a REFUSAL -- the one case § 8 permits identifiers to be stripped
    in -- may read as ``excluded``, sourced and ``direct`` only where a rung
    actually retrieved the record it refutes on. ``unavailable`` and
    ``not_evaluated`` are lookup failures, and a lookup failure is not evidence
    that an accession is false, so they read as ``unresolved`` and ask for
    review. So does an ``Unknown``-backed placeholder: that row is legitimate
    biology preservation (§ 13), it is described truthfully and nothing here
    changes whether it ships.
    """
    meta = _safe_dict(row.get("mapping_meta"))
    resolution = _safe_dict(meta.get("resolution"))
    status = str(resolution.get("status") or "").strip()
    if not status or status == "not_applicable":
        return None
    route = " ".join((
        str(resolution.get("order_step") or ""), str(meta.get("chosen_rule") or ""),
    )).strip()
    locator = route or str(meta.get("provider") or meta.get("source") or "") or status
    issue = str(resolution.get("issue") or resolution.get("failed_check") or "")

    # C-073 identity admission. An accession this stage REFUSED TO SHIP is a
    # decision § 3 has to be able to answer for, and it is neither a refutation
    # (no record was retrieved that contradicts anything) nor a lookup failure.
    # A row that still ships other grounded identifiers keeps the origin those
    # identifiers earn and carries the refusal as an uncertainty; a row left with
    # nothing reads ``excluded``, sourceless, exactly as an unevidenced removal
    # does below. The branch is inert on every payload without the record.
    admission = _safe_dict(meta.get(identity_admission.META_KEY))
    withheld = _safe_dict(admission.get("withheld"))
    if withheld:
        taken = ", ".join(f"{key}={value}" for key, value in sorted(withheld.items()))
        rules = ", ".join(sorted({
            str(rule) for rule in _safe_list(admission.get("rules")) if str(rule or "").strip()
        })) or identity_admission.RULE_NOT_SUPPORTED
        remaining = _mapping_lineage_sources(
            _mapping_lineage_row_ids(row, meta), locator=locator
        )
        uncertainty = (
            f"identity admission withheld {taken} ({rules}); the entity, its name and its "
            "graph role are preserved and the identifier is recorded under "
            "rejected_mapped_ids rather than deleted"
        )
        if remaining and status == "matched":
            indirect = any(
                token in route.casefold() for token in _MAPPING_LINEAGE_INDIRECT_ROUTES
            )
            return {
                "origin": "database_grounded",
                "support": "indirect" if indirect else "direct",
                "sources": remaining,
                "reason": (
                    f"resolved against a database record via {locator}, with "
                    f"{len(withheld)} identifier(s) withheld by identity admission"
                ),
                "review_required": True,
                "uncertainty": uncertainty,
            }
        return {
            "origin": "excluded", "support": "unsupported", "sources": (),
            "reason": (
                "the identifier was withheld because this stage could not support the "
                f"claim it makes ({rules}): {taken}"
            ),
            "review_required": True,
            "uncertainty": uncertainty,
        }

    verdict = _safe_dict(meta.get("identity_verdict"))

    # Refutation. A protein that went through the ladder is judged on its
    # verification status; a row that never had one (compounds, complexes) is
    # judged on the name gate. Either can refuse, and neither implies evidence.
    gate = _safe_dict(meta.get("name_gate"))
    # ``rejected`` alone is not proof a record was retrieved: the compound-name
    # rule sets it at ``:5005`` BEFORE the candidate lookup at ``:5012``, so
    # ``entity_type_incompatible`` refutes on the entity's own name and has no
    # record to name. Rung 2's own result is what says evidence exists.
    ladder_rejected = (
        str(verdict.get("verification_status") or "") == VERIFICATION_REJECTED
        and str(_safe_dict(verdict.get("checks")).get("candidate_evidence") or "")
        in ("ok", "identity_evidence_candidate")
    )
    gate_rejected = not ladder_rejected and (
        # a ladder that refused without retrieving, or -- where no ladder ran --
        # the name gate. A ladder that did NOT refuse is never overruled by the
        # gate: `unavailable` and `not_evaluated` preserve, they do not exclude.
        str(verdict.get("verification_status") or "") == VERIFICATION_REJECTED
        or (not verdict and str(gate.get("verdict") or "") == "reject")
    )
    contradicting = _mapping_lineage_sources(meta.get("rejected_mapped_ids"), locator=locator)

    # A rung RETRIEVED evidence and it refutes the claim. Only here is there a
    # record that states the contradiction, so only here may the entry name one
    # and call its support ``direct``.
    if ladder_rejected and contradicting:
        return {
            "origin": "excluded", "support": "direct", "sources": contradicting,
            "reason": (
                "the retrieved record contradicts this entity, so the identifier it "
                f"names was refuted and removed ({issue or 'refuted_identity'})"
            ),
            "review_required": True,
            "uncertainty": (
                "the entity ships without a database identity: the identifier it "
                "carried was refuted by a retrieved record"
            ),
        }

    # The name gate refused the match without any rung retrieving a refutation.
    # The REMOVAL happened, so the origin is still ``excluded`` -- "could not be
    # grounded" and "deliberately removed" are different facts (C-015). But the
    # gate compares STRINGS: ``ferric iron`` against ``Fe3+`` fails
    # ``no_shared_meaningful_token`` while KEGG C14819 in fact names it. Nothing
    # was retrieved that states this identifier is wrong, so the entry names no
    # source and claims no support -- ``excluded`` is not a SOURCED origin, so
    # ``unsupported`` with no sources is exactly what an unevidenced removal
    # looks like. The gate's own finding and the name it compared are recorded
    # instead of a contradiction nobody established.
    if gate_rejected:
        compared = ", ".join(
            str(value) for value in _safe_list(gate.get("compared_names"))[:3] if str(value or "").strip()
        ) or str(gate.get("resolved_name") or "")
        removed = ", ".join(
            f"{key}={value}"
            for key, value in sorted(_safe_dict(meta.get("rejected_mapped_ids")).items())
        )
        return {
            "origin": "excluded", "support": "unsupported", "sources": (),
            "reason": (
                "the match was refused without a record being retrieved "
                f"({gate.get('reason') or verdict.get('reason') or issue or 'name_gate_reject'}"
                f"), so the identifier was removed ({removed or 'none recorded'})"
            ),
            "review_required": True,
            "uncertainty": (
                "no retrieved record contradicts this identifier: the refusal judged this "
                f"entity's name against {compared or 'no candidate name'} and found no "
                "shared evidence. The removal is a lexical refusal, not a refutation"
            ),
        }

    # § 8 ``unavailable`` / ``not_evaluated``: the accession is preserved as an
    # unverified claim, not promoted and not erased.
    claim = _safe_dict(meta.get("unverified_identity_claim"))
    if claim:
        named = ", ".join(
            f"{key}={value}"
            for key, value in sorted(_safe_dict(claim.get("identifiers")).items())
        )
        return {
            "origin": "unresolved", "support": "unsupported", "sources": (),
            "reason": (
                "identity verification could not be completed "
                f"({claim.get('verification_status') or 'unknown'})"
            ),
            "review_required": True,
            "uncertainty": (
                f"the submitted identifier is preserved as an unverified claim ({named}); "
                "a lookup failure is not evidence that it is false"
            ),
        }

    if str(meta.get("identity_status") or "") == IDENTITY_PLACEHOLDER or (
        is_pathbank_unknown_protein(row)
    ):
        return {
            "origin": "unresolved", "support": "unsupported", "sources": (),
            "reason": "the actor ships on the PathBank Unknown-backed placeholder",
            "review_required": True,
            "uncertainty": (
                "the biology is preserved but the identity is not established: the record "
                "named is a placeholder, not this entity"
            ),
        }

    sources = _mapping_lineage_sources(_mapping_lineage_row_ids(row, meta), locator=locator)
    if status == "matched" and sources:
        indirect = any(token in route.casefold() for token in _MAPPING_LINEAGE_INDIRECT_ROUTES)
        return {
            "origin": "database_grounded",
            "support": "indirect" if indirect else "direct",
            "sources": sources,
            "reason": f"resolved against a database record via {locator}",
            "review_required": False, "uncertainty": "",
        }

    # Everything left is a resolution this stage could not ground: ``novel``,
    # ``ambiguous``, ``unresolved`` -- or a ``matched`` row carrying no
    # retrieved record, which may not claim a database backing it cannot name.
    return {
        "origin": "unresolved", "support": "unsupported", "sources": (),
        "reason": f"identifier resolution ended {status}"
                  + (f" ({issue})" if issue else ""),
        "review_required": True,
        "uncertainty": "no database record was established for this entity",
    }


def _record_mapping_lineage(entities: Dict[str, Any]) -> Dict[str, int]:
    """Attribute every named entity row's identity to this stage, in place.

    Attribution is positional (:class:`LineageEntry` carries no entity id), so
    the row written is the row that owns the identifier -- never a sibling and
    never a resolver result. The rows here belong to ``map_payload``'s own
    ``deepcopy`` of the caller's payload; the mapping cache stores resolver
    results and never an entity row, and this pass runs after ``cache.save()``,
    so a lineage write cannot reach the cache file.

    The entry is built OUTSIDE the guarded block on purpose: a malformed entry
    of this stage's own making -- a sourceless ``database_grounded``, say --
    must raise through C-015's validator rather than be swallowed. What is
    guarded is a malformed lineage that ARRIVED on the row, which is counted and
    skipped: recording provenance may not change which identifiers this stage
    ships, and a stage that died on a bad inbound record would change exactly
    that. :func:`record_lineage` re-emits every entry it reads, so an earlier
    stage's attribution survives.

    **Idempotence is this writer's job.** C-015 keeps duplicates deliberately
    ("dedup removes"), so ``record`` appends unconditionally and re-running the
    mapper over an already-attributed payload would attribute it twice. The
    guard is C-015's OWN content identity -- :class:`LineageEntry` is a frozen
    dataclass whose equality covers exactly the fields ``_entry_key``
    enumerates, with ``sources`` already canonically ordered by its
    ``__post_init__`` -- so no private key, nonce, counter or timestamp is
    invented here, and an entry that genuinely DIFFERS (a later pass with
    another reason, or another record) is still recorded. ``map_payload`` runs
    more than once over the same payload with gap resolution in between, and
    those two passes may reach different verdicts; only an exactly equivalent
    repeat is suppressed.
    """
    counts = {"attributed": 0, "unchanged": 0, "skipped": 0, "inbound_lineage_errors": 0}
    for rows in entities.values():
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict) or not _canonical_name(str(row.get("name") or "")):
                continue
            facts = _mapping_lineage_facts(row)
            if facts is None:
                counts["skipped"] += 1
                continue
            entry = LineageEntry(
                stage=_MAPPING_LINEAGE_STAGE,
                paper_explicit=_MAPPING_LINEAGE_PAPER_EXPLICIT,
                **facts,
            )
            try:
                if entry in read_lineage(row).entries:
                    counts["unchanged"] += 1
                    continue
                record_lineage(row, entry)
            except LineageError:
                counts["inbound_lineage_errors"] += 1
                continue
            counts["attributed"] += 1
    return counts


# ── C-073 identity admission (F-096) ─────────────────────────────────────────
# Two refusals this stage could not make before, both run at the tail of
# ``map_payload`` and both PRE-FREEZE, inside mapping: merge rule 8 forbids an
# exporter repairing biology after the canonical graph is frozen, and the card
# explicitly forbids "merely deleting identifiers after export".
#
# Neither refusal DELETES anything (merge rule 7). The identifiers come off
# ``mapped_ids`` through the same ``_strip_rejected_identifiers`` the name gate
# uses and land under ``mapping_meta.rejected_mapped_ids`` with a reason; the
# entity row keeps its name, its class and every process that references it.
#
# Both fail open. Pass A cannot run without a source index and never invents one;
# pass B needs no index at all, because a collision is visible in the payload's
# own rows. "Not evaluated" is never "false" (PRODUCT_CONTRACT § 8).


def _identity_admission_kind(bucket: str) -> str:
    """This bucket's kind class -- which is also the scalar column
    ``_strip_rejected_identifiers`` should clear. One notion, one definition,
    owned by the predicate module."""
    return identity_admission.entity_kind_class(bucket)


def _identity_admission_rows(entities: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    """Every named row in a bucket this mapper resolves identifiers for.

    Confined to :data:`_DIRECTLY_MAPPED_ENTITY_BUCKETS`, so species rows,
    subcellular locations, cell types and every other bucket this stage stamps
    ``not_applicable`` are outside the gate by construction rather than by luck.
    """
    out: List[Tuple[str, Dict[str, Any]]] = []
    for bucket in sorted(_DIRECTLY_MAPPED_ENTITY_BUCKETS):
        for row in _safe_list(entities.get(bucket)):
            if isinstance(row, dict) and _canonical_name(str(row.get("name") or "")):
                out.append((bucket, row))
    return out


def _identity_admission_eligible(row: Dict[str, Any]) -> Dict[str, str]:
    """The real external accessions a row is about to ship, or ``{}``.

    An Unknown-backed placeholder ships no identity CLAIM -- PRODUCT_CONTRACT
    § 13 keeps it precisely because the biology is preserved while the identity
    is not asserted -- so there is nothing to withhold and it is skipped.
    """
    meta = _safe_dict(row.get("mapping_meta"))
    if is_pathbank_unknown_protein(row) or str(meta.get("identity_status") or "") == IDENTITY_PLACEHOLDER:
        return {}
    return identity_admission.external_accessions(row)


def _withhold_identity(
    row: Dict[str, Any],
    doomed: Dict[str, str],
    *,
    bucket: str,
    rule: str,
    detail: str,
) -> Dict[str, str]:
    """Take ``doomed`` off the row and file it, auditably. Returns what moved.

    The identifiers are moved, never dropped: ``_strip_rejected_identifiers``
    removes exactly the values that match, and they are merged into -- never over
    -- whatever ``rejected_mapped_ids`` the name gate already recorded on this
    row, because a second refusal on a second pass must not erase the first.
    """
    removed = _strip_rejected_identifiers(row, doomed, kind=_identity_admission_kind(bucket))
    if not removed:
        return {}
    meta = row.get("mapping_meta")
    if not isinstance(meta, dict):
        meta = {}
        row["mapping_meta"] = meta
    rejected = dict(_safe_dict(meta.get("rejected_mapped_ids")))
    rejected.update(removed)
    meta["rejected_mapped_ids"] = rejected

    record = meta.get(identity_admission.META_KEY)
    if not isinstance(record, dict):
        record = {"schema_version": identity_admission.SCHEMA_VERSION, "withheld": {}, "rules": [], "details": []}
        meta[identity_admission.META_KEY] = record
    record.setdefault("withheld", {}).update(removed)
    rules = record.setdefault("rules", [])
    if rule not in rules:
        rules.append(rule)
    record.setdefault("details", []).append({"rule": rule, "detail": detail, "identifiers": dict(removed)})
    return removed


def _admit_identities(payload: Dict[str, Any], entities: Dict[str, Any]) -> Dict[str, Any]:
    """Withhold identities this stage cannot support. Returns the audit record.

    PASS A -- unsupported identity. A row about to ship real external accessions
    must have at least one of its ``name``, ``raw_name``, ``short_name``,
    ``aliases`` or ``synonyms`` locatable in the source index, compared
    punctuation- and case-insensitively. ``succinyl-CoA`` on PMC12180156 has
    none: zero occurrences of "succinyl" in 67,304 characters, shipped with four
    real accessions on a leg that passed every gate. The rule is PAPER-RELATIVE,
    which is the point -- the same name in PMC12856317 IS in that source and is
    kept.

    PASS B -- incompatible KIND. One accession cannot denote both a protein and a
    metabolite. Where a ``(namespace, accession)`` pair is claimed by rows that
    differ in kind AND in normalized name, it is withheld from EVERY claimant:
    neither row carries evidence that it, rather than its rival, owns the
    accession, so picking a winner would ship a coin toss as a fact.

    A shared accession WITHIN one kind is not touched. D-035 clause 3c makes it
    PROOF that two differently-named rows are the same biological entity, and a
    name-difference rule would read that locked decision backwards: measured over
    all committed ``final_mapped.json`` artifacts it refuses 41 correct pairs
    (``EntB`` / ``Isochorismatase (EntB)`` on ``uniprot:P0ADI4``, ``PEtN`` /
    ``Phosphoethanolamine``, ``LMRG_02730`` / ``MenI``) to catch the 1 real one.
    Two rows with the same normalized name are one entity written twice and are
    never a conflict, whichever buckets they landed in.

    PASS C -- a declared cofactor ROLE no reaction uses. C-081 / F-096. A row
    filed ``class: "cofactor"`` is claiming a HELPER role, not pathway
    membership. If no reaction and no transport in this payload names it as an
    input, output, enzyme, modifier, cargo or transporter, the graph gives it no
    role at all, and its accessions certify a membership the pathway never
    claims. ``Pyridoxal 5'-phosphate`` on both T-106 PMC12856317 legs is the type
    case: 22 occurrences of ``PLP`` in the source, so pass A says supported; no
    rival claimant on that run, so pass B is silent; and the only process naming
    it is the interaction ``"pyridoxal 5-phosphate binds ALAS2"``. A cofactor a
    reaction DOES use keeps every accession -- ``ATP`` declares the same role
    nine times across the committed corpus and is never touched.

    ORDER: A, then B, then C, and the LAST step is load-bearing rather than
    cosmetic. Pass C runs after pass B because withholding early would DESTROY
    pass B's evidence: on 2026-08-21_2239 ``drugbank:DB00114`` is claimed by both
    the protein ``ALAS2`` and the compound ``Pyridoxal 5'-phosphate``, and pass B
    takes it off BOTH -- which is the only thing that stops the protein row
    shipping a compound accession. Refusing the compound first makes the
    collision invisible and leaves ``ALAS2`` holding ``DB00114``. Measured:
    running C before B drops
    ``test_c073_identity_admission.py::test_the_whole_committed_corpus_yields_one_conflict_and_no_collateral``
    from one conflict to zero. C last is strictly additive -- it sees only rows
    the first two passes left shipping.

    Pass A runs first so that a row whose whole identity is already refused does
    not go on to contest an accession it is no longer shipping.
    """
    index = identity_admission.read_source_index(payload)
    rows = _identity_admission_rows(entities)
    offered = _safe_dict(payload).get(identity_admission.SOURCE_INDEX_KEY)
    if index is not None:
        index_status, index_reason = "evaluated", ""
    elif isinstance(offered, dict) and not str(offered.get("normalized") or "").strip():
        index_status, index_reason = (
            identity_admission.STATUS_NOT_EVALUATED, identity_admission.NOT_EVALUATED_EMPTY_INDEX
        )
    else:
        index_status, index_reason = (
            identity_admission.STATUS_NOT_EVALUATED, identity_admission.NOT_EVALUATED_NO_INDEX
        )
    report: Dict[str, Any] = {
        "schema_version": identity_admission.SCHEMA_VERSION,
        "source_index": {
            "status": index_status,
            "reason": index_reason,
            "length": index.length if index is not None else 0,
            "offered": identity_admission.SOURCE_INDEX_KEY in _safe_dict(payload),
        },
        "withheld": [],
        "kind_conflicts": [],
        "counts": {
            "rows_examined": 0, "supported": 0, "not_evaluated": 0,
            "rows_withheld": 0, "identifiers_withheld": 0, "kind_conflicts": 0,
            "cofactor_rows_examined": 0, "cofactor_used_by_a_reaction": 0,
            "cofactor_not_evaluated": 0, "cofactor_rows_withheld": 0,
        },
        "cofactor_participation": {
            "status": "evaluated", "reason": "", "reactions_seen": True,
        },
    }

    # D-118 § 1: the members of each slash list a row is named by AND the paper writes.
    # Exact token run, not ``index.contains``: that skips the bare "2" and would let
    # "STIM1" alone vouch for STIM2. ponytail: the index has no slashes, so "STIM1 2"
    # in running text also counts; keep the raw text in the index if that ever bites.
    listed_members: Dict[str, str] = {}
    if index is not None:
        haystack = f" {index.normalized} "
        for bucket_rows in entities.values():
            for named in _safe_list(bucket_rows):
                list_name = str(_safe_dict(named).get("name") or "")
                members = _paper_named_members(list_name)
                if members and f" {identity_admission.normalize_text(list_name)} " in haystack:
                    for member in members:
                        listed_members.setdefault(identity_admission.normalize_name_key(member), list_name)

    # ── pass A ───────────────────────────────────────────────────────────────
    for bucket, row in rows:
        shipping = _identity_admission_eligible(row)
        if not shipping:
            continue
        report["counts"]["rows_examined"] += 1
        support = identity_admission.identity_support(row, index, listed_members)
        if support["status"] == identity_admission.STATUS_SUPPORTED:
            report["counts"]["supported"] += 1
            continue
        if support["status"] == identity_admission.STATUS_NOT_EVALUATED:
            report["counts"]["not_evaluated"] += 1
            continue
        removed = _withhold_identity(
            row, shipping, bucket=bucket,
            rule=identity_admission.RULE_NOT_SUPPORTED,
            detail=(
                f"no name, raw_name, short_name, alias or synonym of this entity is "
                f"locatable in the source ({support['evaluated']} name(s) looked for)"
            ),
        )
        if not removed:
            continue
        report["counts"]["rows_withheld"] += 1
        report["counts"]["identifiers_withheld"] += len(removed)
        report["withheld"].append({
            "bucket": bucket, "name": str(row.get("name") or ""),
            "rule": identity_admission.RULE_NOT_SUPPORTED,
            "identifiers": dict(removed),
            "names_evaluated": support["evaluated"],
        })

    # ── pass B ───────────────────────────────────────────────────────────────
    surviving = [
        (bucket, identity_admission.entity_kind_class(bucket), row, _identity_admission_eligible(row))
        for bucket, row in rows
    ]
    conflicts = identity_admission.find_kind_conflicting_accessions(
        (kind, row.get("name"), shipping)
        for _bucket, kind, row, shipping in surviving
        if shipping
    )
    if conflicts:
        contested = list(conflicts)
        report["counts"]["kind_conflicts"] = len(contested)
        report["kind_conflicts"] = [
            {
                "namespace": namespace,
                "accession": accession,
                "claimants": [dict(claimant) for claimant in claimants],
            }
            for (namespace, accession), claimants in conflicts.items()
        ]
        for bucket, _kind, row, shipping in surviving:
            doomed = {
                namespace: value
                for namespace, value in shipping.items()
                if identity_admission.conflict_matches(namespace, value, contested)
            }
            if not doomed:
                continue
            removed = _withhold_identity(
                row, doomed, bucket=bucket,
                rule=identity_admission.RULE_ACCESSION_KIND_CONFLICT,
                detail=(
                    "this accession is also claimed by a differently-named entity of the "
                    "other kind (protein vs compound) in the same payload, so no claimant "
                    "may ship it"
                ),
            )
            if not removed:
                continue
            existing = next(
                (entry for entry in report["withheld"]
                 if entry["name"] == str(row.get("name") or "") and entry["bucket"] == bucket
                 and entry["rule"] == identity_admission.RULE_ACCESSION_KIND_CONFLICT),
                None,
            )
            if existing is None:
                report["counts"]["rows_withheld"] += 1
                report["withheld"].append({
                    "bucket": bucket, "name": str(row.get("name") or ""),
                    "rule": identity_admission.RULE_ACCESSION_KIND_CONFLICT,
                    "identifiers": dict(removed),
                })
            else:
                existing["identifiers"].update(removed)
            report["counts"]["identifiers_withheld"] += len(removed)
    # ── pass C ──────────────────────────────────────────────────
    participants = identity_admission.reaction_participant_names(payload)
    if participants is None:
        report["cofactor_participation"] = {
            "status": identity_admission.STATUS_NOT_EVALUATED,
            "reason": identity_admission.NOT_EVALUATED_NO_REACTIONS,
            "reactions_seen": False,
        }
    for bucket, row in rows:
        if not identity_admission.declares_cofactor_role(row):
            continue
        shipping = _identity_admission_eligible(row)
        if not shipping:
            continue
        report["counts"]["cofactor_rows_examined"] += 1
        used = identity_admission.cofactor_participation(row, participants)
        if used["status"] == identity_admission.STATUS_SUPPORTED:
            report["counts"]["cofactor_used_by_a_reaction"] += 1
            continue
        if used["status"] == identity_admission.STATUS_NOT_EVALUATED:
            report["counts"]["cofactor_not_evaluated"] += 1
            continue
        removed = _withhold_identity(
            row, shipping, bucket=bucket,
            rule=identity_admission.RULE_COFACTOR_ROLE_UNUSED,
            detail=(
                f"this row declares the cofactor ROLE, and no reaction or transport in "
                f"this payload uses it as an input, output, enzyme, modifier, cargo or "
                f"transporter ({used['evaluated']} name(s) looked for). A cofactor a "
                f"reaction does use keeps its identifiers"
            ),
        )
        if not removed:
            continue
        report["counts"]["cofactor_rows_withheld"] += 1
        report["counts"]["rows_withheld"] += 1
        report["counts"]["identifiers_withheld"] += len(removed)
        report["withheld"].append({
            "bucket": bucket, "name": str(row.get("name") or ""),
            "rule": identity_admission.RULE_COFACTOR_ROLE_UNUSED,
            "identifiers": dict(removed),
            "names_evaluated": used["evaluated"],
        })

    return report


def _stamp_named_entity_mapping_metadata(entities: Dict[str, Any]) -> Dict[str, int]:
    """Give every named entity an explicit Stage 2 resolution policy.

    Compound, protein, and protein-complex rows are populated by their mapping
    loops. Species rows are populated by species hydration. All other named
    buckets are intentionally outside this mapper's ID-resolution scope and
    receive an explicit ``not_applicable`` resolution instead of looking like
    an accidental mapping omission.
    """

    counts = {
        "named_rows": 0,
        "directly_mapped_rows": 0,
        "species_rows": 0,
        "not_applicable_rows": 0,
        "unresolved_rows": 0,
    }
    for bucket, rows in entities.items():
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict) or not _canonical_name(str(row.get("name") or "")):
                continue
            counts["named_rows"] += 1
            mapping_meta = row.setdefault("mapping_meta", {})
            if not isinstance(mapping_meta, dict):
                mapping_meta = {}
                row["mapping_meta"] = mapping_meta

            resolution = mapping_meta.get("resolution")
            if isinstance(resolution, dict) and str(resolution.get("status") or "").strip():
                if bucket in _DIRECTLY_MAPPED_ENTITY_BUCKETS:
                    counts["directly_mapped_rows"] += 1
                elif bucket == "species":
                    counts["species_rows"] += 1
                else:
                    counts["not_applicable_rows"] += 1
                continue

            if bucket == "species":
                species_resolution = _safe_dict(mapping_meta.get("species_resolution"))
                status = str(species_resolution.get("status") or "unresolved")
                species_mapping_resolution: Dict[str, str] = {
                    "status": status,
                    "order_step": str(
                        species_resolution.get("chosen_rule")
                        or species_resolution.get("source")
                        or "species_hydration"
                    ),
                }
                issue = str(species_resolution.get("reason") or "").strip()
                if issue:
                    species_mapping_resolution["issue"] = issue
                mapping_meta["resolution"] = species_mapping_resolution
                counts["species_rows"] += 1
            elif bucket in _DIRECTLY_MAPPED_ENTITY_BUCKETS:
                mapping_meta["resolution"] = {
                    "status": "unresolved",
                    "issue": "mapping_result_missing",
                    "order_step": "entity_mapping",
                }
                counts["directly_mapped_rows"] += 1
                counts["unresolved_rows"] += 1
            else:
                mapping_meta["resolution"] = {
                    "status": "not_applicable",
                    "issue": "entity_bucket_not_mapped",
                    "order_step": "not_applicable",
                }
                counts["not_applicable_rows"] += 1
    return counts


# ── ORCH-759a / ORCH-759 E1: an unreferenced duplicate protein row is folded ──
#
# ``_reconcile_components_against_local_proteins`` matches a component on UniProt
# first, first row wins. On the enterobactin 3-draw leg that renamed the wrapper
# component ``enterobactin synthase`` (P11454, from the audit) to ``EntF`` (P11454)
# at Stage 6 and left the row ``enterobactin synthase`` referenced by nothing. The
# strict orphan cleanup runs only at Stage 3, so the final pre-export gate stopped a
# ``review_required`` pathway on "Protein has degree 0" -- an irrelevant degree-zero
# entity as a terminal blocker (PRODUCT_CONTRACT § 1). Reconciliation is left as it
# is; this runs after it and only folds the row it left behind.
#
# A row is folded into another protein row ONLY when both carry the same ADMITTED
# accession (rule 3's ``_admitted_ids``: never a candidate, a withheld id, a
# best-effort, low-confidence or placeholder mapping) and no admitted accession of
# theirs disagrees, both have the same species, the folded row is referenced by
# nothing (no process, location row, element-collection state or complex component
# names it) and the survivor is referenced. Its name becomes an alias on the
# survivor, its quotes move there, and the fold is recorded in the mapping report
# under a key no prompt may carry. Any other degree-0 row is untouched, so the gate
# still catches it.


def _fold_key(value: Any) -> str:
    """Case-, space- and punctuation-blind: coarser than every name key the gates use, so
    a reference any of them would see is seen here (a false hit only blocks a fold)."""

    return re.sub(r"[^0-9a-z]+", "", str(value or "").casefold())


def _exact_key(value: Any) -> str:
    """Whitespace-collapsed casefold: finer than the gates' name key (see the caller)."""

    return " ".join(str(value or "").casefold().split())


def _strings(value: Any) -> List[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        value = list(value.values())
    return [text for item in value for text in _strings(item)] if isinstance(value, list) else []


def _row_name_variants(row: Dict[str, Any]) -> List[str]:
    """A row's name and every alias the reconciler or the gate registry can match it by."""

    names = [str(row.get("name") or "")]
    for field in ("aliases", "alias", "synonyms", "synonym"):
        raw = row.get(field)
        names.extend(_split_synonyms(raw) if isinstance(raw, str) else [v for v in _safe_list(raw) if isinstance(v, str)])
    return [name for name in names if name.strip()]


#: An entity row's evidence-bearing fields: ``entity_admission._spans``' keys plus
#: ``apply_audit_patch._ACTOR_ROW_EVIDENCE_KEYS``, each a string, a list, or a dict entry.
_ENTITY_QUOTE_KEYS = ("evidence", "source_refs", "evidence_quote", "source_evidence", "source_text")


def _entity_quotes(row: Dict[str, Any]) -> List[str]:
    quotes: List[str] = []
    for key in _ENTITY_QUOTE_KEYS:
        value = row.get(key)
        for quote in value if isinstance(value, list) else [value]:
            if isinstance(quote, dict):
                quote = quote.get("span") or quote.get("text") or quote.get("quote")
            if isinstance(quote, str) and quote.strip() and quote not in quotes:
                quotes.append(quote)
    return quotes


_PROTEIN_POINTER = re.compile(r"^/entities/proteins/(\d+)(/.*)?$")


def _move_protein_pointers(node: Any, index_map: Dict[int, int], folded: Set[int]) -> None:
    """Rewrite each ``json_pointer`` naming a protein by its pre-fold index; a folded row's
    pointer names its survivor (without the sub-path, as rule 3 does for reactions)."""

    if isinstance(node, dict):
        for key, value in node.items():
            match = _PROTEIN_POINTER.match(value) if key == "json_pointer" and isinstance(value, str) else None
            if match:
                old = int(match.group(1))
                node[key] = f"/entities/proteins/{index_map.get(old, old)}" + ("" if old in folded else match.group(2) or "")
            else:
                _move_protein_pointers(value, index_map, folded)
    elif isinstance(node, list):
        for value in node:
            _move_protein_pointers(value, index_map, folded)


def _fold_unreferenced_duplicate_proteins(payload: Dict[str, Any], report: Dict[str, Any]) -> None:
    """Stage 6 only (``map_payload(..., merge_identity_duplicates=True)``), after
    reconciliation; mutates ``payload`` and ``report`` in place. See the block comment."""

    from t2pw.pipeline.stage_one_ensemble import _admitted_ids  # function-local: layering, as rule 3

    entities = _safe_dict(payload.get("entities"))
    proteins = entities.get("proteins")
    if not isinstance(proteins, list):
        return
    complexes = [row for row in _safe_list(entities.get("protein_complexes")) if isinstance(row, dict)]
    references = {
        _fold_key(text)
        for text in _strings([
            payload.get("processes"),
            payload.get("element_locations"),
            [row.get("components") for row in complexes],
            [_safe_dict(row).get("element_states") for row in _safe_list(entities.get("element_collections"))],
        ])
    }
    rows = [(index, row) for index, row in enumerate(proteins)
            if isinstance(row, dict) and _canonical_name(str(row.get("name") or ""))]

    def same_identity(index: int, other_index: int) -> bool:
        mine, theirs = folded_ids[index], folded_ids[other_index]
        return (any(theirs.get(ns) == v for ns, v in mine.items())
                and not any(ns in theirs and theirs[ns] != v for ns, v in mine.items()))

    def referenced(index: int, row: Dict[str, Any]) -> bool:
        # The name and the key always name THIS row. An alias is excused only when, after
        # the fold, it still resolves to the same thing: it is another protein's or
        # complex's own NAME, or every other protein holding it shares this row's admitted
        # identity and no complex holds it as an alias. Compared exactly (finer than the
        # gate's key), so nothing is excused that the gate's registry would not resolve.
        names = {_exact_key(other.get("name")) for other_index, other in rows if other_index != index}
        names |= {_exact_key(row_.get("name")) for row_ in complexes}

        def excused(alias: str) -> bool:
            key = _exact_key(alias)
            if key in names:
                return True
            holders = [other_index for other_index, other in rows if other_index != index
                       and key in {_exact_key(name) for name in _row_name_variants(other)}]
            in_complex = any(key in {_exact_key(name) for name in _row_name_variants(row_)} for row_ in complexes)
            return bool(holders) and not in_complex and all(same_identity(index, j) for j in holders)

        own = [row.get("name"), row.get("key")]
        own += [name for name in _row_name_variants(row) if not excused(name)]
        return any(_fold_key(name) in references for name in own if isinstance(name, str) and _fold_key(name))

    admitted = {index: _admitted_ids(row) for index, row in rows}
    folded_ids = {index: {ns: v.casefold() for ns, v in ids.items()} for index, ids in admitted.items()}
    is_referenced = {index: referenced(index, row) for index, row in rows}
    folds: List[Dict[str, Any]] = []
    survivor_of: Dict[int, int] = {}
    for index, row in rows:
        species = _species_hint_from_row(row)
        mine = folded_ids[index]
        if is_referenced[index] or not mine or not any(species.values()):
            continue
        for other_index, other in rows:
            theirs = folded_ids[other_index]
            shared = {ns: admitted[index][ns] for ns, v in mine.items() if theirs.get(ns) == v}
            if (other_index == index or not is_referenced[other_index] or not shared
                    or any(ns in theirs and theirs[ns] != v for ns, v in mine.items())
                    or _species_hint_from_row(other) != species):
                continue
            survivor_names = {_exact_key(name) for name in _row_name_variants(other)}
            alias = row["name"] if _exact_key(row["name"]) not in survivor_names else ""
            if alias:
                synonyms = other.get("synonyms")
                other["synonyms"] = [*(_split_synonyms(synonyms) if isinstance(synonyms, str) else _safe_list(synonyms)), alias]
            held = _entity_quotes(other)
            moved = [quote for quote in _entity_quotes(row) if quote not in held]
            if moved:
                refs = other.get("source_refs")
                other["source_refs"] = [*(refs if isinstance(refs, list) else ([refs] if isinstance(refs, str) and refs.strip() else [])), *moved]
            folds.append({
                "rule": "unreferenced_protein_row_shares_an_admitted_accession",
                "survivor": other["name"],
                "folded": row["name"],
                "shared_accessions": shared,
                "species": species,
                "alias_added": alias,
                "quotes_moved": moved,
                "folded_row_names": _row_name_variants(row),
                "folded_mapped_ids": deepcopy(_safe_dict(row.get("mapped_ids"))),
                "folded_provenance_lineage": deepcopy(_safe_list(row.get("provenance_lineage"))),
                "folded_rag_provenance": deepcopy(row.get("rag_provenance")),
                "folded_source_papers": deepcopy(row.get("source_papers")),
            })
            survivor_of[index] = other_index
            break
    if not folds:
        return
    kept = [index for index in range(len(proteins)) if index not in survivor_of]
    new_index = {old: new for new, old in enumerate(kept)}
    index_map = {**new_index, **{old: new_index[survivor] for old, survivor in survivor_of.items()}}
    proteins[:] = [proteins[index] for index in kept]
    _move_protein_pointers(report, index_map, set(survivor_of))
    report[DUPLICATE_PROTEIN_FOLDS_KEY] = folds


def map_payload(
    payload: Dict[str, Any],
    *,
    cache_path: Path,
    id_source: str = "hybrid",
    db_config: Optional[Dict[str, Any]] = None,
    use_cache: bool = True,
    invalidate_cache_keys: Any = None,
    allow_complex_wrapper_creation: bool = True,
    allow_structural_cleanup: bool = True,
    mode: ExportMode = DEFAULT_EXPORT_MODE,
    merge_identity_duplicates: bool = False,
    paper_text: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolve every entity in ``payload`` against PathBank/UniProt/ChEBI.

    ``paper_text`` (VIS-19): the run's paper. A compound named by an abbreviation the paper defines ("glucose (Glu)")
    is then judged by that full name (:func:`_apply_full_name`); ``None``, the default, maps exactly as before.

    ``mode`` selects the export policy. ``"research"`` only makes *name handling*
    lenient: a ``:`` in an unhinted entity name stops being read as PathWhiz
    complex syntax, so a novel biological name survives as itself instead of
    being re-routed to the complex mapper. It does not relax any gate and does
    not change which identifiers are accepted -- wrapper creation stays under
    the separate ``allow_complex_wrapper_creation`` flag the caller already owns.

    ``merge_identity_duplicates`` (D-104 amendment 5, ORCH-754a): ``True`` only on the
    Stage-6 pass. It then runs D-104 rule 3 last
    (:func:`t2pw.pipeline.stage_one_ensemble.merge_on_mapped_identity`, itself a no-op
    unless this run's Stage 1 pooled 2+ draws) and moves this report's reaction pointers
    with it. Before rule 3, and at any draw count, it folds an unreferenced protein row
    into the referenced row sharing its admitted accession
    (:func:`_fold_unreferenced_duplicate_proteins`, ORCH-759a). ``False``, the default,
    leaves every caller's output exactly as before.
    """

    if not isinstance(payload, dict):
        raise ValueError("Input JSON must be an object.")
    lenient_names = is_research(mode)
    initial_generated_wrapper_names = {
        _normalize_name(str(row.get("name") or ""))
        for row in _safe_list(_safe_dict(payload.get("entities")).get("protein_complexes"))
        if isinstance(row, dict)
        and row.get("generated") is True
        and _normalize_name(str(row.get("name") or ""))
    }
    mapped = deepcopy(payload)

    source_mode = (id_source or os.getenv("PATHBANK_ID_SOURCE", "hybrid")).strip().lower()
    if source_mode not in {"api", "db", "hybrid"}:
        source_mode = "hybrid"

    client = HttpClient()
    cache = MappingCache(cache_path, enabled=use_cache)
    _invalidate_cache_entries(cache, invalidate_cache_keys)
    db: Optional[PathBankDbResolver] = None
    if source_mode in {"db", "hybrid"}:
        db = PathBankDbResolver.from_env(db_config)

    entities = _safe_dict(mapped.get("entities"))
    proteins = _safe_list(entities.get("proteins"))
    compounds = _safe_list(entities.get("compounds"))
    protein_complexes = _safe_list(entities.get("protein_complexes"))
    protein_like_names = _collect_protein_like_names(mapped)

    species_llm_enabled = str(os.getenv("T2PW_SPECIES_LLM", "1")).strip().lower() not in {"0", "false", "no", "off"}
    species_ncbi_enabled = str(os.getenv("T2PW_SPECIES_NCBI", "1")).strip().lower() not in {"0", "false", "no", "off"}
    species_report = hydrate_species_references(
        mapped,
        db=db,
        use_llm=species_llm_enabled,
        client=client,
        enable_ncbi=species_ncbi_enabled,
        cache=cache,
    )

    global_organism = _extract_global_organism(mapped)
    protein_locations = _entity_locations(mapped, "protein_locations", "protein")
    compound_locations = _entity_locations(mapped, "compound_locations", "compound")

    logs: List[Dict[str, Any]] = []
    proteins_mapped = 0
    compounds_mapped = 0
    protein_ambiguous = 0
    compound_ambiguous = 0
    proteins_mapped_by_db = 0
    proteins_mapped_by_api = 0
    compounds_mapped_by_db = 0
    compounds_mapped_by_api = 0
    compounds_rerouted_to_protein = 0
    compounds_skipped_as_complex = 0
    protein_complexes_skipped = 0
    protein_complexes_mapped = 0
    protein_complexes_ambiguous = 0
    protein_complexes_novel = 0
    protein_complexes_gap_issues = 0
    low_confidence_mappings = 0
    best_effort_mappings = 0
    # Entities whose identifier was refused because the thing it names has nothing
    # to do with the entity name (PhoP -> NAD, pmrHFIJKLM -> LacI, 'mcr genes' ->
    # human mineralocorticoid receptor, all shipped by run 2026-07-28_0919).
    name_gate_rejections = 0
    # Protein export policy counters. See docs/protein_export_policy.md.
    ambiguous_real_candidates_rejected = 0
    false_protein_promotions_blocked = int(
        _safe_dict(_safe_dict(mapped.get("protein_export_policy")).get("summary")).get(
            "false_protein_promotions_blocked", 0
        )
    )
    # ORCH-762: one taxonomy answer per organism per pass, and the payload's own
    # enzyme -> reaction assignment for the FX4 tie-break.
    taxon_memo: Dict[str, Optional[Dict[str, Any]]] = {}
    enzyme_reactions = _enzyme_reaction_signatures(mapped)
    evidence_quotes = _payload_evidence_quotes(mapped)
    paper_lexicon = None
    if isinstance(paper_text, str) and paper_text.strip() and db is not None and db.available():
        from t2pw.pipeline.paper_lexicon import PaperLexicon  # function-local: layering

        paper_lexicon = PaperLexicon(paper_text)

    def _identity_context(row: Any, row_name: str, row_organism: str) -> Dict[str, Any]:
        return {
            "taxonomy_id": _requested_taxonomy_id(row, entities, row_organism),
            "taxon_memo": taxon_memo,
            "foreign_symbols": _foreign_enzyme_symbols(row_name, enzyme_reactions),
            # ORCH-797b: the paper's own sentences naming this protein (the alias tie-break).
            "paper_quotes": [quote for quote in evidence_quotes if _name_in_text(row_name, quote)],
        }

    for idx, protein in enumerate(proteins):
        if not isinstance(protein, dict):
            continue
        name = (protein.get("name") or "").strip() if isinstance(protein.get("name"), str) else ""
        if not name:
            logs.append(
                {
                    "entity_type": "protein",
                    "name": "",
                    "json_pointer": f"/entities/proteins/{idx}",
                    "status": "unmapped",
                    "reason": "missing_name",
                    "location": "",
                }
            )
            continue
        organism = (
            protein.get("organism")
            or protein.get("species")
            or _safe_dict(protein.get("species_ref")).get("name")
            or ""
        ).strip() if isinstance(
            protein.get("organism") or protein.get("species") or _safe_dict(protein.get("species_ref")).get("name"),
            str,
        ) else ""
        if not organism and global_organism:
            organism = global_organism
            protein["organism"] = global_organism

        result = _map_protein_with_strategy(
            id_source=source_mode,
            db=db,
            client=client,
            cache=cache,
            name=name,
            organism=organism,
            protein_row=protein,
            identity_context=_identity_context(protein, name, organism),
        )
        provider = str(result.get("provider") or ("PathBankDB" if result.get("source") == "db" else "UniProt"))
        source = str(result.get("source") or ("db" if provider == "PathBankDB" else "api"))
        identity_scope = _safe_dict(result.get("identity_scope"))
        if identity_scope:
            # FX2: the row is judged against the organism its scoped lookup was judged
            # against -- every re-check below uses the same ``organism``.
            organism = str(identity_scope.get("verdict_organism") or organism)

        protein.setdefault("mapping_meta", {})
        protein["mapping_meta"]["query"] = {"name": name, "organism": organism}
        if identity_scope:
            protein["mapping_meta"]["query"]["taxonomy_id"] = str(identity_scope.get("requested_taxonomy_id") or "")
        protein["mapping_meta"]["provider"] = provider
        protein["mapping_meta"]["source"] = source
        protein["mapping_meta"]["candidates"] = result.get("candidates", [])
        protein["mapping_meta"]["chosen_rule"] = result.get("chosen_rule", "")
        protein["mapping_meta"]["confidence"] = float(result.get("confidence", 0.0))
        protein["mapping_meta"]["reviewed"] = bool(result.get("reviewed", False))
        protein["mapping_meta"]["resolution"] = _safe_dict(result.get("resolution"))
        for meta_key in [
            "matched_alias",
            "alias_source",
            "resolved_name",
            "queries_tried",
            "literature_aliases",
            "method",
            "best_effort",
            # The resolver-return path's half of the B1 audit trail. Without it
            # a row rejected by _apply_name_plausibility_gate ->
            # _novel_result_from_identity_verdict reaches the payload carrying
            # resolution.failed_check but NO identity_verdict, so the rung that
            # rejected it and the candidate it judged are both unrecorded --
            # 13 of the 22 rejected protein rows in runs_verify/2026-08-04_1306
            # and _1234 were invisible for exactly this reason. The row-level
            # re-verification sweep already writes meta["identity_verdict"]
            # directly (:5336); this is the other site.
            #
            # Instrumentation only. The sole reader, _placeholder_failure_reason
            # (:6483), prefers verdict["reason"] over resolution["failed_check"]
            # and those two carry the same string by construction -- failed_check
            # is omitted precisely when it would equal resolution["issue"] -- so
            # the reason it produces is unchanged.
            "identity_verdict",
            # ORCH-762 FX4: which records the gene-synonym tie-break set aside, and why.
            "gene_synonym_collision",
        ]:
            if result.get(meta_key):
                protein["mapping_meta"][meta_key] = result.get(meta_key)

        if result.get("status") == "mapped":
            protein["mapped_ids"] = _merge_mapped_ids(_safe_dict(protein.get("mapped_ids")), _safe_dict(result.get("mapped_ids")))
            # Stamp PathWhiz internal protein ID directly on entity for json_to_sbml
            if result.get("pathbank_protein_id"):
                protein["pathbank_protein_id"] = int(result["pathbank_protein_id"])
                protein["mapping_meta"]["pathbank_protein_id"] = int(result["pathbank_protein_id"])
            identity_report = _enforce_shipped_identity_names(
                protein, result, kind="protein", entity_name=name, organism=organism
            )
            if identity_report.get("rejected"):
                # Judged on the accession that is actually on the row after the
                # merge, not on the one the resolver happened to pick this pass.
                name_gate_rejections += 1
                status = "unmapped"
                reason = _NAME_GATE_ISSUE
            else:
                protein["mapping_meta"].setdefault(
                    "identity_status",
                    IDENTITY_PLACEHOLDER
                    if str(result.get("chosen_rule") or "") == _PATHBANK_UNKNOWN_FALLBACK_RULE
                    else IDENTITY_VERIFIED,
                )
                proteins_mapped += 1
                if source == "db":
                    proteins_mapped_by_db += 1
                else:
                    proteins_mapped_by_api += 1
                status = "mapped"
                reason = ""
        elif (
            str(result.get("reason", "")) == "ambiguous"
            or _safe_dict(result.get("resolution")).get("status") == "ambiguous"
        ) and _safe_list(result.get("candidates")):
            # An ambiguous candidate list is resolved by evidence or not at all.
            # It used to be resolved by list order ("first candidate with a
            # UniProt ID"), which is not a decision -- the resolver returns
            # candidates in query order, so the winner was whichever organism
            # UniProt happened to rank first. Every candidate now runs the same
            # ladder as a normal result; a lone survivor with sufficient margin
            # is a real mapping, and anything else routes to the Unknown-backed
            # functional complex further down Stage 6.
            protein_ambiguous += 1
            chosen, ambiguity = _resolve_ambiguous_protein_candidates(
                name,
                organism=organism,
                result=result,
            )
            protein["mapping_meta"]["ambiguity"] = ambiguity
            if chosen is not None:
                protein["mapped_ids"] = _merge_mapped_ids(
                    _safe_dict(protein.get("mapped_ids")), _safe_dict(chosen.get("mapped_ids"))
                )
                if chosen.get("pathbank_protein_id"):
                    protein["pathbank_protein_id"] = int(chosen["pathbank_protein_id"])
                    protein["mapping_meta"]["pathbank_protein_id"] = int(chosen["pathbank_protein_id"])
                protein["mapping_meta"]["chosen_rule"] = "ambiguous_verified_single_candidate"
                protein["mapping_meta"]["identity_status"] = IDENTITY_VERIFIED
                protein["mapping_meta"]["identity_verdict"] = chosen.get("identity_verdict")
                protein["mapping_meta"]["resolution"] = {
                    "status": "matched",
                    "issue": "ambiguous_resolved_by_identity_verification",
                    "order_step": "ambiguous_verified_single_candidate",
                }
                proteins_mapped += 1
                if source == "db":
                    proteins_mapped_by_db += 1
                else:
                    proteins_mapped_by_api += 1
                status = "mapped"
                reason = ""
            else:
                ambiguous_real_candidates_rejected += 1
                # Candidates are moved aside, never left in place: the second
                # mapping pass promotes mapping_meta.candidates back to a match,
                # which would re-admit by order what was just refused on evidence.
                protein["mapping_meta"]["rejected_candidates"] = [
                    row for row in _safe_list(result.get("candidates")) if isinstance(row, dict)
                ][:8]
                protein["mapping_meta"]["candidates"] = []
                protein["mapping_meta"]["chosen_rule"] = "ambiguous_unverified"
                protein["mapping_meta"]["identity_status"] = IDENTITY_UNRESOLVED
                protein["mapping_meta"]["resolution"] = {
                    "status": "ambiguous",
                    "issue": str(ambiguity.get("reason") or "ambiguous_unverified"),
                    "order_step": "ambiguous_identity_verification",
                }
                status = "unmapped"
                reason = "ambiguous_unverified"
                identity_report = _enforce_shipped_identity_names(
                    protein, result, kind="protein", entity_name=name, organism=organism
                )
                if identity_report.get("rejected"):
                    name_gate_rejections += 1
        else:
            status = "unmapped"
            reason = str(result.get("reason", "unknown"))
            if reason == "ambiguous" or _safe_dict(result.get("resolution")).get("status") == "ambiguous":
                protein_ambiguous += 1
            # The resolver may have refused this pass while an *earlier* pass had
            # already written an identifier onto the row (map_payload runs twice
            # with gap resolution in between). 'mcr genes' shipped P08235 that way
            # in run 2026-07-28_0919, so the row's own identifiers are re-checked
            # here and pulled back out when they name something else entirely.
            identity_report = _enforce_shipped_identity_names(
                protein, result, kind="protein", entity_name=name, organism=organism
            )
            if identity_report.get("rejected"):
                name_gate_rejections += 1
                reason = _NAME_GATE_ISSUE

        result_confidence = float(result.get("confidence", 0.0) or 0.0)
        is_best_effort = bool(result.get("best_effort"))
        if status == "mapped" and result_confidence < 0.78:
            low_confidence_mappings += 1
        if status == "mapped" and is_best_effort:
            best_effort_mappings += 1

        protein_meta_resolution = _safe_dict(protein["mapping_meta"].get("resolution"))
        logs.append(
            {
                "entity_type": "protein",
                "name": name,
                "json_pointer": f"/entities/proteins/{idx}",
                "status": status,
                "reason": reason,
                "location": ", ".join(protein_locations.get(name, [])),
                "organism": organism,
                "candidate_count": len(_safe_list(protein["mapping_meta"].get("candidates"))),
                "source": source,
                "provider": provider,
                "confidence": result_confidence,
                "chosen_rule": str(protein["mapping_meta"].get("chosen_rule") or ""),
                "best_effort": is_best_effort,
                # Read from the row, not from the resolver result: the name gate
                # can downgrade a "matched" result to novel after the fact, and a
                # log that still said "matched" would be the same dishonest audit
                # trail this fix exists to remove.
                "resolution_status": protein_meta_resolution.get("status", ""),
                "resolution_issue": protein_meta_resolution.get("issue", ""),
            }
        )

    # ORCH-759e repair 1: each reaction's actors as this first rewrite saw them, for the
    # late pass below to judge F-116 against (never written to the payload or the report).
    _pre_rewrite_actors: Dict[int, Any] = {}
    family_report: Dict[str, Any] = {}
    if allow_complex_wrapper_creation:
        # ORCH-783 family conversion, moved here by ORCH-791 (ORCH-789 C1 + C3/PKC): it is
        # an identity step, so it runs before anything that wraps or drops on identity.
        # Run after the rewrite (its old place), it came too late twice: the rewrite had
        # already dropped the id-less "PKC" modifier as redundant (KI-007; wnt_ca's 5 PKC
        # rows then named an undeclared entity) and had judged "Fzd2 activates G protein"
        # against a bare, identity-less "G protein", leaving the identified Fzd2 bare.
        family_report = _apply_family_complexes(
            mapped,
            client=client if source_mode != "db" else None,
            cache=cache,
            db=db if db is not None and db.available() else None,
        )
        enzyme_complex_report = _rewrite_reaction_protein_enzymes_to_complexes(
            mapped,
            db=db,
            cache=cache,
            global_organism=global_organism,
            pre_rewrite_actors=_pre_rewrite_actors,
        )
    else:
        enzyme_complex_report = {
            "summary": {"reaction_protein_enzymes_rewritten_to_complexes": 0},
            "actions": [],
            "skipped": True,
            "reason": "complex_wrapper_creation_disabled",
        }
    protein_complexes = _safe_list(entities.get("protein_complexes"))

    # ── Post-mapping protein cleanup ──────────────────────────────────────────
    # Rule: a complex only needs ONE protein with a valid UniProt/DrugBank.
    # If a complex already has at least one valid component, drop the invalid
    # ones from that complex and, if they are no longer referenced anywhere,
    # remove them from entities.proteins entirely so the gate does not reject
    # the whole payload for their sake.
    # For complexes that have NO valid component at all, call the LLM to
    # obtain a UniProt accession for each remaining unknown protein.

    _ID_SENTINELS_PM = frozenset({"unknown", "n/a", "na", "none", ""})

    def _has_valid_id(p_row: Dict[str, Any]) -> bool:
        ids = _safe_dict(p_row.get("mapped_ids"))
        for _id_val in (ids.get("uniprot"), ids.get("drugbank")):
            _v = str(_id_val or "").strip()
            if _v and _v.lower() not in _ID_SENTINELS_PM:
                return True
        return False

    def _prune_invalid_complex_components(_targets: List[Any]) -> None:
        # Phase 1 over ``_targets``; ORCH-759e repair 1 runs it again for the late pass's complexes.
        nonlocal proteins
        _proteins_current = _safe_list(entities.get("proteins"))
        _p_by_norm: Dict[str, Dict[str, Any]] = {
            _normalize_name(str(_p.get("name") or "")): _p
            for _p in _proteins_current
            if isinstance(_p, dict) and _p.get("name")
        }

        # Phase 1: prune invalid components from complexes that have at least one valid one.
        _dropped_norms: Set[str] = set()
        for _pc in _targets:
            if not isinstance(_pc, dict):
                continue
            _comps = _safe_list(_pc.get("components"))
            if not _comps:
                continue
            _valid: List[Any] = []
            _invalid: List[Any] = []
            for _comp in _comps:
                _cname = str(_comp if isinstance(_comp, str) else _safe_dict(_comp).get("name") or "")
                _crow = _p_by_norm.get(_normalize_name(_cname))
                if _crow and _has_valid_id(_crow):
                    _valid.append(_comp)
                else:
                    _invalid.append(_comp)
            if _valid and _invalid:
                _pc["components"] = _valid
                for _comp in _invalid:
                    _cname = str(_comp if isinstance(_comp, str) else _safe_dict(_comp).get("name") or "")
                    _dropped_norms.add(_normalize_name(_cname))

        # Only remove a protein if it is no longer referenced by any complex.
        _still_needed: Set[str] = set()
        for _pc in protein_complexes:
            if not isinstance(_pc, dict):
                continue
            for _comp in _safe_list(_pc.get("components")):
                _cname = str(_comp if isinstance(_comp, str) else _safe_dict(_comp).get("name") or "")
                _still_needed.add(_normalize_name(_cname))
        # ORCH-792 (ORCH-789 D4): a process that names the protein needs it too (TCF, named by
        # two interactions). Removing it here left those processes on an undeclared entity.
        _still_needed.update(_normalize_name(_text) for _text in _strings(mapped.get("processes")))

        _remove_norms = _dropped_norms - _still_needed
        if _remove_norms:
            _quarantine_bucket = mapped.get("quarantined_proteins")
            if not isinstance(_quarantine_bucket, list):
                _quarantine_bucket = []
                mapped["quarantined_proteins"] = _quarantine_bucket
            _kept_proteins: List[Any] = []
            for _p in _safe_list(entities.get("proteins")):
                if (
                    isinstance(_p, dict)
                    and _normalize_name(str(_p.get("name") or "")) in _remove_norms
                ):
                    _quarantine_bucket.append(
                        {
                            "name": _canonical_name(str(_p.get("name") or "")),
                            "reason": "unresolved_complex_component_no_longer_referenced",
                            "pass": "map_payload.structural_cleanup",
                            "action": "quarantined_from_entities_proteins",
                            "had_external_identity": has_protein_external_identity(_p),
                            "original_row": deepcopy(_p),
                        }
                    )
                    continue
                _kept_proteins.append(_p)
            entities["proteins"] = _kept_proteins
            proteins = _safe_list(entities.get("proteins"))

    if allow_structural_cleanup:
        _prune_invalid_complex_components(protein_complexes)

    # Phase 2: UniProt API fallback (with gap-model LLM synonym expansion) for every
    # protein that still has no valid id after DB mapping and complex pruning.
    # Controlled by T2PW_LLM_PROTEIN_FALLBACK env flag (default enabled).
    # Model used for synonym suggestions is OPENROUTER_GAP_MODEL (set in _ai_protein_synonym_lookup).
    _api_fallback_enabled = (os.environ.get("T2PW_LLM_PROTEIN_FALLBACK", "1") or "1").strip() not in ("0", "false", "no", "off")
    _late_resolved: Set[str] = set()  # ORCH-759e: proteins this fallback gave an identity
    if _api_fallback_enabled:
        for _p_row in _safe_list(entities.get("proteins")):
            if (
                not isinstance(_p_row, dict)
                or is_pathbank_unknown_protein(_p_row)
                or _has_valid_id(_p_row)
            ):
                continue
            _p_name = str(_p_row.get("name") or "").strip()
            _p_org = str(
                _p_row.get("organism") or _p_row.get("species")
                or _safe_dict(_p_row.get("species_ref")).get("name")
                or global_organism or ""
            ).strip()
            if not _p_name or not _p_org:
                continue
            # ORCH-762: the last lookup is scoped like the first. Unscoped, this is where
            # a free-text "Lactococcus lactis" would bring MenA -> A2RHR6 (subsp. cremoris)
            # straight back after the scoped loop refused to find it.
            _p_context = _identity_context(_p_row, _p_name, _p_org)
            _p_scope = _memo_taxon_scope(_p_context, client, cache) if _p_context["taxonomy_id"] else None
            if _p_scope is not None:
                _p_org = str(_p_scope["bound_name"] or _p_org)
            try:
                # Consult the run's own cache before issuing work. This leg is
                # the LAST place an unresolved protein is asked about, so the
                # same (name, organism) arrives here once per row that failed
                # DB mapping -- and until now it re-ran the whole UniProt ladder
                # AND the LLM alias tier every single time, with a live cache
                # object sitting in scope. The path itself is unchanged; only
                # the repetition is removed.
                _fb_key = f"api-fallback-v1::{_normalize_name(_p_name)}::{_normalize_name(_p_org)}"
                if _p_scope is not None:
                    _fb_key = (
                        # v3 (ORCH-797b): same reason as ``api-v10`` (``protein_names``).
                        f"api-fallback-v3::{_normalize_name(_p_name)}"
                        f"::tax:{_p_scope['requested_taxonomy_id']}>{_p_scope['bound_taxonomy_id']}"
                    )
                _fb_cached = cache.get("proteins", _fb_key)
                if _fb_cached is not None:
                    _api_result = deepcopy(_fb_cached)
                else:
                    _api_result = map_protein_uniprot(client, _p_name, _p_org, cache=cache, taxon_scope=_p_scope)
                    # A transport failure is NOT memoized. ``map_protein_uniprot``
                    # reports an unreachable UniProt as
                    # ``reason='network_error:...'`` with ``status='unmapped'``,
                    # and this cache is persistent -- storing it would turn one
                    # outage into a permanent, silent "no such protein" for that
                    # (name, organism) on every later run. PRODUCT_CONTRACT S8: a
                    # lookup failure is not evidence that an accession is false.
                    # Same rule the alias memo already follows.
                    if not str(_api_result.get("reason") or "").startswith("network_error:"):
                        cache.set("proteins", _fb_key, deepcopy(_api_result))
                # Same ladder as the main protein loop. This fallback is where run
                # 2026-07-28_0919 first wrote UniProt P08235 (human
                # mineralocorticoid receptor) onto the E. coli entity 'mcr genes';
                # it calls map_protein_uniprot with no row aliases, so its ladder
                # degrades faster than the main one and it needs the check most.
                _api_result = _break_gene_synonym_collision(
                    _api_result, _p_name, _p_context["foreign_symbols"], _p_org
                )
                _api_result = _break_alias_tie_by_paper_wording(
                    _api_result, _p_name, _p_context["paper_quotes"], _p_org
                )
                _api_result = _apply_name_plausibility_gate(
                    _api_result, _p_name, kind="protein", organism=_p_org
                )
                if _api_result.get("status") == "mapped":
                    _api_ids = _safe_dict(_api_result.get("mapped_ids"))
                    if _api_ids:
                        _p_row["mapped_ids"] = _merge_mapped_ids(
                            _safe_dict(_p_row.get("mapped_ids")), _api_ids
                        )
                        if _p_scope is not None:
                            _p_row.setdefault("mapping_meta", {})["query"] = {
                                "name": _p_name,
                                "organism": _p_org,
                                "taxonomy_id": str(_p_scope["requested_taxonomy_id"]),
                            }
                        _p_row.setdefault("mapping_meta", {}).update({
                            "chosen_rule": "api_uniprot_fallback",
                            "resolution": {
                                "status": "matched",
                                "issue": "api_resolved",
                                "order_step": "api_uniprot_fallback",
                            },
                        })
                        # Re-judged on the merged row, not on the result: the row
                        # may already have carried a different accession, and
                        # _merge_mapped_ids keeps the older one.
                        _api_report = _enforce_shipped_identity_names(
                            _p_row, _api_result, kind="protein", entity_name=_p_name, organism=_p_org
                        )
                        if _api_report.get("rejected"):
                            name_gate_rejections += 1
                        else:
                            _p_row["mapping_meta"]["identity_status"] = IDENTITY_VERIFIED
                            proteins_mapped += 1
                            _late_resolved.add(_normalize_name(_p_name))
            except Exception:
                pass
    # ORCH-759e: the wrapper rewrite above ran while these proteins had no identity, so it
    # left them bare and nothing later wraps a protein that has one. The same rewrite runs
    # again for them alone, here, so their wrappers take the rest of Stage 6 exactly as the
    # main loop's do (complex mapping, then the Unknown fallback). It writes nothing to the
    # report, which reaches an LLM prompt (D-104 amendment 2); the wrapper row records it.
    # Repair 1: F-116 judges the reaction as the first rewrite saw it, and the complexes this
    # pass builds or changes take the structural-cleanup Phase 1 that the main loop's took.
    if allow_complex_wrapper_creation and _late_resolved:
        _components_before = {id(row): deepcopy(_safe_dict(row).get("components")) for row in protein_complexes}
        _rewrite_reaction_protein_enzymes_to_complexes(
            mapped, db=db, cache=cache, global_organism=global_organism, only_proteins=_late_resolved,
            pre_rewrite_actors=_pre_rewrite_actors,
        )
        if allow_structural_cleanup:
            _prune_invalid_complex_components([
                row for row in protein_complexes
                if id(row) not in _components_before or _components_before[id(row)] != _safe_dict(row).get("components")
            ])
    # ─────────────────────────────────────────────────────────────────────────

    for idx, complex_row in enumerate(protein_complexes):
        if not isinstance(complex_row, dict):
            continue
        name = (complex_row.get("name") or "").strip() if isinstance(complex_row.get("name"), str) else ""
        if not name:
            continue
        organism = (
            complex_row.get("organism")
            or complex_row.get("species")
            or _safe_dict(complex_row.get("species_ref")).get("name")
            or global_organism
            or ""
        )
        organism = organism.strip() if isinstance(organism, str) else ""
        existing_meta = _safe_dict(complex_row.get("mapping_meta"))
        is_unknown_fallback_complex = bool(
            existing_meta.get("chosen_rule") == _PATHBANK_UNKNOWN_FALLBACK_RULE
            and any(
                is_pathbank_unknown_protein(
                    next(
                        (
                            protein
                            for protein in proteins
                            if isinstance(protein, dict)
                            and _normalize_name(str(protein.get("name") or ""))
                            == _normalize_name(_component_name(component))
                        ),
                        {},
                    )
                )
                for component in _safe_list(complex_row.get("components"))
            )
        )
        if is_unknown_fallback_complex:
            result = _with_resolution(
                {
                    "status": "unmapped",
                    "reason": "explicit_pathbank_unknown_sentinel_component",
                    "provider": "PathBankDB",
                    "source": "db",
                    "confidence": 0.0,
                    "chosen_rule": _PATHBANK_UNKNOWN_FALLBACK_RULE,
                    "candidates": [],
                    "components": _safe_list(complex_row.get("components")),
                    "issues": [],
                },
                "fallback",
                issue="pathbank_unknown_sentinel_component",
                order_step=_PATHBANK_UNKNOWN_FALLBACK_RULE,
            )
        else:
            result = _map_complex_with_strategy(
                id_source=source_mode,
                db=db,
                cache=cache,
                name=name,
                organism=organism,
                complex_row=complex_row,
            )
        result.setdefault("provider", "PathBankDB" if result.get("source") == "db" else "none")
        result.setdefault("source", "db" if result.get("provider") == "PathBankDB" else "none")
        result["components"] = _reconcile_components_against_local_proteins(
            _safe_list(result.get("components")),
            proteins,
        )
        # F-133. Decided ONCE, for the ROW, before the result is consumed --
        # the same shape as the ``is_unknown_fallback_complex`` short-circuit
        # above. A generated wrapper stands for one protein, so it may not take
        # the identity of a complex whose membership it does not claim. Guarding
        # any single assignment below would leave the other two component
        # branches and both id writes free to attach the same superset; swapping
        # the result makes one decision govern all five, and the mapping_meta
        # written from it then describes what actually happened.
        wrapper_identity_refusal = (
            _generated_wrapper_superset_identity_refusal(complex_row, result, proteins)
            if _result_confers_complex_identity(result)
            else {}
        )
        if wrapper_identity_refusal:
            result = _wrapper_identity_refused_result(
                complex_row, result, wrapper_identity_refusal, proteins
            )
        complex_row.setdefault("mapping_meta", {})
        complex_row["mapping_meta"]["route"] = "complex"
        complex_row["mapping_meta"]["query"] = {"name": name, "organism": organism}
        complex_row["mapping_meta"]["provider"] = str(result.get("provider") or "none")
        complex_row["mapping_meta"]["source"] = str(result.get("source") or "none")
        complex_row["mapping_meta"]["chosen_rule"] = str(result.get("chosen_rule") or "")
        complex_row["mapping_meta"]["confidence"] = float(result.get("confidence", 0.0) or 0.0)
        complex_row["mapping_meta"]["candidates"] = result.get("candidates", [])
        complex_row["mapping_meta"]["resolution"] = _safe_dict(result.get("resolution"))
        complex_row["mapping_meta"]["issues"] = _safe_list(result.get("issues"))
        if _safe_dict(result.get("refused_superset_complex")):
            complex_row["mapping_meta"]["refused_superset_complex"] = _safe_dict(
                result.get("refused_superset_complex")
            )
        if _safe_list(result.get("issues")):
            protein_complexes_gap_issues += len(_safe_list(result.get("issues")))
        if result.get("species_id"):
            complex_row["species_id"] = int(result["species_id"])
            complex_row["mapping_meta"]["species_id"] = int(result["species_id"])
        if result.get("status") == "mapped":
            # A confident DB match carries its own authoritative, fully-hydrated
            # component list (stoichiometry, pathbank_protein_id, etc.). Prefer it
            # over whatever extraction/Stage-4a-derived components complex_row
            # already holds, since those may be missing required fields (e.g.
            # stoichiometry) that only the DB match can supply.
            complex_row["components"] = result["components"]
        elif _safe_list(complex_row.get("components")):
            complex_row["components"] = _reconcile_components_against_local_proteins(
                _safe_list(complex_row.get("components")),
                proteins,
            )
        elif _safe_list(result.get("components")):
            complex_row["components"] = result["components"]

        if result.get("status") == "mapped":
            protein_complexes_mapped += 1
            if result.get("pathbank_complex_id"):
                complex_row["pathbank_complex_id"] = int(result["pathbank_complex_id"])
                complex_row["mapping_meta"]["pathbank_complex_id"] = int(result["pathbank_complex_id"])
            if result.get("pathbank_protein_complex_id"):
                complex_row["pathbank_protein_complex_id"] = int(result["pathbank_protein_complex_id"])
                complex_row["mapping_meta"]["pathbank_protein_complex_id"] = int(result["pathbank_protein_complex_id"])
            complex_status = "mapped"
            complex_reason = ""
        else:
            resolution_status = str(_safe_dict(result.get("resolution")).get("status") or "")
            if str(result.get("reason") or "") == "ambiguous" or resolution_status == "ambiguous":
                protein_complexes_ambiguous += 1
            if resolution_status == "novel":
                protein_complexes_novel += 1
                if result.get("species_id"):
                    complex_row["species_id"] = int(result["species_id"])
            protein_complexes_skipped += 1
            complex_status = "unmapped"
            complex_reason = str(result.get("reason") or _safe_dict(result.get("resolution")).get("issue") or "complex_unresolved")
        result_confidence = float(result.get("confidence", 0.0) or 0.0)
        is_best_effort = bool(result.get("best_effort"))
        if complex_status == "mapped" and result_confidence < 0.78:
            low_confidence_mappings += 1
        if complex_status == "mapped" and is_best_effort:
            best_effort_mappings += 1
        logs.append(
            {
                "entity_type": "protein_complex",
                "name": name,
                "json_pointer": f"/entities/protein_complexes/{idx}",
                "status": complex_status,
                "reason": complex_reason,
                "location": ", ".join(protein_locations.get(name, [])),
                "organism": organism,
                "candidate_count": len(_safe_list(result.get("candidates"))),
                "source": str(result.get("source") or "none"),
                "provider": str(result.get("provider") or "none"),
                "confidence": result_confidence,
                "chosen_rule": str(result.get("chosen_rule") or ""),
                "best_effort": is_best_effort,
                "resolution_status": _safe_dict(result.get("resolution")).get("status", ""),
                "resolution_issue": _safe_dict(result.get("resolution")).get("issue", ""),
                "gap_issues": _safe_list(result.get("issues")),
            }
        )

    for idx, compound in enumerate(compounds):
        if not isinstance(compound, dict):
            continue
        name = (compound.get("name") or "").strip() if isinstance(compound.get("name"), str) else ""
        if not name:
            logs.append(
                {
                    "entity_type": "compound",
                    "name": "",
                    "json_pointer": f"/entities/compounds/{idx}",
                    "status": "unmapped",
                    "reason": "missing_name",
                    "location": "",
                }
            )
            continue

        route = route_entity_for_mapping(
            name,
            "compound",
            protein_like_names=protein_like_names,
            lenient_names=lenient_names,
        )
        result: Dict[str, Any]
        provider = "none"
        source = "none"
        if route["route"] == "compound":
            result = _map_compound_with_strategy(
                id_source=source_mode,
                db=db,
                client=client,
                cache=cache,
                name=name,
                compound_row=compound,
            )
            provider = str(result.get("provider") or ("PathBankDB" if result.get("source") == "db" else "ChEBI/KEGG/HMDB"))
            source = str(result.get("source") or ("db" if provider == "PathBankDB" else "api"))
        elif route["route"] == "protein":
            compounds_rerouted_to_protein += 1
            result = _map_protein_with_strategy(
                id_source=source_mode,
                db=db,
                client=client,
                cache=cache,
                name=name,
                organism=global_organism,
                protein_row={"name": name},
                identity_context=_identity_context({}, name, global_organism),
            )
            provider = str(result.get("provider") or ("PathBankDB" if result.get("source") == "db" else "UniProt"))
            source = str(result.get("source") or ("db" if provider == "PathBankDB" else "api"))
        else:
            compounds_skipped_as_complex += 1
            result = {
                "status": "unmapped",
                "reason": "routed_to_complex_entity",
                "provider": "PathBankDB",
                "source": "db",
                "candidates": [],
            }
            _with_resolution(result, "unresolved", issue="compound_row_is_complex")

        full_name = _paper_full_name(name, paper_lexicon) if route["route"] == "compound" else ""
        full_name_note: Dict[str, Any] = {}
        if full_name:
            result, full_name_note = _apply_full_name(compound, result, full_name, db)
        # The full name's row was confirmed by name or PathBank synonym (compound_confirm), which is stricter than the
        # lexical name gate: "glutamate" -> L-Glutamic acid shares no token, PDEA's phosphodimethylethanolamine neither.
        full_name_chosen = full_name_note.get("decision") in ("added", "changed")

        compound.setdefault("mapping_meta", {})
        compound["mapping_meta"]["query"] = {"name": name}
        if full_name:
            compound["mapping_meta"]["query"]["full_name"] = full_name
            compound["mapping_meta"]["full_name"] = full_name_note
        elif _safe_dict(compound["mapping_meta"].get("full_name")).get("decision") != "refused":
            # OQ-19: a "refused" note on a row with no full name this pass stays (OQ-16 carries it onto a folded row; a
            # pass without paper_text, e.g. gap resolution, also leaves an abbreviation row's own note). Others are popped.
            compound["mapping_meta"].pop("full_name", None)
        compound_scope = _safe_dict(result.get("identity_scope"))
        if compound_scope:
            # Repair round 1, B3: a rerouted compound borrows like a protein, so it records
            # the taxon it was resolved for and is flagged like one.
            compound["mapping_meta"]["query"]["taxonomy_id"] = str(compound_scope.get("requested_taxonomy_id") or "")
        compound["mapping_meta"]["route"] = route["route"]
        compound["mapping_meta"]["route_reason"] = route["reason"]
        compound["mapping_meta"]["providers"] = [provider]
        compound["mapping_meta"]["source"] = source
        compound["mapping_meta"]["candidates"] = result.get("candidates", [])
        compound["mapping_meta"]["chosen_rule"] = result.get("chosen_rule", "")
        compound["mapping_meta"]["confidence"] = float(result.get("confidence", 0.0))
        compound["mapping_meta"]["resolution"] = _safe_dict(result.get("resolution"))

        gate_kind = "protein" if route["route"] == "protein" else "compound"
        if result.get("status") == "mapped":
            compound["mapped_ids"] = _merge_mapped_ids(_safe_dict(compound.get("mapped_ids")), _safe_dict(result.get("mapped_ids")))
            # Stamp PathWhiz internal compound ID directly on entity for json_to_sbml
            if result.get("pathbank_compound_id"):
                compound["pathbank_compound_id"] = int(result["pathbank_compound_id"])
                compound["mapping_meta"]["pathbank_compound_id"] = int(result["pathbank_compound_id"])
            identity_report = {"rejected": False} if full_name_chosen else _enforce_shipped_identity_names(
                compound,
                result,
                kind=gate_kind,
                entity_name=name,
                organism=(
                    str(_safe_dict(result.get("identity_scope")).get("verdict_organism") or global_organism)
                    if route["route"] == "protein"
                    else ""
                ),
            )
            if identity_report.get("rejected"):
                # 'PhoP' lands here: a protein name routed through the compound
                # mapper, resolved to PathBank compound 721 "NAD" via KEGG C00003
                # with confidence 1.0 in run 2026-07-28_0919. The routing defect is
                # not fixed here, but its result no longer ships.
                name_gate_rejections += 1
                status = "unmapped"
                reason = _NAME_GATE_ISSUE
            else:
                if route["route"] == "compound":
                    compounds_mapped += 1
                    if source == "db":
                        compounds_mapped_by_db += 1
                    else:
                        compounds_mapped_by_api += 1
                status = "mapped"
                reason = ""
        else:
            status = "unmapped"
            reason = str(result.get("reason", "unknown"))
            if route["route"] == "compound" and (
                reason == "ambiguous" or _safe_dict(result.get("resolution")).get("status") == "ambiguous"
            ):
                compound_ambiguous += 1
            identity_report = _enforce_shipped_identity_names(
                compound,
                result,
                kind=gate_kind,
                entity_name=name,
                organism=(
                    str(_safe_dict(result.get("identity_scope")).get("verdict_organism") or global_organism)
                    if route["route"] == "protein"
                    else ""
                ),
            )
            if identity_report.get("rejected"):
                name_gate_rejections += 1
                reason = _NAME_GATE_ISSUE

        result_confidence = float(result.get("confidence", 0.0) or 0.0)
        is_best_effort = bool(result.get("best_effort"))
        if status == "mapped" and result_confidence < 0.78:
            low_confidence_mappings += 1
        if status == "mapped" and is_best_effort:
            best_effort_mappings += 1

        compound_meta_resolution = _safe_dict(compound["mapping_meta"].get("resolution"))
        logs.append(
            {
                "entity_type": "compound",
                "name": name,
                "json_pointer": f"/entities/compounds/{idx}",
                "status": status,
                "reason": reason,
                "route": route["route"],
                "route_reason": route["reason"],
                "location": ", ".join(compound_locations.get(name, [])),
                "candidate_count": len(_safe_list(compound["mapping_meta"].get("candidates"))),
                "source": source,
                "provider": provider,
                "confidence": result_confidence,
                "chosen_rule": str(compound["mapping_meta"].get("chosen_rule") or ""),
                "best_effort": is_best_effort,
                # See the protein log above: the row, not the resolver result, is
                # the honest record of what shipped.
                "resolution_status": compound_meta_resolution.get("status", ""),
                "resolution_issue": compound_meta_resolution.get("issue", ""),
            }
        )

    if allow_complex_wrapper_creation:
        # ORCH-783: family-named proteins became complexes before the first rewrite
        # (ORCH-791), so the Unknown fallbacks below only see the families no member
        # source could fill. Their report entries keep their old place in the report.
        # Counters only when nonzero: a payload with no family maps byte-identically.
        enzyme_complex_report.setdefault("summary", {}).update(
            {k: v for k, v in _safe_dict(family_report.get("summary")).items() if v}
        )
        enzyme_complex_report.setdefault("actions", []).extend(_safe_list(family_report.get("actions")))
        unknown_fallback_report = _apply_pathbank_unknown_enzyme_fallback(mapped)
        enzyme_complex_report.setdefault("summary", {}).update(
            _safe_dict(unknown_fallback_report.get("summary"))
        )
        enzyme_complex_report.setdefault("actions", []).extend(
            _safe_list(unknown_fallback_report.get("actions"))
        )
        complex_unknown_fallback_report = _apply_pathbank_unknown_complex_fallback(mapped)
        enzyme_complex_report.setdefault("summary", {}).update(
            _safe_dict(complex_unknown_fallback_report.get("summary"))
        )
        enzyme_complex_report.setdefault("actions", []).extend(
            _safe_list(complex_unknown_fallback_report.get("actions"))
        )
        proteins = _safe_list(entities.get("proteins"))
        protein_complexes = _safe_list(entities.get("protein_complexes"))

    mapping_metadata_policy = _stamp_named_entity_mapping_metadata(entities)

    cache.save()
    if db is not None:
        db.close()

    # C-073 / F-096. Deliberately here: after every resolution loop, so it judges
    # what the payload is ACTUALLY about to ship rather than what a loop intended;
    # after ``cache.save()``, so a withheld identifier cannot reach the mapping
    # cache file; and before the attribution pass below, so the refusal it makes
    # is the thing § 3 attributes. It is still inside mapping and still
    # pre-freeze, which is what merge rule 8 requires of a biological refusal.
    identity_admission_report = _admit_identities(mapped, entities)
    if allow_complex_wrapper_creation:
        # ORCH-786: admission can withhold a reused family member's accession
        # ("STIM2" from "STIM1/2"), which would stop the whole pathway at post_remap.
        _drop_unidentified_family_members(mapped, enzyme_complex_report)

    # PRODUCT_CONTRACT § 3 attribution for this stage, deliberately last and
    # deliberately after ``cache.save()``: every mapping decision is already
    # made, so this pass can only describe them, and no lineage write can reach
    # the mapping cache file even through an alias nobody expected. The census
    # it returns is intentionally NOT added to ``report`` -- this card changes
    # no observable mapping output other than ``provenance_lineage`` itself.
    _record_mapping_lineage(entities)

    proteins_total = len([p for p in proteins if isinstance(p, dict) and isinstance(p.get("name"), str) and p.get("name").strip()])
    compounds_total = len([c for c in compounds if isinstance(c, dict) and isinstance(c.get("name"), str) and c.get("name").strip()])
    protein_complexes_total = len(
        [c for c in protein_complexes if isinstance(c, dict) and isinstance(c.get("name"), str) and c.get("name").strip()]
    )
    generated_wrapper_names = {
        _normalize_name(str(row.get("name") or ""))
        for row in protein_complexes
        if isinstance(row, dict)
        and row.get("generated") is True
        and _normalize_name(str(row.get("name") or ""))
    }
    ambiguous_log_rows = [
        row
        for row in logs
        if str(row.get("reason") or "") == "ambiguous"
        or str(row.get("resolution_status") or "") == "ambiguous"
    ]
    ambiguous_log_ids = {id(row) for row in ambiguous_log_rows}

    # ── protein export policy census ─────────────────────────────────────────
    # Read off the final payload, not off the counters, so it reports what
    # actually shipped. The four protein outcomes are mutually exclusive by
    # construction: verified real, Unknown-backed placeholder, sentinel, or a
    # bare unresolved row -- and the last of those is the number that says
    # whether strict export can succeed.
    verified_real_proteins = 0
    bare_unresolved_proteins_remaining = 0
    for row in proteins:
        if not isinstance(row, dict) or not _canonical_name(str(row.get("name") or "")):
            continue
        if is_pathbank_unknown_protein(row):
            continue
        if str(_safe_dict(row.get("mapping_meta")).get("identity_status") or "") == IDENTITY_PLACEHOLDER:
            continue
        if has_protein_external_identity(row):
            verified_real_proteins += 1
        else:
            bare_unresolved_proteins_remaining += 1
    unknown_backed_functional_complexes = sum(
        1
        for row in protein_complexes
        if isinstance(row, dict)
        and _safe_dict(row.get("mapping_meta")).get("chosen_rule") == _PATHBANK_UNKNOWN_FALLBACK_RULE
        and any(
            _to_positive_int(_safe_dict(component).get("pathbank_protein_id"))
            == _PATHBANK_UNKNOWN_PROTEIN_ID
            for component in _safe_list(row.get("components"))
        )
    )
    unused_proteins_quarantined = len(
        [row for row in _safe_list(mapped.get("quarantined_proteins")) if isinstance(row, dict)]
    )
    # Carried forward, not replaced: Stage 3 counted what it refused to promote
    # and what it quarantined, and that record has no other home.
    policy_summary = dict(
        _safe_dict(_safe_dict(mapped.get("protein_export_policy")).get("summary"))
    )
    policy_summary.update(
        {
            "verified_real_proteins": verified_real_proteins,
            "unknown_backed_functional_complexes": unknown_backed_functional_complexes,
            "ambiguous_real_candidates_rejected": ambiguous_real_candidates_rejected,
            "unused_proteins_quarantined": unused_proteins_quarantined,
            "false_protein_promotions_blocked": false_protein_promotions_blocked,
            "bare_unresolved_proteins_remaining": bare_unresolved_proteins_remaining,
        }
    )
    protein_export_policy = {
        "stage": "post_mapping",
        "summary": policy_summary,
        "minimum_score": _REAL_PROTEIN_MIN_SCORE,
        "minimum_margin": _REAL_PROTEIN_MIN_MARGIN,
    }
    mapped["protein_export_policy"] = protein_export_policy

    summary = {
        "proteins_total": proteins_total,
        "proteins_mapped": proteins_mapped,
        "proteins_mapped_pct": round((100.0 * proteins_mapped / proteins_total), 2) if proteins_total else 0.0,
        "proteins_ambiguous": protein_ambiguous,
        "compounds_total": compounds_total,
        "compounds_mapped": compounds_mapped,
        "compounds_mapped_pct": round((100.0 * compounds_mapped / compounds_total), 2) if compounds_total else 0.0,
        "compounds_ambiguous": compound_ambiguous,
        "id_source_mode": source_mode,
        "db_available": bool(db and db.available()),
        "db_last_error": db.last_error if db else "",
        "proteins_mapped_by_db": proteins_mapped_by_db,
        "proteins_mapped_by_api": proteins_mapped_by_api,
        "compounds_mapped_by_db": compounds_mapped_by_db,
        "compounds_mapped_by_api": compounds_mapped_by_api,
        "compounds_rerouted_to_protein": compounds_rerouted_to_protein,
        "compounds_skipped_as_complex": compounds_skipped_as_complex,
        "protein_complexes_total": protein_complexes_total,
        "protein_complexes_mapped": protein_complexes_mapped,
        "protein_complexes_novel": protein_complexes_novel,
        "protein_complexes_ambiguous": protein_complexes_ambiguous,
        "protein_complexes_gap_issues": protein_complexes_gap_issues,
        "protein_complexes_skipped": protein_complexes_skipped,
        "complexes_skipped": compounds_skipped_as_complex + protein_complexes_skipped,
        "species_hydrated": int(species_report.get("hydrated", 0)),
        "species_matched": int(species_report.get("matched", 0)),
        "species_novel": int(species_report.get("novel", 0)),
        "low_confidence_mappings": low_confidence_mappings,
        "best_effort_mappings": best_effort_mappings,
        "name_gate_rejections": name_gate_rejections,
        "entities_mapped": sum(1 for row in logs if row.get("status") == "mapped"),
        "entities_ambiguous": len(ambiguous_log_rows),
        "entities_unmapped": sum(
            1
            for row in logs
            if row.get("status") == "unmapped" and id(row) not in ambiguous_log_ids
        ),
        "structural_cleanup_enabled": allow_structural_cleanup,
        "generated_wrappers_created": len(
            generated_wrapper_names - initial_generated_wrapper_names
        ),
    }
    summary.update(_safe_dict(enzyme_complex_report.get("summary")))
    summary.update(_safe_dict(protein_export_policy.get("summary")))

    report = {
        "summary": summary,
        "species": species_report,
        "entities": logs,
        "enzyme_complex_conversion": enzyme_complex_report,
        "mapping_metadata_policy": mapping_metadata_policy,
        "protein_export_policy": protein_export_policy,
    }
    # Reported when this pass was OFFERED evidence -- the payload carries a source
    # index key, usable or not -- or when it withheld something. A payload that
    # offers none gets silence, not a section claiming "not evaluated" about a
    # question nobody asked, and that is also what keeps ``map_payload``'s
    # observable output byte-identical on every legacy payload and on the pinned
    # lineage golden (§ 7), which carries rows with accessions and no index.
    # Offered-but-unusable is the case that MUST speak: the section then reads
    # ``source_index.status == "not_evaluated"``, never "supported", so a reader
    # can tell fail-open from a clean bill of health.
    if identity_admission.SOURCE_INDEX_KEY in mapped or identity_admission_report["withheld"]:
        report[identity_admission.REPORT_KEY] = identity_admission_report
    if merge_identity_duplicates:
        from t2pw.pipeline.stage_one_ensemble import merge_on_mapped_identity  # function-local: layering

        # ORCH-759a: on the Stage-6 pass itself, whatever the draw count -- never gated on
        # rule 3's pooled-draws check, which the app's post-pipeline run cannot see (ORCH-758 D4).
        _fold_unreferenced_duplicate_proteins(mapped, report)
        merge_on_mapped_identity(mapped, report=report)
    # ORCH-762 / D-108 § 3: a borrowed identity is flagged with its source strain, in the
    # mapping report and on the payload for the human-facing outputs, under a key no LLM
    # prompt may carry (PROMPT_OMITTED_PAYLOAD_KEYS, D-104 amendment 2). Last, so it
    # describes what the payload really ships; absent when nothing is borrowed, so every
    # other payload and report keeps its exact shape.
    borrowed = _borrowed_protein_identities(mapped, taxon_memo)
    mapped.pop(BORROWED_PROTEIN_IDENTITIES_KEY, None)
    if borrowed:
        mapped[BORROWED_PROTEIN_IDENTITIES_KEY] = borrowed
        report[BORROWED_PROTEIN_IDENTITIES_KEY] = deepcopy(borrowed)
    return {"payload": mapped, "report": report}


def run_mapping(
    input_path: Path,
    output_path: Path,
    report_path: Path,
    *,
    cache_path: Path,
    id_source: str = "hybrid",
    db_config: Optional[Dict[str, Any]] = None,
    use_cache: bool = True,
    invalidate_cache_keys: Any = None,
    allow_complex_wrapper_creation: bool = True,
    allow_structural_cleanup: bool = True,
    mode: ExportMode = DEFAULT_EXPORT_MODE,
    merge_identity_duplicates: bool = False,
) -> Dict[str, Any]:
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Input JSON must be an object.")
    result = map_payload(
        payload,
        cache_path=cache_path,
        id_source=id_source,
        db_config=db_config,
        use_cache=use_cache,
        invalidate_cache_keys=invalidate_cache_keys,
        allow_complex_wrapper_creation=allow_complex_wrapper_creation,
        allow_structural_cleanup=allow_structural_cleanup,
        mode=mode,
        merge_identity_duplicates=merge_identity_duplicates,
    )
    mapped = _safe_dict(result.get("payload"))
    report = _safe_dict(result.get("report"))
    output_path.write_text(json.dumps(mapped, indent=2, ensure_ascii=False), encoding="utf-8")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def resolve_mapping_gaps(
    payload: Dict[str, Any],
    mapping_report: Dict[str, Any],
    db: "PathBankDbResolver",
    *,
    global_organism: str = "",
) -> Dict[str, Any]:
    """Re-attempt resolution of every unmapped/ambiguous entity using DB primitives.

    Returns a dict with:
        resolved_count  - how many newly resolved
        total           - how many were attempted
        rows            - per-entity result rows
        patched_payload - deepcopy of payload with mapped_ids stamped in for resolved entities
    """
    from copy import deepcopy

    entity_logs = _safe_list(mapping_report.get("entities"))
    targets = [
        e for e in entity_logs
        if isinstance(e, dict) and (e.get("status") == "unmapped" or e.get("reason") == "ambiguous")
    ]

    patched = deepcopy(payload)
    p_entities = _safe_dict(patched.get("entities"))
    proteins_list = _safe_list(p_entities.get("proteins"))
    compounds_list = _safe_list(p_entities.get("compounds"))
    protein_complexes_list = _safe_list(p_entities.get("protein_complexes"))

    for entry in targets:
        if not isinstance(entry, dict):
            continue
        entry_name = str(entry.get("name") or "").strip()
        entry_type = str(entry.get("entity_type") or "").strip()
        entry_organism = str(entry.get("organism") or global_organism or "").strip()
        if not entry_name or not entry_organism:
            continue
        if entry_type == "protein":
            for ep in proteins_list:
                if isinstance(ep, dict) and ep.get("name") == entry_name and not _species_hint_from_row(ep).get("name"):
                    ep["organism"] = entry_organism
        elif entry_type == "protein_complex":
            for pc in protein_complexes_list:
                if isinstance(pc, dict) and pc.get("name") == entry_name and not _species_hint_from_row(pc).get("name"):
                    pc["organism"] = entry_organism

    species_hydration = hydrate_species_references(patched, db=db, use_llm=False)

    rows: List[Dict[str, Any]] = []
    resolved_count = 0

    for entry in targets:
        name = str(entry.get("name") or "").strip()
        etype = str(entry.get("entity_type") or "").strip()
        organism = str(entry.get("organism") or global_organism or "").strip()
        if not name:
            continue
        if not organism and etype == "protein":
            for ep in proteins_list:
                if isinstance(ep, dict) and ep.get("name") == name:
                    organism = str(ep.get("organism") or ep.get("species") or _safe_dict(ep.get("species_ref")).get("name") or "").strip()
                    break
        if not organism and etype == "protein_complex":
            for pc in protein_complexes_list:
                if isinstance(pc, dict) and pc.get("name") == name:
                    organism = str(pc.get("organism") or pc.get("species") or _safe_dict(pc.get("species_ref")).get("name") or "").strip()
                    break

        result: Dict[str, Any] = {}
        try:
            if etype == "protein":
                result = db.map_protein_by_name_species(name, organism)
            elif etype == "compound":
                result = db.map_compound_by_name(name)
            elif etype == "protein_complex":
                complex_row = next((pc for pc in protein_complexes_list if isinstance(pc, dict) and pc.get("name") == name), None)
                result = db.map_protein_complex_row(_safe_dict(complex_row) or {"name": name}, organism)
            else:
                result = db.map_compound_by_name(name)
        except Exception as exc:  # noqa: BLE001
            result = {"status": "error", "reason": str(exc), "candidates": [], "confidence": 0.0, "chosen_rule": ""}

        if etype == "protein":
            # The gap resolver is a real-ID route like any other: it writes a
            # UniProt accession straight onto the row from a *name* lookup, which
            # is exactly the query shape that resolved 'pmrHFIJKLM' to the lactose
            # operon repressor. Curated PathBank protein rows keep their
            # exemption inside the ladder, so a legitimate gap fill still lands.
            result = _apply_name_plausibility_gate(
                result, name, kind="protein", organism=organism
            )
        elif etype == "compound":
            result = _apply_name_plausibility_gate(result, name, kind="compound")

        resolved = result.get("status") == "mapped"
        if resolved:
            resolved_count += 1

        top_cand = (_safe_list(result.get("candidates")) or [{}])[0]
        rows.append({
            "type": etype,
            "name": name,
            "organism": organism,
            "was_unmapped_reason": entry.get("reason", ""),
            "resolved": resolved,
            "confidence": round(float(result.get("confidence") or 0.0), 4),
            "chosen_rule": result.get("chosen_rule", ""),
            "top_candidate_name": str(top_cand.get("name") or top_cand.get("uniprot") or ""),
            "mapped_ids": _safe_dict(result.get("mapped_ids")) if resolved else {},
        })

        if not resolved:
            continue

        new_ids = _safe_dict(result.get("mapped_ids"))
        if etype == "protein":
            for ep in proteins_list:
                if isinstance(ep, dict) and ep.get("name") == name:
                    ep["mapped_ids"] = _merge_mapped_ids(_safe_dict(ep.get("mapped_ids")), new_ids)
                    ep.setdefault("mapping_meta", {})["db_gap_resolved"] = True
                    ep["mapping_meta"]["confidence"] = result.get("confidence")
                    if result.get("pathbank_protein_id"):
                        ep["pathbank_protein_id"] = int(result["pathbank_protein_id"])
        elif etype == "compound":
            for ec in compounds_list:
                if isinstance(ec, dict) and ec.get("name") == name:
                    ec["mapped_ids"] = _merge_mapped_ids(_safe_dict(ec.get("mapped_ids")), new_ids)
                    ec.setdefault("mapping_meta", {})["db_gap_resolved"] = True
                    ec["mapping_meta"]["confidence"] = result.get("confidence")
                    if result.get("pathbank_compound_id"):
                        ec["pathbank_compound_id"] = int(result["pathbank_compound_id"])
        elif etype == "protein_complex":
            for pc in protein_complexes_list:
                if isinstance(pc, dict) and pc.get("name") == name:
                    pc.setdefault("mapping_meta", {})["db_gap_resolved"] = True
                    pc["mapping_meta"]["confidence"] = result.get("confidence")
                    pc["mapping_meta"]["resolution"] = _safe_dict(result.get("resolution"))
                    pc["mapping_meta"]["issues"] = _safe_list(result.get("issues"))
                    if result.get("species_id"):
                        pc["species_id"] = int(result["species_id"])
                    if result.get("pathbank_complex_id"):
                        pc["pathbank_complex_id"] = int(result["pathbank_complex_id"])
                        pc["mapping_meta"]["pathbank_complex_id"] = int(result["pathbank_complex_id"])
                    if result.get("pathbank_protein_complex_id"):
                        pc["pathbank_protein_complex_id"] = int(result["pathbank_protein_complex_id"])
                        pc["mapping_meta"]["pathbank_protein_complex_id"] = int(result["pathbank_protein_complex_id"])
                    if _safe_list(result.get("components")):
                        pc["components"] = result["components"]

    return {
        "resolved_count": resolved_count,
        "total": len(rows),
        "rows": rows,
        "species_hydration": species_hydration,
        "patched_payload": patched,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic ID mapping for proteins and compounds.")
    parser.add_argument("--in", dest="input_path", required=True, help="Input audited JSON path")
    parser.add_argument("--out", dest="output_path", default="final.mapped.json", help="Output mapped JSON path")
    parser.add_argument(
        "--report",
        dest="report_path",
        default="mapping_report.json",
        help="Output mapping report JSON path",
    )
    parser.add_argument(
        "--cache",
        dest="cache_path",
        default="id_mapping_cache.json",
        help="Cache file path for deterministic mapping reuse",
    )
    parser.add_argument(
        "--id-source",
        dest="id_source",
        choices=["api", "db", "hybrid"],
        default=os.getenv("PATHBANK_ID_SOURCE", "hybrid"),
        help="ID resolver mode: api, db, or hybrid (db first then api fallback).",
    )
    parser.add_argument("--db-host", dest="db_host", default=os.getenv("PATHBANK_DB_HOST", ""))
    parser.add_argument("--db-port", dest="db_port", type=int, default=int(os.getenv("PATHBANK_DB_PORT", "3306")))
    parser.add_argument("--db-user", dest="db_user", default=os.getenv("PATHBANK_DB_USER", ""))
    parser.add_argument("--db-password", dest="db_password", default=os.getenv("PATHBANK_DB_PASSWORD", ""))
    parser.add_argument("--db-schema", dest="db_schema", default=os.getenv("PATHBANK_DB_SCHEMA", "pathbank"))
    args = parser.parse_args()

    report = run_mapping(
        Path(args.input_path),
        Path(args.output_path),
        Path(args.report_path),
        cache_path=Path(args.cache_path),
        id_source=args.id_source,
        db_config={
            "host": args.db_host,
            "port": args.db_port,
            "user": args.db_user,
            "password": args.db_password,
            "schema": args.db_schema,
        },
    )
    print(f"Wrote mapped JSON: {args.output_path}")
    print(
        "Protein mapped: "
        f"{report['summary']['proteins_mapped']}/{report['summary']['proteins_total']} | "
        "Compound mapped: "
        f"{report['summary']['compounds_mapped']}/{report['summary']['compounds_total']}"
    )


if __name__ == "__main__":
    main()
