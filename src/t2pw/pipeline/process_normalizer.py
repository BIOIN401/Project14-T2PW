
from __future__ import annotations

import json
import re
from collections import defaultdict
from copy import deepcopy
from typing import AbstractSet, Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from t2pw.pipeline.name_keys import reference_key, strict_key
from t2pw.pipeline.entity_identity import (
    PATHBANK_UNKNOWN_FALLBACK_RULE,
    PATHBANK_UNKNOWN_PROTEIN_ID,
    PATHBANK_UNKNOWN_PROTEIN_NAME,
    PATHBANK_UNKNOWN_PROTEIN_UNIPROT,
    compound_name_block_rule,
    has_protein_external_identity,
    is_generated_complex_wrapper,
    is_pathbank_unknown_protein,
    is_placeholder_identity,
    placeholder_claims_real_identity,
    protein_external_identity,
    protein_species_context,
    route_entity_for_mapping,
)
from t2pw.pipeline.enzyme_cues import (
    ENZYME_EVIDENCE_CUE_RE,
    MAX_INJECTOR_EVIDENCE_CHARS,
    cue_near_name,
)
from t2pw.pipeline.export_mode import (
    DEFAULT_EXPORT_MODE,
    RESEARCH,
    ExportMode,
    is_research,
)
from t2pw.pipeline.failure_detail import (
    closest_names,
    detail as build_detail,
    row_digest,
    scrub_detail,
)


# ---------------------------------------------------------------------------
# Biochemical alias map — collapses common synonyms to one canonical name
# before graph building so variants don't create phantom duplicate nodes.
# Keys are the result of .strip().casefold(); values are canonical display names.
# ---------------------------------------------------------------------------
BIOCHEMICAL_ALIAS_MAP: Dict[str, str] = {
    # Acetyl-CoA variants
    "acetyl-coa": "Acetyl-CoA",
    "acetyl coa": "Acetyl-CoA",
    "acetyl coenzyme a": "Acetyl-CoA",
    "acetyl-coenzyme a": "Acetyl-CoA",
    # CoA variants
    "coa-sh": "CoA-SH",
    "hscoa": "CoA-SH",
    "coenzyme a": "CoA-SH",
    # NAD+/NADH
    "nad": "NAD+",
    "nad+": "NAD+",
    "nadh": "NADH",
    # NADP+/NADPH
    "nadp": "NADP+",
    "nadp+": "NADP+",
    "nadph": "NADPH",
    # FAD/FADH2
    "fad": "FAD",
    "fadh2": "FADH2",
    "fadh₂": "FADH2",
    # TCA cycle metabolites
    "oxaloacetic acid": "oxaloacetate",
    "alpha-ketoglutarate": "α-ketoglutarate",
    "alpha ketoglutarate": "α-ketoglutarate",
    "2-oxoglutarate": "α-ketoglutarate",
    "2 oxoglutarate": "α-ketoglutarate",
    "succinic acid": "succinate",
    "fumaric acid": "fumarate",
    "malic acid": "malate",
    "citric acid": "citrate",
    "isocitric acid": "isocitrate",
    "pyruvic acid": "pyruvate",
    # Phosphate / nucleotides
    "phosphoenolpyruvate": "phosphoenolpyruvate",
    "pep": "phosphoenolpyruvate",
    "atp": "ATP",
    "adp": "ADP",
    "amp": "AMP",
    "gtp": "GTP",
    "gdp": "GDP",
    # Other
    "pi": "Pi",
    "ppi": "PPi",
    "inorganic phosphate": "Pi",
    "inorganic pyrophosphate": "PPi",
}


def force_reactions_non_spontaneous(
    payload: Dict[str, Any],
    *,
    report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Spontaneity is not modeled currently; every reaction is forced to spontaneous=false."""
    processes = _safe_dict(payload.get("processes"))
    for row in _safe_list(processes.get("reactions")):
        if isinstance(row, dict):
            row["spontaneous"] = False
    return payload


def apply_biochemical_aliases(
    payload: Dict[str, Any],
    *,
    report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Rewrite compound (and protein) names that are known biochemical synonyms to
    their canonical form, using BIOCHEMICAL_ALIAS_MAP.

    This runs *before* other normalization steps so that downstream passes see
    consistent names and don't create phantom duplicate nodes for e.g.
    "Acetyl-CoA" vs "acetyl coa" vs "Acetyl CoA".

    Only the entity registry rows and reaction input/output token lists are
    rewritten here; full pointer-based rewriting is left to the existing
    rewrite_process_references / canonicalize_same_as_aliases passes.
    """
    rep = report if isinstance(report, dict) else _new_report()
    rewrites: List[Dict[str, Any]] = []

    def _alias(name: str) -> str:
        key = _canonical(name).casefold()
        return BIOCHEMICAL_ALIAS_MAP.get(key, name)

    def _alias_list(rows: List[Dict[str, Any]]) -> None:
        for row in rows:
            if not isinstance(row, dict):
                continue
            orig = _canonical(str(row.get("name", "")))
            canon = _alias(orig)
            if canon != orig:
                row["name"] = canon
                rewrites.append({"from": orig, "to": canon})

    entities = _safe_dict(payload.get("entities", {}))
    _alias_list(_safe_list(entities.get("compounds")))
    _alias_list(_safe_list(entities.get("proteins")))

    # Rewrite tokens in reaction inputs / outputs
    processes = _safe_dict(payload.get("processes", {}))
    for rxn in _safe_list(processes.get("reactions")):
        if not isinstance(rxn, dict):
            continue
        for side in ("inputs", "outputs"):
            tokens = rxn.get(side)
            if not isinstance(tokens, list):
                continue
            rxn[side] = [_alias(t) if isinstance(t, str) else t for t in tokens]

    # Rewrite plain-string participant names on interactions and transport cargo.
    # These are the same class of bare compound/protein reference as reaction
    # inputs/outputs, but were previously left out of this pass entirely.
    for interaction in _safe_list(processes.get("interactions")):
        if not isinstance(interaction, dict):
            continue
        for field in ("entity_1", "entity_2", "left", "right", "source", "target"):
            value = interaction.get(field)
            if isinstance(value, str) and value:
                interaction[field] = _alias(value)

    for transport in _safe_list(processes.get("transports")):
        if not isinstance(transport, dict):
            continue
        for field in ("cargo", "cargo_complex"):
            value = transport.get(field)
            if isinstance(value, str) and value:
                transport[field] = _alias(value)

    if rewrites:
        rep.setdefault("actions", []).append({
            "type": "biochemical_alias_rewrite",
            "count": len(rewrites),
            "rewrites": rewrites[:30],  # cap log size
        })

    return payload


PROTEIN_LIKE_RE = re.compile(
    r"(protein|globulin|peroxidase|symporter|deiodinase|atpase|enzyme|receptor|transporter|kinase|phosphatase)",
    flags=re.IGNORECASE,
)
DEFAULT_SCAFFOLD_NAMES = {"thyroglobulin"}
BYPRODUCT_SUFFIX_DENYLIST = ("acid",)
BYPRODUCT_TOKEN_DENYLIST = {
    "water",
    "proton",
    "oxygen",
    "hydrogen peroxide",
    "carbon dioxide",
    "phosphate",
    "pyrophosphate",
}
BIOCHEMICAL_COLON_RE = re.compile(r"(?<![A-Za-z0-9])\d+\s*:\s*\d+(?![A-Za-z0-9])")


# ── Entity-type gate vocabulary — names that denote NUCLEIC ACID ─────────────
# Run 2026-07-28_0919, paper PMC13278307 ("An Overview of Mobile Colistin
# Resistance (mcr) Genes", strict) PASSED every gate -- ok=true, 0 errors, 37
# warnings, a 200,266-byte PWML -- while shipping six rows whose declared entity
# type contradicts what their own name says they are:
#
#   entities.compounds : 'pmrHFIJKLM operon'   (an LPS-modification DNA operon)
#   entities.proteins  : 'arnBCADTEF operon', 'pmrCAB operon', 'mcr genes',
#                        'arnBCADTEF', 'pmrHFIJKLM'                (all DNA)
#
# Nothing in the tree noticed, because no validator we own has ever asked what
# KIND of thing a name denotes. validate_post_mapping checks that mapping_meta /
# resolution / status EXIST; run_strict_post_normalization_gates checks that a
# protein has species and an accession and that every actor reference resolves.
# All of those are satisfied by a DNA operon filed as a compound. The one report
# that mentions these rows -- strict/pwml_ir_report.json -- has the failure mode
# inverted: it flags 'pmrHFIJKLM operon' with compound_db_resolution_failed, i.e.
# it complains about the row that harmlessly FAILED to resolve, and says nothing
# about the rows that resolved confidently to the wrong molecule.
#
# The bucket is not a cosmetic label. It selects the database
# (map_ids._DIRECTLY_MAPPED_ENTITY_BUCKETS), which is why a DNA operon was
# queried against PathBank compound tables at all, and it selects the PWML
# section the row is exported in (pwml/ir.py ENTITY_BUCKETS).
#
# Both regexes below were measured, not guessed: replayed over every entity row
# of every payload artifact under runs/ (12 payload files, 209 distinct names,
# 275 compound rows) they match exactly the six names above and nothing else.
#
# Trailing gene/operon/locus noun. Anchored at the END on purpose: an operon
# name followed by a role noun is a PROTEIN, not DNA -- 'Lactose operon
# repressor' (UniProt P03023) is the very entry that run 2026-07-28_0919
# mis-shipped as the identity of pmrHFIJKLM, and it must not be caught here.
# The optional ')' lets 'colistin resistance (mcr) genes' match.
NUCLEIC_ACID_TAIL_RE = re.compile(
    r"(?:^|[\s\-/(])(?:gene\s+clusters?|operons?|genes?|locus|loci)\s*\)?\s*$",
    flags=re.IGNORECASE,
)

# Bacterial gene-cluster shorthand: a three-letter lowercase root followed by one
# uppercase letter per gene in the cluster -- 'arnBCADTEF' is arnB/arnC/arnA/
# arnD/arnT/arnE/arnF, 'pmrHFIJKLM' is seven pmr genes. Four uppercase letters is
# the floor because three-letter tails collide with ordinary protein shorthand
# ('proNGF'), and the lowercase roots below are excluded for the same reason:
# 'pro'/'pre'/'apo' are biochemical prefixes, not gene roots, so 'proBDNF' must
# not be read as a gene cluster. This rule is ADVISORY ONLY (see
# enforce_entity_type_consistency) precisely because it is a shape heuristic
# rather than an explicit noun.
GENE_CLUSTER_SYMBOL_RE = re.compile(r"^[a-z]{3}[A-Z]{4,}$")
GENE_CLUSTER_PREFIX_DENYLIST = frozenset({"pro", "pre", "apo", "iso", "sub", "cis"})

# Identifier fields each mapping loop writes, per bucket. When a row leaves its
# bucket because its name denotes DNA, every identifier it is carrying was
# produced by querying the wrong database and must not ride along into
# entities.nucleic_acids -- that is the identifier-falsification class 92e1192
# fixed at the resolver, applied here at the relocation. This is not
# hypothetical: in run 2026-07-28_0919 the protein row 'arnBCADTEF operon'
# carried UniProt P30843 and 'pmrHFIJKLM' carried P03023 ("Lactose operon
# repressor"), both obtained by asking UniProt about DNA. ``pathwhiz_id`` is on
# every list because the PathWhiz id space is per entity type (pwml/ir.py reads
# it as the fallback db id for each bucket in turn), so a compound's pathwhiz_id
# means something else entirely once the row is a nucleic acid.
_BUCKET_IDENTITY_FIELDS: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
    # bucket -> (row-level fields, mapped_ids keys)
    "compounds": (
        (
            "pathbank_compound_id",
            "pw_compound_id",
            "pathwhiz_id",
            "hmdb_id",
            "kegg_id",
            "chebi_id",
            "pubchem_cid",
            "drugbank_id",
        ),
        (
            "pathbank_compound_id",
            "hmdb",
            "kegg",
            "chebi",
            "pubchem",
            "drugbank",
            "biocyc",
            "chemspider",
            "pwc_id",
        ),
    ),
    "proteins": (
        (
            "pathbank_protein_id",
            "pw_protein_id",
            "pathwhiz_id",
            "uniprot",
            "uniprot_id",
            "drugbank",
            "drugbank_id",
        ),
        ("pathbank_protein_id", "uniprot", "drugbank"),
    ),
    "protein_complexes": (
        (
            "pathbank_complex_id",
            "pathbank_protein_complex_id",
            "pw_complex_id",
            "pathwhiz_id",
        ),
        ("pathbank_complex_id", "pathbank_protein_complex_id"),
    ),
}


class GateValidationError(ValueError):
    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.details = details or {}


def _safe_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _safe_list(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def _normalize(value: str) -> str:
    # D-120 § 1 (ORCH-797a): the one reference key every stage shares (quarantine, admission, pre-freeze, IR).
    return reference_key(value)


def _norm_text(value: Any) -> str:
    text = str(value or "").strip().casefold()
    text = re.sub(r"[^a-z0-9\-\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _canonical(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "").strip())


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# Charge notation, never a composite separator (ORCH-758a). At the end of a name:
# any plus run, digits first or not, spaced or not (NAD+, H+, Ca2+, Ca++, Fe+++,
# "Ca ++", "Ca 2+"). Inside a name, before a space, "/", "-", ")", "]" or ",":
# a "++" run ("voltage-gated Ca ++ channels"), element digits then "+" ("Ca2+
# channel", "Mg2+/ATP"), or one "+" glued to the left before "/" or "-"
# ("Na+/K+-ATPase"). A lone spaced "+" ("A + B") or one between two words
# ("glucose+fructose") is still a separator.
# ponytail: lexical; an unevenly spaced composite whose left member ends in a
# digit ("CO2+ H2O") now reads as one name. Add an element list if that shows up.
_CHARGE_PLUS_RE = re.compile(
    r"\s*\d*\++$"
    r"|(?<=\()\+(?=\))"  # "(+)": optical rotation / "H(+)", one name
    r"|(?:\s?\+{2,}|(?<=[A-Za-z])\s?\d+\+|(?<=[A-Za-z0-9])\+(?=[/-]))(?=[\s/\-)\],])"
)


def _has_plus_token(value: str) -> bool:
    return "+" in _CHARGE_PLUS_RE.sub("", _canonical(value))


def _split_composite(value: str) -> List[str]:
    text = _canonical(value)
    if not text:
        return []
    # a plus the charge regex marks (charge or "(+)") stays in its name; a separator is a spaced plus or one between two words
    text = _CHARGE_PLUS_RE.sub(lambda m: m.group().replace("+", "\0"), text)
    parts = [p for p in re.split(r"\s+\+\s+|(?<=\S)\+(?=\S)", text) if p.strip()]
    if any(_has_plus_token(p.replace("\0", "+")) for p in parts):  # a part still holds a separator (oddly spaced, "A+ B", "ATP +H2O"): split at every unmasked plus
        parts = [p for p in re.split(r"\s*\+\s*", text) if p.strip()]
    return [part.replace("\0", "+").strip() for part in parts]


# ---------------------------------------------------------------------------
# Defense-in-depth against " ; "-joined pathway-metadata garbage names.
#
# A RAG synthesis defect can emit an entity whose *name* is an entire pathway
# serialized with " ; " separators (a pathway id + species + compartments +
# every compound). Such a name is not chemistry and must never reach the
# pre-export gate as one giant "protein"/"compound". This mirrors, at the core,
# the way " + " composites are already caught — but is deliberately NARROW: it
# fires only on the unambiguous garbage signature (a " ; " separator AND a
# pathway-id / biological-state descriptor / absurd word count), so no
# legitimately-named entity is ever affected.
# ---------------------------------------------------------------------------
_PATHWAY_METADATA_SEP = " ; "
_PATHWAY_BLOB_ID_RE = re.compile(r"^pathway\d", re.IGNORECASE)
_PATHWAY_BLOB_STATE_RE = re.compile(r",\s*cell\s*,", re.IGNORECASE)
_PATHWAY_BLOB_MAX_WORDS = 12


def _is_pathway_metadata_blob(name: str) -> bool:
    """True for a " ; "-joined pathway-metadata blob masquerading as a name."""
    text = _canonical(name)
    if _PATHWAY_METADATA_SEP not in text:
        return False
    if _PATHWAY_BLOB_ID_RE.match(text):
        return True
    if _PATHWAY_BLOB_STATE_RE.search(text):
        return True
    return len(text.split()) > _PATHWAY_BLOB_MAX_WORDS


def _quarantine_pathway_metadata_blobs(
    payload: Dict[str, Any], report: Dict[str, Any]
) -> None:
    """Drop any entity whose name is a " ; "-joined pathway-metadata blob.

    Runs before composite handling so the garbage never reaches the gate as a
    single giant name. Only the narrow garbage signature is matched
    (:func:`_is_pathway_metadata_blob`); legitimate names are untouched.
    """
    entities = _safe_dict(payload.get("entities"))
    for bucket in ("compounds", "proteins", "protein_complexes"):
        rows = entities.get(bucket)
        if not isinstance(rows, list):
            continue
        kept: List[Any] = []
        for row in rows:
            name = (
                _canonical(str(row.get("name", "")))
                if isinstance(row, dict)
                else ""
            )
            if name and _is_pathway_metadata_blob(name):
                report.setdefault("actions", []).append(
                    {
                        "type": "pathway_metadata_blob_quarantined",
                        "bucket": bucket,
                        "name": name[:240],
                    }
                )
                continue
            kept.append(row)
        rows[:] = kept


def _composite_key(value: str) -> str:
    parts = [_normalize(part) for part in _split_composite(value)]
    parts = [part for part in parts if part]
    return "+".join(parts)


def _dedupe_preserve(values: Sequence[str]) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for value in values:
        c = _canonical(value)
        n = _normalize(c)
        if not c or not n or n in seen:
            continue
        seen.add(n)
        out.append(c)
    return out


def _entity_lists(payload: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    entities = _safe_dict(payload.setdefault("entities", {}))
    if not isinstance(entities.get("compounds"), list):
        entities["compounds"] = []
    if not isinstance(entities.get("proteins"), list):
        entities["proteins"] = []
    if not isinstance(entities.get("protein_complexes"), list):
        entities["protein_complexes"] = []
    return _safe_list(entities["compounds"]), _safe_list(entities["proteins"]), _safe_list(entities["protein_complexes"])


def _process_lists(payload: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    processes = _safe_dict(payload.setdefault("processes", {}))
    if not isinstance(processes.get("reactions"), list):
        processes["reactions"] = []
    if not isinstance(processes.get("transports"), list):
        processes["transports"] = []
    return _safe_list(processes["reactions"]), _safe_list(processes["transports"])


def _research_mode(report: Any) -> bool:
    """Whether this run is a relaxed research-mode run.

    The export mode rides on the shared ``report`` dict rather than on a keyword
    of every pass. ``report`` is already threaded through all of them *and*
    through their nested helpers, so reading it here avoids adding the same
    argument to a dozen signatures and re-plumbing every closure -- and it keeps
    the standalone validators callable exactly as they are today.

    A missing key means strict, so every existing caller (and ``_new_report``,
    which deliberately does not set it) behaves byte-for-byte as before.
    """

    return is_research(report.get("export_mode") if isinstance(report, dict) else None)


def _note_research_relaxation(
    report: Any,
    *,
    action: str,
    pointer: str = "",
    **detail: Any,
) -> None:
    """Record content that strict mode would have deleted or rejected.

    Research mode is fail-open but never fail-silent: every preserved row and
    every skipped rewrite lands in ``report["actions"]`` under a
    ``research_mode_`` prefix so the review panel can show exactly what strict
    mode would have thrown away.
    """

    if not isinstance(report, dict):
        return
    entry: Dict[str, Any] = {"type": f"research_mode_{action}", "export_mode": RESEARCH}
    if pointer:
        entry["json_pointer"] = pointer
    entry.update(detail)
    report.setdefault("actions", []).append(entry)
    summary = report.get("summary")
    if isinstance(summary, dict):
        summary["research_mode_relaxations"] = int(summary.get("research_mode_relaxations") or 0) + 1


def _new_report() -> Dict[str, Any]:
    return {
        "summary": {
            "complexes_created": 0,
            "composites_rewritten": 0,
            "reactions_rewritten": 0,
            "scaffold_split_reactions": 0,
            "entities_moved_out_of_compounds": 0,
            "entities_added_as_compounds": 0,
            "entities_added_as_proteins": 0,
            "catalysts_promoted_to_enzymes": 0,
            "interaction_enzymes_promoted": 0,
            "scaffold_inputs_added": 0,
            "scaffold_in_modifiers_count": 0,
            "n_plus_tokens_remaining": 0,
            "complexes_list": [],
            "n_autostate_created": 0,
            "n_entities_assigned_to_autostate": 0,
            "transporters_attached": 0,
            "enzymes_attached_from_reaction_evidence": 0,
            "modifier_refs_canonicalized": 0,
            "modifier_refs_dropped": 0,
            "forbidden_complexes_removed": 0,
            "dedupe_removed_reactions": 0,
            "dedupe_removed_transports": 0,
            "dedupe_removed": 0,
            "dedupe_removed_total": 0,
            "no_op_removed_count": 0,
            "no_op_quarantined_count": 0,
            "locked_no_op_quarantined_count": 0,
            "evidenced_no_op_quarantined_count": 0,
            "unsupported_no_op_dropped_count": 0,
            "duplicate_locked_reactions_quarantined_count": 0,
            "n_same_as_groups": 0,
            "n_aliases_rewritten": 0,
            "n_entities_deduped": 0,
            "n_single_protein_complexes_removed": 0,
            "complex_named_proteins_relocated": 0,
            "nucleic_acid_named_entities_relocated": 0,
            "entity_type_mismatches_flagged": 0,
            "unresolved_complex_components_dropped": 0,
            "component_only_proteins_removed": 0,
            "pruned_disconnected_proteins": [],
            "pruned_disconnected_proteins_count": 0,
            "alias_example_mappings": [],
            # Protein export policy counters. See docs/protein_export_policy.md.
            "false_protein_promotions_blocked": 0,
            "unused_proteins_quarantined": 0,
            "unused_proteins_flagged_for_review": 0,
        },
        "rewrite_map": {},
        "actions": [],
    }


def _species_confidence(row: Dict[str, Any]) -> float:
    meta = _safe_dict(row.get("mapping_meta"))
    species_resolution = _safe_dict(meta.get("species_resolution"))
    mapping_resolution = _safe_dict(meta.get("resolution"))
    return max(
        _to_float(row.get("confidence")),
        _to_float(species_resolution.get("confidence")),
        _to_float(mapping_resolution.get("confidence")),
    )


def _select_default_species_name(entities: Dict[str, Any]) -> str:
    species_rows: List[Tuple[str, Dict[str, Any], int]] = []
    seen_species: Set[str] = set()
    for index, row in enumerate(_safe_list(entities.get("species"))):
        if not isinstance(row, dict) or not isinstance(row.get("name"), str):
            continue
        name = _canonical(row["name"])
        norm = _normalize(name)
        if not name or not norm or norm in seen_species:
            continue
        seen_species.add(norm)
        species_rows.append((name, row, index))
    if not species_rows:
        return ""
    if len(species_rows) == 1:
        return species_rows[0][0]

    usage_counts: Dict[str, int] = {}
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
                usage_counts[norm] = usage_counts.get(norm, 0) + 1

    def score(entry: Tuple[str, Dict[str, Any], int]) -> Tuple[float, int, int, int]:
        name, row, index = entry
        norm = _normalize(name)
        has_db_id = int(bool(row.get("pathbank_species_id") or row.get("species_id") or row.get("taxonomy_id")))
        return (_species_confidence(row), usage_counts.get(norm, 0), has_db_id, -index)

    return max(species_rows, key=score)[0]


def _entity_name_norms(rows: Sequence[Any]) -> Set[str]:
    out: Set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        if isinstance(row.get("name"), str) and row.get("name").strip():
            out.add(_normalize(row["name"]))
        for synonym in _safe_list(row.get("synonyms")):
            if isinstance(synonym, str) and synonym.strip():
                out.add(_normalize(synonym))
    return out


def row_is_referenced(row: Mapping[str, Any], referenced_norms: AbstractSet[str]) -> bool:
    """ORCH-799a: does ``referenced_norms`` reach ``row`` under its name or any synonym?

    The empty norm never counts (a punctuation-only name normalizes to ``""``).
    """

    return bool((_entity_name_norms([row]) & referenced_norms) - {""})


def _find_entity_row(rows: Sequence[Any], name: str) -> Optional[Dict[str, Any]]:
    target = _normalize(name)
    if not target:
        return None
    for row in rows:
        if isinstance(row, dict) and isinstance(row.get("name"), str) and _normalize(row["name"]) == target:
            return row
    return None


def _remove_entity(rows: List[Dict[str, Any]], name: str) -> bool:
    target = _normalize(name)
    before = len(rows)
    rows[:] = [
        row
        for row in rows
        if not (
            isinstance(row, dict)
            and isinstance(row.get("name"), str)
            and _normalize(row["name"]) == target
        )
    ]
    return len(rows) != before


def _carry_refusal_record(primary_row: Dict[str, Any], meta: Dict[str, Any], extra_meta: Dict[str, Any]) -> None:
    """OQ-16: add the folded-in row's refusal record to ``meta`` (the merged ``mapping_meta``, mutated).

    ``rejected_mapped_ids`` is merged (primary's entries win a key clash). ``full_name`` is carried when the primary
    has none and its decision is ``refused``. ``identity_admission`` is carried when the primary has none, cut down
    to the ids this fold actually adds (carried, and not already refused by the primary); nothing is carried when
    none are left. Nothing else of ``extra_meta`` crosses.
    One narrowing: a refused entry whose value the primary row itself (the ``primary`` argument of the merge) ships
    as an id (top level, ``mapping_meta`` scalar or ``mapped_ids``; compared by namespace and normalized value) is
    NOT carried, because the primary earned that id by its own name. The carried record is then partial.
    """
    from t2pw.pwml.compound_resolution import _id_namespace, _refused_value  # lazy: avoids an import cycle

    def _scalar(value: Any) -> bool:
        return isinstance(value, (str, int, float)) and not isinstance(value, bool) and bool(_refused_value(value))

    def _entry(key: Any, value: Any) -> tuple:
        return (_id_namespace(key), _refused_value(value))

    # What the primary row itself ships: ``primary_row`` is the caller's primary argument, never the merge in progress,
    # so the result does not depend on the key order of ``extra``.
    shipped = {
        _entry(key, value)
        for source in (primary_row, primary_row.get("mapping_meta"), primary_row.get("mapped_ids"))
        if isinstance(source, dict)
        for key, value in source.items()
        if _scalar(value)
    }
    own = meta.get("rejected_mapped_ids") if isinstance(meta.get("rejected_mapped_ids"), dict) else {}
    own_entries = {_entry(key, value) for key, value in own.items() if _scalar(value)}
    carried = {
        key: deepcopy(value)
        for key, value in (extra_meta.get("rejected_mapped_ids") or {}).items()
        if not (_scalar(value) and _entry(key, value) in shipped)
    } if isinstance(extra_meta.get("rejected_mapped_ids"), dict) else {}
    if carried:
        meta["rejected_mapped_ids"] = {**carried, **own}
    # Entries this fold really adds: not clashing with, and not already refused by, the primary's own record.
    added = {
        _entry(key, value)
        for key, value in carried.items()
        if key not in own and _scalar(value) and _entry(key, value) not in own_entries
    }
    if meta.get("full_name") in (None, "", [], {}) and isinstance(extra_meta.get("full_name"), dict) \
            and extra_meta["full_name"].get("decision") == "refused":
        meta["full_name"] = deepcopy(extra_meta["full_name"])
    admission = extra_meta.get("identity_admission")
    if meta.get("identity_admission") in (None, "", [], {}) and isinstance(admission, dict) and added:
        # Only the notes for ids this fold adds: a note for an id nobody refused here would re-classify (un-refuse)
        # the primary's own refusals in ``honoured_refused_ids``, which applies ``details`` to the merged dict.
        def _only_added(ids: Any) -> Any:
            if not isinstance(ids, dict):
                return ids
            return {k: v for k, v in ids.items() if _scalar(v) and _entry(k, v) in added}

        kept = deepcopy(admission)
        if isinstance(kept.get("withheld"), dict):
            kept["withheld"] = _only_added(kept["withheld"])
        if isinstance(kept.get("details"), list):
            details = []
            for detail in kept["details"]:
                if isinstance(detail, dict) and isinstance(detail.get("identifiers"), dict):
                    detail["identifiers"] = _only_added(detail["identifiers"])
                    if not detail["identifiers"]:
                        continue
                details.append(detail)
            kept["details"] = details
        if kept.get("withheld") or kept.get("details"):
            meta["identity_admission"] = kept


def _merge_dicts_keep_existing(primary: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    """Fold ``extra`` into a copy of ``primary``; the primary's values win.

    OQ-16: when both rows carry a non-empty ``mapping_meta`` dict, the primary's stays and only the refusal
    record of ``extra`` (see :func:`_carry_refusal_record`) is added, so the result does not depend on row order.
    """

    def _is_blank(value: Any) -> bool:
        if value is None:
            return True
        if isinstance(value, str):
            return not value.strip()
        if isinstance(value, list):
            return len(value) == 0
        if isinstance(value, dict):
            return len(value) == 0
        return False

    out = deepcopy(primary)
    for key, value in extra.items():
        if key == "name":
            continue
        if key not in out:
            out[key] = deepcopy(value)
            continue
        if key == "evidence":
            current = out.get(key)
            if _is_blank(current) and not _is_blank(value):
                out[key] = deepcopy(value)
            elif isinstance(current, str) and isinstance(value, str) and len(value.strip()) > len(current.strip()):
                out[key] = value
            continue
        if key == "mapping_meta" and isinstance(out.get(key), dict) and out[key] and isinstance(value, dict):
            _carry_refusal_record(primary, out[key], value)
            continue
        if key == "mapped_ids" and isinstance(out.get(key), dict) and isinstance(value, dict):
            merged = dict(value)
            merged.update(out[key])
            out[key] = merged
            continue
        if isinstance(out.get(key), list) and isinstance(value, list):
            if all(isinstance(v, str) for v in out.get(key, [])) and all(isinstance(v, str) for v in value):
                out[key] = _dedupe_preserve([str(v) for v in out.get(key, [])] + [str(v) for v in value])
            elif _is_blank(out.get(key)) and not _is_blank(value):
                out[key] = deepcopy(value)
            continue
        if _is_blank(out.get(key)) and not _is_blank(value):
            out[key] = deepcopy(value)
    return out


def _dedupe_named_rows(rows: List[Dict[str, Any]]) -> None:
    by_norm: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = _canonical(str(row.get("name", "")))
        if not name:
            continue
        row["name"] = name
        norm = _normalize(name)
        current = by_norm.get(norm)
        if current is None:
            by_norm[norm] = row
        else:
            by_norm[norm] = _merge_dicts_keep_existing(current, row)
    rows[:] = list(by_norm.values())


def _declared_compound_norms(payload: Dict[str, Any]) -> Set[str]:
    """Names the payload itself files as compounds, minus any it also declares a protein.

    ``BIOCHEMICAL_ALIAS_MAP`` is folded in on both sides -- a synonym key and the
    canonical name it collapses to name the same molecule, and this pass may run
    before or after :func:`apply_biochemical_aliases` rewrote it.
    """

    compounds, proteins, complexes = _entity_lists(payload)
    declared_protein_norms = _entity_name_norms(proteins) | _entity_name_norms(complexes)
    norms: Set[str] = set()
    for row in compounds:
        if not isinstance(row, dict):
            continue
        for value in [row.get("name"), *_safe_list(row.get("synonyms")), *_safe_list(row.get("aliases"))]:
            norm = _normalize(_canonical(str(value or "")))
            if norm:
                norms.add(norm)
    for key, canonical in BIOCHEMICAL_ALIAS_MAP.items():
        if _normalize(canonical) in norms or _normalize(key) in norms:
            norms.add(_normalize(key))
            norms.add(_normalize(canonical))
    return norms - declared_protein_norms


def _compound_promotion_block_rule(name: str, payload: Dict[str, Any]) -> str:
    """Rule id when ``name`` may not be promoted to a protein, else ``""``.

    Delegates to the shared leaf predicate so mapping and normalization make the
    same call, and hands it this payload's compound registry.
    """

    return compound_name_block_rule(name, compound_names=_declared_compound_norms(payload))


def _protein_like_norms(payload: Dict[str, Any]) -> Set[str]:
    _, proteins, complexes = _entity_lists(payload)
    norms = _entity_name_norms(proteins)
    compound_norms = _declared_compound_norms(payload)
    for row in complexes:
        if not isinstance(row, dict):
            continue
        name = _canonical(str(row.get("name", "")))
        if name:
            norms.add(_normalize(name))
        for component in _safe_list(row.get("components")):
            if not (isinstance(component, str) and component.strip() and PROTEIN_LIKE_RE.search(component)):
                continue
            # Same rule as _is_protein_like: a component the payload registers as
            # a compound is not made protein-like by the regex matching it.
            if compound_name_block_rule(component, compound_names=compound_norms):
                continue
            norms.add(_normalize(component))
    return norms


def _is_protein_like(name: str, payload: Dict[str, Any]) -> bool:
    if _is_biochemical_colon_name(name):
        return False
    norm = _normalize(name)
    if not norm:
        return False
    protein_like_set = _protein_like_norms(payload)
    if norm in protein_like_set:
        return True
    # Ordered before the router and the regex on purpose: both of those answer
    # "does this name look like a protein?", and for 'coenzyme A' the honest
    # answer to that question is yes and the honest answer to "is this a
    # protein?" is no. An explicit protein/complex declaration already won above.
    if _compound_promotion_block_rule(name, payload):
        return False
    try:
        routed = route_entity_for_mapping(name, "compound", protein_like_names=protein_like_set)
        if str(routed.get("route", "")).strip().lower() in {"protein", "complex"}:
            return True
    except Exception:  # noqa: BLE001
        pass
    return bool(PROTEIN_LIKE_RE.search(name))


def nucleic_acid_name_verdict(name: str) -> str:
    """Name-shape verdict: does this name denote DNA/RNA rather than a molecule?

    Returns the id of the rule that fired, or "" when the name says nothing about
    entity type. Two rules, in decreasing strength:

      "gene_or_operon_noun"  -- the name ENDS in an explicit nucleic-acid noun
                                ('pmrHFIJKLM operon', 'mcr genes', 'pmrCAB
                                operon'). An operon is DNA by definition; there
                                is no reading of 'X operon' under which the
                                thing named is a metabolite or a polypeptide.
      "gene_cluster_symbol"  -- bacterial gene-cluster shorthand
                                ('arnBCADTEF', 'pmrHFIJKLM'). A shape heuristic,
                                so callers treat it as advisory.

    Deliberately conservative in three places, each because of a name that is
    really in the corpus:

    * The noun must be terminal. 'Lactose operon repressor' is a protein -- and
      is the exact UniProt entry (P03023) that run 2026-07-28_0919 attached to
      pmrHFIJKLM -- so a role noun after 'operon' has to defeat the rule.
    * A biochemical colon name is never DNA. '18:1' style lipid shorthand shares
      no structure with this vocabulary but reuses the same helper elsewhere in
      this module, and matching it here would be nonsense.
    * A generated complex wrapper is never DNA. map_ids._wrapper_complex_name
      turned 'mcr genes' into 'mcr genes complex' in the same run; the wrapper is
      a (wrong) protein complex, and the terminal-noun anchor already excludes it
      because 'complex' is the last word. Stated here so the anchor is not
      "simplified" away later.
    """

    text = _canonical(name)
    if not text or _is_biochemical_colon_name(text):
        return ""
    if NUCLEIC_ACID_TAIL_RE.search(text):
        return "gene_or_operon_noun"
    if GENE_CLUSTER_SYMBOL_RE.match(text) and text[:3].casefold() not in GENE_CLUSTER_PREFIX_DENYLIST:
        return "gene_cluster_symbol"
    return ""


def _catalyst_reference_norms(payload: Dict[str, Any]) -> Set[str]:
    """Normalized names used anywhere as an enzyme, modifier, or transporter.

    These are the actor slots that ``run_strict_post_normalization_gates`` checks
    against ``protein_registry_norms`` (compounds are not in that registry), so a
    name in any of them cannot be relocated out of proteins/protein_complexes
    without manufacturing a hard gate error of the form "Unknown protein/modifier
    reference: <name>".
    """

    processes = _safe_dict(payload.get("processes"))
    norms: Set[str] = set()
    for reaction in _safe_list(processes.get("reactions")):
        if not isinstance(reaction, dict):
            continue
        for key in ("enzymes", "modifiers"):
            for actor in _safe_list(reaction.get(key)):
                norm = _normalize(_actor_name_from_row(actor))
                if norm:
                    norms.add(norm)
    for transport in _safe_list(processes.get("transports")):
        if not isinstance(transport, dict):
            continue
        for actor in _safe_list(transport.get("transporters")):
            norm = _normalize(_actor_name_from_row(actor))
            if norm:
                norms.add(norm)
    for rct in _safe_list(processes.get("reaction_coupled_transports")):
        if not isinstance(rct, dict):
            continue
        for actor in _safe_list(rct.get("enzymes")):
            norm = _normalize(_actor_name_from_row(actor))
            if norm:
                norms.add(norm)
    return norms


def _scaffold_norms(payload: Dict[str, Any]) -> Set[str]:
    _, _, complexes = _entity_lists(payload)
    scaffolds = {_normalize(name) for name in DEFAULT_SCAFFOLD_NAMES if _normalize(name)}
    for row in complexes:
        if not isinstance(row, dict):
            continue
        name = _canonical(str(row.get("name", "")))
        parts = _complex_components(name, payload=payload, assume_complex=True)
        if len(parts) < 2:
            continue
        first = _canonical(parts[0])
        if first:
            scaffolds.add(_normalize(first))
    return scaffolds

def _ensure_protein(name: str, payload: Dict[str, Any], report: Dict[str, Any]) -> str:
    c_name = _canonical(name)
    if not c_name:
        return ""
    compounds, proteins, complexes = _entity_lists(payload)
    existing_complex = _find_entity_row(complexes, c_name)
    if existing_complex is not None:
        return _canonical(str(existing_complex.get("name", c_name)))
    if _find_entity_row(proteins, c_name) is None:
        # Carry class/confidence/provenance/source_refs from compound row if present
        existing = _find_entity_row(compounds, c_name) or {}
        new_row: Dict[str, Any] = {"name": c_name}
        for key in ("class", "confidence", "provenance", "source_refs"):
            if key in existing:
                new_row[key] = deepcopy(existing[key])
        proteins.append(new_row)
        report["summary"]["entities_added_as_proteins"] += 1
        report["actions"].append({"type": "entity_added_protein", "name": c_name})
    if _remove_entity(compounds, c_name):
        report["summary"]["entities_moved_out_of_compounds"] += 1
        report["actions"].append({"type": "entity_moved_compound_to_protein", "name": c_name})
    _dedupe_named_rows(proteins)
    return c_name


def _ensure_compound(name: str, payload: Dict[str, Any], report: Dict[str, Any]) -> str:
    c_name = _canonical(name)
    if not c_name:
        return ""
    compounds, proteins, complexes = _entity_lists(payload)
    if _find_entity_row(proteins, c_name) or _find_entity_row(complexes, c_name):
        return c_name
    if _find_entity_row(compounds, c_name) is None:
        compounds.append({"name": c_name, "class": "compound", "confidence": 0.8, "provenance": "inferred"})
        report["summary"]["entities_added_as_compounds"] += 1
        report["actions"].append({"type": "entity_added_compound", "name": c_name})
    _dedupe_named_rows(compounds)
    return c_name


def _colon_parts(name: str) -> List[str]:
    text = _canonical(name)
    if ":" not in text:
        return []
    return [part.strip() for part in text.split(":") if part.strip()]


def _is_biochemical_colon_name(name: str) -> bool:
    text = _canonical(name)
    if ":" not in text:
        return False
    lowered = text.casefold()
    if re.search(r"\(\s*\d+\s*:\s*\d+\s*\)", lowered):
        return True
    if re.search(r"\b[A-Za-z][A-Za-z0-9]*-\d+\s*:\s*\d+-CoA\b", text, flags=re.IGNORECASE):
        return True
    return bool(BIOCHEMICAL_COLON_RE.search(text))


def _known_complex_norms(payload: Dict[str, Any]) -> Set[str]:
    entities = _safe_dict(payload.get("entities"))
    return {
        _normalize(_canonical(str(row.get("name", ""))))
        for row in _safe_list(entities.get("protein_complexes"))
        if isinstance(row, dict) and _canonical(str(row.get("name", ""))) and not _is_biochemical_colon_name(str(row.get("name", "")))
    }


def _is_known_complex_name(name: str, payload: Dict[str, Any]) -> bool:
    norm = _normalize(_canonical(name))
    return bool(norm and norm in _known_complex_norms(payload))


def _is_explicit_complex_colon_syntax(
    name: str,
    payload: Optional[Dict[str, Any]] = None,
    *,
    assume_complex: bool = False,
) -> bool:
    text = _canonical(name)
    if ":" not in text or _is_biochemical_colon_name(text):
        return False
    parts = _colon_parts(text)
    if len(parts) < 2:
        return False
    if assume_complex:
        return True
    if re.search(r"\bcomplex\b", text, flags=re.IGNORECASE):
        return True
    if any(PROTEIN_LIKE_RE.search(part) for part in parts):
        return True
    if payload is not None:
        if _is_known_complex_name(text, payload):
            return True
        if _is_protein_like(parts[0], payload):
            return True
    return False


def _complex_components(
    name: str,
    payload: Optional[Dict[str, Any]] = None,
    *,
    assume_complex: bool = False,
) -> List[str]:
    if not _is_explicit_complex_colon_syntax(name, payload, assume_complex=assume_complex):
        return []
    return _colon_parts(name)


def _is_likely_byproduct(token: str) -> bool:
    t = _canonical(token).casefold()
    if not t:
        return False
    if t in BYPRODUCT_TOKEN_DENYLIST:
        return True
    return any(t.endswith(suffix) for suffix in BYPRODUCT_SUFFIX_DENYLIST)


def canonicalize_modifier_name(name: str) -> str:
    text = _canonical(name).replace("_", " ")
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return ""
    lowered = text.casefold()
    if lowered.endswith(" complex"):
        text = text[: -len(" complex")].strip()
    return re.sub(r"\s+", " ", text).strip()


def _canonical_complex_name(name: str) -> str:
    text = _canonical(name)
    if not text:
        return ""
    parts = _complex_components(text)
    if len(parts) >= 2:
        return ":".join(parts)
    return text


def _has_explicit_composite_token(left: str, right: str, evidence_text: str) -> bool:
    if not _canonical(evidence_text):
        return False
    left_e = re.escape(_canonical(left))
    right_e = re.escape(_canonical(right))
    return bool(re.search(rf"{left_e}\s*\+\s*{right_e}", evidence_text, flags=re.IGNORECASE))


def _reaction_output_complex_evidence(
    *,
    left: str,
    right: str,
    evidence_text: str,
) -> Dict[str, bool]:
    evidence = _canonical(evidence_text).casefold()
    if not evidence:
        return {"supported": False, "exact_composite": False, "complex_phrase": False}
    left_e = re.escape(_canonical(left))
    right_e = re.escape(_canonical(right))

    exact_plus_patterns = [
        rf"{left_e}\s*\+\s*{right_e}",
    ]
    exact_composite = any(re.search(pattern, evidence, flags=re.IGNORECASE) for pattern in exact_plus_patterns)

    binding_patterns = [
        rf"{left_e}\s+bound\s+to\s+{right_e}",
        rf"{left_e}\s*-\s*{right_e}\s+complex",
        rf"{left_e}\s+conjugated\s+to\s+{right_e}",
    ]
    complex_phrase = any(re.search(pattern, evidence, flags=re.IGNORECASE) for pattern in binding_patterns)
    return {
        "supported": bool(exact_composite or complex_phrase),
        "exact_composite": bool(exact_composite),
        "complex_phrase": bool(complex_phrase),
    }


def materialize_complex(
    nameA: str,
    nameB: str,
    payload: Dict[str, Any],
    *,
    report: Optional[Dict[str, Any]] = None,
    extra_components: Optional[Sequence[str]] = None,
    source_token: str = "",
    evidence_text: str = "",
    caller: str = "",
) -> str:
    rep = report if isinstance(report, dict) else _new_report()
    source = _canonical(source_token)
    if source and ":" in source and not _is_explicit_complex_colon_syntax(source, payload):
        _ensure_compound(source, payload, rep)
        return source

    parts = [nameA, nameB]
    if extra_components:
        parts.extend(list(extra_components))
    clean_parts = _dedupe_preserve(parts)
    if len(clean_parts) < 2:
        return clean_parts[0] if clean_parts else ""

    for idx, part in enumerate(clean_parts):
        if _is_protein_like(part, payload) or idx == 0:
            _ensure_protein(part, payload, rep)
        else:
            _ensure_compound(part, payload, rep)

    complex_name = ":".join(clean_parts)
    _, _, complexes = _entity_lists(payload)
    existing = _find_entity_row(complexes, complex_name)
    if existing is not None:
        existing["name"] = complex_name
        existing["components"] = clean_parts
        rep["actions"].append(
            {
                "type": "complex_creation_debug",
                "status": "existing",
                "name": complex_name,
                "components": clean_parts,
                "composite_token": _canonical(source_token),
                "evidence_snippet": _canonical(evidence_text)[:240],
                "calling_function": caller or "materialize_complex",
            }
        )
        return complex_name

    complexes.append({"name": complex_name, "components": clean_parts, "class": "protein_complex", "confidence": 0.8, "provenance": "inferred"})
    _dedupe_named_rows(complexes)
    rep["summary"]["complexes_created"] += 1
    rep["actions"].append(
        {
            "type": "complex_created",
            "name": complex_name,
            "components": clean_parts,
            "composite_token": _canonical(source_token),
            "evidence_snippet": _canonical(evidence_text)[:240],
            "calling_function": caller or "materialize_complex",
        }
    )
    rep["actions"].append(
        {
            "type": "complex_creation_debug",
            "status": "created",
            "name": complex_name,
            "components": clean_parts,
            "composite_token": _canonical(source_token),
            "evidence_snippet": _canonical(evidence_text)[:240],
            "calling_function": caller or "materialize_complex",
        }
    )
    return complex_name


def _rewrite_token(
    token: str,
    payload: Dict[str, Any],
    report: Dict[str, Any],
    rewrite_map: Dict[str, str],
    pointer: str,
    *,
    evidence_text: str = "",
) -> List[str]:
    text = _canonical(token)
    if not text:
        return []
    direct_norm = _normalize(text)
    if direct_norm in rewrite_map:
        return [rewrite_map[direct_norm]]
    ckey = _composite_key(text)
    if ckey and ckey in rewrite_map:
        return [rewrite_map[ckey]]

    if not _has_plus_token(text):
        existing_complex = _find_entity_row(_entity_lists(payload)[2], text)
        if existing_complex is not None:
            return [_canonical(str(existing_complex.get("name", text)))]
        if len(_complex_components(text, payload=payload)) >= 2:
            parts = _complex_components(text, payload=payload)
            complex_name = materialize_complex(
                parts[0],
                parts[1],
                payload,
                report=report,
                extra_components=parts[2:],
                source_token=text,
                evidence_text=evidence_text,
                caller="_rewrite_token",
            )
            rewrite_map[direct_norm] = complex_name
            return [complex_name]
        if _is_protein_like(text, payload):
            _ensure_protein(text, payload, report)
        else:
            _ensure_compound(text, payload, report)
        return [text]

    parts = _split_composite(text)
    if len(parts) < 2:
        return [text]

    if _is_protein_like(parts[0], payload):
        is_reaction_output_pointer = "/processes/reactions/" in pointer and pointer.endswith("/outputs")
        if is_reaction_output_pointer:
            right = parts[1] if len(parts) > 1 else ""
            signal = _reaction_output_complex_evidence(left=parts[0], right=right, evidence_text=evidence_text)
            supported = bool(signal.get("supported", False))
            exact_composite = bool(signal.get("exact_composite", False))
            block_for_byproduct = _is_likely_byproduct(right) and not exact_composite
            if (not supported) or block_for_byproduct:
                out: List[str] = []
                for part in parts:
                    c_part = _canonical(part)
                    if not c_part:
                        continue
                    if _is_protein_like(c_part, payload):
                        _ensure_protein(c_part, payload, report)
                    else:
                        _ensure_compound(c_part, payload, report)
                    out.append(c_part)
                report["actions"].append(
                    {
                        "type": "composite_not_materialized_without_evidence",
                        "json_pointer": pointer,
                        "from": text,
                        "to": out,
                        "supported_by_evidence": supported,
                        "exact_composite_match": exact_composite,
                        "blocked_by_byproduct_rule": block_for_byproduct,
                    }
                )
                return out
        complex_name = materialize_complex(
            parts[0],
            parts[1],
            payload,
            report=report,
            extra_components=parts[2:],
            source_token=text,
            evidence_text=evidence_text,
            caller="_rewrite_token",
        )
        rewrite_map[ckey] = complex_name
        rewrite_map[direct_norm] = complex_name
        report["summary"]["composites_rewritten"] += 1
        report["actions"].append(
            {
                "type": "composite_rewritten_to_complex",
                "json_pointer": pointer,
                "from": text,
                "to": complex_name,
            }
        )
        return [complex_name]

    if _research_mode(report):
        # A compound+compound composite has no PathWhiz ``protein_complex``
        # representation, but that is a limit of the importer's data model, not
        # a reason to lose the reaction this token appears in. Keep both halves
        # as their own entities, exactly as the no-evidence branch above does,
        # and let the process reference them side by side.
        kept: List[str] = []
        for part in parts:
            c_part = _canonical(part)
            if not c_part:
                continue
            if _is_protein_like(c_part, payload):
                _ensure_protein(c_part, payload, report)
            else:
                _ensure_compound(c_part, payload, report)
            kept.append(c_part)
        _note_research_relaxation(
            report,
            action="composite_kept_unmaterialized",
            pointer=pointer,
            reason="no protein-like left component; strict mode aborts here",
            **{"from": text, "to": kept},
        )
        return kept or [text]

    raise ValueError(
        f"Composite token '{text}' at {pointer} has no protein-like left component; "
        "compound+compound composite materialization is not supported."
    )


def _collapse_reaction_outputs(outputs: List[str]) -> List[str]:
    complex_parts: Set[str] = set()
    for token in outputs:
        for part in _complex_components(token):
            complex_parts.add(_normalize(part))
    if not complex_parts:
        return outputs
    collapsed: List[str] = []
    for token in outputs:
        if _normalize(token) in complex_parts and not _complex_components(token):
            continue
        collapsed.append(token)
    return collapsed


def rewrite_process_references(
    payload: Dict[str, Any],
    rewrite_map: Dict[str, str],
    *,
    report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    rep = report if isinstance(report, dict) else _new_report()
    reactions, transports = _process_lists(payload)

    for ridx, reaction in enumerate(reactions):
        if not isinstance(reaction, dict):
            continue
        changed = False
        reaction_evidence = _canonical(str(reaction.get("evidence", "")))
        for side in ["inputs", "outputs"]:
            pointer = f"/processes/reactions/{ridx}/{side}"
            new_tokens: List[str] = []
            for token in _safe_list(reaction.get(side)):
                if not isinstance(token, str):
                    continue
                rewritten = _rewrite_token(
                    token,
                    payload,
                    rep,
                    rewrite_map,
                    pointer,
                    evidence_text=reaction_evidence,
                )
                if [_canonical(token)] != rewritten:
                    changed = True
                new_tokens.extend(rewritten)
            new_tokens = _dedupe_preserve(new_tokens)
            if side == "outputs":
                collapsed = _collapse_reaction_outputs(new_tokens)
                if collapsed != new_tokens:
                    changed = True
                    rep["summary"]["scaffold_split_reactions"] += 1
                new_tokens = collapsed
            reaction[side] = new_tokens
        if changed:
            rep["summary"]["reactions_rewritten"] += 1

    rewritten_transports: List[Dict[str, Any]] = []
    for tidx, transport in enumerate(transports):
        if not isinstance(transport, dict):
            continue
        pointer = f"/processes/transports/{tidx}/cargo"
        row = deepcopy(transport)
        transport_evidence = _canonical(str(row.get("evidence", "")))
        cargo_raw = _canonical(
            str(
                row.get("cargo_complex") if isinstance(row.get("cargo_complex"), str) else row.get("cargo") or ""
            )
        )
        if not cargo_raw:
            rewritten_transports.append(row)
            continue

        rewritten = _rewrite_token(
            cargo_raw,
            payload,
            rep,
            rewrite_map,
            pointer,
            evidence_text=transport_evidence,
        )
        if len(rewritten) == 1:
            cargo_value = rewritten[0]
            if ":" in cargo_value:
                row["cargo"] = None
                row["cargo_complex"] = cargo_value
            else:
                row["cargo"] = cargo_value
                row.pop("cargo_complex", None)
            rewritten_transports.append(row)
            continue

        for part in rewritten:
            clone = deepcopy(row)
            clone["cargo"] = part
            clone.pop("cargo_complex", None)
            rewritten_transports.append(clone)
            rep["actions"].append({"type": "transport_split_row", "json_pointer": pointer, "from": cargo_raw, "to": part})

    _safe_dict(payload.setdefault("processes", {}))["transports"] = rewritten_transports
    rep["rewrite_map"] = dict(rewrite_map)
    return payload

def _rewrite_element_locations(payload: Dict[str, Any], rewrite_map: Dict[str, str], report: Dict[str, Any]) -> None:
    element_locations = _safe_dict(payload.setdefault("element_locations", {}))
    if not isinstance(element_locations.get("compound_locations"), list):
        element_locations["compound_locations"] = []
    if not isinstance(element_locations.get("protein_locations"), list):
        element_locations["protein_locations"] = []

    compound_locations = _safe_list(element_locations["compound_locations"])
    protein_locations = _safe_list(element_locations["protein_locations"])

    def _append_unique(rows: List[Dict[str, Any]], row: Dict[str, Any], key: str) -> None:
        name = _canonical(str(row.get(key, "")))
        state = _canonical(str(row.get("biological_state", "")))
        if not name:
            return
        for existing in rows:
            if not isinstance(existing, dict):
                continue
            ex_name = _canonical(str(existing.get(key, "")))
            ex_state = _canonical(str(existing.get("biological_state", "")))
            if _normalize(ex_name) == _normalize(name) and _normalize(ex_state) == _normalize(state):
                return
        rows.append(row)

    kept_compounds: List[Dict[str, Any]] = []
    for idx, row in enumerate(compound_locations):
        if not isinstance(row, dict):
            continue
        raw_name = _canonical(str(row.get("compound", "")))
        if not raw_name:
            continue
        rewritten = _rewrite_token(raw_name, payload, report, rewrite_map, f"/element_locations/compound_locations/{idx}/compound")
        for token in rewritten:
            if _complex_components(token, payload=payload) or _is_protein_like(token, payload):
                moved = dict(row)
                moved.pop("compound", None)
                moved["protein"] = token
                _append_unique(protein_locations, moved, "protein")
            else:
                kept = dict(row)
                kept["compound"] = token
                _append_unique(kept_compounds, kept, "compound")

    cleaned_proteins: List[Dict[str, Any]] = []
    for idx, row in enumerate(protein_locations):
        if not isinstance(row, dict):
            continue
        raw_name = _canonical(str(row.get("protein", "")))
        if not raw_name:
            continue
        rewritten = _rewrite_token(raw_name, payload, report, rewrite_map, f"/element_locations/protein_locations/{idx}/protein")
        for token in rewritten:
            moved = dict(row)
            moved["protein"] = token
            _append_unique(cleaned_proteins, moved, "protein")

    element_locations["compound_locations"] = kept_compounds
    element_locations["protein_locations"] = cleaned_proteins


def normalize_composites(payload: Dict[str, Any], *, report: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    rep = report if isinstance(report, dict) else _new_report()
    # Defense-in-depth: strip any " ; "-joined pathway-metadata blob that leaked
    # in as an entity name before any composite handling runs, so it can never
    # reach the pre-export gate as one giant name.
    _quarantine_pathway_metadata_blobs(payload, rep)
    compounds, proteins, complexes = _entity_lists(payload)
    _process_lists(payload)

    for rows in [compounds, proteins, complexes]:
        for row in rows:
            if isinstance(row, dict) and isinstance(row.get("name"), str):
                row["name"] = _canonical(row["name"])

    for row in list(complexes):
        if not isinstance(row, dict):
            continue
        name = _canonical(str(row.get("name", "")))
        if not name:
            continue
        if _is_biochemical_colon_name(name):
            _remove_entity(complexes, name)
            _ensure_compound(name, payload, rep)
            continue
        if _has_plus_token(name):
            parts = _split_composite(name)
            if len(parts) >= 2:
                if not _is_protein_like(parts[0], payload):
                    if _research_mode(rep):
                        # Keep the complex row as the paper stated it rather than
                        # killing the run over a name PathWhiz cannot model.
                        _note_research_relaxation(
                            rep,
                            action="composite_complex_kept",
                            pointer="/entities/protein_complexes",
                            name=name,
                            left_token=parts[0],
                            reason="non protein-like left token; strict mode aborts here",
                        )
                        continue
                    raise ValueError(
                        f"Composite complex '{name}' has non protein-like left token '{parts[0]}'; unsupported."
                    )
                canonical = materialize_complex(
                    parts[0],
                    parts[1],
                    payload,
                    report=rep,
                    extra_components=parts[2:],
                    source_token=name,
                    caller="normalize_composites",
                )
                rep["rewrite_map"][_composite_key(name)] = canonical
                rep["rewrite_map"][_normalize(name)] = canonical
                _remove_entity(complexes, name)
                continue
        parts = _complex_components(name, payload=payload, assume_complex=True)
        if len(parts) >= 2:
            row["name"] = ":".join(parts)
            row["components"] = _dedupe_preserve(parts)

    kept_compounds: List[Dict[str, Any]] = []
    for row in compounds:
        if not isinstance(row, dict):
            continue
        name = _canonical(str(row.get("name", "")))
        if not name:
            continue
        if _has_plus_token(name):
            parts = _split_composite(name)
            if len(parts) >= 2 and _is_protein_like(parts[0], payload):
                canonical = materialize_complex(
                    parts[0],
                    parts[1],
                    payload,
                    report=rep,
                    extra_components=parts[2:],
                    source_token=name,
                    caller="normalize_composites",
                )
                rep["rewrite_map"][_composite_key(name)] = canonical
                rep["rewrite_map"][_normalize(name)] = canonical
                rep["summary"]["entities_moved_out_of_compounds"] += 1
                rep["summary"]["composites_rewritten"] += 1
                continue
            if _research_mode(rep):
                # Strict mode aborts the whole run here. Research mode keeps the
                # compound exactly as extracted -- a "A+B" name is a formatting
                # problem for the importer, not evidence that the paper is wrong.
                _note_research_relaxation(
                    rep,
                    action="composite_compound_kept",
                    pointer="/entities/compounds",
                    name=name,
                    left_token=parts[0] if parts else "",
                    reason="no protein-like left component; strict mode aborts here",
                )
                kept_compounds.append(row)
                continue
            raise ValueError(
                f"Composite entity '{name}' in /entities/compounds has no protein-like left component; unsupported."
            )
        kept_compounds.append(row)
    compounds[:] = kept_compounds

    _dedupe_named_rows(compounds)
    _dedupe_named_rows(proteins)
    _dedupe_named_rows(complexes)

    rewrite_process_references(payload, _safe_dict(rep.get("rewrite_map")), report=rep)
    _rewrite_element_locations(payload, _safe_dict(rep.get("rewrite_map")), rep)
    _dedupe_named_rows(compounds)
    _dedupe_named_rows(proteins)
    _dedupe_named_rows(complexes)
    return payload


def rewrite_reactions_to_complex_states(payload: Dict[str, Any], *, report: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    rep = report if isinstance(report, dict) else _new_report()
    reactions, _ = _process_lists(payload)
    scaffold_norms = _scaffold_norms(payload)

    for ridx, reaction in enumerate(reactions):
        if not isinstance(reaction, dict):
            continue
        outputs = _dedupe_preserve([str(v) for v in _safe_list(reaction.get("outputs")) if isinstance(v, str)])
        if not outputs:
            continue

        scaffold_tokens: List[str] = []
        non_protein_tokens: List[str] = []
        for token in outputs:
            norm = _normalize(token)
            if ":" in token:
                continue
            if norm in scaffold_norms:
                scaffold_tokens.append(token)
            elif not _is_protein_like(token, payload):
                non_protein_tokens.append(token)

        if not scaffold_tokens or not non_protein_tokens:
            continue

        reaction_evidence = _canonical(str(reaction.get("evidence", "")))
        rewritten = False
        consumed_non_protein: Set[str] = set()
        new_outputs: List[str] = []
        base_outputs = list(outputs)

        for scaffold in scaffold_tokens:
            chosen = ""
            chosen_exact = False
            best_score = -1
            for candidate in non_protein_tokens:
                if _normalize(candidate) in consumed_non_protein:
                    continue
                signal = _reaction_output_complex_evidence(
                    left=scaffold,
                    right=candidate,
                    evidence_text=reaction_evidence,
                )
                if not bool(signal.get("supported", False)):
                    continue
                exact_composite = bool(signal.get("exact_composite", False))
                if _is_likely_byproduct(candidate) and not exact_composite:
                    continue
                score = 2 if exact_composite else 1
                if score > best_score:
                    chosen = candidate
                    chosen_exact = exact_composite
                    best_score = score
            if not chosen:
                continue
            complex_name = materialize_complex(
                scaffold,
                chosen,
                payload,
                report=rep,
                source_token=f"{scaffold}+{chosen}",
                evidence_text=reaction_evidence,
                caller="rewrite_reactions_to_complex_states",
            )
            consumed_non_protein.add(_normalize(chosen))
            base_outputs = [
                tok
                for tok in base_outputs
                if _normalize(tok) not in {_normalize(scaffold), _normalize(chosen)}
            ]
            new_outputs.append(complex_name)
            rewritten = True
            rep["actions"].append(
                {
                    "type": "reaction_output_scaffold_state_bound",
                    "json_pointer": f"/processes/reactions/{ridx}/outputs",
                    "scaffold": scaffold,
                    "product": chosen,
                    "complex": complex_name,
                    "exact_composite_match": chosen_exact,
                }
            )

        if rewritten:
            base_outputs.extend(new_outputs)
            reaction["outputs"] = _dedupe_preserve(base_outputs)
            rep["summary"]["reactions_rewritten"] += 1
            rep["summary"]["scaffold_split_reactions"] += 1
            rep["actions"].append(
                {
                    "type": "reaction_output_scaffold_split_rewrite",
                    "json_pointer": f"/processes/reactions/{ridx}/outputs",
                    "outputs": reaction["outputs"],
                }
            )
    return payload


def cleanup_disallowed_complexes(
    payload: Dict[str, Any],
    *,
    report: Optional[Dict[str, Any]] = None,
    forbidden_complexes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    rep = report if isinstance(report, dict) else _new_report()
    summary = _safe_dict(rep.setdefault("summary", {}))
    summary.setdefault("forbidden_complexes_removed", 0)
    compounds, _, complexes = _entity_lists(payload)
    reactions, transports = _process_lists(payload)
    element_locations = _safe_dict(payload.setdefault("element_locations", {}))
    compound_locations = _safe_list(element_locations.get("compound_locations"))
    protein_locations = _safe_list(element_locations.get("protein_locations"))
    if not isinstance(element_locations.get("compound_locations"), list):
        element_locations["compound_locations"] = compound_locations
    if not isinstance(element_locations.get("protein_locations"), list):
        element_locations["protein_locations"] = protein_locations

    forbidden_norms = {
        _normalize(_canonical_complex_name(name))
        for name in (forbidden_complexes or ["thyroglobulin:2-aminoacrylic acid"])
        if _normalize(_canonical_complex_name(name))
    }
    evidence_by_complex_norm: Dict[str, List[str]] = {}

    def _collect_evidence(complex_name: str, evidence: str) -> None:
        norm = _normalize(_canonical_complex_name(complex_name))
        if not norm:
            return
        evidence_by_complex_norm.setdefault(norm, []).append(_canonical(evidence))

    for reaction in reactions:
        if not isinstance(reaction, dict):
            continue
        evidence = _canonical(str(reaction.get("evidence", "")))
        for side in ["inputs", "outputs"]:
            for token in _safe_list(reaction.get(side)):
                if isinstance(token, str) and len(_complex_components(token, payload=payload)) >= 2:
                    _collect_evidence(token, evidence)

    for transport in transports:
        if not isinstance(transport, dict):
            continue
        evidence = _canonical(str(transport.get("evidence", "")))
        token = transport.get("cargo_complex")
        if isinstance(token, str) and token.strip():
            _collect_evidence(token, evidence)

    disallowed_by_norm: Dict[str, Dict[str, Any]] = {}
    kept_complexes: List[Dict[str, Any]] = []
    for idx, row in enumerate(complexes):
        if not isinstance(row, dict):
            continue
        name = _canonical_complex_name(str(row.get("name", "")))
        if not name:
            continue
        row["name"] = name
        if _is_biochemical_colon_name(name):
            summary["forbidden_complexes_removed"] += 1
            rep["actions"].append(
                {
                    "type": "biochemical_colon_complex_removed",
                    "json_pointer": f"/entities/protein_complexes/{idx}/name",
                    "name": name,
                }
            )
            _remove_entity(complexes, name)
            _ensure_compound(name, payload, rep)
            continue
        parts = _complex_components(name, payload=payload, assume_complex=True)
        if len(parts) < 2:
            kept_complexes.append(row)
            continue
        left = _canonical(parts[0])
        right = _canonical(parts[1])
        norm = _normalize(name)
        explicit_supported = any(
            _has_explicit_composite_token(left, right, evidence_text)
            for evidence_text in evidence_by_complex_norm.get(norm, [])
            if _canonical(evidence_text)
        )
        forbidden = norm in forbidden_norms
        byproduct_block = _is_likely_byproduct(right) and not explicit_supported
        if forbidden or byproduct_block:
            disallowed_by_norm[norm] = {
                "name": name,
                "left": left,
                "right": right,
                "forbidden": forbidden,
                "byproduct_block": byproduct_block,
                "explicit_supported": explicit_supported,
                "entity_pointer": f"/entities/protein_complexes/{idx}/name",
            }
            summary["forbidden_complexes_removed"] += 1
            rep["actions"].append(
                {
                    "type": "forbidden_or_byproduct_complex_removed",
                    "json_pointer": f"/entities/protein_complexes/{idx}/name",
                    "complex": name,
                    "left": left,
                    "right": right,
                    "forbidden": forbidden,
                    "byproduct_block": byproduct_block,
                    "explicit_composite_support": explicit_supported,
                }
            )
            _ensure_compound(right, payload, rep)
            _ensure_protein(left, payload, rep)
            continue
        kept_complexes.append(row)
    complexes[:] = kept_complexes

    if not disallowed_by_norm:
        return payload

    def _rewrite_token_if_disallowed(token: str, *, side: str, pointer: str) -> List[str]:
        token_name = _canonical_complex_name(token)
        norm = _normalize(token_name)
        info = disallowed_by_norm.get(norm)
        if info is None:
            return [_canonical(token)]
        left = _canonical(str(info.get("left", "")))
        right = _canonical(str(info.get("right", "")))
        if side == "outputs":
            replacement = [right] if right else []
        elif side == "inputs":
            replacement = [left, right] if left and right else [right or left]
        else:
            replacement = [right] if right else []
        rep["actions"].append(
            {
                "type": "forbidden_complex_reference_rewritten",
                "json_pointer": pointer,
                "from": token_name,
                "to": replacement,
            }
        )
        return [part for part in replacement if part]

    for ridx, reaction in enumerate(reactions):
        if not isinstance(reaction, dict):
            continue
        for side in ["inputs", "outputs"]:
            pointer = f"/processes/reactions/{ridx}/{side}"
            rewritten: List[str] = []
            for token in _safe_list(reaction.get(side)):
                if not isinstance(token, str):
                    continue
                rewritten.extend(_rewrite_token_if_disallowed(token, side=side, pointer=pointer))
            reaction[side] = _dedupe_preserve([tok for tok in rewritten if tok])

    for tidx, transport in enumerate(transports):
        if not isinstance(transport, dict):
            continue
        cargo = _canonical(str(transport.get("cargo", "")))
        cargo_norm = _normalize(_canonical_complex_name(cargo))
        cargo_info = disallowed_by_norm.get(cargo_norm)
        if cargo_info is not None:
            right = _canonical(str(cargo_info.get("right", "")))
            if right:
                transport["cargo"] = right
                transport.pop("cargo_complex", None)
                rep["actions"].append(
                    {
                        "type": "forbidden_complex_transport_rewritten",
                        "json_pointer": f"/processes/transports/{tidx}/cargo",
                        "from": cargo,
                        "to": right,
                    }
                )
        cargo_complex = _canonical(str(transport.get("cargo_complex", "")))
        if cargo_complex:
            norm = _normalize(_canonical_complex_name(cargo_complex))
            info = disallowed_by_norm.get(norm)
            if info is not None:
                right = _canonical(str(info.get("right", "")))
                if right:
                    transport["cargo"] = right
                    transport.pop("cargo_complex", None)
                    rep["actions"].append(
                        {
                            "type": "forbidden_complex_transport_rewritten",
                            "json_pointer": f"/processes/transports/{tidx}",
                            "from": cargo_complex,
                            "to": right,
                        }
                    )

    for cidx, row in enumerate(compound_locations):
        if not isinstance(row, dict):
            continue
        cname = _canonical_complex_name(str(row.get("compound", "")))
        info = disallowed_by_norm.get(_normalize(cname))
        if info is None:
            continue
        right = _canonical(str(info.get("right", "")))
        if right:
            row["compound"] = right
            rep["actions"].append(
                {
                    "type": "forbidden_complex_location_rewritten",
                    "json_pointer": f"/element_locations/compound_locations/{cidx}/compound",
                    "from": cname,
                    "to_compound": right,
                }
            )

    new_protein_locations: List[Dict[str, Any]] = []
    for pidx, row in enumerate(protein_locations):
        if not isinstance(row, dict):
            continue
        pname = _canonical_complex_name(str(row.get("protein", "")))
        norm = _normalize(pname)
        info = disallowed_by_norm.get(norm)
        if info is None:
            new_protein_locations.append(row)
            continue
        right = _canonical(str(info.get("right", "")))
        if right:
            moved = dict(row)
            moved.pop("protein", None)
            moved["compound"] = right
            compound_locations.append(moved)
        rep["actions"].append(
            {
                "type": "forbidden_complex_location_rewritten",
                "json_pointer": f"/element_locations/protein_locations/{pidx}/protein",
                "from": pname,
                "to_compound": right,
            }
        )
    element_locations["protein_locations"] = new_protein_locations
    element_locations["compound_locations"] = compound_locations
    _dedupe_named_rows(compounds)
    _dedupe_named_rows(complexes)
    return payload


class _AliasUnionFind:
    def __init__(self) -> None:
        self.parent: Dict[str, str] = {}

    def add(self, item: str) -> None:
        key = _normalize(item)
        if key and key not in self.parent:
            self.parent[key] = key

    def find(self, item: str) -> str:
        key = _normalize(item)
        if not key:
            return ""
        self.add(key)
        root = self.parent[key]
        while root != self.parent[root]:
            root = self.parent[root]
        current = key
        while current != root:
            nxt = self.parent[current]
            self.parent[current] = root
            current = nxt
        return root

    def union(self, left: str, right: str) -> None:
        lnorm = _normalize(left)
        rnorm = _normalize(right)
        if not lnorm or not rnorm:
            return
        lroot = self.find(lnorm)
        rroot = self.find(rnorm)
        if not lroot or not rroot or lroot == rroot:
            return
        if lroot < rroot:
            self.parent[rroot] = lroot
        else:
            self.parent[lroot] = rroot

    def groups(self) -> Dict[str, Set[str]]:
        out: Dict[str, Set[str]] = {}
        for key in list(self.parent.keys()):
            root = self.find(key)
            if not root:
                continue
            out.setdefault(root, set()).add(key)
        return out


def _is_same_as_relationship(value: str) -> bool:
    norm = _normalize(value).replace(" ", "")
    return norm in {"sameas", "same_as"}


def _actor_name_from_row(row: Any) -> str:
    if isinstance(row, str):
        return _canonical(row)
    if not isinstance(row, dict):
        return ""
    for field in ["entity", "protein", "protein_name", "protein_complex", "enzyme", "modifier", "name"]:
        value = _canonical(str(row.get(field, "")))
        if value:
            return value
    return ""


def _component_name_from_row(row: Any) -> str:
    if isinstance(row, str):
        return _canonical(row)
    if not isinstance(row, dict):
        return ""
    for field in ["name", "protein", "entity", "protein_name"]:
        value = _canonical(str(row.get(field, "")))
        if value:
            return value
    return ""


def _rewrite_component_rows(
    rows: List[Any],
    rewrite_name: Callable[[str], str],
) -> List[Any]:
    rewritten_rows: List[Any] = []
    seen_norms: Set[str] = set()
    for row in rows:
        name = _component_name_from_row(row)
        if not name:
            continue
        rewritten_name = rewrite_name(name)
        norm = _normalize(rewritten_name)
        if not rewritten_name or not norm or norm in seen_norms:
            continue
        seen_norms.add(norm)
        if isinstance(row, dict):
            updated = deepcopy(row)
            for field in ["name", "protein", "entity", "protein_name"]:
                if _canonical(str(updated.get(field, ""))):
                    updated[field] = rewritten_name
                    break
            else:
                updated["name"] = rewritten_name
            rewritten_rows.append(updated)
        else:
            rewritten_rows.append(rewritten_name)
    return rewritten_rows


def drop_unresolved_complex_component_proteins(
    payload: Dict[str, Any],
    *,
    report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Drop synthetic component-only proteins that cannot satisfy export identity gates."""
    rep = report if isinstance(report, dict) else _new_report()
    summary = _safe_dict(rep.setdefault("summary", {}))
    summary.setdefault("unresolved_complex_components_dropped", 0)
    summary.setdefault("component_only_proteins_removed", 0)
    rep.setdefault("actions", [])

    entities = _safe_dict(payload.setdefault("entities", {}))
    proteins = _safe_list(entities.get("proteins"))
    complexes = _safe_list(entities.get("protein_complexes"))
    processes = _safe_dict(payload.get("processes"))

    process_ref_norms: Set[str] = set()

    def remember_ref(value: Any) -> None:
        name = _canonical(str(value or ""))
        norm = _normalize(name)
        if norm:
            process_ref_norms.add(norm)

    for reaction in _safe_list(processes.get("reactions")):
        if not isinstance(reaction, dict):
            continue
        for side in ("inputs", "outputs"):
            for token in _safe_list(reaction.get(side)):
                remember_ref(token)
        for key in ("enzymes", "modifiers", "catalysts"):
            for row in _safe_list(reaction.get(key)):
                remember_ref(_actor_name_from_row(row))
                if isinstance(row, dict):
                    remember_ref(row.get("entity"))
        for field in ("enzyme", "modifier", "protein", "protein_name", "protein_complex"):
            remember_ref(reaction.get(field))
    for transport in _safe_list(processes.get("transports")):
        if not isinstance(transport, dict):
            continue
        remember_ref(transport.get("cargo"))
        remember_ref(transport.get("cargo_complex"))
        for row in _safe_list(transport.get("transporters")):
            remember_ref(_actor_name_from_row(row))
            if isinstance(row, dict):
                remember_ref(row.get("entity"))
    for interaction in _safe_list(processes.get("interactions")):
        if not isinstance(interaction, dict):
            continue
        remember_ref(interaction.get("entity_1") or interaction.get("left") or interaction.get("source"))
        remember_ref(interaction.get("entity_2") or interaction.get("right") or interaction.get("target"))

    component_refs: Dict[str, List[Tuple[Dict[str, Any], Any]]] = defaultdict(list)
    identified_component_norms: Set[str] = set()
    process_referenced_component_norms: Set[str] = set()
    for complex_row in complexes:
        if not isinstance(complex_row, dict):
            continue
        complex_is_process_referenced = (
            _normalize(str(complex_row.get("name", ""))) in process_ref_norms
        )
        for component in _safe_list(complex_row.get("components")):
            component_name = _component_name_from_row(component)
            norm = _normalize(component_name)
            if not norm:
                continue
            component_refs[norm].append((complex_row, component))
            if isinstance(component, dict) and has_protein_external_identity(component):
                identified_component_norms.add(norm)
            if complex_is_process_referenced:
                process_referenced_component_norms.add(norm)

    rogue_norms: Set[str] = set()
    for protein in proteins:
        if not isinstance(protein, dict):
            continue
        name = _canonical(str(protein.get("name", "")))
        norm = _normalize(name)
        if (
            norm
            and norm in component_refs
            and norm not in process_ref_norms
            and norm not in process_referenced_component_norms
            and norm not in identified_component_norms
            and not has_protein_external_identity(protein)
        ):
            rogue_norms.add(norm)

    if not rogue_norms:
        return payload

    kept_proteins: List[Any] = []
    for protein in proteins:
        if not isinstance(protein, dict):
            kept_proteins.append(protein)
            continue
        norm = _normalize(str(protein.get("name", "")))
        if norm in rogue_norms:
            summary["component_only_proteins_removed"] += 1
            rep["actions"].append(
                {
                    "type": "component_only_protein_removed",
                    "name": _canonical(str(protein.get("name", ""))),
                }
            )
            continue
        kept_proteins.append(protein)
    entities["proteins"] = kept_proteins

    for complex_idx, complex_row in enumerate(complexes):
        if not isinstance(complex_row, dict):
            continue
        components = _safe_list(complex_row.get("components"))
        kept_components: List[Any] = []
        for component_idx, component in enumerate(components):
            component_name = _component_name_from_row(component)
            norm = _normalize(component_name)
            if norm in rogue_norms:
                summary["unresolved_complex_components_dropped"] += 1
                rep["actions"].append(
                    {
                        "type": "unresolved_complex_component_dropped",
                        "json_pointer": f"/entities/protein_complexes/{complex_idx}/components/{component_idx}",
                        "complex": _canonical(str(complex_row.get("name", ""))),
                        "component": component_name,
                    }
                )
                continue
            kept_components.append(component)
        complex_row["components"] = kept_components

    return payload


def _quarantine_protein(
    payload: Dict[str, Any],
    row: Dict[str, Any],
    *,
    reason: str,
    pass_name: str,
) -> None:
    """Record a protein removed by a cleanup pass, with why and what it carried.

    Strict export deletes these rows; deleting an entity a paper stated without
    leaving a trace is how a reviewer loses the ability to tell "we dropped it"
    from "we never saw it". The list rides on the payload beside
    ``quarantined_locked_reactions``, which is the same idea for processes.
    """

    bucket = payload.get("quarantined_proteins")
    if not isinstance(bucket, list):
        bucket = []
        payload["quarantined_proteins"] = bucket
    bucket.append(
        {
            "name": _canonical(str(row.get("name", ""))),
            "reason": reason,
            "pass": pass_name,
            "action": "quarantined_from_entities_proteins",
            "had_external_identity": has_protein_external_identity(row),
            "external_identity": protein_external_identity(row),
            "identity_status": (
                "placeholder" if is_placeholder_identity(row)
                else ("verified" if has_protein_external_identity(row) else "unresolved")
            ),
            "original_row": deepcopy(row),
        }
    )


def drop_process_orphan_proteins(
    payload: Dict[str, Any],
    *,
    report: Optional[Dict[str, Any]] = None,
    mode: ExportMode = DEFAULT_EXPORT_MODE,
) -> Dict[str, Any]:
    """Drop proteins that no surviving process references.

    This catches the case where extraction produces individual subunit entries (e.g., NdmC, NdmD,
    NdmE) while the reactions only reference the complex form (e.g., NdmCDE complex), leaving the
    subunits as degree-0 orphans that would fail the hard-gate connectivity check.

    An external identifier used to exempt a row here, which is the prune/gate
    contradiction: the pass spared a mapped-but-unreferenced protein and the
    connectivity gate three calls later failed the payload for exactly that row
    (four of PMC12444477's strict-leg errors in run 2026-07-28_2122). Being
    mapped says the identifier is right, not that the pathway uses it -- so
    strict mode now quarantines an unused protein whether or not it is mapped,
    and ``mode="research"`` keeps it and flags it instead.

    Components of a surviving protein_complex are never orphans: their edge runs
    through the complex, and that is what makes the Unknown-backed functional
    complex's sentinel component survive this pass.
    """
    rep = report if isinstance(report, dict) else _new_report()
    summary = _safe_dict(rep.setdefault("summary", {}))
    summary.setdefault("orphan_proteins_dropped", 0)
    summary.setdefault("unused_proteins_quarantined", 0)
    summary.setdefault("unused_proteins_flagged_for_review", 0)
    rep.setdefault("actions", [])
    retain_and_flag = is_research(mode)

    entities = _safe_dict(payload.setdefault("entities", {}))
    proteins = _safe_list(entities.get("proteins"))
    processes = _safe_dict(payload.get("processes"))

    process_ref_norms: Set[str] = set()

    def _remember(value: Any) -> None:
        name = _canonical(str(value or ""))
        norm = _normalize(name)
        if norm:
            process_ref_norms.add(norm)

    for reaction in _safe_list(processes.get("reactions")):
        if not isinstance(reaction, dict):
            continue
        for side in ("inputs", "outputs"):
            for token in _safe_list(reaction.get(side)):
                _remember(token)
        for key in ("enzymes", "modifiers", "catalysts"):
            for row in _safe_list(reaction.get(key)):
                _remember(_actor_name_from_row(row))
                if isinstance(row, dict):
                    _remember(row.get("entity"))
        for field in ("enzyme", "modifier", "protein", "protein_name", "protein_complex"):
            _remember(reaction.get(field))

    for transport in _safe_list(processes.get("transports")):
        if not isinstance(transport, dict):
            continue
        _remember(transport.get("cargo"))
        _remember(transport.get("cargo_complex"))
        for row in _safe_list(transport.get("transporters")):
            _remember(_actor_name_from_row(row))
            if isinstance(row, dict):
                _remember(row.get("entity"))

    for interaction in _safe_list(processes.get("interactions")):
        if not isinstance(interaction, dict):
            continue
        _remember(interaction.get("entity_1") or interaction.get("left") or interaction.get("source"))
        _remember(interaction.get("entity_2") or interaction.get("right") or interaction.get("target"))

    # A component of a surviving complex is still semantically referenced even
    # when processes point at the complex rather than the component protein.
    for complex_row in _safe_list(entities.get("protein_complexes")):
        if not isinstance(complex_row, dict):
            continue
        for component in _safe_list(complex_row.get("components")):
            _remember(_component_name_from_row(component))

    kept: List[Any] = []
    for protein in proteins:
        if not isinstance(protein, dict):
            kept.append(protein)
            continue
        name = _canonical(str(protein.get("name", "")))
        norm = _normalize(name)
        if not norm or norm in process_ref_norms:
            kept.append(protein)
            continue
        if retain_and_flag:
            summary["unused_proteins_flagged_for_review"] += 1
            rep["actions"].append(
                {
                    "type": "research_mode_unused_protein_flagged",
                    "name": name,
                    "reason": "not_referenced_by_any_surviving_process",
                    "had_external_identity": has_protein_external_identity(protein),
                }
            )
            kept.append(protein)
            continue
        summary["orphan_proteins_dropped"] += 1
        summary["unused_proteins_quarantined"] += 1
        _quarantine_protein(
            payload,
            protein,
            reason="not_referenced_by_any_surviving_process",
            pass_name="drop_process_orphan_proteins",
        )
        rep["actions"].append(
            {
                "type": "orphan_protein_dropped",
                "name": name,
                "had_external_identity": has_protein_external_identity(protein),
            }
        )

    entities["proteins"] = kept
    return payload


def _token_parts_for_aliasing(token: str) -> List[str]:
    text = _canonical(token)
    if not text:
        return []
    parts: List[str] = [text]
    if _complex_components(text):
        parts.extend(_complex_components(text))
    elif _has_plus_token(text):
        parts.extend(_split_composite(text))
    return _dedupe_preserve(parts)


def _dedupe_location_rows(rows: List[Any], *, key_name: str) -> List[Dict[str, Any]]:
    kept: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, str]] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = _canonical(str(row.get(key_name, "")))
        state = _canonical(str(row.get("biological_state", "")))
        if not name:
            continue
        key = (_normalize(name), _normalize(state))
        if key in seen:
            continue
        seen.add(key)
        kept.append(row)
    return kept


# F23: a SAME_AS union rewrites every use of one name into the other, so it is applied only when the two names are
# one molecule. An LLM-inferred "spermidine SAME_AS N1-acetylspermidine" (a substrate and its product) used to fold the
# product into the substrate and silently delete the acetylation step.
_PAREN_RE = re.compile(r"\(([^()]*)\)")
# Stereo / configuration prefixes that do not change which compound is meant ("E,E-farnesol", "L-alanine", "all-trans-retinol").
_INTERIOR_STEREO_RE = re.compile(r"(?<=-)[dl]-", re.IGNORECASE)
_STEREO_PREFIX_RE = re.compile(r"^(?:all-trans|trans|cis|meso|dl|[dl]|[rsez](?:,[rsez])*|\([rsez+-](?:,[rsez])*\))-", re.IGNORECASE)


def _compact(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", strict_key(name))


def _alias_forms(name: str) -> Set[str]:
    """The name, the name without its parentheticals, each parenthetical's items ("irinotecan (CPT-11)"), and each of those
    without stereo markers ("E,E-farnesol", "N-acetyl-L-glutamate")."""
    forms = {name, _PAREN_RE.sub(" ", name)}
    for group in _PAREN_RE.findall(name):
        forms.update(part for part in re.split(r"[,;]", group))
    out: Set[str] = set()
    for form in forms:
        form = _canonical(form)
        if form:
            out.add(form)
            out.add(_INTERIOR_STEREO_RE.sub("", _STEREO_PREFIX_RE.sub("", form)))
    return out


def _is_abbreviation_of(short: str, long: str) -> bool:
    """``short`` looks like an abbreviation (no space, <= 8 characters, capitals or a capitalised 3-letter form: "ART", "TYK2",
    "Ala") and its characters occur in order in ``long``, starting at the beginning of one of its words."""
    short_c = re.sub(r"[^A-Za-z0-9]", "", short)
    if not short_c or " " in short.strip() or len(short_c) > 8:
        return False
    capitals = sum(1 for ch in short_c if ch.isupper() or ch.isdigit())
    if not (capitals >= 2 or (len(short_c) <= 3 and short_c[0].isupper())):
        return False
    target = long.casefold()
    first = short_c[0].casefold()
    for match in re.finditer(r"[a-z0-9]+", target):
        if target[match.start()] != first:
            continue
        pos = match.start()
        for ch in short_c.casefold():
            pos = target.find(ch, pos)
            if pos < 0:
                break
            pos += 1
        else:
            return len(re.sub(r"[^a-z0-9]", "", target)) > len(short_c)
    return False


_SYNONYM_RESOLVER: Optional[Callable[[str], str]] = None


def _shares_synonym_token(left: str, right: str) -> bool:
    """The project's offline synonym index (``data/id_mapping_cache.json``) puts both names on one database id. Loaded on first
    use only, because only a SAME_AS claim that fails every cheaper test gets here; a missing file means no merge."""
    global _SYNONYM_RESOLVER
    if _SYNONYM_RESOLVER is None:
        from pathlib import Path

        from t2pw.rag.synonyms import build_offline_synonym_resolver

        _SYNONYM_RESOLVER = build_offline_synonym_resolver(str(Path(__file__).resolve().parents[3] / "data" / "id_mapping_cache.json"))
    a, b = _SYNONYM_RESOLVER(left), _SYNONYM_RESOLVER(right)
    return a == b and a.startswith("syn::")


def _names_are_variants(left: str, right: str) -> bool:
    """Spelling variant, parenthetical alias, stereo marker, or abbreviation (whole name or word by word: "GSH synthetase")."""
    for a in _alias_forms(left):
        for b in _alias_forms(right):
            if _compact(a) == _compact(b):
                return True
            if _is_abbreviation_of(a, b) or _is_abbreviation_of(b, a):
                return True
            if _shares_synonym_token(a, b):
                return True
            wa, wb = re.split(r"[\s-]+", a), re.split(r"[\s-]+", b)
            if len(wa) == len(wb) > 1 and all(
                _compact(x) == _compact(y)
                or _is_abbreviation_of(x, y)
                or _is_abbreviation_of(y, x)
                or _shares_synonym_token(x, y)
                for x, y in zip(wa, wb)
            ):
                return True
    return False


_ALIAS_CUE_RE = re.compile(
    r"\b(?:also (?:called|known as|referred to as)|referred to as|formerly|previously|re-?designated|synonym|aka|same (?:protein|molecule|compound))\b",
    re.IGNORECASE,
)


def _evidence_declares_alias(left: str, right: str, evidence: str) -> bool:
    """The interaction's own quote names one side in a parenthesis after the other ("menaquinone (MK, vitamin K2)"), or names both
    next to an explicit alias cue ("paraxanthine also known as 1,7-dimethylxanthine")."""
    text = str(evidence or "")
    lk, rk = _compact(left), _compact(right)
    if not (lk and rk and text):
        return False
    for match in _PAREN_RE.finditer(text):
        group = _compact(match.group(1))
        before = _compact(text[max(0, match.start() - 120) : match.start()])
        items = {_compact(part) for part in re.split(r"[,;]", match.group(1))}
        if lk in items and rk in items:
            return True
        for named, other in ((lk, rk), (rk, lk)):
            if other in group and named in before:
                return True
    flat = _compact(text)
    if lk not in flat or rk not in flat:
        return False
    # an explicit alias cue, or a quote that is just a definition ("AOH: Artemisinol")
    return bool(_ALIAS_CUE_RE.search(text) or re.fullmatch(r"\s*[^:=]{1,40}[:=][^:=]{1,80}", text))


def _shared_database_id(left_row: Any, right_row: Any) -> bool:
    """Two entity rows carry the same value for the same identifier field (ChEBI, KEGG, HMDB, UniProt, ...)."""
    if not isinstance(left_row, dict) or not isinstance(right_row, dict):
        return False

    def _ids(row: Dict[str, Any]) -> Set[Tuple[str, str]]:
        found: Set[Tuple[str, str]] = set()
        for fields, mapped_keys in _BUCKET_IDENTITY_FIELDS.values():
            for field in fields:
                if field != "pathwhiz_id":
                    found.add((field.removesuffix("_id"), str(row.get(field) or "").strip().casefold()))
            mapped = row.get("mapped_ids")
            for field in mapped_keys if isinstance(mapped, dict) else ():
                found.add((field.removesuffix("_id"), str(mapped.get(field) or "").strip().casefold()))
        return {pair for pair in found if pair[1] and pair[1] not in {"none", "0"}}

    return bool(_ids(left_row) & _ids(right_row))


def _opposite_sides_of_one_reaction(payload: Dict[str, Any], left: str, right: str) -> bool:
    """Folding the two names would turn a reaction into "X -> X" (the item-56 failure: spermidine -> N1-acetylspermidine)."""
    lk, rk = _normalize(left), _normalize(right)
    for reaction in _safe_list(_safe_dict(payload.get("processes")).get("reactions")):
        if not isinstance(reaction, dict):
            continue
        sides = []
        for side in ("inputs", "outputs"):
            sides.append({_normalize(part) for tok in _safe_list(reaction.get(side)) if isinstance(tok, str) for part in _token_parts_for_aliasing(tok)})
        if (lk in sides[0] and rk in sides[1]) or (rk in sides[0] and lk in sides[1]):
            return True
    return False


def _same_as_verdict(payload: Dict[str, Any], left: str, right: str, evidence: Any) -> Tuple[bool, str]:
    """(apply the union?, why). A SAME_AS is applied when the names are provably one molecule (same name, shared database id,
    spelling/abbreviation/stereo variant, the project's synonym index, the paper's own alias quote). When nothing proves it, it is
    still applied (the old behaviour, so an unprovable real synonym such as BH4 is not lost) unless the payload argues against it:
    the two sit on opposite sides of one reaction, or one name is the other plus a substituent ("N1-acetylspermidine")."""
    if _normalize(left) == _normalize(right):
        return True, "same_name"
    rows: Dict[str, Any] = {}
    for bucket in _entity_lists(payload):
        for row in bucket:
            if isinstance(row, dict):
                rows.setdefault(_normalize(str(row.get("name", ""))), row)
    if _shared_database_id(rows.get(_normalize(left)), rows.get(_normalize(right))):
        return True, "shared_database_id"
    if _names_are_variants(left, right):
        return True, "name_variant"
    alias_a, alias_b = BIOCHEMICAL_ALIAS_MAP.get(left.strip().casefold()), BIOCHEMICAL_ALIAS_MAP.get(right.strip().casefold())
    if alias_a and alias_a == alias_b:
        return True, "biochemical_alias_map"
    if _evidence_declares_alias(left, right, evidence):
        return True, "evidence_alias"
    if _opposite_sides_of_one_reaction(payload, left, right):
        return False, "opposite_sides_of_one_reaction"
    lc, rc = sorted((_compact(left), _compact(right)), key=len)
    if len(lc) >= 4 and lc in rc:
        return False, "one_name_contains_the_other"
    return True, "unverified"


def canonicalize_same_as_aliases(
    payload: Dict[str, Any],
    *,
    report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    rep = report if isinstance(report, dict) else _new_report()
    summary = _safe_dict(rep.setdefault("summary", {}))
    summary.setdefault("n_same_as_groups", 0)
    summary.setdefault("n_aliases_rewritten", 0)
    summary.setdefault("n_entities_deduped", 0)
    summary.setdefault("n_single_protein_complexes_removed", 0)
    summary.setdefault("alias_example_mappings", [])

    compounds, proteins, complexes = _entity_lists(payload)
    processes = _safe_dict(payload.setdefault("processes", {}))
    reactions = _safe_list(processes.get("reactions"))
    transports = _safe_list(processes.get("transports"))
    if not isinstance(processes.get("interactions"), list):
        processes["interactions"] = []
    interactions = _safe_list(processes.get("interactions"))
    element_locations = _safe_dict(payload.setdefault("element_locations", {}))
    if not isinstance(element_locations.get("compound_locations"), list):
        element_locations["compound_locations"] = []
    if not isinstance(element_locations.get("protein_locations"), list):
        element_locations["protein_locations"] = []

    alias_display: Dict[str, str] = {}
    enzyme_ref_freq: Dict[str, int] = {}
    io_ref_freq: Dict[str, int] = {}
    entity_registry_norms: Set[str] = set()
    single_complex_map: Dict[str, str] = {}

    def _remember_display(name: str) -> None:
        cname = _canonical(name)
        norm = _normalize(cname)
        if not norm:
            return
        if norm not in alias_display:
            alias_display[norm] = cname

    def _bump(counter: Dict[str, int], name: str) -> None:
        cname = _canonical(name)
        norm = _normalize(cname)
        if not norm:
            return
        counter[norm] = counter.get(norm, 0) + 1
        _remember_display(cname)

    # Preserve single-protein complexes: reaction enzymes are represented as
    # complexes even when the complex has one protein component.
    kept_complexes: List[Dict[str, Any]] = []
    for idx, row in enumerate(complexes):
        if not isinstance(row, dict):
            continue
        complex_name = _canonical(str(row.get("name", "")))
        components = _rewrite_component_rows(_safe_list(row.get("components")), _canonical)
        if not components and complex_name and ":" not in complex_name:
            components = [complex_name]
        component_names = [_component_name_from_row(component) for component in components]
        if len(component_names) == 1 and not _is_known_complex_name(component_names[0], payload):
            _ensure_protein(component_names[0], payload, rep)
        row["name"] = complex_name
        if components:
            row["components"] = components
        kept_complexes.append(row)
    complexes[:] = kept_complexes

    # Gather registry names.
    for rows in [proteins, compounds, complexes]:
        for row in rows:
            if not isinstance(row, dict):
                continue
            name = _canonical(str(row.get("name", "")))
            norm = _normalize(name)
            if not norm:
                continue
            entity_registry_norms.add(norm)
            _remember_display(name)
            if rows is complexes:
                for comp in _safe_list(row.get("components")):
                    comp_name = _component_name_from_row(comp)
                    comp_norm = _normalize(comp_name)
                    if comp_norm:
                        entity_registry_norms.add(comp_norm)
                        _remember_display(comp_name)

    # Gather reaction references for canonical-selection priority.
    for reaction in reactions:
        if not isinstance(reaction, dict):
            continue
        for side in ["inputs", "outputs"]:
            for token in _safe_list(reaction.get(side)):
                if not isinstance(token, str):
                    continue
                for part in _token_parts_for_aliasing(token):
                    _bump(io_ref_freq, part)
        for key in ["enzymes", "modifiers"]:
            for row in _safe_list(reaction.get(key)):
                actor_name = _actor_name_from_row(row)
                if actor_name:
                    _bump(enzyme_ref_freq, actor_name)
        for field in ["enzyme", "modifier", "protein", "protein_name", "protein_complex"]:
            value = reaction.get(field)
            if isinstance(value, str):
                _bump(enzyme_ref_freq, value)

    # Build SAME_AS equivalence classes from interactions.
    uf = _AliasUnionFind()
    skipped_same_as: Set[int] = set()
    for idx, row in enumerate(interactions):
        if not isinstance(row, dict):
            continue
        if not _is_same_as_relationship(str(row.get("relationship", ""))):
            continue
        left = _canonical(str(row.get("entity_1", "")))
        right = _canonical(str(row.get("entity_2", "")))
        if not left or not right:
            continue
        apply_union, why = _same_as_verdict(payload, left, right, row.get("evidence"))
        if not apply_union:
            rep["actions"].append(
                {
                    "type": "same_as_skipped_different_molecules",
                    "json_pointer": f"/processes/interactions/{idx}",
                    "entity_1": left,
                    "entity_2": right,
                    "reason": why,
                }
            )
            skipped_same_as.add(idx)
            continue
        uf.add(left)
        uf.add(right)
        uf.union(left, right)
        _remember_display(left)
        _remember_display(right)
        rep["actions"].append(
            {
                "type": "same_as_edge_registered",
                "json_pointer": f"/processes/interactions/{idx}",
                "entity_1": left,
                "entity_2": right,
            }
        )

    groups = [group for group in uf.groups().values() if len(group) >= 2]
    groups.sort(key=lambda group: tuple(sorted(group)))
    summary["n_same_as_groups"] = int(summary.get("n_same_as_groups", 0)) + len(groups)

    alias_map: Dict[str, str] = {}
    example_mappings: List[Dict[str, str]] = []

    def _candidate_rank(norm: str) -> Tuple[int, int, str, str]:
        display = alias_display.get(norm, norm)
        if norm in enzyme_ref_freq:
            return (0, -int(enzyme_ref_freq.get(norm, 0)), _normalize(display), display)
        if norm in io_ref_freq:
            return (1, -int(io_ref_freq.get(norm, 0)), _normalize(display), display)
        if norm in entity_registry_norms:
            return (2, 0, _normalize(display), display)
        return (3, 0, _normalize(display), display)

    for group in groups:
        candidates = sorted(group)
        canonical_norm = sorted(candidates, key=_candidate_rank)[0]
        canonical_name = alias_display.get(canonical_norm, canonical_norm)
        for norm in candidates:
            alias_map[norm] = canonical_name
            alias_name = alias_display.get(norm, norm)
            if _normalize(alias_name) != _normalize(canonical_name) and len(example_mappings) < 10:
                example_mappings.append({"alias": alias_name, "canonical": canonical_name})

    for norm, target in single_complex_map.items():
        alias_map[norm] = target
        if len(example_mappings) < 10:
            alias_name = alias_display.get(norm, norm)
            if _normalize(alias_name) != _normalize(target):
                example_mappings.append({"alias": alias_name, "canonical": target})

    def _resolve_alias_target(norm: str) -> str:
        current_norm = _normalize(norm)
        if not current_norm:
            return ""
        seen: Set[str] = set()
        current_name = alias_map.get(current_norm, alias_display.get(current_norm, current_norm))
        while True:
            next_norm = _normalize(current_name)
            if not next_norm or next_norm in seen:
                break
            seen.add(next_norm)
            next_name = alias_map.get(next_norm)
            if not next_name:
                break
            current_name = next_name
        return _canonical(current_name)

    resolved_alias_map: Dict[str, str] = {}
    for norm in sorted(alias_map.keys()):
        target = _resolve_alias_target(norm)
        if target:
            resolved_alias_map[norm] = target

    rewrite_count = 0

    def _rewrite_name(name: str) -> str:
        nonlocal rewrite_count
        cname = _canonical(name)
        norm = _normalize(cname)
        if not norm:
            return ""
        target = resolved_alias_map.get(norm)
        if not target:
            return cname
        if _canonical(target) != cname:
            rewrite_count += 1
            rep["actions"].append(
                {
                    "type": "alias_rewrite",
                    "from": cname,
                    "to": target,
                }
            )
        return _canonical(target)

    def _rewrite_token(token: str) -> str:
        text = _canonical(token)
        if not text:
            return ""
        parts = _complex_components(text, payload=payload)
        if parts:
            rewritten = _dedupe_preserve(
                [
                    rewritten_part
                    for rewritten_part in [_rewrite_name(part) for part in parts]
                    if rewritten_part
                ]
            )
            return ":".join(rewritten)
        if _has_plus_token(text):
            parts = _split_composite(text)
            rewritten = _dedupe_preserve(
                [
                    rewritten_part
                    for rewritten_part in [_rewrite_name(part) for part in parts]
                    if rewritten_part
                ]
            )
            return " + ".join(rewritten)
        return _rewrite_name(text)

    def _rewrite_actor_rows(rows: List[Any]) -> List[Any]:
        out: List[Any] = []
        for row in rows:
            if isinstance(row, str):
                out.append(_rewrite_name(row))
                continue
            if not isinstance(row, dict):
                continue
            updated = dict(row)
            for field in ["entity", "protein", "protein_name", "protein_complex", "enzyme", "modifier", "name"]:
                if isinstance(updated.get(field), str):
                    updated[field] = _rewrite_token(str(updated.get(field)))
            out.append(updated)
        return out

    # Rewrite entity lists.
    for rows in [proteins, compounds]:
        for row in rows:
            if not isinstance(row, dict):
                continue
            row["name"] = _rewrite_name(str(row.get("name", "")))
    rewritten_complexes: List[Dict[str, Any]] = []
    for row in complexes:
        if not isinstance(row, dict):
            continue
        updated = dict(row)
        updated["name"] = _rewrite_token(str(updated.get("name", "")))
        comps = _safe_list(updated.get("components"))
        updated["components"] = _rewrite_component_rows(comps, _rewrite_name)
        component_names = [_component_name_from_row(component) for component in updated["components"]]
        if len(component_names) == 1 and not _is_known_complex_name(component_names[0], payload):
            _ensure_protein(component_names[0], payload, rep)
        rewritten_complexes.append(updated)
    complexes[:] = rewritten_complexes

    # Rewrite process references.
    for ridx, reaction in enumerate(reactions):
        if not isinstance(reaction, dict):
            continue
        for side in ["inputs", "outputs"]:
            rewritten = []
            for token in _safe_list(reaction.get(side)):
                if not isinstance(token, str):
                    continue
                value = _rewrite_token(token)
                if value:
                    rewritten.append(value)
            reaction[side] = _dedupe_preserve(rewritten)
        for key in ["enzymes", "modifiers"]:
            rows = _safe_list(reaction.get(key))
            if not isinstance(reaction.get(key), list):
                reaction[key] = rows
            reaction[key] = _rewrite_actor_rows(rows)
        for field in ["enzyme", "modifier", "protein", "protein_name", "protein_complex"]:
            if isinstance(reaction.get(field), str):
                reaction[field] = _rewrite_token(str(reaction.get(field)))
        for eidx, row in enumerate(_safe_list(reaction.get("elements_with_states"))):
            if not isinstance(row, dict):
                continue
            if isinstance(row.get("element"), str):
                row["element"] = _rewrite_token(str(row.get("element")))
                rep["actions"].append(
                    {
                        "type": "elements_with_states_element_rewritten",
                        "json_pointer": f"/processes/reactions/{ridx}/elements_with_states/{eidx}/element",
                        "value": row["element"],
                    }
                )

    for tidx, transport in enumerate(transports):
        if not isinstance(transport, dict):
            continue
        if isinstance(transport.get("cargo"), str):
            transport["cargo"] = _rewrite_token(str(transport.get("cargo")))
        if isinstance(transport.get("cargo_complex"), str):
            transport["cargo_complex"] = _rewrite_token(str(transport.get("cargo_complex")))
        rows = _safe_list(transport.get("transporters"))
        if not isinstance(transport.get("transporters"), list):
            transport["transporters"] = rows
        transport["transporters"] = _rewrite_actor_rows(rows)
        for eidx, row in enumerate(_safe_list(transport.get("elements_with_states"))):
            if not isinstance(row, dict):
                continue
            if isinstance(row.get("element"), str):
                row["element"] = _rewrite_token(str(row.get("element")))
                rep["actions"].append(
                    {
                        "type": "elements_with_states_element_rewritten",
                        "json_pointer": f"/processes/transports/{tidx}/elements_with_states/{eidx}/element",
                        "value": row["element"],
                    }
                )

    # Rewrite interactions (including SAME_AS pointers).
    rewritten_interactions: List[Dict[str, Any]] = []
    seen_interaction_keys: Set[Tuple[str, str, str]] = set()
    for idx, row in enumerate(interactions):
        if not isinstance(row, dict):
            continue
        if idx in skipped_same_as:
            continue  # recorded as same_as_skipped_different_molecules; not two names for one molecule
        updated = dict(row)
        if isinstance(updated.get("entity_1"), str):
            updated["entity_1"] = _rewrite_token(str(updated.get("entity_1")))
        if isinstance(updated.get("entity_2"), str):
            updated["entity_2"] = _rewrite_token(str(updated.get("entity_2")))
        if _is_same_as_relationship(str(updated.get("relationship", ""))) and _normalize(
            str(updated.get("entity_1", ""))
        ) == _normalize(str(updated.get("entity_2", ""))):
            # Both sides resolved to the same canonical name (e.g. a same-as
            # declaration whose two forms both aliased to one registry entry,
            # or a degenerate self-referential declaration to begin with).
            # There is no remaining alias information to carry forward.
            rep["actions"].append(
                {
                    "type": "same_as_interaction_resolved_to_noop",
                    "json_pointer": f"/processes/interactions/{idx}",
                }
            )
            continue
        key = (
            _normalize(str(updated.get("relationship", ""))),
            _normalize(str(updated.get("entity_1", ""))),
            _normalize(str(updated.get("entity_2", ""))),
        )
        if key in seen_interaction_keys:
            rep["actions"].append(
                {
                    "type": "interaction_deduped_after_alias_rewrite",
                    "json_pointer": f"/processes/interactions/{idx}",
                }
            )
            continue
        seen_interaction_keys.add(key)
        rewritten_interactions.append(updated)
    processes["interactions"] = rewritten_interactions

    # Rewrite element-location references.
    compound_locations = _safe_list(element_locations.get("compound_locations"))
    protein_locations = _safe_list(element_locations.get("protein_locations"))
    for row in compound_locations:
        if isinstance(row, dict) and isinstance(row.get("compound"), str):
            row["compound"] = _rewrite_token(str(row.get("compound")))
    for row in protein_locations:
        if isinstance(row, dict) and isinstance(row.get("protein"), str):
            row["protein"] = _rewrite_token(str(row.get("protein")))
    element_locations["compound_locations"] = _dedupe_location_rows(compound_locations, key_name="compound")
    element_locations["protein_locations"] = _dedupe_location_rows(protein_locations, key_name="protein")

    # Ensure every enzyme actor has a concrete registry entry.
    for reaction in reactions:
        if not isinstance(reaction, dict):
            continue
        for key in ["enzymes", "modifiers"]:
            for row in _safe_list(reaction.get(key)):
                actor_name = _actor_name_from_row(row)
                if not actor_name:
                    continue
                if ":" in actor_name:
                    continue
                if _find_entity_row(complexes, actor_name) is not None:
                    continue
                _ensure_protein(actor_name, payload, rep)

    # Final entity dedupe pass.
    pre_dedupe_count = len(compounds) + len(proteins) + len(complexes)
    _dedupe_named_rows(compounds)
    _dedupe_named_rows(proteins)
    _dedupe_named_rows(complexes)
    post_dedupe_count = len(compounds) + len(proteins) + len(complexes)
    summary["n_entities_deduped"] = int(summary.get("n_entities_deduped", 0)) + max(0, pre_dedupe_count - post_dedupe_count)
    summary["n_aliases_rewritten"] = int(summary.get("n_aliases_rewritten", 0)) + rewrite_count
    summary["alias_example_mappings"] = example_mappings[:10]
    return payload


def normalize_process_actor_schema(payload: Dict[str, Any], *, report: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    rep = report if isinstance(report, dict) else _new_report()
    summary = _safe_dict(rep.setdefault("summary", {}))
    summary.setdefault("modifier_refs_canonicalized", 0)
    summary.setdefault("modifier_refs_dropped", 0)
    summary.setdefault("non_protein_catalysts_dropped", 0)
    rep.setdefault("actions", [])
    allowed_enzyme_entity_types = {"protein", "protein_complex"}
    dropped_enzyme_entity_types = {"compound", "cofactor", "ion", "small_molecule", "metabolite"}
    enzyme_export_roles = {"", "catalyst", "enzyme", "activator", "inhibitor"}
    entities = _safe_dict(payload.get("entities"))
    protein_rows = _safe_list(entities.get("proteins"))
    complex_rows = _safe_list(entities.get("protein_complexes"))
    compound_rows = _safe_list(entities.get("compounds"))
    protein_by_norm = {
        _normalize(_canonical(str(row.get("name", "")))): _canonical(str(row.get("name", "")))
        for row in protein_rows
        if isinstance(row, dict) and _canonical(str(row.get("name", "")))
    }
    complex_by_norm = {
        _normalize(_canonical_complex_name(str(row.get("name", "")))): _canonical_complex_name(str(row.get("name", "")))
        for row in complex_rows
        if isinstance(row, dict) and _canonical_complex_name(str(row.get("name", "")))
    }
    compound_by_norm = {
        _normalize(_canonical(str(row.get("name", "")))): _canonical(str(row.get("name", "")))
        for row in compound_rows
        if isinstance(row, dict) and _canonical(str(row.get("name", "")))
    }
    reactions, transports = _process_lists(payload)

    def _resolve_actor_name(raw_value: str) -> Optional[Tuple[str, str]]:
        raw = _canonical(raw_value)
        if not raw:
            return None
        candidates = [raw, canonicalize_modifier_name(raw), _canonical_complex_name(raw)]
        deduped_candidates = _dedupe_preserve([c for c in candidates if _canonical(c)])
        for candidate in deduped_candidates:
            norm = _normalize(_canonical_complex_name(candidate))
            if norm in complex_by_norm:
                return "protein_complex", complex_by_norm[norm]
            if norm in protein_by_norm:
                return "protein", protein_by_norm[norm]
            if norm in compound_by_norm:
                return "compound", compound_by_norm[norm]
        return None

    def _record_non_protein_catalyst_drop(
        pointer: str, name: str, entity_type: str, role: str, source_field: str
    ) -> bool:
        """Record a non-protein catalyst; return True when it must be dropped.

        PathWhiz can only carry a protein or protein_complex as a reaction
        enzyme, so strict mode deletes cofactors and metal ions that a paper
        asserted as catalytic. That is a limit of the importer, not a biological
        judgement, so research mode keeps the actor and flags it instead. This
        is the single decision point for all five drop sites below.
        """

        if _research_mode(rep):
            _note_research_relaxation(
                rep,
                action="non_protein_catalyst_kept",
                pointer=pointer,
                name=name,
                entity_type=entity_type,
                role=role or "catalyst",
                source_field=source_field,
                reason="non-protein catalyst; strict mode drops it for the importer",
            )
            return False
        summary["non_protein_catalysts_dropped"] += 1
        summary["modifier_refs_dropped"] += 1
        rep["actions"].append(
            {
                "type": "non_protein_catalyst_dropped",
                "json_pointer": pointer,
                "name": name,
                "entity_type": entity_type,
                "role": role or "catalyst",
                "source_field": source_field,
            }
        )
        return True

    def _rewrite_actor_rows(rows: List[Any], pointer_prefix: str, *, drop_unknown: bool = True) -> List[Dict[str, Any]]:
        kept: List[Dict[str, Any]] = []
        for idx, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            pointer = f"{pointer_prefix}/{idx}"
            source_field = ""
            raw_name = ""
            for field in ["entity", "protein", "protein_complex", "name"]:
                candidate = _canonical(str(row.get(field, "")))
                if candidate:
                    source_field = field
                    raw_name = candidate
                    break
            if not raw_name:
                if not drop_unknown:
                    kept.append(row)
                continue

            explicit_entity_type = _canonical(str(row.get("entity_type") or row.get("type") or "")).casefold()
            role = _canonical(str(row.get("role", ""))).casefold()
            if (
                explicit_entity_type in dropped_enzyme_entity_types
                and (pointer_prefix.endswith("/enzymes") or role in enzyme_export_roles)
            ):
                if _record_non_protein_catalyst_drop(
                    pointer, raw_name, explicit_entity_type, role, source_field
                ):
                    continue
                kept.append(row)
                continue

            resolved = _resolve_actor_name(raw_name)
            if resolved is None:
                if drop_unknown and _research_mode(rep):
                    # An actor whose name did not normalize to a declared entity
                    # is exactly the ungrounded catalyst a reviewer must see.
                    # Dropping it destroys the provenance link; keep and flag.
                    _note_research_relaxation(
                        rep,
                        action="unknown_actor_kept",
                        pointer=pointer,
                        name=raw_name,
                        source_field=source_field,
                        reason="actor resolves to no declared entity; strict mode drops it",
                    )
                    kept.append(row)
                    continue
                if drop_unknown:
                    summary["modifier_refs_dropped"] += 1
                    rep["actions"].append(
                        {
                            "type": "schema_drift_drop_unknown_actor",
                            "json_pointer": pointer,
                            "name": raw_name,
                            "source_field": source_field,
                        }
                    )
                    continue
                kept.append(row)
                continue

            entity_type, canonical_name = resolved
            updated = dict(row)
            for field in ["protein", "protein_complex", "name", "protein_name"]:
                updated.pop(field, None)
            updated["entity"] = canonical_name
            updated["entity_type"] = entity_type
            # Keep the legacy typed key during migration for downstream SBML
            # consumers that have not yet switched to the canonical fields.
            if entity_type in {"protein", "protein_complex"}:
                updated[entity_type] = canonical_name
            if source_field != "entity" or _normalize(raw_name) != _normalize(canonical_name):
                summary["modifier_refs_canonicalized"] += 1
                rep["actions"].append(
                    {
                        "type": "schema_drift_actor_canonicalized",
                        "json_pointer": pointer,
                        "from_field": source_field,
                        "to_field": "entity",
                        "from_name": raw_name,
                        "to_name": canonical_name,
                    }
                )
            kept.append(updated)
        return kept

    for ridx, reaction in enumerate(reactions):
        if not isinstance(reaction, dict):
            continue
        for key in ["enzymes", "modifiers"]:
            rows = _safe_list(reaction.get(key))
            if not isinstance(reaction.get(key), list):
                reaction[key] = rows
            reaction[key] = _rewrite_actor_rows(rows, f"/processes/reactions/{ridx}/{key}")

    # Post-process: normalise modifiers[] to entity/entity_type schema and migrate legacy enzymes[].
    for ridx, reaction in enumerate(reactions):
        if not isinstance(reaction, dict):
            continue
        # 1. Ensure modifiers[] rows use entity/entity_type schema.
        new_modifiers: List[Dict[str, Any]] = []
        for midx, mod in enumerate(_safe_list(reaction.get("modifiers"))):
            if not isinstance(mod, dict):
                continue
            updated_mod = dict(mod)
            if not updated_mod.get("entity"):
                # Migrate from old protein/protein_complex/name key to entity/entity_type.
                for old_key, old_type in [("protein_complex", "protein_complex"), ("protein", "protein"), ("name", "protein")]:
                    val = _canonical(str(updated_mod.get(old_key, "")))
                    if val:
                        updated_mod["entity"] = val
                        updated_mod.setdefault("entity_type", old_type)
                        updated_mod.pop(old_key, None)
                        break
            if not updated_mod.get("entity_type") and updated_mod.get("entity"):
                updated_mod["entity_type"] = "protein"
            for old_key in ["protein", "protein_complex", "name", "protein_name"]:
                updated_mod.pop(old_key, None)
            updated_mod.setdefault("role", "catalyst")
            entity_type = _canonical(str(updated_mod.get("entity_type", ""))).casefold()
            role = _canonical(str(updated_mod.get("role", "catalyst"))).casefold() or "catalyst"
            if entity_type in dropped_enzyme_entity_types and role in enzyme_export_roles:
                if _record_non_protein_catalyst_drop(
                    f"/processes/reactions/{ridx}/modifiers/{midx}",
                    _canonical(str(updated_mod.get("entity", ""))),
                    entity_type,
                    role,
                    "entity",
                ):
                    continue
            if updated_mod.get("entity"):
                new_modifiers.append(updated_mod)
        reaction["modifiers"] = new_modifiers

        # 1b. Correct entity_type when entity name matches a known protein_complex
        #     (covers cases where the LLM used entity_type="protein" for a complex).
        for mod in reaction["modifiers"]:
            if not isinstance(mod, dict):
                continue
            entity = _canonical(str(mod.get("entity", "")))
            if not entity or mod.get("entity_type") != "protein":
                continue
            norm = _normalize(_canonical_complex_name(entity))
            if norm in complex_by_norm:
                mod["entity_type"] = "protein_complex"
                mod["entity"] = complex_by_norm[norm]
                mod.pop("protein_complex", None)

        # 1c. Migrate enzymes[] rows to entity/entity_type schema (mirrors modifier migration above).
        new_enzymes: List[Dict[str, Any]] = []
        for eidx, enz in enumerate(_safe_list(reaction.get("enzymes"))):
            if not isinstance(enz, dict):
                continue
            updated_enz = dict(enz)
            if not updated_enz.get("entity"):
                # Migrate from old protein_complex/protein/name key to entity/entity_type.
                for old_key, old_type in [("protein_complex", "protein_complex"), ("protein", "protein"), ("name", "protein")]:
                    val = _canonical(str(updated_enz.get(old_key, "")))
                    if val:
                        updated_enz["entity"] = val
                        updated_enz.setdefault("entity_type", old_type)
                        updated_enz.pop(old_key, None)
                        break
            if not updated_enz.get("entity_type") and updated_enz.get("entity"):
                updated_enz["entity_type"] = "protein"
            for old_key in ["protein", "protein_complex", "name", "protein_name"]:
                updated_enz.pop(old_key, None)
            updated_enz.setdefault("role", "catalyst")
            entity_type = _canonical(str(updated_enz.get("entity_type", ""))).casefold()
            role = _canonical(str(updated_enz.get("role", "catalyst"))).casefold() or "catalyst"
            if entity_type in dropped_enzyme_entity_types and role in enzyme_export_roles:
                if _record_non_protein_catalyst_drop(
                    f"/processes/reactions/{ridx}/enzymes/{eidx}",
                    _canonical(str(updated_enz.get("entity", ""))),
                    entity_type,
                    role,
                    "entity",
                ):
                    continue
            if updated_enz.get("entity"):
                new_enzymes.append(updated_enz)
        reaction["enzymes"] = new_enzymes

        # 2. Migrate legacy enzymes[] → modifiers[] with role: "catalyst".
        enzyme_rows = _safe_list(reaction.get("enzymes"))
        if enzyme_rows:
            existing_modifier_norms: Set[str] = {
                _normalize(_canonical(str(m.get("entity", ""))))
                for m in reaction["modifiers"]
                if isinstance(m, dict) and _canonical(str(m.get("entity", "")))
            }
            for enz in enzyme_rows:
                if not isinstance(enz, dict):
                    continue
                ename = ""
                etype = "protein"
                for k, t in [("entity", None), ("protein_complex", "protein_complex"), ("protein", "protein"), ("name", "protein")]:
                    v = _canonical(str(enz.get(k, "")))
                    if v:
                        ename = v
                        if k == "entity":
                            etype = _canonical(str(enz.get("entity_type") or "protein")).casefold()
                        elif t:
                            etype = t
                        break
                if not ename or _normalize(ename) in existing_modifier_norms:
                    continue
                if etype not in allowed_enzyme_entity_types:
                    if _record_non_protein_catalyst_drop(
                        f"/processes/reactions/{ridx}/enzymes",
                        ename,
                        etype,
                        str(enz.get("role") or "catalyst"),
                        "entity",
                    ):
                        continue
                reaction["modifiers"].append({
                    "entity": ename,
                    "entity_type": etype,
                    "role": str(enz.get("role") or "catalyst"),
                    "evidence": _canonical(str(enz.get("evidence", ""))),
                    "confidence": float(enz.get("confidence", 1.0)),
                    "provenance": str(enz.get("provenance") or "extracted"),
                })
                existing_modifier_norms.add(_normalize(ename))
                summary["modifier_refs_canonicalized"] += 1
        # Rebuild enzymes[] from modifiers[] (role=catalyst only) using entity/entity_type schema.
        # The canonical representation remains modifiers[]; enzymes[] is kept in sync as a view.
        canonical_enzymes: List[Dict[str, Any]] = []
        seen_enzyme_norms: Set[Tuple[str, str]] = set()
        for mod in reaction["modifiers"]:
            if not isinstance(mod, dict):
                continue
            role = _canonical(str(mod.get("role", "catalyst"))).casefold() or "catalyst"
            if role != "catalyst":
                continue
            entity = _canonical(str(mod.get("entity", "")))
            if not entity:
                continue
            entity_type = _canonical(str(mod.get("entity_type", "protein"))).casefold() or "protein"
            if entity_type not in allowed_enzyme_entity_types:
                if entity_type not in dropped_enzyme_entity_types:
                    continue
                if _record_non_protein_catalyst_drop(
                    f"/processes/reactions/{ridx}/modifiers",
                    entity,
                    entity_type,
                    role,
                    "entity",
                ):
                    continue
                # Research mode: the catalyst stays in the enzymes view with its
                # real entity_type, so the reviewer sees what the paper actually
                # claimed rather than a silently shortened list.
            key = (entity_type, _normalize(entity))
            if key in seen_enzyme_norms:
                continue
            seen_enzyme_norms.add(key)
            canonical_row: Dict[str, Any] = {
                "entity": entity,
                "entity_type": entity_type,
                "role": "catalyst",
                "confidence": mod.get("confidence", 1.0),
                "provenance": mod.get("provenance", "extracted"),
            }
            evidence = _canonical(str(mod.get("evidence", "")))
            if evidence:
                canonical_row["evidence"] = evidence
            canonical_enzymes.append(canonical_row)
        if canonical_enzymes or "enzymes" in reaction:
            reaction["enzymes"] = canonical_enzymes

    for tidx, transport in enumerate(transports):
        if not isinstance(transport, dict):
            continue
        rows = _safe_list(transport.get("transporters"))
        if not isinstance(transport.get("transporters"), list):
            transport["transporters"] = rows
        transport["transporters"] = _rewrite_actor_rows(rows, f"/processes/transports/{tidx}/transporters")

    processes = _safe_dict(payload.get("processes"))
    for iidx, interaction in enumerate(_safe_list(processes.get("interactions"))):
        if not isinstance(interaction, dict):
            continue
        rows = _safe_list(interaction.get("participants"))
        if "participants" in interaction:
            interaction["participants"] = _rewrite_actor_rows(
                rows,
                f"/processes/interactions/{iidx}/participants",
                drop_unknown=False,
            )
    return payload


def _declared_side_state(row: Dict[str, Any], side: str, states: Sequence[Any]) -> str:
    """State the row itself declares for one side of a transport, else ``""``.

    A transport row lists its per-side states in ``elements_with_states``
    (``side`` = ``left``/``right``). When the row-level ``from``/``to`` field is
    empty, that declared state is the stated one; the single ``__auto_state__``
    placeholder would put BOTH sides in the same state. Used only if every
    declaration for the side names the same state and that state exists in
    ``biological_states``; nothing is inferred from prose.
    """

    names = set()
    for ews in _safe_list(row.get("elements_with_states")):
        if isinstance(ews, dict) and str(ews.get("side", "")).strip().lower() == side:
            name = _normalize(str(ews.get("biological_state", "")))  # same key as the lookup below: "Cytosol" and "cytosol" agree
            if name:
                names.add(name)
    if len(names) != 1:
        return ""
    found = _find_entity_row(states, next(iter(names)))
    return found["name"] if found else ""


def ensure_autostates(payload: Dict[str, Any], *, report: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    rep = report if isinstance(report, dict) else _new_report()
    auto_state_name = "__auto_state__"
    auto_location_name = "cell"

    if not isinstance(payload.get("entities"), dict):
        payload["entities"] = {}
    entities = _safe_dict(payload.get("entities"))
    if not isinstance(entities.get("subcellular_locations"), list):
        entities["subcellular_locations"] = []
    subcellular_locations = _safe_list(entities.get("subcellular_locations"))
    if _find_entity_row(subcellular_locations, auto_location_name) is None:
        subcellular_locations.append({"name": auto_location_name})
    auto_species_name = _select_default_species_name(entities)

    if not isinstance(payload.get("biological_states"), list):
        payload["biological_states"] = []
    biological_states = _safe_list(payload.get("biological_states"))
    auto_state = None
    for row in biological_states:
        if not isinstance(row, dict) or not isinstance(row.get("name"), str):
            continue
        if _normalize(row["name"]) == _normalize(auto_state_name):
            auto_state = row
            break
    if auto_state is None:
        auto_state = {"name": auto_state_name, "subcellular_location": auto_location_name}
        if auto_species_name:
            auto_state["species"] = auto_species_name
        biological_states.append(auto_state)
        rep["summary"]["n_autostate_created"] += 1
    else:
        if not _canonical(str(auto_state.get("subcellular_location", ""))):
            auto_state["subcellular_location"] = auto_location_name
        if auto_species_name and not _canonical(str(auto_state.get("species") or auto_state.get("organism") or "")):
            auto_state["species"] = auto_species_name

    if auto_species_name:
        for row in biological_states:
            if not isinstance(row, dict):
                continue
            if not _canonical(str(row.get("species") or row.get("organism") or "")):
                row["species"] = auto_species_name

    element_locations = _safe_dict(payload.setdefault("element_locations", {}))
    for list_key in ["compound_locations", "protein_locations"]:
        rows = _safe_list(element_locations.get(list_key))
        for row in rows:
            if not isinstance(row, dict):
                continue
            state = _canonical(str(row.get("biological_state", "")))
            if state:
                continue
            row["biological_state"] = auto_state_name
            rep["summary"]["n_entities_assigned_to_autostate"] += 1

    _, transports = _process_lists(payload)
    for row in transports:
        if not isinstance(row, dict):
            continue
        from_state = _canonical(str(row.get("from_biological_state", "")))
        to_state = _canonical(str(row.get("to_biological_state", "")))
        # A declared state is used only if it differs from what the other side ends up with; equal sides would be a new
        # left == right transport, so that side keeps the placeholder (as before this change).
        left_decl = "" if from_state else _declared_side_state(row, "left", biological_states)
        right_decl = "" if to_state else _declared_side_state(row, "right", biological_states)
        if not from_state:
            other = to_state or right_decl or auto_state_name
            row["from_biological_state"] = left_decl if left_decl and _normalize(left_decl) != _normalize(other) else auto_state_name
            rep["summary"]["n_entities_assigned_to_autostate"] += 1
        if not to_state:
            other = row["from_biological_state"]
            row["to_biological_state"] = right_decl if right_decl and _normalize(right_decl) != _normalize(other) else auto_state_name
            rep["summary"]["n_entities_assigned_to_autostate"] += 1
    return payload


#: ``element_locations`` buckets whose rows the PWML required-field gate treats as
#: VISIBLE entities and therefore demands a ``biological_state`` on -- the gate's
#: own ``location_fields`` keys (``pwml/ir.py``, the
#: ``visible_entity_missing_location_state`` check). Duplicated here rather than
#: imported so this module keeps importing nothing from the exporter; the two are
#: locked together by a test that reads the gate's own table, so they cannot drift
#: apart silently.
#:
#: KNOWN ASYMMETRY -- the guard SCANS FOUR BUCKETS, ``ensure_autostates`` ASSIGNS TO
#: TWO (``REV-121`` finding 2, and it is a real limitation rather than a
#: misreading).
#:
#: :func:`ensure_autostates` iterates ``compound_locations`` and
#: ``protein_locations`` only. ``nucleic_acid_locations`` and
#: ``element_collection_locations`` are scanned by clause 2 of
#: :func:`autostate_restoration_required` and are never assigned to. So a payload
#: whose ONLY unassigned visible row sits in one of those two buckets would fire the
#: guard, be mutated -- a placeholder state and a ``cell`` compartment added -- and
#: **still fail the gate on the row that provoked it.**
#:
#: LATENT, NOT LIVE, and measured rather than assumed. Over the 154 archived
#: production legs (``evidence/c121_bucket_gap_census.py``,
#: ``evidence/g11/C-121/35`` and ``36``): ``nucleic_acid_locations`` rows appear on
#: **4** legs, ``element_collection_locations`` rows on **10**, and **not one leg in
#: either bucket carries a row missing a state.** Zero legs exercise the gap, so
#: C-121 changes no outcome anywhere in the corpus because of it.
#:
#: DELIBERATELY NOT FIXED HERE. Narrowing this tuple to the two assigned buckets
#: would make the guard blind to rows the gate still refuses; widening
#: ``ensure_autostates`` to assign the other two would change what that function
#: does to every payload in the pipeline, not only at C-121's seam. Both are
#: behaviour changes, both would need the whole five-leg / 40-leg verification run
#: again, and neither is authorized under ``D-099``.
#:
#: THE SPECIFIC HAZARD a future reader must not step on:
#: ``tests/test_c121_autostate_lifecycle.py::test_the_visible_location_buckets_are_the_gates_own_buckets``
#: locks this tuple to the gate's ``location_fields`` table. That lock is deliberate
#: -- it stops the guard going blind to a bucket -- but it is one-directional: if a
#: later card adds a FIFTH bucket to the gate, this tuple must widen to keep that
#: test green, the guard will then scan five buckets, and the assignment side will
#: still cover two. **The gap widens silently, and green tests will say nothing.**
#:
#: WHAT A FUTURE CARD SHOULD DO: make the assignment side and the scan side one
#: list rather than two, by teaching ``ensure_autostates`` to iterate
#: ``_VISIBLE_LOCATION_BUCKETS`` itself, and pin the equality with a test that fails
#: when the two disagree. That is a change to ``ensure_autostates``'s behaviour for
#: every payload, so it needs its own authorization, its own census over the quiet
#: set, and its own G9 proof -- which is exactly why C-121 records it instead of
#: taking it.
_VISIBLE_LOCATION_BUCKETS: Tuple[str, ...] = (
    "compound_locations",
    "protein_locations",
    "nucleic_acid_locations",
    "element_collection_locations",
)

#: Process buckets whose presence means the payload still carries something worth
#: exporting. Read in the same three-bucket form the strict seam's own content
#: test uses, so "exportable content survives" means one thing in this codebase.
_EXPORTABLE_PROCESS_BUCKETS: Tuple[str, ...] = ("reactions", "transports", "interactions")


def autostate_restoration_required(payload: Mapping[str, Any]) -> bool:
    """Does this payload still need the compartment placeholder re-established?

    **F-192.** :func:`ensure_autostates` runs exactly once, from
    :func:`normalize_process_payload`. The strict quarantine sweep runs later and
    ``_prune_biological_states`` removes every state nothing surviving references
    -- correctly, by its own policy -- and ``audit_repair`` can add an
    element-location row *after* the one pass that would have assigned one. Either
    way nothing re-establishes the placeholder, and the PWML required-field gate
    then refuses a payload whose biology, identity and reaction support are all
    sound.

    The predicate is the authorized **disjunction** (``D-099`` § 3), not a
    row-scoped rule::

        exportable content survives
        AND ( zero biological_states
              OR some surviving visible element-location row carries no
                 biological_state )

    It is not row-scoped because the two ORCH-734 blockers have **zero** surviving
    element-location rows: a row-scoped invariant has nothing to act on and
    repairs neither of them. Their single gate error is ``no_biological_states``,
    which clause 1 catches; clause 2 is the ``audit_repair`` shape, an **absent**
    reference rather than a dangling one. A dangling one cannot occur --
    ``_prune_biological_states`` removes a state only when nothing references it,
    so a surviving row cannot point at a removed state.

    **Why the guard is the whole fix and not a nicety.** Re-running
    :func:`ensure_autostates` unconditionally at the strict seam changes the
    payload on 40 archived production legs where this predicate is quiet, six of
    them legs that produce a PWML today: each would gain a spurious
    ``__auto_state__`` and a ``cell`` subcellular location and every graph hash
    would move.

    **FIVE archived legs fire, and the figure is only meaningful with its
    measurement conditions attached** (``ORCH-737``, which verified it at the call
    site after ``REV-121`` challenged it):

    * measured **at the production call site** -- driving :func:`quarantine_and_close`
      over all 154 archived legs and comparing the resulting payloads -- not by
      evaluating this predicate on a payload read off disk;
    * with **each leg in its own export mode**: ``research`` for a ``/research/``
      leg, ``pathwhiz`` for a ``/strict/`` one;
    * five payloads moved, **zero** legs changed their reaction set and **zero**
      changed their quarantine ``ok``.

    The **"no false positives, no false negatives"** qualifier is narrower than the
    firing count and must not be quoted without it: it is a cross-tabulation against
    each leg's **committed** ``pwml_required_field_gate_report.json``, and **99 of
    the 154 legs have no such report**. Over the 55 that do, the split is exact. On
    the other 99 the claim is that the predicate is quiet, which is measured -- not
    that a gate report agreed with it, which cannot be.

    **THE TRAP, recorded because two independent measurements have now fallen into
    it.** A naive probe returns **SEVEN**, and both extra legs are measurement
    artifacts rather than firings:

    * evaluating this predicate on the raw committed ``final_mapped.json`` instead of
      at the call site -- which is how this card's own census and the pre-dispatch
      census were taken. It happened to give the right answer for the five; it is
      not the same measurement;
    * driving a ``/research/`` leg through **strict** quarantine, which production
      never does. Research mode runs every decision and **applies none of them**
      (``export_mode.py``), so the same leg pushed down the strict path loses states
      production would have kept, arrives here with none, and fires clause 1. In the
      mode production actually runs them in, neither extra leg moves at all.

    So: seven is what you get by asking the wrong question two different ways, and
    the answer to the question production asks is five.

    ``content`` is checked FIRST and is not a formality. An empty graph must stay
    empty: a payload with nothing to export is a refusal upstream of here, and
    manufacturing a state for it would dress a dead run as a serializable one.
    """

    processes = _safe_dict(payload.get("processes"))
    content = any(
        _safe_list(processes.get(bucket)) for bucket in _EXPORTABLE_PROCESS_BUCKETS
    )
    if not content:
        return False
    states = [
        row
        for row in _safe_list(payload.get("biological_states"))
        if isinstance(row, dict)
    ]
    if not states:
        return True
    element_locations = _safe_dict(payload.get("element_locations"))
    for bucket in _VISIBLE_LOCATION_BUCKETS:
        for row in _safe_list(element_locations.get(bucket)):
            if not isinstance(row, dict):
                continue
            if not _canonical(str(row.get("biological_state") or "")):
                return True
    return False


def restore_autostates_if_required(
    payload: Dict[str, Any], *, report: Optional[Dict[str, Any]] = None
) -> bool:
    """Re-establish the compartment placeholder, and **only** where it is required.

    Returns ``True`` when it acted. When
    :func:`autostate_restoration_required` is False this **changes nothing at all**
    -- not one byte of ``payload`` -- which is the property that makes the fix
    inert on the 40 archived legs an unguarded re-run would perturb.

    The body is :func:`ensure_autostates` itself rather than a narrower
    reimplementation, deliberately. The placeholder's name, its ``cell``
    subcellular location and the transport ``from``/``to`` fallbacks are one
    lifecycle, and a second copy of them here would be free to drift from the
    Stage-3 pass that every payload already went through -- the exact class of
    defect F-083 is. What restoration adds is **presentation scaffolding, not
    biology**: it admits no process, changes no participant, role, direction or
    stoichiometry, and adds no entity to the pathway. Reaction counts on all five
    firing legs are identical to the archived payload, which is the measurement
    that says so rather than the assertion.

    ``ensure_autostates`` is idempotent, so a caller may run this more than once
    without compounding anything.
    """

    if not autostate_restoration_required(payload):
        return False
    ensure_autostates(payload, report=report)
    return True


def backfill_reaction_compartments(
    payload: Dict[str, Any],
    *,
    report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    For every reaction whose ``biological_state`` is empty, attempt to inherit
    a compartment from its reactants/products/modifiers.

    Strategy
    --------
    1. Build a map of {entity_name_norm: biological_state_name} from all
       compound_locations and protein_locations.
    2. For each reaction with no biological_state, collect the biological_states
       of all its inputs, outputs, and modifier entities.
    3. If all resolved states agree on the same canonical compartment, assign
       that state to the reaction's biological_state.
    """
    rep = report if isinstance(report, dict) else _new_report()
    rep.setdefault("summary", {}).setdefault("n_reactions_compartment_backfilled", 0)

    # Build entity → biological_state lookup
    element_locations = _safe_dict(payload.get("element_locations", {}))
    entity_state: Dict[str, str] = {}
    for list_key in ("compound_locations", "protein_locations", "nucleic_acid_locations",
                     "element_collection_locations"):
        for row in _safe_list(element_locations.get(list_key)):
            if not isinstance(row, dict):
                continue
            for key in ("compound", "protein", "nucleic_acid", "element_collection"):
                name = _canonical(str(row.get(key, "")))
                if not name:
                    continue
                state = _canonical(str(row.get("biological_state", "")))
                if state:
                    entity_state[_normalize(name)] = state

    # Build biological_state → compartment_canonical lookup
    state_compartment: Dict[str, str] = {}
    for bs in _safe_list(payload.get("biological_states")):
        if not isinstance(bs, dict):
            continue
        name = _canonical(str(bs.get("name", "")))
        canon = _canonical(str(bs.get("compartment_canonical", "")))
        if name and canon:
            state_compartment[name] = canon

    processes = _safe_dict(payload.get("processes", {}))
    reactions = _safe_list(processes.get("reactions"))

    for rxn in reactions:
        if not isinstance(rxn, dict):
            continue
        if _canonical(str(rxn.get("biological_state", ""))):
            continue  # already assigned

        # Collect entity names from inputs + outputs + modifiers
        participant_names: List[str] = []
        for side in ("inputs", "outputs"):
            for token in _safe_list(rxn.get(side)):
                if isinstance(token, str):
                    participant_names.append(token)
        for mod in _safe_list(rxn.get("modifiers")):
            if isinstance(mod, dict):
                name = _canonical(str(mod.get("entity", "")))
                if name:
                    participant_names.append(name)

        # Resolve each participant to its compartment canonical
        compartments_seen: Set[str] = set()
        for name in participant_names:
            state_name = entity_state.get(_normalize(name))
            if state_name:
                comp = state_compartment.get(state_name)
                if comp:
                    compartments_seen.add(comp)

        if len(compartments_seen) == 1:
            inferred_comp = next(iter(compartments_seen))
            # Find the first biological_state that has this canonical compartment
            inferred_state = next(
                (s for s, c in state_compartment.items() if c == inferred_comp),
                None,
            )
            if inferred_state:
                rxn["biological_state"] = inferred_state
                rep["summary"]["n_reactions_compartment_backfilled"] += 1
                rep.setdefault("actions", []).append({
                    "type": "reaction_compartment_backfill",
                    "reaction": rxn.get("name", ""),
                    "assigned_state": inferred_state,
                    "inferred_from": participant_names[:5],
                })

    return payload


def attach_transporters_from_evidence(payload: Dict[str, Any], *, report: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    rep = report if isinstance(report, dict) else _new_report()
    entities = _safe_dict(payload.get("entities"))
    element_locations = _safe_dict(payload.get("element_locations"))
    _, transports = _process_lists(payload)

    known_transporters: List[str] = [
        _canonical(str(row.get("name", "")))
        for row in _safe_list(entities.get("proteins"))
        if isinstance(row, dict) and _canonical(str(row.get("name", "")))
    ]
    if not known_transporters:
        return payload

    protein_location_rows = [
        row
        for row in _safe_list(element_locations.get("protein_locations"))
        if isinstance(row, dict) and _canonical(str(row.get("evidence", "")))
    ]

    cue_prefix = r"(?:using|via|through|transported by)"

    known_norm_to_name = {_normalize(name): name for name in known_transporters if _normalize(name)}

    def _match_transporter(
        text: str,
        *,
        cargo_tokens: Sequence[str],
        require_cargo_hit: bool,
    ) -> Optional[Tuple[str, str]]:
        evidence_text = _canonical(text)
        if not evidence_text:
            return None
        evidence_norm = evidence_text.casefold()
        for transporter_name in sorted(known_transporters, key=len, reverse=True):
            pname = _canonical(transporter_name)
            if not pname:
                continue
            pattern = re.compile(rf"\b{cue_prefix}\s+{re.escape(pname)}\b", flags=re.IGNORECASE)
            match = pattern.search(evidence_text)
            if not match:
                continue
            if require_cargo_hit and cargo_tokens:
                cargo_hit = any(_canonical(token).casefold() in evidence_norm for token in cargo_tokens if _canonical(token))
                if not cargo_hit:
                    continue
            return pname, evidence_text[match.start() : match.end()]
        return None

    for tidx, transport in enumerate(transports):
        if not isinstance(transport, dict):
            continue
        transporters = _safe_list(transport.get("transporters"))
        if not isinstance(transport.get("transporters"), list):
            transport["transporters"] = transporters
        existing_norms: Set[str] = set()
        for existing in transporters:
            if not isinstance(existing, dict):
                continue
            existing_name = _actor_name_from_row(existing)
            if existing_name and _normalize(existing_name) in known_norm_to_name:
                existing_norms.add(_normalize(existing_name))

        cargo_value = (
            transport.get("cargo_complex")
            if isinstance(transport.get("cargo_complex"), str) and _canonical(str(transport.get("cargo_complex", "")))
            else transport.get("cargo")
        )
        cargo = _canonical(str(cargo_value or ""))
        cargo_tokens = [cargo]
        cargo_tokens.extend(_complex_components(cargo, payload=payload))

        evidence = _canonical(str(transport.get("evidence", "")))
        matched = (
            _match_transporter(evidence, cargo_tokens=cargo_tokens, require_cargo_hit=False)
            if evidence
            else None
        )

        if matched is None:
            from_state = _canonical(str(transport.get("from_biological_state", "")))
            to_state = _canonical(str(transport.get("to_biological_state", "")))
            for prow in protein_location_rows:
                prow_evidence = _canonical(str(prow.get("evidence", "")))
                prow_state = _canonical(str(prow.get("biological_state", "")))
                if prow_state and from_state and to_state and prow_state not in {from_state, to_state}:
                    continue
                matched = _match_transporter(
                    prow_evidence,
                    cargo_tokens=cargo_tokens,
                    require_cargo_hit=True,
                )
                if matched is not None:
                    break

        if matched is None:
            continue
        transporter_name, snippet = matched
        transporter_norm = _normalize(transporter_name)
        if transporter_norm not in existing_norms:
            transporters.append({"protein": known_norm_to_name.get(transporter_norm, transporter_name), "evidence": snippet})
            existing_norms.add(transporter_norm)
            rep["summary"]["transporters_attached"] += 1
            rep["actions"].append(
                {
                    "type": "transporter_attached_from_evidence",
                    "json_pointer": f"/processes/transports/{tidx}/transporters",
                    "protein": known_norm_to_name.get(transporter_norm, transporter_name),
                    "snippet": snippet,
                }
            )
        transport["transporters"] = transporters
    return payload


# The cue regex and the window scanner moved to ``t2pw.pipeline.enzyme_cues``
# so that ``pipeline._inject_name_based_modifiers`` -- the Stage-2 pass that
# manufactured 204 enzyme rows from 9 Stage-1 enzymes for PMC12444477 in run
# 2026-07-28_0919 -- can apply the identical predicate instead of a bare
# substring test. The old private names are kept as aliases so nothing in this
# 4,500-line module has to be re-read to follow the move.
_ENZYME_EVIDENCE_CUE_RE = ENZYME_EVIDENCE_CUE_RE
_cue_near_name = cue_near_name


def attach_enzymes_from_reaction_evidence(
    payload: Dict[str, Any],
    *,
    report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Attach enzyme actors when reaction evidence names one protein near a catalysis cue."""
    rep = report if isinstance(report, dict) else _new_report()
    summary = _safe_dict(rep.setdefault("summary", {}))
    summary.setdefault("enzymes_attached_from_reaction_evidence", 0)
    rep.setdefault("actions", [])

    entities = _safe_dict(payload.get("entities"))
    protein_names = [
        _canonical(str(row.get("name", "")))
        for row in _safe_list(entities.get("proteins"))
        if isinstance(row, dict) and _canonical(str(row.get("name", "")))
    ]
    complex_names = [
        _canonical(str(row.get("name", "")))
        for row in _safe_list(entities.get("protein_complexes"))
        if isinstance(row, dict) and _canonical(str(row.get("name", "")))
    ]
    protein_norms = {_normalize(name) for name in protein_names}
    generated_wrapper_member_by_norm: Dict[str, str] = {}
    for row in _safe_list(entities.get("protein_complexes")):
        if not isinstance(row, dict) or not is_generated_complex_wrapper(row):
            continue
        complex_name = _canonical(str(row.get("name", "")))
        components = _safe_list(row.get("components"))
        if not complex_name or len(components) != 1:
            continue
        component = components[0]
        component_name = _component_name_from_row(component)
        component_norm = _normalize(component_name)
        if not component_norm or component_norm not in protein_norms:
            continue
        if isinstance(component, dict):
            stoichiometry = component.get("stoichiometry")
            try:
                if stoichiometry in (None, "") or int(stoichiometry) < 1:
                    continue
            except (TypeError, ValueError):
                continue
        generated_wrapper_member_by_norm[_normalize(complex_name)] = component_norm
    actor_candidates: List[Tuple[str, str]] = [("protein", name) for name in protein_names]
    actor_candidates.extend(("protein_complex", name) for name in complex_names)
    if not actor_candidates:
        return payload

    reactions, _ = _process_lists(payload)
    for ridx, reaction in enumerate(reactions):
        if not isinstance(reaction, dict):
            continue
        if not isinstance(reaction.get("enzymes"), list):
            reaction["enzymes"] = _safe_list(reaction.get("enzymes"))
        if not isinstance(reaction.get("modifiers"), list):
            reaction["modifiers"] = _safe_list(reaction.get("modifiers"))

        existing_norms = {
            _normalize(_actor_name_from_row(row))
            for row in _safe_list(reaction.get("enzymes")) + _safe_list(reaction.get("modifiers"))
            if _actor_name_from_row(row)
        }
        # A Stage 6 generated single-protein wrapper already attached to the
        # reaction represents its declared component.  Derive that relationship
        # from the wrapper metadata and component structure, never from a name
        # suffix; genuine multi-protein complexes must not suppress members.
        existing_norms.update(
            generated_wrapper_member_by_norm[actor_norm]
            for actor_norm in tuple(existing_norms)
            if actor_norm in generated_wrapper_member_by_norm
        )
        evidence_text = _canonical(
            " ".join(
                str(value or "")
                for value in (reaction.get("name", ""), reaction.get("evidence", ""))
            )
        )
        # Refuse to mine a retrieved corpus. ``rag/conform.py`` flattens a RAG
        # row's evidence list into one string, so ``reaction["evidence"]`` on an
        # adopted payload can be six figures of text -- 139,576 characters on
        # reaction #14 of the PMC12444477 strict payload in run 2026-07-28_0919,
        # one 4,812-character passage repeated 29 times. Skip the row entirely
        # rather than truncate: a truncation would silently change which actor
        # the exactly-one-match test below sees, and "the first 400 characters
        # named exactly one protein" is not evidence of catalysis.
        #
        # Do not read this as the fix. The ``len(matches) != 1`` test eight lines
        # down already fails closed on a corpus, because a corpus names many
        # actors -- replaying this function over the four merged payloads of run
        # 2026-07-28_0919 with their actors cleared, the guard changes **zero**
        # rows (1 attachment either way). It is here so the bound is stated at
        # both name-based attachers instead of being an accident of multi-actor
        # text, and so a blob that happens to name exactly one protein cannot
        # slip through. The pass that actually manufactured enzymes is
        # ``pipeline._inject_name_based_modifiers``, which had no such test.
        if len(evidence_text) > MAX_INJECTOR_EVIDENCE_CHARS:
            continue
        matches: List[Tuple[str, str, str]] = []
        for entity_type, actor_name in sorted(actor_candidates, key=lambda item: len(item[1]), reverse=True):
            actor_norm = _normalize(actor_name)
            if not actor_norm or actor_norm in existing_norms:
                continue
            snippet = _cue_near_name(evidence_text, actor_name)
            if snippet:
                matches.append((entity_type, actor_name, snippet))

        if len(matches) != 1:
            continue
        entity_type, actor_name, snippet = matches[0]
        reaction["enzymes"].append(
            {
                "entity": actor_name,
                "entity_type": entity_type,
                "role": "catalyst",
                "evidence": snippet,
                "confidence": 0.75,
                "provenance": "inferred",
            }
        )
        existing_norms.add(_normalize(actor_name))
        summary["enzymes_attached_from_reaction_evidence"] += 1
        rep["actions"].append(
            {
                "type": "enzyme_attached_from_reaction_evidence",
                "json_pointer": f"/processes/reactions/{ridx}/enzymes",
                "entity": actor_name,
                "entity_type": entity_type,
                "snippet": snippet,
            }
        )

    return payload


_CATALYTIC_REL_RE = re.compile(
    r"(catalyz|catalys|enzyme|activat|catalytic|promotes|facilitate)",
    flags=re.IGNORECASE,
)
_INHIBITION_REL_RE = re.compile(
    r"(inhibit|block|suppress|downregulat|repress)",
    flags=re.IGNORECASE,
)
_TRANSPORT_REL_RE = re.compile(
    r"(transport|carry|carri|shuttle|translocat)",
    flags=re.IGNORECASE,
)


def _modifier_role_from_relationship(relationship: str) -> str:
    """Determine modifier role from relationship text."""
    if _INHIBITION_REL_RE.search(relationship):
        return "inhibitor"
    if _TRANSPORT_REL_RE.search(relationship):
        return "transporter"
    if _CATALYTIC_REL_RE.search(relationship):
        if re.search(r"(activat|promot|stimulat)", relationship, re.IGNORECASE) and not re.search(r"(catalyz|catalys|enzyme)", relationship, re.IGNORECASE):
            return "activator"
    return "catalyst"


def promote_interaction_enzymes(payload: Dict[str, Any], *, report: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Move protein-catalysis interactions into reaction enzymes lists.

    The LLM sometimes generates enzyme-reaction relationships as
    processes/interactions entries (entity_1=protein, entity_2=reaction name,
    relationship="catalyzes") rather than putting the protein in
    reactions[].enzymes.  This step finds those interactions, adds the protein
    to the matching reaction's enzymes list, and removes the interaction so it
    doesn't interfere with later validation.
    """
    rep = report if isinstance(report, dict) else _new_report()
    _, proteins, complexes = _entity_lists(payload)
    protein_norms = _entity_name_norms(proteins) | _entity_name_norms(complexes)

    processes = _safe_dict(payload.setdefault("processes", {}))
    reactions = _safe_list(processes.get("reactions", []))
    interactions = _safe_list(processes.get("interactions", []))

    # Build normalised-name → reaction index map
    rxn_norm_to_idx: Dict[str, int] = {}
    for ridx, rxn in enumerate(reactions):
        if not isinstance(rxn, dict):
            continue
        rname = _canonical(str(rxn.get("name", "")))
        if rname:
            rxn_norm_to_idx[_normalize(rname)] = ridx

    kept_interactions: List[Dict[str, Any]] = []
    promoted = 0
    for iidx, inter in enumerate(interactions):
        if not isinstance(inter, dict):
            kept_interactions.append(inter)
            continue

        relationship = str(inter.get("relationship", ""))
        e1 = _canonical(str(inter.get("entity_1", "")))
        e2 = _canonical(str(inter.get("entity_2", "")))

        _is_modifier_rel = (
            _CATALYTIC_REL_RE.search(relationship)
            or _INHIBITION_REL_RE.search(relationship)
            or _TRANSPORT_REL_RE.search(relationship)
        )
        if not _is_modifier_rel:
            kept_interactions.append(inter)
            continue

        # Determine which entity is the protein and which is the reaction
        protein_name: Optional[str] = None
        rxn_idx: Optional[int] = None

        e1_norm = _normalize(e1)
        e2_norm = _normalize(e2)

        if e1_norm in protein_norms and e2_norm in rxn_norm_to_idx:
            protein_name = e1
            rxn_idx = rxn_norm_to_idx[e2_norm]
        elif e2_norm in protein_norms and e1_norm in rxn_norm_to_idx:
            protein_name = e2
            rxn_idx = rxn_norm_to_idx[e1_norm]
        elif e1_norm in protein_norms:
            # Protein is clear but reaction name doesn't match exactly —
            # try fuzzy: does any reaction name appear as substring of e2?
            for rnorm, ridx in rxn_norm_to_idx.items():
                if rnorm and (rnorm in e2_norm or e2_norm in rnorm):
                    protein_name = e1
                    rxn_idx = ridx
                    break
        elif e2_norm in protein_norms:
            for rnorm, ridx in rxn_norm_to_idx.items():
                if rnorm and (rnorm in e1_norm or e1_norm in rnorm):
                    protein_name = e2
                    rxn_idx = ridx
                    break

        if protein_name is None or rxn_idx is None:
            kept_interactions.append(inter)
            continue

        rxn = reactions[rxn_idx]
        if not isinstance(rxn.get("modifiers"), list):
            rxn["modifiers"] = []
        modifiers_list = rxn["modifiers"]
        # Check both actor collections: ``enzymes`` is canonical and ``modifiers``
        # its mirror, so a protein already recorded as an enzyme must not be
        # promoted again — the export gate counts that as the same protein complex
        # assigned twice.
        modifier_entity_norms: set = set()
        for mod in list(modifiers_list) + _safe_list(rxn.get("enzymes")):
            if isinstance(mod, dict):
                for k in ["entity", "protein", "protein_complex", "name"]:
                    v = _canonical(str(mod.get(k, "")))
                    if v:
                        modifier_entity_norms.add(_normalize(v))
                        break

        pnorm = _normalize(protein_name)
        if pnorm not in modifier_entity_norms:
            role = _modifier_role_from_relationship(relationship)
            entity_type = "protein_complex" if _is_known_complex_name(protein_name, payload) else "protein"
            new_mod: Dict[str, Any] = {
                "entity": protein_name,
                "entity_type": entity_type,
                "role": role,
                "evidence": _canonical(str(inter.get("evidence", ""))),
                "confidence": float(inter.get("confidence", 1.0)),
                "provenance": "inferred",
            }
            modifiers_list.append(new_mod)
            promoted += 1
            if isinstance(rep.get("actions"), list):
                rep["actions"].append({
                    "type": "interaction_modifier_promoted",
                    "json_pointer": f"/processes/interactions/{iidx}",
                    "protein": protein_name,
                    "role": role,
                    "reaction_idx": rxn_idx,
                })
        # Drop the interaction — it is now encoded in the reaction modifiers list

    if promoted:
        processes["interactions"] = kept_interactions
        if isinstance(rep.get("summary"), dict):
            rep["summary"]["interaction_enzymes_promoted"] += promoted

    return payload


def promote_catalysts(payload: Dict[str, Any], *, report: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    rep = report if isinstance(report, dict) else _new_report()
    reactions, _ = _process_lists(payload)
    _, proteins, complexes = _entity_lists(payload)
    protein_norms = _entity_name_norms(proteins) | _entity_name_norms(complexes)
    complex_norms = _entity_name_norms(complexes)
    scaffold_norms = _scaffold_norms(payload)
    summary = _safe_dict(rep.setdefault("summary", {}))
    summary.setdefault("false_protein_promotions_blocked", 0)

    for ridx, reaction in enumerate(reactions):
        if not isinstance(reaction, dict):
            continue
        inputs = _dedupe_preserve([str(v) for v in _safe_list(reaction.get("inputs")) if isinstance(v, str)])
        outputs = _dedupe_preserve([str(v) for v in _safe_list(reaction.get("outputs")) if isinstance(v, str)])
        modifiers_list = _safe_list(reaction.get("modifiers"))
        if not isinstance(reaction.get("modifiers"), list):
            reaction["modifiers"] = modifiers_list

        output_complex_parts: Set[str] = set()
        for token in outputs:
            for part in _complex_components(token, payload=payload):
                output_complex_parts.add(_normalize(part))
        # Dedupe promoted catalysts against BOTH actor collections. ``enzymes`` is
        # the canonical list and ``modifiers`` its mirror, so an actor already
        # recorded as an enzyme must not be promoted a second time — that hands the
        # required-field gate the same protein complex twice
        # (``duplicate_reaction_enzyme_complex``), once via each collection.
        modifier_entity_norms: Set[str] = set()
        for actor in list(modifiers_list) + _safe_list(reaction.get("enzymes")):
            if not isinstance(actor, dict):
                continue
            for key in ["entity", "protein", "protein_complex", "name"]:
                value = _canonical(str(actor.get(key, "")))
                if value:
                    modifier_entity_norms.add(_normalize(value))
                    break

        kept_inputs: List[str] = []
        promotable: List[str] = []
        for token in inputs:
            norm = _normalize(token)
            is_protein_token = norm in protein_norms or _is_protein_like(token, payload)
            if not is_protein_token:
                # Counted only when the protein-like regex WOULD have promoted it:
                # that is the population this guard exists to hold back, and a
                # silently-corrected count would read as "nothing was wrong".
                if norm not in protein_norms and PROTEIN_LIKE_RE.search(token):
                    blocked_rule = _compound_promotion_block_rule(token, payload)
                    if blocked_rule:
                        summary["false_protein_promotions_blocked"] += 1
                        rep.setdefault("actions", []).append({
                            "type": "false_protein_promotion_blocked",
                            "json_pointer": f"/processes/reactions/{ridx}/inputs",
                            "name": token,
                            "rule": blocked_rule,
                        })
                kept_inputs.append(token)
                continue
            if norm in scaffold_norms:
                kept_inputs.append(token)
                continue
            if norm in output_complex_parts:
                kept_inputs.append(token)
                continue
            promotable.append(token)

        # Restore complex scaffolds before deciding whether the reaction still has
        # reactants: a row whose declared inputs were all promotable proteins is
        # usually left with a legitimate scaffold input by this pass.
        present_inputs = {_normalize(token) for token in kept_inputs}
        for out_token in outputs:
            parts = _complex_components(out_token, payload=payload)
            if len(parts) < 2:
                continue
            scaffold = parts[0]
            scaffold_norm = _normalize(scaffold)
            if scaffold_norm and scaffold_norm not in present_inputs and _is_protein_like(scaffold, payload):
                kept_inputs.append(scaffold)
                present_inputs.add(scaffold_norm)
                _ensure_protein(scaffold, payload, rep)
                rep["summary"]["scaffold_inputs_added"] += 1
                rep["actions"].append({"type": "scaffold_input_added", "json_pointer": f"/processes/reactions/{ridx}/inputs", "name": scaffold, "for_output_complex": out_token})

        # If promotion would still leave the reaction with no reactants at all, the
        # required-field gate rejects it as ``reaction_missing_left_participants``.
        # A row whose only inputs are proteins and which gains no scaffold is
        # usually a mis-parse rather than a real catalytic step, so leave it intact
        # and let filter_unresolvable_reactions judge it on its merits instead of
        # silently hollowing it out here.
        if promotable and not kept_inputs:
            kept_inputs.extend(promotable)
            rep["actions"].append({
                "type": "catalyst_promotion_skipped_would_empty_inputs",
                "json_pointer": f"/processes/reactions/{ridx}/inputs",
                "names": list(promotable),
            })
            promotable = []

        for token in promotable:
            norm = _normalize(token)
            if norm not in modifier_entity_norms:
                entity_type = "protein_complex" if norm in complex_norms else "protein"
                modifiers_list.append({
                    "entity": token,
                    "entity_type": entity_type,
                    "role": "catalyst",
                    "evidence": "",
                    "confidence": 1.0,
                    "provenance": "extracted",
                })
                modifier_entity_norms.add(norm)
                rep["summary"]["catalysts_promoted_to_enzymes"] += 1
                rep["actions"].append({"type": "catalyst_promoted_to_modifier", "json_pointer": f"/processes/reactions/{ridx}/inputs", "name": token})

        reaction["inputs"] = _dedupe_preserve(kept_inputs)
        reaction["outputs"] = _dedupe_preserve(outputs)
        reaction["modifiers"] = modifiers_list
    return payload

def _reaction_modifier_names(reaction: Dict[str, Any]) -> List[str]:
    names: List[str] = []
    for key in ["modifiers", "enzymes"]:
        for row in _safe_list(reaction.get(key)):
            if not isinstance(row, dict):
                continue
            for name_key in ["entity", "protein", "protein_complex", "name"]:
                value = _canonical(str(row.get(name_key, "")))
                if value:
                    names.append(value)
                    break
    return _dedupe_preserve(names)


def _evidence_length(row: Dict[str, Any]) -> int:
    score = len(_canonical(str(row.get("evidence", ""))))
    for key in ["modifiers", "enzymes", "transporters"]:
        for item in _safe_list(row.get(key)):
            if isinstance(item, dict):
                score += len(_canonical(str(item.get("evidence", ""))))
    return score


def _is_inferred(row: Dict[str, Any]) -> bool:
    if isinstance(row.get("inference"), dict):
        return True
    if bool(row.get("inferred", False)):
        return True
    for key in ["modifiers", "enzymes", "transporters"]:
        for item in _safe_list(row.get(key)):
            if isinstance(item, dict) and isinstance(item.get("inference"), dict):
                return True
    return False


def _best_record(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    def _score(item: Dict[str, Any]) -> Tuple[int, int, int, int, int]:
        inferred = 1 if _is_inferred(item) else 0
        observed = 1 if bool(item.get("observed", False)) else 0
        enzyme_evidence = 0
        for key in ["enzymes", "transporters"]:
            for row in _safe_list(item.get(key)):
                if isinstance(row, dict) and _canonical(str(row.get("evidence", ""))):
                    enzyme_evidence += 1
        evidence_len = _evidence_length(item)
        payload_len = len(json.dumps(item, ensure_ascii=False))
        return (1 - inferred, observed, enzyme_evidence, evidence_len, payload_len)

    return a if _score(a) >= _score(b) else b


def dedupe_processes(payload: Dict[str, Any], *, report: Optional[Dict[str, Any]] = None) -> Dict[str, int]:
    rep = report if isinstance(report, dict) else _new_report()
    summary = _safe_dict(rep.setdefault("summary", {}))
    summary.setdefault("no_op_removed_count", 0)
    summary.setdefault("no_op_quarantined_count", 0)
    summary.setdefault("locked_no_op_quarantined_count", 0)
    summary.setdefault("evidenced_no_op_quarantined_count", 0)
    summary.setdefault("unsupported_no_op_dropped_count", 0)
    summary.setdefault("duplicate_locked_reactions_quarantined_count", 0)
    summary.setdefault("dedupe_removed_reactions", 0)
    summary.setdefault("dedupe_removed_transports", 0)
    summary.setdefault("dedupe_removed", 0)
    summary.setdefault("dedupe_removed_total", 0)
    rep.setdefault("actions", [])
    reactions, transports = _process_lists(payload)

    existing_quarantine = payload.get("quarantined_locked_reactions")
    quarantined: List[Dict[str, Any]] = (
        [deepcopy(row) for row in existing_quarantine if isinstance(row, dict)]
        if isinstance(existing_quarantine, list)
        else []
    )

    def _lock_id(reaction: Dict[str, Any]) -> str:
        value = reaction.get("locked_reaction_id")
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, (int, float)):
            return str(value)
        return ""

    def _has_direct_evidence(reaction: Dict[str, Any]) -> bool:
        return _evidence_length(reaction) > 0 or bool(reaction.get("observed", False))

    def _quarantine_reaction(
        reaction: Dict[str, Any],
        *,
        reaction_index: int,
        reason: str,
        count_as_no_op: bool,
    ) -> None:
        lock_id = _lock_id(reaction)
        record: Dict[str, Any] = {
            "reaction_name": _canonical(str(reaction.get("name", ""))) or "<unnamed>",
            "reason": reason,
            "action": "quarantined_from_active_reactions",
            "json_pointer": f"/processes/reactions/{reaction_index}",
            "original_reaction": deepcopy(reaction),
        }
        if lock_id:
            record["locked_reaction_id"] = lock_id
        quarantined.append(record)
        if count_as_no_op:
            summary["no_op_quarantined_count"] += 1
        if lock_id and count_as_no_op:
            summary["locked_no_op_quarantined_count"] += 1
        elif lock_id:
            summary["duplicate_locked_reactions_quarantined_count"] += 1
        else:
            summary["evidenced_no_op_quarantined_count"] += 1
        actions = rep.get("actions")
        if isinstance(actions, list):
            actions.append(
                {
                    "type": "reaction_quarantined",
                    "reason": reason,
                    "json_pointer": record["json_pointer"],
                    "reaction_name": record["reaction_name"],
                    **({"locked_reaction_id": lock_id} if lock_id else {}),
                }
            )

    reaction_by_key: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    reaction_index_by_key: Dict[Tuple[Any, ...], int] = {}
    for reaction_index, reaction in enumerate(reactions):
        if not isinstance(reaction, dict):
            continue
        in_norm = [_normalize(v) for v in _safe_list(reaction.get("inputs")) if isinstance(v, str) and _canonical(v)]
        out_norm = [_normalize(v) for v in _safe_list(reaction.get("outputs")) if isinstance(v, str) and _canonical(v)]
        if in_norm and out_norm:
            no_op_reason = ""
            if sorted(in_norm) == sorted(out_norm):
                no_op_reason = "coarse_grained_same_entity_transformation"
            # Proteolysis/no-op style: all outputs already present in inputs, no novel produced token.
            elif set(out_norm).issubset(set(in_norm)):
                no_op_reason = "output_subset_of_input_without_distinct_product"
            if no_op_reason:
                summary["no_op_removed_count"] += 1
                if _lock_id(reaction) or _has_direct_evidence(reaction):
                    _quarantine_reaction(
                        reaction,
                        reaction_index=reaction_index,
                        reason=no_op_reason,
                        count_as_no_op=True,
                    )
                else:
                    summary["unsupported_no_op_dropped_count"] += 1
                    actions = rep.get("actions")
                    if isinstance(actions, list):
                        actions.append(
                            {
                                "type": "reaction_dropped",
                                "reason": "unsupported_no_op",
                                "classification_reason": no_op_reason,
                                "json_pointer": f"/processes/reactions/{reaction_index}",
                                "reaction_name": _canonical(str(reaction.get("name", ""))) or "<unnamed>",
                            }
                        )
                continue
        key = (
            "reaction",
            tuple(sorted(in_norm)),
            tuple(sorted(out_norm)),
            _normalize(str(reaction.get("biological_state", ""))),
            tuple(sorted(_normalize(v) for v in _reaction_modifier_names(reaction))),
        )
        existing = reaction_by_key.get(key)
        if existing is None:
            reaction_by_key[key] = reaction
            reaction_index_by_key[key] = reaction_index
        elif _lock_id(existing) and not _lock_id(reaction):
            reaction_by_key[key] = existing
        elif _lock_id(reaction) and not _lock_id(existing):
            reaction_by_key[key] = reaction
            reaction_index_by_key[key] = reaction_index
        elif (
            _lock_id(existing)
            and _lock_id(reaction)
            and _lock_id(existing) != _lock_id(reaction)
        ):
            selected = _best_record(existing, reaction)
            if selected is existing:
                loser = reaction
                loser_index = reaction_index
            else:
                loser = existing
                loser_index = reaction_index_by_key[key]
                reaction_index_by_key[key] = reaction_index
            reaction_by_key[key] = selected
            _quarantine_reaction(
                loser,
                reaction_index=loser_index,
                reason="duplicate_locked_reaction",
                count_as_no_op=False,
            )
        else:
            reaction_by_key[key] = _best_record(existing, reaction)

    transport_by_key: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    for transport in transports:
        if not isinstance(transport, dict):
            continue
        cargo_value = (
            transport.get("cargo_complex")
            if isinstance(transport.get("cargo_complex"), str) and _canonical(transport.get("cargo_complex"))
            else transport.get("cargo")
        )
        transporter_names = []
        for row in _safe_list(transport.get("transporters")):
            if not isinstance(row, dict):
                continue
            value = _actor_name_from_row(row)
            if value:
                transporter_names.append(value)
        key = (
            "transport",
            _normalize(str(cargo_value or "")),
            _normalize(str(transport.get("from_biological_state", ""))),
            _normalize(str(transport.get("to_biological_state", ""))),
            tuple(sorted(_normalize(v) for v in transporter_names)),
        )
        existing = transport_by_key.get(key)
        transport_by_key[key] = transport if existing is None else _best_record(existing, transport)

    deduped_reactions = list(reaction_by_key.values())
    deduped_transports = list(transport_by_key.values())
    removed_reactions = max(0, len(reactions) - len(deduped_reactions))
    removed_transports = max(0, len(transports) - len(deduped_transports))

    processes = _safe_dict(payload.setdefault("processes", {}))
    processes["reactions"] = deduped_reactions
    processes["transports"] = deduped_transports

    if quarantined or isinstance(existing_quarantine, list):
        payload["quarantined_locked_reactions"] = quarantined

    active_locked_ids = {
        _lock_id(reaction)
        for reaction in deduped_reactions
        if isinstance(reaction, dict) and _lock_id(reaction)
    }
    quarantined_locked_ids = {
        _lock_id(record)
        for record in quarantined
        if _lock_id(record)
    }
    prior_filter_report = _safe_dict(payload.get("locked_reaction_filter_report"))
    locked_found = max(
        int(prior_filter_report.get("locked_reactions_found") or 0),
        len(active_locked_ids | quarantined_locked_ids),
    )
    if locked_found:
        payload["locked_reaction_filter_report"] = {
            "locked_reactions_found": locked_found,
            "exported_locked_reactions": len(active_locked_ids),
            "quarantined_locked_reactions": len(quarantined_locked_ids),
            "unaccounted_locked_reactions": max(
                0,
                locked_found - len(active_locked_ids | quarantined_locked_ids),
            ),
        }

    rep["summary"]["dedupe_removed_reactions"] += removed_reactions
    rep["summary"]["dedupe_removed_transports"] += removed_transports
    rep["summary"]["dedupe_removed"] += removed_reactions + removed_transports
    rep["summary"]["dedupe_removed_total"] = rep["summary"]["dedupe_removed"]
    return {
        "reactions_removed": removed_reactions,
        "transports_removed": removed_transports,
        "dedupe_removed": removed_reactions + removed_transports,
        "no_op_removed_count": int(rep["summary"].get("no_op_removed_count", 0)),
        "no_op_quarantined_count": int(rep["summary"].get("no_op_quarantined_count", 0)),
    }


def validate_no_composites(payload: Dict[str, Any]) -> None:
    entities = _safe_dict(payload.get("entities"))
    processes = _safe_dict(payload.get("processes"))
    errors: List[str] = []

    for idx, row in enumerate(_safe_list(entities.get("compounds"))):
        if isinstance(row, dict) and _has_plus_token(_canonical(str(row.get("name", "")))):
            errors.append(f"/entities/compounds/{idx}/name has '+' token: {row.get('name', '')}")

    for ridx, reaction in enumerate(_safe_list(processes.get("reactions"))):
        if not isinstance(reaction, dict):
            continue
        for side in ["inputs", "outputs"]:
            for tidx, token in enumerate(_safe_list(reaction.get(side))):
                if isinstance(token, str) and _has_plus_token(token):
                    errors.append(f"/processes/reactions/{ridx}/{side}/{tidx} has '+' token: {token}")

    for tidx, transport in enumerate(_safe_list(processes.get("transports"))):
        if not isinstance(transport, dict):
            continue
        for key in ["cargo", "cargo_complex"]:
            token = transport.get(key)
            if isinstance(token, str) and _has_plus_token(token):
                errors.append(f"/processes/transports/{tidx}/{key} has '+' token: {token}")

    if errors:
        raise ValueError("Composite validation failed:\n" + "\n".join(errors[:40]))


def validate_registry_references(payload: Dict[str, Any]) -> None:
    compounds, proteins, complexes = _entity_lists(payload)
    # ``nucleic_acids`` belongs in the registry and never was. The bucket is a
    # first-class member of the payload schema (payload_models.NucleicAcidModel),
    # the PWML IR lists ``nucleic_acid`` as a legal ``reaction_member``
    # (pwml/ir.py:1394), and writer.py emits reaction_nucleic_acid_visualizations
    # -- so a reaction has always been allowed to consume or produce a nucleic
    # acid, while this validator, which decides whether such a reference is
    # "unknown", only ever looked at compounds/proteins/protein_complexes. The
    # gap was invisible while nothing put anything in the bucket; it became a
    # hard failure the moment enforce_entity_type_consistency started relocating
    # 'pmrHFIJKLM operon' out of entities.compounds, because that operon is a
    # reaction input of PMC13278307 in run 2026-07-28_0919 and would have been
    # reported as "/processes/reactions/3/inputs/0 unknown entity".
    nucleic_acids = _safe_list(_safe_dict(payload.get("entities")).get("nucleic_acids"))
    registry = (
        _entity_name_norms(compounds)
        | _entity_name_norms(proteins)
        | _entity_name_norms(complexes)
        | _entity_name_norms(nucleic_acids)
    )
    processes = _safe_dict(payload.get("processes"))
    errors: List[str] = []

    for ridx, reaction in enumerate(_safe_list(processes.get("reactions"))):
        if not isinstance(reaction, dict):
            continue
        for side in ["inputs", "outputs"]:
            for tidx, token in enumerate(_safe_list(reaction.get(side))):
                if isinstance(token, str) and _canonical(token) and _normalize(token) not in registry:
                    errors.append(f"/processes/reactions/{ridx}/{side}/{tidx} unknown entity: {token}")
        for actor_key in ["enzymes", "modifiers"]:
            for eidx, enzyme in enumerate(_safe_list(reaction.get(actor_key))):
                if not isinstance(enzyme, dict):
                    continue
                enzyme_name = _actor_name_from_row(enzyme)
                if enzyme_name and _normalize(enzyme_name) not in registry:
                    errors.append(
                        f"/processes/reactions/{ridx}/{actor_key}/{eidx} unknown modifier: {enzyme_name}"
                    )

    for tidx, transport in enumerate(_safe_list(processes.get("transports"))):
        if not isinstance(transport, dict):
            continue
        cargo = transport.get("cargo_complex") if isinstance(transport.get("cargo_complex"), str) and _canonical(transport.get("cargo_complex")) else transport.get("cargo")
        if isinstance(cargo, str) and _canonical(cargo) and _normalize(cargo) not in registry:
            errors.append(f"/processes/transports/{tidx}/cargo unknown entity: {cargo}")
        for tridx, transporter in enumerate(_safe_list(transport.get("transporters"))):
            if not isinstance(transporter, dict):
                continue
            transporter_name = _actor_name_from_row(transporter)
            if transporter_name and _normalize(transporter_name) not in registry:
                errors.append(
                    f"/processes/transports/{tidx}/transporters/{tridx} unknown transporter: {transporter_name}"
                )

    for iidx, interaction in enumerate(_safe_list(processes.get("interactions"))):
        if not isinstance(interaction, dict):
            continue
        left = interaction.get("left") or interaction.get("entity_1") or interaction.get("source")
        right = interaction.get("right") or interaction.get("entity_2") or interaction.get("target")
        for side_name, side in [("entity_1", left), ("entity_2", right)]:
            if isinstance(side, str) and _canonical(side) and _normalize(side) not in registry:
                errors.append(
                    f"/processes/interactions/{iidx}/{side_name} unknown entity: {side}"
                )

    if errors:
        raise ValueError("Registry validation failed:\n" + "\n".join(errors[:40]))


def validate_no_scaffold_modifiers(payload: Dict[str, Any], *, report: Optional[Dict[str, Any]] = None) -> None:
    rep = report if isinstance(report, dict) else _new_report()
    scaffold_norms = _scaffold_norms(payload)
    processes = _safe_dict(payload.get("processes"))
    errors: List[str] = []
    found = 0

    for ridx, reaction in enumerate(_safe_list(processes.get("reactions"))):
        if not isinstance(reaction, dict):
            continue
        for key in ["enzymes", "modifiers"]:
            for midx, row in enumerate(_safe_list(reaction.get(key))):
                if not isinstance(row, dict):
                    continue
                name = _actor_name_from_row(row)
                if not name:
                    continue
                if _normalize(name) in scaffold_norms:
                    found += 1
                    errors.append(f"/processes/reactions/{ridx}/{key}/{midx} scaffold in modifier: {name}")
    rep["summary"]["scaffold_in_modifiers_count"] = found
    if errors:
        raise ValueError("Scaffold modifier validation failed:\n" + "\n".join(errors[:40]))


def compute_normalization_stats(payload: Dict[str, Any], report: Dict[str, Any]) -> Dict[str, Any]:
    rep = report if isinstance(report, dict) else _new_report()
    summary = _safe_dict(rep.setdefault("summary", {}))
    summary.setdefault("n_same_as_groups", 0)
    summary.setdefault("n_aliases_rewritten", 0)
    summary.setdefault("n_entities_deduped", 0)
    summary.setdefault("n_single_protein_complexes_removed", 0)
    summary.setdefault("alias_example_mappings", [])
    entities = _safe_dict(payload.get("entities"))
    processes = _safe_dict(payload.get("processes"))
    complexes = [
        _canonical(str(row.get("name", "")))
        for row in _safe_list(entities.get("protein_complexes"))
        if isinstance(row, dict) and _canonical(str(row.get("name", "")))
    ]

    plus_remaining = 0
    for row in _safe_list(entities.get("compounds")):
        if isinstance(row, dict) and _has_plus_token(str(row.get("name", ""))):
            plus_remaining += 1
    for reaction in _safe_list(processes.get("reactions")):
        if not isinstance(reaction, dict):
            continue
        for side in ["inputs", "outputs"]:
            plus_remaining += sum(
                1
                for token in _safe_list(reaction.get(side))
                if isinstance(token, str) and _has_plus_token(token)
            )
    for transport in _safe_list(processes.get("transports")):
        if not isinstance(transport, dict):
            continue
        for key in ["cargo", "cargo_complex"]:
            token = transport.get(key)
            if isinstance(token, str) and _has_plus_token(token):
                plus_remaining += 1

    rep["summary"]["n_plus_tokens_remaining"] = plus_remaining
    rep["summary"]["complexes_list"] = sorted(set(complexes))
    rep["summary"]["alias_canonicalization"] = {
        "n_same_as_groups": int(rep["summary"].get("n_same_as_groups", 0)),
        "n_aliases_rewritten": int(rep["summary"].get("n_aliases_rewritten", 0)),
        "n_entities_deduped": int(rep["summary"].get("n_entities_deduped", 0)),
        "n_single_protein_complexes_removed": int(rep["summary"].get("n_single_protein_complexes_removed", 0)),
        "example_mappings": _safe_list(rep["summary"].get("alias_example_mappings"))[:10],
    }
    return _safe_dict(rep.get("summary"))


def prune_disconnected_proteins(
    payload: Dict[str, Any],
    *,
    report: Optional[Dict[str, Any]] = None,
    mode: ExportMode = DEFAULT_EXPORT_MODE,
) -> List[str]:
    """Remove degree-0 proteins, quarantining what was removed.

    An external identifier no longer exempts a row. Strict export is the
    PathWhiz importer's contract and the connectivity gate below rejects a
    degree-0 protein regardless of identity, so sparing a mapped one here only
    moved the failure three calls downstream -- it never saved the row. What
    identity *does* change is the record: ``quarantined_proteins`` says whether
    what was dropped had been verified, so an unused mapped protein is visible
    rather than silently absent.

    ``mode="research"`` keeps every degree-0 protein and flags it instead, and a
    component of a surviving protein_complex is exempt in both modes.
    """
    from t2pw.pipeline.qa_graph import build_graph, degrees, get_entities, node

    rep = report if isinstance(report, dict) else None
    summary = _safe_dict(rep.setdefault("summary", {})) if rep is not None else {}
    if rep is not None:
        summary.setdefault("pruned_disconnected_proteins", [])
        summary.setdefault("pruned_disconnected_proteins_count", 0)
        summary.setdefault("unused_proteins_quarantined", 0)
        summary.setdefault("unused_proteins_flagged_for_review", 0)
        rep.setdefault("actions", [])
    retain_and_flag = is_research(mode)

    adj, _ = build_graph(payload)
    deg = degrees(adj)
    ents = get_entities(payload)

    component_norms = {
        _normalize(_component_name_from_row(component))
        for complex_row in _safe_list(_safe_dict(payload.get("entities")).get("protein_complexes"))
        if isinstance(complex_row, dict)
        for component in _safe_list(complex_row.get("components"))
        if _normalize(_component_name_from_row(component))
    }
    disconnected = {
        name
        for name in ents.get("proteins", set())
        if deg.get(node("protein", name), 0) == 0 and _normalize(name) not in component_norms
    }
    if not disconnected:
        return []

    proteins_list = _safe_list(_safe_dict(payload.get("entities")).get("proteins"))
    pruned: List[str] = []
    flagged: List[Dict[str, Any]] = []
    kept: List[Any] = []
    for row in proteins_list:
        if not isinstance(row, dict):
            kept.append(row)
            continue
        name = _canonical(str(row.get("name", "")))
        if name in disconnected:
            if retain_and_flag:
                flagged.append(
                    {
                        "type": "research_mode_disconnected_protein_flagged",
                        "name": name,
                        "reason": "degree_zero_after_normalization",
                        "had_external_identity": has_protein_external_identity(row),
                    }
                )
                kept.append(row)
                continue
            _quarantine_protein(
                payload,
                row,
                reason="degree_zero_after_normalization",
                pass_name="prune_disconnected_proteins",
            )
            pruned.append(name)
            continue
        kept.append(row)
    payload.setdefault("entities", {})["proteins"] = kept  # type: ignore[index]

    pruned = sorted(pruned)
    if rep is not None:
        summary["pruned_disconnected_proteins"] = pruned
        summary["pruned_disconnected_proteins_count"] = len(pruned)
        summary["unused_proteins_quarantined"] = (
            int(summary.get("unused_proteins_quarantined", 0)) + len(pruned)
        )
        summary["unused_proteins_flagged_for_review"] = (
            int(summary.get("unused_proteins_flagged_for_review", 0)) + len(flagged)
        )
        actions = rep.setdefault("actions", [])
        if isinstance(actions, list):
            for name in pruned:
                actions.append({"type": "disconnected_protein_pruned", "name": name})
            actions.extend(flagged)
    return pruned


def _unknown_reference_detail(
    actor: Any,
    actor_name: str,
    registry_names: Mapping[str, str],
) -> Dict[str, Any]:
    """Detail for an actor that is not in the protein/complex registry.

    "Unknown protein/modifier reference: X" is the gate's highest-volume error
    and says the least. X is almost never absent from the payload -- it is
    present under a spelling the registry normalized differently, which the
    message cannot show because normalization happens on both sides of a
    membership test that then reports neither. So record both forms of the
    reference, the nearest declared names, and the size of the set it missed:
    an empty registry is a normalization bug upstream, a registry of 40 with no
    close match is a genuinely undeclared protein, and a registry with one
    near-miss is a name to fix.
    """

    normalized = _normalize(actor_name)
    return build_detail(
        actor_name=actor_name,
        actor_normalized=normalized,
        actor_row=row_digest(actor),
        did_you_mean=closest_names(actor_name, registry_names.values()),
        registry_size=len(registry_names),
        registry_sample=sorted(registry_names.values())[:10],
    )


#: The gate's two messages for a protein attached to nothing, each followed by
#: one space and the name. Shared so ``strict_quarantine``'s per-row pass reads
#: the gate's own wording (ORCH-773); the messages are byte-identical to before.
DEGREE_ZERO_PROTEIN_MESSAGE = "Protein has degree 0 after normalization:"
ISOLATED_LOCATED_PROTEIN_MESSAGE = "Located protein is isolated in connectivity graph:"


def run_strict_post_normalization_gates(
    payload: Dict[str, Any],
    *,
    report: Optional[Dict[str, Any]] = None,
    forbidden_complexes: Optional[Sequence[str]] = None,
    enforce_all_proteins_connected: bool = False,
) -> Dict[str, Any]:
    rep = report if isinstance(report, dict) else _new_report()
    stats = compute_normalization_stats(payload, rep)
    # Dict[str, Any] rather than Dict[str, str]: an error may now carry a
    # structured ``detail`` alongside its two string fields.
    errors: List[Dict[str, Any]] = []
    forbidden_norms = {
        _normalize(_canonical(name))
        for name in (forbidden_complexes or ["thyroglobulin:2-aminoacrylic acid"])
        if _normalize(_canonical(name))
    }

    entities = _safe_dict(payload.get("entities"))
    processes = _safe_dict(payload.get("processes"))
    element_locations = _safe_dict(payload.get("element_locations"))
    proteins = _safe_list(entities.get("proteins"))
    complexes = _safe_list(entities.get("protein_complexes"))
    protein_pointer_by_norm = {
        _normalize(_canonical(str(row.get("name", "")))): f"/entities/proteins/{idx}/name"
        for idx, row in enumerate(proteins)
        if isinstance(row, dict) and _canonical(str(row.get("name", "")))
    }
    complex_pointer_by_norm = {
        _normalize(_canonical(str(row.get("name", "")))): f"/entities/protein_complexes/{idx}/name"
        for idx, row in enumerate(complexes)
        if isinstance(row, dict) and _canonical(str(row.get("name", "")))
    }
    protein_registry_norms = _entity_name_norms(proteins) | _entity_name_norms(complexes)
    # The same registry keyed for humans. ``protein_registry_norms`` holds
    # normalized keys, which are what the membership test needs and the worst
    # thing to show a reviewer -- a suggestion has to be pasteable back into the
    # payload, so it must be the declared display name.
    protein_registry_names: Dict[str, str] = {
        _normalize(_canonical(str(row.get("name", "")))): _canonical(str(row.get("name", "")))
        for row in [*proteins, *complexes]
        if isinstance(row, dict) and _canonical(str(row.get("name", "")))
    }
    generated_complex_norms = {
        _normalize(_canonical(str(row.get("name", ""))))
        for row in complexes
        if isinstance(row, dict) and is_generated_complex_wrapper(row) and _canonical(str(row.get("name", "")))
    }
    proteins_by_norm = {
        _normalize(_canonical(str(row.get("name", "")))): row
        for row in proteins
        if isinstance(row, dict) and _canonical(str(row.get("name", "")))
    }
    proteins_by_uniprot = {
        protein_external_identity(row).casefold(): row
        for row in proteins
        if isinstance(row, dict) and protein_external_identity(row)
    }

    def _add_error(
        path: str,
        reason: str,
        detail: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Record a gate failure, optionally with the value that failed.

        ``path`` says where and ``reason`` says which rule; neither says what
        the row held. ``detail`` closes that, riding into
        ``GateValidationError.details`` and on to the app and
        ``gate_fail_report.json`` unchanged. Bounded by ``scrub_detail``, and
        omitted when empty so errors keep the exact ``{"path", "reason"}`` shape
        ``batch.driver`` and the audit-retry prompts already read.
        See ``docs/regression_baseline_2026-07-28.md`` §4.
        """

        error: Dict[str, Any] = {"path": path, "reason": reason}
        scrubbed = scrub_detail(detail)
        if scrubbed:
            error["detail"] = scrubbed
        errors.append(error)

    def _check_forbidden(path: str, token: str, row: Any = None) -> None:
        if _normalize(_canonical(token)) in forbidden_norms:
            _add_error(
                path,
                f"Forbidden complex reference detected: {token}",
                build_detail(
                    token=token,
                    normalized=_normalize(_canonical(token)),
                    forbidden_rules=sorted(forbidden_norms),
                    row=row,
                ),
            )

    def _has_positive_component_stoichiometry(component: Any) -> bool:
        if isinstance(component, str):
            return True
        if not isinstance(component, dict):
            return False
        value = component.get("stoichiometry")
        if value in (None, ""):
            return False
        try:
            return int(value) >= 1
        except (TypeError, ValueError):
            return False

    lock_report = payload.get("locked_reaction_filter_report")
    if lock_report is not None:
        lock_pointer = "/locked_reaction_filter_report/unaccounted_locked_reactions"
        if not isinstance(lock_report, dict):
            _add_error(
                "/locked_reaction_filter_report",
                "Locked reaction accounting report must be an object.",
                build_detail(
                    found_type=type(lock_report).__name__,
                    found_value=lock_report,
                ),
            )
        elif "unaccounted_locked_reactions" in lock_report:
            unaccounted = lock_report.get("unaccounted_locked_reactions")
            if isinstance(unaccounted, bool) or not isinstance(unaccounted, int) or unaccounted < 0:
                _add_error(
                    lock_pointer,
                    "Locked reaction accounting is malformed: "
                    "unaccounted_locked_reactions must be a non-negative integer.",
                    build_detail(
                        found_type=type(unaccounted).__name__,
                        found_value=unaccounted,
                        lock_report=lock_report,
                    ),
                )
            elif unaccounted > 0:
                _add_error(
                    lock_pointer,
                    f"Locked reaction accounting failed: {unaccounted} locked reaction(s) are neither active nor quarantined.",
                    # The report's own tallies say whether the shortfall is on
                    # the active or the quarantined side -- the whole question
                    # this error raises and never answered.
                    build_detail(
                        unaccounted=unaccounted,
                        lock_report=lock_report,
                    ),
                )

    for duplicate_norm in sorted(set(protein_pointer_by_norm) & set(complex_pointer_by_norm)):
        protein_row = next(
            row
            for row in proteins
            if isinstance(row, dict)
            and _normalize(_canonical(str(row.get("name", "")))) == duplicate_norm
        )
        duplicate_name = _canonical(str(protein_row.get("name", "")))
        duplicate_complex_row = next(
            (
                row
                for row in complexes
                if isinstance(row, dict)
                and _normalize(_canonical(str(row.get("name", "")))) == duplicate_norm
            ),
            None,
        )
        _add_error(
            protein_pointer_by_norm[duplicate_norm],
            f"Entity '{duplicate_name}' is declared as both a protein and a protein_complex; "
            f"entity types must be disjoint (complex declaration: {complex_pointer_by_norm[duplicate_norm]}).",
            # Both rows, because the fix is to delete one of them and only their
            # contents say which is the duplicate and which is the real entity.
            build_detail(
                normalized=duplicate_norm,
                protein_row=row_digest(protein_row, pointer=protein_pointer_by_norm[duplicate_norm]),
                protein_complex_row=row_digest(
                    duplicate_complex_row, pointer=complex_pointer_by_norm[duplicate_norm]
                ),
            ),
        )

    if int(stats.get("n_plus_tokens_remaining", 0)) != 0:
        _add_error(
            "/normalization_stats/n_plus_tokens_remaining",
            f"Expected 0 plus tokens, found {int(stats.get('n_plus_tokens_remaining', 0))}.",
            build_detail(
                n_plus_tokens_remaining=int(stats.get("n_plus_tokens_remaining", 0)),
                normalization_stats=stats,
            ),
        )

    for idx, row in enumerate(_safe_list(entities.get("compounds"))):
        if isinstance(row, dict):
            _check_forbidden(f"/entities/compounds/{idx}/name", str(row.get("name", "")), row)
    for idx, row in enumerate(_safe_list(entities.get("proteins"))):
        if isinstance(row, dict):
            _check_forbidden(f"/entities/proteins/{idx}/name", str(row.get("name", "")), row)
    for idx, row in enumerate(_safe_list(entities.get("proteins"))):
        if not isinstance(row, dict):
            continue
        pname = str(row.get("name", "")).strip()
        if not pname:
            continue
        pnorm = _normalize(_canonical(pname))
        if pnorm in generated_complex_norms or pname.casefold().endswith(" complex"):
            _add_error(
                f"/entities/proteins/{idx}",
                f"Generated protein complex wrapper '{pname}' must be listed under protein_complexes, not proteins.",
                # Two independent triggers share this message: the name collides
                # with a generated wrapper, or it merely ends in " complex". They
                # need different fixes (delete the duplicate vs. relocate the
                # row), so record which one fired.
                build_detail(
                    name=pname,
                    matched_generated_wrapper=pnorm in generated_complex_norms,
                    name_ends_with_complex=pname.casefold().endswith(" complex"),
                    row=row_digest(row),
                ),
            )
        species = protein_species_context(row)
        if not species:
            _add_error(
                f"/entities/proteins/{idx}",
                f"Protein '{pname}' is missing species/organism.",
                # protein_species_context reads several keys; showing the row
                # tells the reviewer whether the species is absent or merely
                # sitting under a key this resolver does not consult.
                row_digest(row),
            )
        ext_id = protein_external_identity(row)
        if not ext_id:
            _add_error(
                f"/entities/proteins/{idx}",
                f"Protein '{pname}' is missing a UniProt or DrugBank identifier.",
                row_digest(row),
            )
        # A placeholder that ships a plausible accession, or reports a "matched"
        # resolution, is the one shape every other check here waves through: the
        # identity gate above sees an identifier and stops. Strict export accepts
        # a *correctly formed* Unknown-backed placeholder and refuses one posing
        # as a real UniProt match.
        posing = placeholder_claims_real_identity(row)
        if posing:
            _add_error(
                f"/entities/proteins/{idx}",
                f"Protein '{pname}' is a placeholder presented as a real mapping ({posing}).",
                build_detail(
                    name=pname,
                    rule=posing,
                    identity_status="placeholder",
                    external_identity=ext_id,
                    row=row_digest(row),
                ),
            )
    for idx, row in enumerate(_safe_list(entities.get("protein_complexes"))):
        if not isinstance(row, dict):
            continue
        _check_forbidden(f"/entities/protein_complexes/{idx}/name", str(row.get("name", "")), row)
        if not is_generated_complex_wrapper(row):
            continue
        pcname = str(row.get("name") or idx).strip()
        if not protein_species_context(row):
            _add_error(
                f"/entities/protein_complexes/{idx}",
                f"Generated protein complex '{pcname}' is missing species/organism.",
                row_digest(row),
            )
        components = _safe_list(row.get("components"))
        if not components:
            _add_error(
                f"/entities/protein_complexes/{idx}/components",
                f"Generated protein complex '{pcname}' must include at least one protein component.",
                build_detail(
                    found_type=type(row.get("components")).__name__,
                    row=row_digest(row),
                ),
            )
            continue
        for cidx, component in enumerate(components):
            cname = _component_name_from_row(component)
            comp_identity = protein_external_identity(component)
            if not _has_positive_component_stoichiometry(component):
                _add_error(
                    f"/entities/protein_complexes/{idx}/components/{cidx}",
                    f"Generated protein complex '{pcname}' component '{cname or cidx}' is missing positive stoichiometry.",
                    build_detail(
                        component_name=cname,
                        stoichiometry=(
                            component.get("stoichiometry") if isinstance(component, dict) else None
                        ),
                        stoichiometry_type=type(
                            component.get("stoichiometry") if isinstance(component, dict) else None
                        ).__name__,
                        component=component,
                    ),
                )
            match = proteins_by_norm.get(_normalize(_canonical(cname))) if cname else None
            if match is None and comp_identity:
                match = proteins_by_uniprot.get(comp_identity.casefold())
            if match is None:
                _add_error(
                    f"/entities/protein_complexes/{idx}/components/{cidx}",
                    f"Generated protein complex '{pcname}' component '{cname or cidx}' does not resolve to a declared protein.",
                    # This is the gate's most common failure and the most opaque:
                    # the message names a component but not what the registry
                    # holds, so the reviewer cannot tell a typo from a genuinely
                    # undeclared protein. Both lookup keys and the near misses.
                    build_detail(
                        component_name=cname,
                        component_normalized=_normalize(_canonical(cname)) if cname else "",
                        component_identity=comp_identity,
                        did_you_mean=closest_names(
                            cname,
                            (str(declared.get("name", "")) for declared in proteins_by_norm.values()),
                        ),
                        declared_protein_count=len(proteins_by_norm),
                        component=component,
                    ),
                )
                continue
            if not protein_species_context(match):
                _add_error(
                    f"/entities/protein_complexes/{idx}/components/{cidx}",
                    f"Generated protein complex '{pcname}' component protein '{match.get('name')}' is missing species/organism.",
                    # The failing row is the declared protein, not the component
                    # that pointed at it -- so show the protein that must be fixed.
                    row_digest(match, pointer=protein_pointer_by_norm.get(_normalize(_canonical(cname)), "")),
                )
            if not protein_external_identity(match):
                _add_error(
                    f"/entities/protein_complexes/{idx}/components/{cidx}",
                    f"Generated protein complex '{pcname}' component protein '{match.get('name')}' is missing a UniProt or DrugBank identifier.",
                    row_digest(match, pointer=protein_pointer_by_norm.get(_normalize(_canonical(cname)), "")),
                )
            # An Unknown-backed functional complex is accepted -- that is the
            # whole point of the fallback -- but only when its component is the
            # real PathBank sentinel. A component *named* "Unknown" that does not
            # carry id 9659 / uniprot "Unknown" / the fallback rule is a
            # malformed placeholder, and it must not inherit the acceptance.
            if _normalize(_canonical(cname)) == _normalize(PATHBANK_UNKNOWN_PROTEIN_NAME) and not (
                is_pathbank_unknown_protein(match)
            ):
                _add_error(
                    f"/entities/protein_complexes/{idx}/components/{cidx}",
                    f"Generated protein complex '{pcname}' is backed by a malformed Unknown placeholder: "
                    f"component protein '{match.get('name')}' is not the PathBank Unknown sentinel "
                    f"({PATHBANK_UNKNOWN_PROTEIN_ID}).",
                    build_detail(
                        component_name=cname,
                        expected_pathbank_protein_id=PATHBANK_UNKNOWN_PROTEIN_ID,
                        expected_uniprot=PATHBANK_UNKNOWN_PROTEIN_UNIPROT,
                        expected_chosen_rule=PATHBANK_UNKNOWN_FALLBACK_RULE,
                        component_row=row_digest(match),
                    ),
                )

    for ridx, reaction in enumerate(_safe_list(processes.get("reactions"))):
        if not isinstance(reaction, dict):
            continue
        for side in ["inputs", "outputs"]:
            for tidx, token in enumerate(_safe_list(reaction.get(side))):
                if isinstance(token, str):
                    _check_forbidden(f"/processes/reactions/{ridx}/{side}/{tidx}", token, reaction)
        for key in ["enzymes", "modifiers"]:
            for midx, actor in enumerate(_safe_list(reaction.get(key))):
                if not isinstance(actor, dict):
                    continue
                actor_name = _actor_name_from_row(actor)
                if not actor_name:
                    continue
                _check_forbidden(f"/processes/reactions/{ridx}/{key}/{midx}", actor_name, actor)
                if _normalize(actor_name) not in protein_registry_norms:
                    _add_error(
                        f"/processes/reactions/{ridx}/{key}/{midx}",
                        f"Unknown protein/modifier reference: {actor_name}",
                        _unknown_reference_detail(actor, actor_name, protein_registry_names),
                    )

    for tidx, transport in enumerate(_safe_list(processes.get("transports"))):
        if not isinstance(transport, dict):
            continue
        for field in ["cargo_complex", "cargo"]:
            token = transport.get(field)
            if isinstance(token, str):
                _check_forbidden(f"/processes/transports/{tidx}/{field}", token, transport)
        for tridx, actor in enumerate(_safe_list(transport.get("transporters"))):
            if not isinstance(actor, dict):
                continue
            actor_name = _actor_name_from_row(actor)
            if not actor_name:
                continue
            _check_forbidden(f"/processes/transports/{tidx}/transporters/{tridx}", actor_name, actor)
            if _normalize(actor_name) not in protein_registry_norms:
                _add_error(
                    f"/processes/transports/{tidx}/transporters/{tridx}",
                    f"Unknown transporter reference: {actor_name}",
                    _unknown_reference_detail(actor, actor_name, protein_registry_names),
                )

    # These three catch bare ``Exception``, so a genuine bug in a validator and a
    # legitimate validation failure produce the same one-line error. The
    # exception class separates them: a ValueError is the validator rejecting the
    # payload, anything else is the validator itself breaking.
    for validator, pointer, label in (
        (lambda: validate_no_composites(payload), "/processes", "Composite"),
        (lambda: validate_registry_references(payload), "/processes", "Registry"),
        (
            lambda: validate_no_scaffold_modifiers(payload, report=rep),
            "/processes/reactions/*/enzymes",
            "Scaffold modifier",
        ),
    ):
        try:
            validator()
        except Exception as exc:  # noqa: BLE001
            _add_error(
                pointer,
                f"{label} validation failed: {exc}",
                build_detail(
                    exception_type=type(exc).__name__,
                    exception_message=str(exc),
                    validator=label,
                ),
            )

    from t2pw.pipeline.qa_graph import build_graph, connected_components, degrees, get_entities, node

    adj, meta = build_graph(payload)
    comps = connected_components(adj)
    deg = degrees(adj)
    n_edges = sum(len(v) for v in adj.values()) // 2
    main_size = max((len(c) for c in comps), default=0)
    n_nodes = len(adj)
    ents = get_entities(payload)
    protein_nodes = [node("protein", name) for name in sorted(ents.get("proteins", set()))]
    proteins_degree0 = sum(1 for pname in protein_nodes if deg.get(pname, 0) == 0)
    proteins_total = len(protein_nodes)
    proteins_attached = max(0, proteins_total - proteins_degree0)
    connectivity = {
        **meta,
        "n_nodes": n_nodes,
        "n_edges": n_edges,
        "n_components": len(comps),
        "main_component_size": main_size,
        "largest_component_pct": round((100.0 * main_size / n_nodes), 2) if n_nodes else 0.0,
        "n_isolated_nodes": sum(1 for _, d in deg.items() if d == 0),
        "proteins_degree0": proteins_degree0,
        "proteins_attached_pct": round((100.0 * proteins_attached / proteins_total), 2) if proteins_total else 100.0,
    }

    # Proteins declared as components of any protein_complex are degree-0 by design:
    # their network connection flows through the complex, not directly from reactions.
    # ORCH-792 (ORCH-789 C6): the same holds for the located-isolation check below; a
    # family-complex member with its own location row (ORAI2) is not "isolated".
    _complex_component_norms: Set[str] = {
        _normalize(_component_name_from_row(comp))
        for pc_row in complexes
        if isinstance(pc_row, dict)
        for comp in _safe_list(pc_row.get("components"))
        if _normalize(_component_name_from_row(comp))
    }
    located_norm_to_pointers: Dict[str, List[str]] = {}
    for idx, prow in enumerate(_safe_list(element_locations.get("protein_locations"))):
        if not isinstance(prow, dict):
            continue
        pname = _canonical(str(prow.get("protein", "")))
        if not pname:
            continue
        norm = _normalize(pname)
        located_norm_to_pointers.setdefault(norm, []).append(f"/element_locations/protein_locations/{idx}/protein")

    for protein_name in sorted(ents.get("proteins", set())):
        pnode = node("protein", protein_name)
        if deg.get(pnode, 0) > 0:
            continue
        norm = _normalize(protein_name)
        if norm in located_norm_to_pointers and norm not in _complex_component_norms:
            _add_error(
                located_norm_to_pointers[norm][0],
                f"{ISOLATED_LOCATED_PROTEIN_MESSAGE} {protein_name}",
                # A protein given a subcellular location but no edge means its
                # reactions reference it under a different spelling. The near
                # misses among nodes that DO have edges are the candidates.
                build_detail(
                    protein=protein_name,
                    normalized=norm,
                    location_pointers=located_norm_to_pointers[norm],
                    degree=deg.get(pnode, 0),
                    did_you_mean=closest_names(
                        protein_name,
                        (
                            other
                            for other in ents.get("proteins", set())
                            if deg.get(node("protein", other), 0) > 0
                        ),
                    ),
                ),
            )

    if enforce_all_proteins_connected and proteins_degree0 > 0:
        for protein_name in sorted(ents.get("proteins", set())):
            pnode = node("protein", protein_name)
            if deg.get(pnode, 0) == 0:
                pnorm = _normalize(protein_name)
                if pnorm in _complex_component_norms:
                    continue
                _add_error(
                    protein_pointer_by_norm.get(pnorm, f"/entities/proteins/{protein_name}"),
                    f"{DEGREE_ZERO_PROTEIN_MESSAGE} {protein_name}",
                    build_detail(
                        protein=protein_name,
                        normalized=pnorm,
                        # Stated explicitly because the exemption above is the
                        # first thing to check: a component of a declared complex
                        # is degree-0 by design and is skipped, so a protein that
                        # reaches this error is NOT one.
                        is_complex_component=pnorm in _complex_component_norms,
                        proteins_degree0=proteins_degree0,
                        proteins_total=proteins_total,
                        did_you_mean=closest_names(
                            protein_name,
                            (
                                other
                                for other in ents.get("proteins", set())
                                if deg.get(node("protein", other), 0) > 0
                            ),
                        ),
                    ),
                )

    details = {
        "normalization_stats": stats,
        "connectivity": connectivity,
        "errors": errors,
    }
    if errors:
        raise GateValidationError("Hard-gate validation failed after normalization.", details=details)
    return details


#: ``generation_reason`` of the wrapper :func:`relocate_complex_named_proteins`
#: builds; ``strict_quarantine`` reads it for D-113 section 1 (ORCH-773).
COMPLEX_NAMED_SOURCE_WRAPPER_REASON = "complex_named_source_entity_wrapper"


def relocate_complex_named_proteins(
    payload: Dict[str, Any],
    *,
    report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Relocate a source protein whose own name already ends in ' complex'.

    A RAG-assembled pathway can feed an ENZYME actor whose source name already
    ends in ' complex' (e.g. 'QTRT1/QTRT2 complex', a slash-joined heterodimeric
    subunit complex). The single-protein wrapper generator then produces a
    DOUBLED 'QTRT1/QTRT2 complex complex' wrapper while leaving the complex-named
    source sitting in ``entities.proteins`` — which the Stage 3 gate rejects
    ("Generated protein complex wrapper ... must be listed under
    protein_complexes, not proteins."). The prior guards only stopped GENERATED
    wrappers from leaking back into ``proteins``; none of them fired for a bare
    inbound source name ending in "complex". This pass is the authoritative
    safety net: it moves the complex-named row under ``protein_complexes``,
    renames the surviving protein to its subunit form, collapses any
    mapping-doubled wrapper, and rewrites every reference. It repairs both
    freshly-fed and already-cached doubled names.
    """
    rep = report if isinstance(report, dict) else _new_report()
    summary = _safe_dict(rep.setdefault("summary", {}))
    summary.setdefault("complex_named_proteins_relocated", 0)
    rep.setdefault("actions", [])

    _, proteins, complexes = _entity_lists(payload)

    identity_fields = (
        "uniprot",
        "mapped_ids",
        "pathbank_protein_id",
        "species",
        "organism",
        "species_ref",
        "mapping_meta",
    )
    external_fields = ("uniprot", "mapped_ids", "pathbank_protein_id")

    for protein_row in list(proteins):
        if not isinstance(protein_row, dict):
            continue
        complex_name = _canonical(str(protein_row.get("name", "")))
        if not complex_name or not complex_name.casefold().endswith(" complex"):
            continue
        if _is_biochemical_colon_name(complex_name):
            continue
        subunit_name = _canonical(complex_name[: -len(" complex")])
        if not subunit_name or _normalize(subunit_name) == _normalize(complex_name):
            continue
        doubled_name = f"{complex_name} complex"

        # 1. Resolve the target protein_complex row.
        target = _find_entity_row(complexes, complex_name)
        if target is None:
            doubled = _find_entity_row(complexes, doubled_name)
            if doubled is not None:
                # Collapse the mapping-doubled wrapper in place.
                doubled["name"] = complex_name
                target = doubled
            else:
                target = {
                    "name": complex_name,
                    "class": "protein_complex",
                    "generated": True,
                    "generation_reason": COMPLEX_NAMED_SOURCE_WRAPPER_REASON,
                    "confidence": 0.8,
                    "provenance": "inferred",
                    "components": [],
                }
                complexes.append(target)
        if not protein_species_context(target):
            species = protein_species_context(protein_row)
            if species:
                target["species"] = species

        # 2. Rename the protein to its subunit form (merge into an existing row).
        existing_sub = _find_entity_row(proteins, subunit_name)
        if existing_sub is not None and existing_sub is not protein_row:
            for key in identity_fields:
                if key in protein_row and key not in existing_sub:
                    existing_sub[key] = deepcopy(protein_row[key])
            _remove_entity(proteins, complex_name)
            sub_row = existing_sub
        else:
            protein_row["name"] = subunit_name
            sub_row = protein_row

        # 3. One component referencing the subunit, carrying external identity.
        prior_component: Optional[Dict[str, Any]] = None
        for existing_component in _safe_list(target.get("components")):
            if isinstance(existing_component, dict):
                prior_component = existing_component
                break
        component: Dict[str, Any] = {"name": subunit_name, "stoichiometry": 1}
        for source in (sub_row, prior_component):
            if not isinstance(source, dict):
                continue
            for key in external_fields:
                if key not in component and source.get(key) not in (None, "", {}, []):
                    component[key] = deepcopy(source[key])
        target["components"] = [component]

        # 4. Rewrite every reference: doubled_name -> complex_name, and mark any
        #    actor that now resolves to complex_name as a protein_complex.
        complex_norm = _normalize(complex_name)
        doubled_norm = _normalize(doubled_name)

        def _rewrite_actor(row: Any) -> None:
            if not isinstance(row, dict):
                return
            for field in [
                "entity",
                "protein",
                "protein_name",
                "protein_complex",
                "enzyme",
                "modifier",
                "name",
            ]:
                value = row.get(field)
                if not isinstance(value, str):
                    continue
                if _normalize(value) == doubled_norm:
                    row[field] = complex_name
                if _normalize(str(row.get(field, ""))) == complex_norm:
                    row["entity_type"] = "protein_complex"

        reactions, transports = _process_lists(payload)
        for reaction in reactions:
            if not isinstance(reaction, dict):
                continue
            for key in ("enzymes", "modifiers"):
                for actor in _safe_list(reaction.get(key)):
                    _rewrite_actor(actor)
        for transport in transports:
            if not isinstance(transport, dict):
                continue
            for actor in _safe_list(transport.get("transporters")):
                _rewrite_actor(actor)
        processes = _safe_dict(payload.get("processes"))
        for interaction in _safe_list(processes.get("interactions")):
            if not isinstance(interaction, dict):
                continue
            for field in ("entity_1", "entity_2"):
                if (
                    isinstance(interaction.get(field), str)
                    and _normalize(interaction[field]) == doubled_norm
                ):
                    interaction[field] = complex_name
        element_locations = _safe_dict(payload.get("element_locations"))
        for loc in _safe_list(element_locations.get("protein_locations")):
            if (
                isinstance(loc, dict)
                and isinstance(loc.get("protein"), str)
                and _normalize(loc["protein"]) == doubled_norm
            ):
                loc["protein"] = complex_name
        for other in complexes:
            if not isinstance(other, dict) or other is target:
                continue
            comps = other.get("components")
            if not isinstance(comps, list):
                continue
            for i, comp in enumerate(comps):
                if isinstance(comp, dict):
                    for field in ("name", "protein", "entity", "protein_name"):
                        if (
                            isinstance(comp.get(field), str)
                            and _normalize(comp[field]) == doubled_norm
                        ):
                            comp[field] = complex_name
                elif isinstance(comp, str) and _normalize(comp) == doubled_norm:
                    comps[i] = complex_name

        summary["complex_named_proteins_relocated"] = (
            int(summary.get("complex_named_proteins_relocated", 0)) + 1
        )
        rep["actions"].append(
            {
                "type": "complex_named_protein_relocated",
                "from": complex_name,
                "protein": subunit_name,
                "complex": complex_name,
            }
        )

    _dedupe_named_rows(proteins)
    _dedupe_named_rows(complexes)
    return payload


def _relocate_entity_locations(
    payload: Dict[str, Any],
    name: str,
    *,
    to_list_key: str,
    to_field: str,
) -> int:
    """Move every element_locations row for ``name`` into another location list.

    A relocated entity that leaves its ``compound_locations`` row behind is worse
    than one that was never relocated: pwml/ir.py builds locations from the
    location list, and a nucleic acid whose only location row lives under
    ``compound_locations`` would be exported as a compound location pointing at
    an entity that no longer exists in ``entities.compounds``. ensure_autostates
    runs long before this pass and had already written a ``compound_locations``
    row for 'pmrHFIJKLM operon' in run 2026-07-28_0919, so this is not a
    hypothetical.
    """

    element_locations = payload.get("element_locations")
    if not isinstance(element_locations, dict):
        return 0
    norm = _normalize(name)
    if not norm:
        return 0
    source_fields = {
        "compound_locations": "compound",
        "protein_locations": "protein",
        "protein_complex_locations": "protein_complex",
        "nucleic_acid_locations": "nucleic_acid",
        "element_collection_locations": "element_collection",
    }
    moved = 0
    for list_key, field in source_fields.items():
        if list_key == to_list_key:
            continue
        rows = element_locations.get(list_key)
        if not isinstance(rows, list):
            continue
        keep: List[Any] = []
        for row in rows:
            if isinstance(row, dict) and _normalize(str(row.get(field, ""))) == norm:
                moved_row = deepcopy(row)
                moved_row.pop(field, None)
                moved_row[to_field] = _canonical(name)
                target = element_locations.setdefault(to_list_key, [])
                if isinstance(target, list):
                    target.append(moved_row)
                moved += 1
                continue
            keep.append(row)
        if len(keep) != len(rows):
            element_locations[list_key] = keep
    if moved:
        element_locations[to_list_key] = _dedupe_location_rows(
            _safe_list(element_locations.get(to_list_key)), key_name=to_field
        )
    return moved


def enforce_entity_type_consistency(
    payload: Dict[str, Any],
    *,
    report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Entity-TYPE gate: does the bucket a row sits in agree with what it names?

    THE DEFECT. Run 2026-07-28_0919, PMC13278307 ("An Overview of Mobile Colistin
    Resistance (mcr) Genes"), strict leg: PASS, 2098s, 14 reactions, 0 gate
    errors, 200,266-byte PWML -- and six of its 35 entity rows are DNA filed as
    molecules. 'pmrHFIJKLM operon', an LPS-modification operon, sat in
    ``entities.compounds`` and was therefore queried against PathBank compound
    tables; 'arnBCADTEF operon', 'pmrCAB operon', 'mcr genes', 'arnBCADTEF' and
    'pmrHFIJKLM' sat in ``entities.proteins`` and were queried against UniProt,
    which answered 'pmrHFIJKLM' with P03023 "Lactose operon repressor" and
    'mcr genes' with P08235, the human mineralocorticoid receptor.

    The origin is one line of RAG synthesis (rag/synthesize.py:1054,
    ``is_protein = key in enzyme_names``): the bucket is chosen by GRAMMATICAL
    ROLE -- appeared in some reaction's ``enzymes[]`` means protein, appeared
    anywhere else means compound -- and no type judgement is made anywhere. That
    is why the same DNA landed in two different buckets in one payload:
    'pmrHFIJKLM' (an enzymes[] slot) under proteins, 'pmrHFIJKLM operon' (a
    reaction input) under compounds.

    WHY THE GATE IS HERE AND NOT AT THE ORIGIN. This pass is a type gate over the
    assembled payload rather than a patch to the RAG bucketer, so it also covers
    the audit patcher, the gap resolver and Stage 1 -- every producer that can
    write an entity row -- and it runs at the last point where a bucket change
    still reaches the database: streamlit_app.py normalizes at :2197 and does the
    authoritative map_payload at :2787, so a row moved here is looked up in the
    right database (or, for nucleic acids, in none: map_ids
    ._DIRECTLY_MAPPED_ENTITY_BUCKETS excludes the bucket and stamps
    ``not_applicable`` instead).

    WHAT IT DOES, AND THE TWO THINGS IT DELIBERATELY DOES NOT DO.

    1. RELOCATE, but only on the explicit-noun rule and only for a row nothing
       has pinned. 'X operon' / 'X genes' is unambiguously DNA, so such a row is
       moved into ``entities.nucleic_acids`` -- a bucket the exporter has always
       supported (pwml/ir.py:1394 lists ``nucleic_acid`` as a legal
       ``reaction_member``, and writer.py emits
       ``reaction_nucleic_acid_visualizations``) but that the Stage-3 registry
       validator did not know existed until this change.

    2. FLAG, never move, when the row is pinned. A name used as an enzyme,
       modifier or transporter, or as a component of a protein_complex, cannot
       leave proteins/protein_complexes: those slots are checked against
       ``protein_registry_norms``, so moving the row would manufacture a hard
       gate error ("Unknown protein/modifier reference: mcr genes") out of a
       correction. It is also the *defensible* reading -- "the pmrHFIJKLM operon
       catalyses lipid A modification" is a claim about the operon's protein
       products, so ``proteins`` is the closer of the two available answers. Five
       of the run's six rows are pinned this way; the row is stamped with
       ``entity_type_gate`` so the mapper, the reviewer and the report can all
       see the disagreement instead of the run silently claiming a protein.

    3. NOT relocated: the mirror-image defect in the same payload, 'PhoP' (a
       DNA-binding response regulator) and 'phosphorylated PhoP' filed as
       compounds. Moving a compound into ``proteins`` at this point in the
       pipeline manufactures two NEW hard gate errors per row -- "Protein 'PhoP'
       is missing species/organism" and "... is missing a UniProt or DrugBank
       identifier" -- because Stage 2 mapping already ran at streamlit_app.py
       :2065 and stamped identity only on rows that were proteins then. Turning
       that PASS into a FAIL is not a fix. The identifier itself is already
       stopped: 92e1192's name-plausibility gate rejects PhoP -> NAD
       (CHEBI:15846 / KEGG C00003 / CAS 53-84-9). The correct home for that half
       of the class is the pre-mapping seam, which this pass cannot reach.

    Never raises, never deletes, and never fails a run: worst case it stamps
    metadata and increments two counters.
    """

    rep = report if isinstance(report, dict) else _new_report()
    summary = _safe_dict(rep.setdefault("summary", {}))
    summary.setdefault("nucleic_acid_named_entities_relocated", 0)
    summary.setdefault("entity_type_mismatches_flagged", 0)
    rep.setdefault("actions", [])

    entities = _safe_dict(payload.setdefault("entities", {}))
    compounds, proteins, complexes = _entity_lists(payload)

    # Names that cannot leave the protein registry without breaking a gate.
    pinned_norms = _catalyst_reference_norms(payload)
    for complex_row in complexes:
        if not isinstance(complex_row, dict):
            continue
        for component in _safe_list(complex_row.get("components")):
            component_norm = _normalize(_component_name_from_row(component))
            if component_norm:
                pinned_norms.add(component_norm)

    source_buckets = (
        ("compounds", compounds),
        ("proteins", proteins),
        ("protein_complexes", complexes),
    )

    for bucket_name, rows in source_buckets:
        for row in list(rows):
            if not isinstance(row, dict):
                continue
            name = _canonical(str(row.get("name", "")))
            if not name:
                continue
            rule = nucleic_acid_name_verdict(name)
            if not rule:
                continue

            prior = _safe_dict(row.get("entity_type_gate"))
            pinned = _normalize(name) in pinned_norms
            relocatable = rule == "gene_or_operon_noun" and not pinned

            if not relocatable:
                # Idempotent: normalize_process_payload runs a second time inside
                # pwml/writer.py:2650 on the already-normalized payload, and a
                # duplicated action entry would double every count in the report.
                if prior.get("rule") == rule and prior.get("action") == "kept_in_place":
                    continue
                # Both facts are recorded, not just the binding one: a reviewer
                # reading 'mcr genes' in entities.proteins needs to know both
                # that its name says DNA and that the reason it is still a
                # protein is the actor registry, not a weak rule.
                row["entity_type_gate"] = {
                    "declared_bucket": bucket_name,
                    "name_denotes": "nucleic_acid",
                    "rule": rule,
                    "action": "kept_in_place",
                    "pinned_by_actor_reference": pinned,
                    "reason": (
                        "referenced as an enzyme/modifier/transporter or as a protein_complex "
                        "component; relocating would break the actor registry"
                        if pinned
                        else "gene-cluster shape is advisory only, not an explicit nucleic-acid noun"
                    ),
                }
                summary["entity_type_mismatches_flagged"] = (
                    int(summary.get("entity_type_mismatches_flagged", 0)) + 1
                )
                rep["actions"].append(
                    {
                        "type": "entity_type_mismatch_flagged",
                        "name": name,
                        "declared_bucket": bucket_name,
                        "name_denotes": "nucleic_acid",
                        "rule": rule,
                    }
                )
                continue

            _remove_entity(rows, name)
            stripped: List[str] = []
            row_fields, mapped_id_keys = _BUCKET_IDENTITY_FIELDS.get(bucket_name, ((), ()))
            mapped_ids = row.get("mapped_ids")
            for field in row_fields:
                if row.pop(field, None) not in (None, "", {}, []):
                    stripped.append(field)
            if isinstance(mapped_ids, dict):
                for field in mapped_id_keys:
                    if mapped_ids.pop(field, None) not in (None, "", {}, []):
                        stripped.append(f"mapped_ids.{field}")
            row["class"] = "nucleic_acid"
            row["entity_type_gate"] = {
                "declared_bucket": bucket_name,
                "name_denotes": "nucleic_acid",
                "rule": rule,
                "action": "relocated_to_nucleic_acids",
                "stripped_identifier_fields": stripped,
            }
            nucleic_acids = entities.setdefault("nucleic_acids", [])
            if not isinstance(nucleic_acids, list):
                nucleic_acids = []
                entities["nucleic_acids"] = nucleic_acids
            nucleic_acids.append(row)
            _dedupe_named_rows(nucleic_acids)
            locations_moved = _relocate_entity_locations(
                payload,
                name,
                to_list_key="nucleic_acid_locations",
                to_field="nucleic_acid",
            )
            summary["nucleic_acid_named_entities_relocated"] = (
                int(summary.get("nucleic_acid_named_entities_relocated", 0)) + 1
            )
            rep["actions"].append(
                {
                    "type": "entity_relocated_to_nucleic_acids",
                    "name": name,
                    "from_bucket": bucket_name,
                    "rule": rule,
                    "stripped_identifier_fields": stripped,
                    "element_locations_moved": locations_moved,
                }
            )

    return payload


def normalize_process_payload(
    payload: Dict[str, Any],
    *,
    on_checkpoint: Optional[Callable[[str, Dict[str, Any], Dict[str, Any]], None]] = None,
    mode: ExportMode = DEFAULT_EXPORT_MODE,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run the Stage-3 normalization passes.

    ``mode`` selects the export policy. ``"pathwhiz"`` (the default) is today's
    behaviour, unchanged. ``"research"`` keeps content that strict mode deletes
    to satisfy the PathWhiz importer -- disconnected proteins, process-orphan
    proteins, non-protein catalysts -- and records each preserved row in
    ``report["actions"]`` so nothing is dropped silently. The mode is published
    on the report because every pass and nested helper already receives it.

    A relaxation is only coherent if the gate that follows it relaxes too: the
    post-normalization gate below is therefore called with
    ``enforce_all_proteins_connected=not is_research(mode)``, because it used to
    be handed an unconditional ``True`` and then raised on the very orphans this
    mode had just chosen to keep (4 of PMC12444477's 30 research-mode gate errors
    in run 2026-07-28_0919 existed for no other reason).
    """

    data = deepcopy(payload)
    report = _new_report()
    # Only stamped for research runs, so a strict report dict stays byte-identical.
    if is_research(mode):
        report["export_mode"] = RESEARCH

    def _checkpoint(name: str) -> None:
        if on_checkpoint is not None:
            on_checkpoint(name, data, report)

    force_reactions_non_spontaneous(data, report=report)
    _checkpoint("force_reactions_non_spontaneous")
    # Step 0 — collapse biochemical synonyms before any other pass so that all
    # downstream logic sees consistent canonical names (Issue 3).
    apply_biochemical_aliases(data, report=report)
    _checkpoint("apply_biochemical_aliases")
    normalize_composites(data, report=report)
    _checkpoint("normalize_composites")
    rewrite_reactions_to_complex_states(data, report=report)
    _checkpoint("rewrite_reactions_to_complex_states")
    cleanup_disallowed_complexes(data, report=report)
    _checkpoint("cleanup_disallowed_complexes")
    ensure_autostates(data, report=report)
    _checkpoint("ensure_autostates")
    # Backfill missing reaction compartments from participant entity locations (Issue 4).
    backfill_reaction_compartments(data, report=report)
    _checkpoint("backfill_reaction_compartments")
    attach_transporters_from_evidence(data, report=report)
    _checkpoint("attach_transporters_from_evidence")
    attach_enzymes_from_reaction_evidence(data, report=report)
    _checkpoint("attach_enzymes_from_reaction_evidence")
    promote_interaction_enzymes(data, report=report)
    _checkpoint("promote_interaction_enzymes")
    promote_catalysts(data, report=report)
    _checkpoint("promote_catalysts")
    canonicalize_same_as_aliases(data, report=report)
    _checkpoint("canonicalize_same_as_aliases")
    normalize_process_actor_schema(data, report=report)
    _checkpoint("normalize_process_actor_schema")
    relocate_complex_named_proteins(data, report=report)
    _checkpoint("relocate_complex_named_proteins")
    # Placed here, in the bucket-relocation neighbourhood, for two reasons that
    # are both about ordering rather than taste. It must run AFTER
    # normalize_process_actor_schema and relocate_complex_named_proteins, because
    # those are the passes that decide what the final actor rows and complex
    # components are and the type gate reads exactly those to decide what it is
    # allowed to move. It must run BEFORE run_strict_post_normalization_gates and
    # before the orphan/disconnected cleanups, because those judge rows by the
    # bucket they are sitting in -- in run 2026-07-28_0919 the strict gate
    # certified 'pmrHFIJKLM operon' as a compound and 'mcr genes' as a protein
    # with 0 errors, which is the outcome this pass exists to stop.
    enforce_entity_type_consistency(data, report=report)
    _checkpoint("enforce_entity_type_consistency")
    drop_unresolved_complex_component_proteins(data, report=report)
    _checkpoint("drop_unresolved_complex_component_proteins")
    dedupe_processes(data, report=report)
    _checkpoint("dedupe_processes")
    # Reaction classification must run before orphan cleanup. Otherwise a protein
    # attached only to a rejected/quarantined reaction remains long enough to fail
    # the final identity/connectivity gate even though it is no longer exportable.
    # Both passes exist to pre-empt the degree-0 identity/connectivity gate by
    # deleting the offending proteins. In research mode the gate only flags, so
    # deleting is pure content loss: a not-yet-wired protein from a novel paper
    # is exactly what the reviewer needs to see. Keep it and say so.
    if is_research(mode):
        _note_research_relaxation(
            report,
            action="destructive_cleanup_skipped",
            passes=["drop_process_orphan_proteins", "prune_disconnected_proteins"],
            reason="disconnected/orphan proteins are preserved for review instead of deleted",
        )
        _note_research_relaxation(
            report,
            action="connectivity_gate_not_enforced",
            gate="run_strict_post_normalization_gates.enforce_all_proteins_connected",
            reason=(
                "the degree-0 protein rule is the rule the two skipped passes exist to "
                "satisfy; enforcing it here would fail the run on exactly the rows this "
                "mode chose to keep"
            ),
        )
    # Both passes now take the mode themselves: research keeps every unused
    # protein and flags it (which is what the relaxation notes above describe),
    # strict quarantines it. Calling them in both modes is what makes the
    # research-mode census -- ``unused_proteins_flagged_for_review`` -- exist at
    # all; skipping them outright produced no record of what was preserved.
    drop_process_orphan_proteins(data, report=report, mode=mode)
    _checkpoint("drop_process_orphan_proteins")
    prune_disconnected_proteins(data, report=report, mode=mode)
    _checkpoint("prune_disconnected_proteins")
    try:
        gate_details = run_strict_post_normalization_gates(
            data,
            report=report,
            # WHY this is no longer an unconditional True. The two passes above are
            # skipped in research mode precisely so that a not-yet-wired protein from
            # a novel paper survives to the reviewer; passing True here then judged
            # those survivors by the strict rule and raised GateValidationError on
            # them. PMC12444477's research run in 2026-07-28_0919 carried 30 gate
            # errors, and 4 of them ("Protein has degree 0 after normalization") were
            # manufactured by this contradiction alone -- the mode relaxed, then
            # failed itself for having relaxed.
            #
            # This is the smaller of the two available fixes. The alternative, adding
            # a ``mode`` parameter to run_strict_post_normalization_gates, would touch
            # a function with five call sites (streamlit_app.py:2494 and :2892 pass
            # True, interactive_curator.py:538 passes False, streamlit_app.py:4691
            # passes nothing) and would have to define mode semantics for each of
            # them. The flag already IS the knob for this exact rule, so making it
            # follow the same condition as the skip keeps the decision in the one
            # place that made the decision. Strict mode still passes True.
            #
            # NOT covered by this flag, and deliberately left alone: the "Located
            # protein is isolated in connectivity graph" check (:4243-4252) is
            # unconditional and can still fire for a preserved orphan that has an
            # element_locations row. Gating it on this flag would change
            # interactive_curator, which passes False today and still wants that
            # error. In research mode such an error is now recorded as a review flag
            # by batch/driver.py instead of failing the run.
            enforce_all_proteins_connected=not is_research(mode),
        )
        report["gate"] = {"ok": True, **gate_details}
    except GateValidationError as exc:
        gate_details = _safe_dict(exc.details)
        report["gate"] = {"ok": False, **gate_details}
        report.setdefault("actions", []).append(
            {
                "type": "normalization_gate_failed",
                "error_count": len(_safe_list(gate_details.get("errors"))),
            }
        )
    report["gate_details"] = report["gate"]
    _safe_dict(report.setdefault("summary", {}))["gate_error_count"] = len(
        _safe_list(_safe_dict(report.get("gate")).get("errors"))
    )
    _checkpoint("run_strict_post_normalization_gates")
    from t2pw.pipeline.stage_contracts import validate_post_normalization

    actor_contract = validate_post_normalization(data, {"ok": True, "errors": []})
    if is_research(mode):
        # ``validate_post_normalization`` never raises, so in strict mode this
        # assert is what actually turns a canonical-actor-row finding into an
        # abort. Research mode records the same finding and continues.
        if actor_contract.get("ok") is not True:
            _note_research_relaxation(
                report,
                action="actor_contract_flagged",
                reason="canonical actor-row contract failed; strict mode aborts here",
                errors=_safe_list(actor_contract.get("errors")),
            )
            report["actor_contract"] = actor_contract
    else:
        assert actor_contract.get("ok") is True, actor_contract.get("errors")
    _stamp_protein_export_policy(data, report)
    return data, report


def _stamp_protein_export_policy(payload: Dict[str, Any], report: Dict[str, Any]) -> None:
    """Publish this stage's protein-policy counters onto the payload.

    Stage 6 (``map_ids.map_payload``) owns the full census, but two of the six
    numbers can only be counted here -- a promotion this stage refused and a row
    it quarantined leave no trace in the mapped payload. Carrying them on the
    payload is what lets the mapping report print one complete census instead of
    a number that silently starts at zero.
    """

    summary = _safe_dict(report.get("summary"))
    block = payload.get("protein_export_policy")
    if not isinstance(block, dict):
        block = {}
        payload["protein_export_policy"] = block
    existing = _safe_dict(block.get("summary"))
    existing.update(
        {
            "false_protein_promotions_blocked": int(
                summary.get("false_protein_promotions_blocked", 0)
            ),
            "unused_proteins_quarantined": int(summary.get("unused_proteins_quarantined", 0)),
            "unused_proteins_flagged_for_review": int(
                summary.get("unused_proteins_flagged_for_review", 0)
            ),
        }
    )
    block["summary"] = existing
    block["stage"] = "post_normalization"
