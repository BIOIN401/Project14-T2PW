from __future__ import annotations

import logging
import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from t2pw.pipeline.name_keys import reference_key
from t2pw.mapping.compound_confirm import confirm_candidate
from t2pw.pipeline.entity_identity import (
    component_stoichiometry,
    is_generated_complex_wrapper as _is_generated_complex_row,
    protein_external_identity as _protein_external_id,
    protein_species_context as _entity_species_context,
)
from t2pw.pwml.compound_resolution import _compound_external_ids, _resolve_compound_rows
from t2pw.pwml.compound_templates import select_compound_template_id
from t2pw.pwml.interaction_types import (  # noqa: F401 -- re-exported: the names ir.py always had
    PWML_INTERACTION_EDGE_TEMPLATES,
    PWML_INTERACTION_TYPES,
    RELATIONSHIP_TYPE_NOT_STATED,
    _interaction_type_key,
    interaction_relationship_word,
    pwml_export_interaction_type,
    pwml_interaction_type,
    relationship_stated,
)
from t2pw.pwml.db_resolver import PathWhizCompoundResolver, apply_compound_db_resolution, normalize_chebi_id
from t2pw.pwml.name_index import PathwhizNameIndex, default_name_index

logger = logging.getLogger(__name__)

# Sentinel so callers can pass ``name_index=None`` to explicitly disable the
# offline canonicalization, distinct from "not provided -> load the default".
_NAME_INDEX_UNSET = object()

#: Kinds whose name a protein endpoint must not share (ORCH-754b round 2): an endpoint
#: named like a nucleic acid, compound or element collection as well as a protein could
#: mean either -- an sRNA's ``entC`` mRNA target, say -- so it is never drawn as the protein.
AMBIGUOUS_ENDPOINT_KINDS = ("compound", "nucleic_acid", "element_collection")


#: D-W24 (1): the modifier roles that are not catalysis, and the interaction each becomes.
MODIFIER_ROLE_INTERACTION_TYPES = {"activator": "Activation", "inhibitor": "Inhibition"}
MODIFIER_ROLE_VERBS = {"activator": "activates", "inhibitor": "inhibits"}


#: GTP / GDP: currency for anchoring, absent from the writer's currency tables (which also drive layout).
_ANCHOR_EXTRA_CURRENCY = {"names": {"gtp", "gdp", "guanosine triphosphate", "guanosine diphosphate"},
                          "kegg": {"C00044", "C00035"}}


def _is_currency_anchor(entity: Optional[Dict[str, Any]]) -> bool:
    """A currency compound, by the writer's exact-name / KEGG / ChEBI classifier (no acyl-CoA suffix rule,
    so OSB-CoA stays a defining participant) plus GTP / GDP."""
    if not entity or entity.get("entity_type") != "compound":
        return False
    from t2pw.pwml.writer import _currency_name_token, _is_chain_hub_compound_record  # function-local: writer imports ir

    if _is_chain_hub_compound_record(entity):
        return True
    return (_currency_name_token(entity.get("name")) in _ANCHOR_EXTRA_CURRENCY["names"]
            or str(entity.get("kegg_id") or "").strip().upper() in _ANCHOR_EXTRA_CURRENCY["kegg"])


def _evidence_names(evidence: str, entity: Optional[Dict[str, Any]], *more: Any) -> bool:
    """Does the quote name ``entity`` (any of its names) or one of ``more``?"""
    entity = entity or {}
    text = evidence.casefold()
    aliases = [*_safe_list(entity.get("synonyms")), *more,
               *(entity.get(f) for f in ("name", "raw_name", "short_name", "common_name"))]
    for alias in aliases:
        a = _canonical(alias).casefold()
        for variant in (a, a[: -len(" complex")] if a.endswith(" complex") else ""):
            if len(variant) >= 2 and variant in text:
                return True
    return False


def interaction_pwml_verdict(
    raw_type: Any,
    endpoints: Sequence[Tuple[str, Optional[Dict[str, Any]]]],
    ambiguous_endpoints: Sequence[Dict[str, Any]] = (),
) -> Dict[str, Any]:
    """What the PWML export does with one interaction, given its resolved endpoints.

    Text outputs never recompute this: the human-facing record
    (``app.reaction_evidence``) reads the verdict back out of the built IR.

    ``endpoints`` is ``(entity_type, payload row)`` for each side that resolved.
    Returns ``pwml_type`` (``""`` for a word with no PathWhiz type), ``reason`` (``""`` when the row
    is drawn) and ``unwrappable_proteins``. A bare protein cannot be drawn (PathWhiz has
    no protein interaction member). Stage 6 wraps a protein endpoint only when it has a
    species and a UniProt/DrugBank identity, and also refuses some that do (the Unknown
    sentinel, a name another complex already holds, an ambiguous alias), so a protein
    still bare here gets the missing piece named when one is missing, and otherwise
    ``bare_protein_endpoint``: no wrapper exists in this payload, for whatever reason.
    ``ambiguous_endpoints`` lists protein endpoints whose written name also names one of
    :data:`AMBIGUOUS_ENDPOINT_KINDS`; such a row is ``ambiguous_protein_endpoint`` first.
    """
    pwml_type = pwml_export_interaction_type(raw_type)
    verdict: Dict[str, Any] = {"pwml_type": pwml_type, "reason": "", "unwrappable_proteins": []}
    if not pwml_type:
        verdict["reason"] = "untyped_interaction"
        return verdict
    proteins = [row or {} for entity_type, row in endpoints if entity_type == "protein"]
    if not proteins:
        return verdict
    if ambiguous_endpoints:
        verdict["reason"] = "ambiguous_protein_endpoint"
        verdict["ambiguous_endpoints"] = [dict(a) for a in ambiguous_endpoints]
        return verdict
    for row in proteins:
        missing = [
            label
            for label, present in (
                ("species", _entity_species_context(row)),
                ("external_identity", _protein_external_id(row)),
            )
            if not present
        ]
        if missing:
            verdict["unwrappable_proteins"].append({"name": _canonical(row.get("name")), "missing": missing})
    missing_any = {label for u in verdict["unwrappable_proteins"] for label in u["missing"]}
    verdict["reason"] = (
        "protein_endpoint_missing_"
        + "_and_".join(label for label in ("species", "external_identity") if label in missing_any)
        if missing_any
        else "bare_protein_endpoint"
    )
    return verdict


#: The field a compound row carries once compound resolution has ruled on it.
#: Written on **every** row by the resolution machinery -- ``matched``,
#: ``unmatched``, ``legacy_id_unverified``, ``identity_refused_review_required``
#: or ``matched_offline_name_index`` -- so its presence is the verdict and its
#: absence means no resolution ever ran on the row.
COMPOUND_RESOLUTION_VERDICT_FIELD = "db_status"

#: Where the pre-freeze sequence records, **on the payload**, whether a live
#: PathBank resolution DB was actually consulted before the freeze.
#:
#: ``_emit_canonicalization_preflight`` decides whether to warn from
#: ``report["db_resolution"]["available"]``, and D-032 clause 6 (LOCKED) rules
#: ``preflight`` product-visible export content rather than a diagnostic. The
#: value is produced at ``compound_resolution.py:485``, from
#: ``db_resolver.available()`` after a ``None`` resolver has been replaced by
#: ``PathBankDbResolver.from_env()`` -- so reproducing it here would be the
#: exporter probing an external service after the freeze, which D-015 forbids
#: outright. It is **carried**, never inferred.
#:
#: Nor is it inferable from the rows. On an all-legacy population every row
#: carries a ``pathbank_compound_id``, so ``compound_resolution.py:504`` takes
#: the legacy branch and ``continue``s before the resolver is consulted: the
#: resolved rows are byte-identical while ``available`` differs.
#:
#: The payload is the carrier for the same reason
#: :data:`SPECIES_CANONICALIZATION_FIELD` is -- it is the one object every
#: export entry point hands to :func:`build_pwml_ir`, and it survives the
#: freeze, the JSON round trip and ``deepcopy`` intact. It is provenance, not
#: biology: the name is not in ``canonical_hash.GRAPH_FIELDS`` or
#: ``GRAPH_SECTIONS``, so the graph hash never sees it, and nothing projects it
#: into the IR, so the emitted PWML is unchanged.
PREFREEZE_DB_RESOLUTION_FIELD = "prefreeze_db_resolution"

#: ORCH-787 (D-118 § 2). The marker ``strict_quarantine.PREFREEZE_DUPLICATE_OMISSION_FIELD``
#: (same string, asserted equal in ``tests/test_orch787_duplicate_rows_consolidated.py``;
#: a literal so this module's imports do not change) and the blocking IR error a row
#: still carrying it raises.
UNPROVEN_DUPLICATE_MARKER_FIELD = "prefreeze_duplicate_omission"
UNPROVEN_DUPLICATE_ROW_CODE = "PWML_IR_UNPROVEN_DUPLICATE_COMPOUND_ROW"


class UnresolvedCompoundRowError(RuntimeError):
    """A compound row reached the exporter carrying no resolution verdict.

    D-015 (LOCKED) puts compound identity resolution **before** the canonical
    freeze and ``PRODUCT_CONTRACT`` §5 forbids an exporter to "add, remove,
    resolve or reinterpret biological content after the canonical graph is
    frozen". So the exporter refuses such a row loudly rather than resolving it
    late: no defaulted verdict, no warn-and-continue, no silent drop.
    """

    code = "PWML_IR_COMPOUND_VERDICT_MISSING"

    def __init__(self, rows: Sequence[Dict[str, Any]], *, pointer_prefix: str) -> None:
        self.rows = [dict(row) for row in rows]
        self.pointer_prefix = pointer_prefix
        self.names = [_canonical(row.get("name")) for row in self.rows]
        self.keys = [str(row.get("key") or "") for row in self.rows]
        located = ", ".join(
            f"{name or '<unnamed>'} (key={key or '<none>'})"
            for name, key in zip(self.names, self.keys)
        )
        super().__init__(
            f"{self.code}: {len(self.rows)} compound row(s) at {pointer_prefix} carry no "
            f"'{COMPOUND_RESOLUTION_VERDICT_FIELD}' resolution verdict, so compound "
            f"resolution never ran on them before the canonical payload was frozen. The "
            f"PWML exporter does not resolve identity after the freeze (D-015, "
            f"PRODUCT_CONTRACT section 5). Run t2pw.pwml.prefreeze_resolution."
            f"run_prefreeze_resolution on the payload first. Offending rows: {located}"
        )


class DuplicateNamedRowError(RuntimeError):
    """Two **entity** rows collapse onto a single exporter name key.

    Modelled on :class:`UnresolvedCompoundRowError` above and raised for the same
    reason: ``build_pwml_ir`` runs **after** the canonical freeze at every entry
    point that builds an IR, and ``PRODUCT_CONTRACT`` section 5 with permanent
    merge rule 8 forbid the exporter to "add, remove, resolve or reinterpret
    biological content" there. Dropping the second row is exactly that.

    **Entity buckets, plus the one component class C-050j / D-050 names** -- see
    :func:`_dedupe_named_rows` for why every *other* component collision keeps a
    warning instead (F-046), and :class:`PostFreezeComponentMergeError` for the
    exception.

    It is **not** a dangling reference some later gate would catch:
    :func:`_dedupe_named_rows` groups on :func:`_norm` and ``entity_by_name`` is
    keyed on the **same** ``_norm``, so ``resolve_entity`` finds the *survivor* and
    ``unresolved_entity_reference`` never fires. The reference silently repoints to
    a biologically different row -- measured on a real leg (F-039): reaction 9
    ``"lipid IV A -> lipid A precursor"`` was frozen consuming PathBank 40738 /
    ChEBI 60365 and exported consuming PathBank 40982 / ChEBI 58603, with one
    warning and no error.

    A blocking report issue alone would not do: ``_add_issue(report, "error", …)``
    sets ``report["ok"] = False`` but does **not** stop IR construction, so the row
    would still be dropped and an invalid IR still returned. Only raising fails
    before an invalid IR can be emitted.

    This refuses; it never repairs. Consolidating the rows would be post-freeze
    biological repair of a different kind: D-035 is unamended and D-036 defers the
    consolidation engine.
    """

    code = "PWML_IR_DUPLICATE_NAMED_ROW"

    def __init__(
        self,
        *,
        norm_key: str,
        pointer_prefix: str,
        rows: Sequence[Dict[str, Any]],
    ) -> None:
        #: Row *descriptors* -- ``name`` / ``key`` / ``pointer`` -- not the raw
        #: payload rows. The same objects are attached to the structured
        #: ``duplicate_named_record`` report issue, so the machine-readable
        #: account of the collision is identical whether it is read off the
        #: report or off the exception.
        self.rows = [dict(row) for row in rows]
        self.norm_key = norm_key
        self.pointer_prefix = pointer_prefix
        self.names = [str(row.get("name") or "") for row in self.rows]
        self.keys = [str(row.get("key") or "") for row in self.rows]
        self.pointers = [str(row.get("pointer") or "") for row in self.rows]
        located = " and ".join(
            f"'{name or '<unnamed>'}' (key={key or '<unassigned>'}, pointer={pointer})"
            for name, key, pointer in zip(self.names, self.keys, self.pointers)
        )
        super().__init__(
            f"{self.code}: {len(self.rows)} rows at {pointer_prefix} share the PWML "
            f"exporter name key '{norm_key}': {located}. The PWML exporter runs after "
            f"the canonical freeze, so it may not choose between them, drop one, or "
            f"merge them (PRODUCT_CONTRACT section 5, merge rule 8). Dropping one "
            f"silently repoints every reference to the survivor, which carries "
            f"different identifiers. Resolve the collision in the payload before the "
            f"freeze -- see t2pw.pwml.prefreeze_resolution.run_prefreeze_resolution."
        )


class PostFreezeComponentMergeError(DuplicateNamedRowError):
    """The **exporter itself** merged two component rows, after the freeze.

    C-050j / **D-050**. :func:`_apply_create_defaults` *renames* a component row
    (``record["name"] = default_name``), and ``build_pwml_ir`` applies it to the
    ``species`` and ``subcellular_locations`` rows **downstream of the canonical
    hash**. When that rename lands one frozen row on the :func:`_norm` key another
    frozen row already occupies, the collision is **manufactured here**: the frozen
    payload holds two distinct rows, and the unguarded dedupe was about to keep one
    and drop the other with a warning.

    That is not a duplicate the payload authored. It is the exporter
    *reinterpreting biological content after the canonical graph is frozen*, which
    ``PRODUCT_CONTRACT`` section 5 forbids outright and which names **organism
    context** among the properties an export must preserve. The correct repair is
    to move the rename upstream of the freeze; **D-050 puts that explicitly out of
    scope**, so this refuses instead of choosing.

    A subclass rather than a separate exception, so that every caller already
    written as ``except DuplicateNamedRowError`` keeps catching it -- the harm is
    the same class of harm, and only the *author* of the collision differs. The
    inherited message is reused verbatim and extended with that authorship, which
    is the one fact a reader needs and cannot recover from the payload.
    """

    code = "PWML_IR_POST_FREEZE_COMPONENT_MERGE"

    def __init__(
        self,
        *,
        norm_key: str,
        pointer_prefix: str,
        rows: Sequence[Dict[str, Any]],
        origin_norm_keys: Sequence[str],
    ) -> None:
        #: The **distinct** exporter name keys these rows arrived under, before
        #: ``_apply_create_defaults`` ran. Two or more, by construction: one is
        #: the diagnostic's whole point.
        self.origin_norm_keys = sorted({str(key) for key in origin_norm_keys})
        super().__init__(norm_key=norm_key, pointer_prefix=pointer_prefix, rows=rows)
        RuntimeError.__init__(
            self,
            f"{self.args[0]} These rows did NOT collide in the frozen payload: they "
            f"arrived under the distinct exporter name keys {self.origin_norm_keys}, "
            f"and ir._apply_create_defaults renamed one onto the other AFTER the "
            f"canonical hash. The collision is the exporter's own, so collapsing it "
            f"would drop a row the frozen graph still contains.",
        )


ENTITY_BUCKETS = {
    "compound": "compounds",
    "protein": "proteins",
    "nucleic_acid": "nucleic_acids",
    "element_collection": "element_collections",
    "protein_complex": "protein_complexes",
    "bound": "bounds",
}

PROCESS_BUCKETS = {
    "reaction": "reactions",
    "reaction_coupled_transport": "reaction_coupled_transports",
    "transport": "transports",
    "interaction": "interactions",
    "sub_pathway": "sub_pathways",
}


def _safe_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _safe_list(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def _canonical(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip())


def _norm(value: Any) -> str:
    # D-120 § 1 (ORCH-797a): the reference key the quarantine and admission use, so what they admit resolves here.
    return reference_key(value)


def _to_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    try:
        text = str(value).strip()
        if not text:
            return None
        return int(float(text))
    except (TypeError, ValueError):
        return None


def _first_nonempty(row: Dict[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in row and row.get(key) not in (None, ""):
            return row.get(key)
    meta = _safe_dict(row.get("mapping_meta"))
    for key in keys:
        if key in meta and meta.get(key) not in (None, ""):
            return meta.get(key)
    mapped = _safe_dict(row.get("mapped_ids"))
    for key in keys:
        if key in mapped and mapped.get(key) not in (None, ""):
            return mapped.get(key)
    candidates = _safe_list(meta.get("candidates"))
    if candidates and isinstance(candidates[0], dict):
        top = candidates[0]
        # VIS-18: a PathBank compound candidate of a mapping that ended ambiguous is taken only when confirmed to be
        # this row's compound (name / synonym, ids, InChIKey, reviewed row); else nothing (no id beats a wrong id).
        if "pathbank_compound_id" in top and not confirm_candidate(row, top):
            return None
        for key in keys:
            if key in top and top.get(key) not in (None, ""):
                return top.get(key)
    return None


def _db_id(row: Dict[str, Any], keys: Sequence[str]) -> Optional[int]:
    return _to_int(_first_nonempty(row, keys))


SPECIES_CREATE_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "narcissusspaffpseudonarcissus": {  # keyed by _create_default_key (D-120 reference key, ORCH-797a)
        "name": "Narcissus aff. pseudonarcissus MK-2014",
        "taxonomy_id": "1540222",
        "classification": "Eukaryote",
        "common_name": "Daffodil",
        "aliases": ["Narcissus sp. aff. pseudonarcissus"],
    },
}

SUBCELLULAR_LOCATION_CREATE_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "cell": {"name": "cell", "ontology_id": "GO:0005623"},
}


def _display_component_name(value: Any) -> str:
    name = _canonical(value)
    if name and "_" in name and " " not in name:
        name = name.replace("_", " ")
    return _canonical(name)


def _biological_state_component_name(raw: Dict[str, Any], source_key: str) -> str:
    if source_key == "species":
        return _display_component_name(raw.get("species") or raw.get("organism"))
    if source_key == "subcellular_locations":
        return _display_component_name(
            raw.get("subcellular_location")
            or raw.get("subcellular-location")
            or raw.get("compartment")
            or raw.get("compartment_canonical")
        )
    if source_key == "cell_types":
        return _display_component_name(raw.get("cell_type") or raw.get("cell-type"))
    if source_key == "tissues":
        return _display_component_name(raw.get("tissue"))
    return ""


def _hydrate_component_rows_from_biological_states(
    component_rows: Sequence[Any],
    *,
    source_key: str,
    raw_states: Sequence[Dict[str, Any]],
    report: Dict[str, Any],
) -> List[Dict[str, Any]]:
    rows = [dict(row) for row in component_rows if isinstance(row, dict)]
    seen = set()
    for row in rows:
        for alias in [row.get("name"), *_safe_list(row.get("aliases"))]:
            norm = _norm(alias)
            if norm:
                seen.add(norm)

    for idx, raw in enumerate(raw_states):
        name = _biological_state_component_name(raw, source_key)
        norm = _norm(name)
        if not name or not norm or norm in seen:
            continue
        rows.append(
            {
                "name": name,
                "mapping_meta": {
                    "resolution": {
                        "status": "novel",
                        "issue": "inferred_from_biological_state",
                    }
                },
            }
        )
        seen.add(norm)
        _add_issue(
            report,
            "warning",
            "component_inferred_from_biological_state",
            f"Added missing {source_key} component '{name}' from biological_state context.",
            pointer=f"/biological_states/{idx}",
            component_type=source_key,
            name=name,
        )

    return rows


def _dedupe_aliases(values: Iterable[Any]) -> List[str]:
    aliases: List[str] = []
    seen = set()
    for value in values:
        text = _canonical(value)
        norm = _norm(text)
        if not text or not norm or norm in seen:
            continue
        seen.add(norm)
        aliases.append(text)
    return aliases


def _create_default_key(value: Any) -> str:
    return re.sub(r"\s+", " ", _norm(value)).strip()


def _apply_create_defaults(raw: Dict[str, Any], defaults: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    name = _canonical(raw.get("name"))
    default = defaults.get(_create_default_key(name))
    if not default:
        return raw

    record = dict(raw)
    default_name = _canonical(default.get("name"))
    existing_aliases = _safe_list(record.get("aliases"))
    default_aliases = _safe_list(default.get("aliases"))
    aliases = [name, *existing_aliases, *default_aliases]

    if default_name:
        record["name"] = default_name
        aliases.append(default_name)

    for key, value in default.items():
        if key in {"name", "aliases"}:
            continue
        if record.get(key) in (None, ""):
            record[key] = value

    deduped_aliases = _dedupe_aliases(aliases)
    if deduped_aliases:
        record["aliases"] = deduped_aliases
    return record


def _new_report() -> Dict[str, Any]:
    return {
        "ok": True,
        "errors": [],
        "warnings": [],
        "db_resolution": {"compounds": []},
        "unresolved": {
            "db_identities": [],
            "entity_references": [],
            "biological_state_references": [],
        },
        "counts": {},
        "generated_default_state": False,
    }


def _add_issue(
    report: Dict[str, Any],
    severity: str,
    code: str,
    message: str,
    *,
    pointer: str = "",
    **extra: Any,
) -> None:
    issue = {"code": code, "message": message}
    if pointer:
        issue["pointer"] = pointer
    issue.update(extra)
    bucket = "errors" if severity == "error" else "warnings"
    report.setdefault(bucket, []).append(issue)
    if severity == "error":
        report["ok"] = False


#: C-050k / F-048 / D-043. A process reference resolved through a ``_norm`` key that
#: **more than one distinct entity row** claims -- typically one row's ``name``
#: colliding with another row's alias, which :func:`_dedupe_named_rows` cannot see
#: because it groups on ``_norm(name)`` alone and the two rows are genuinely distinct.
#:
#: **Deliberately NOT ``ambiguous_entity_reference``.** That code means "matched
#: multiple entity *types*" and is emitted only from :func:`resolve_entity`'s
#: fall-through branch. **D-043 §4 forbids folding this class into it**: all 20
#: same-type cases the C-050k census measured return from the preferred-type branch,
#: so the existing code is structurally unreachable for exactly the class where
#: ``preferred_order`` cannot disambiguate, and its message would misdescribe them
#: even where it fires. Both codes may appear on one reference; they claim different
#: things.
AMBIGUOUS_ENTITY_ROW_REFERENCE = "ambiguous_entity_row_reference"


def _distinct_entity_candidates(candidates: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One entry per distinct entity ``key``, in candidate order, first occurrence kept.

    The de-duplication is the whole point (**D-041 §5**). ``entity_by_name`` is appended
    to **once per alias slot with no dedupe**, so a single row whose ``name`` and
    ``raw_name`` (or a synonym) normalize alike appears two or more times under one key.
    Measured over the 32 committed legs, ``len(candidates) > 1`` is true for a
    **single** entity under **209** ``_norm`` keys -- so list length is not the
    ambiguity signal and testing it would raise 209 false alarms. Ambiguity is over
    **rows**.
    """

    distinct: Dict[Any, Dict[str, Any]] = {}
    for candidate in candidates:
        key = candidate.get("key")
        if key not in distinct:
            distinct[key] = candidate
    return list(distinct.values())


def _note_ambiguous_entity_rows(
    report: Dict[str, Any],
    *,
    name: str,
    role: str,
    pointer: str,
    candidates: Sequence[Dict[str, Any]],
    bound: Dict[str, Any],
) -> bool:
    """Record that ``name`` matched more than one entity **row**, and which one won.

    **Records; never rebinds.** ``bound`` is what :func:`resolve_entity` has already
    chosen and is passed in rather than recomputed here, so this function cannot move a
    reference: ``PRODUCT_CONTRACT`` §5 names process-to-entity references a
    must-remain-equivalent dimension and permanent merge rule 8 forbids an exporter
    repairing biology after the canonical graph is frozen. Payload row order stays
    authoritative.

    **Severity is ``warning``, per D-041 §2.** ``"error"`` would set
    ``report["ok"] = False`` in :func:`_add_issue` and flip legs between exporting and
    not -- creating and destroying strict successes in both directions, which this card
    is not granted.

    **No equivalence is asserted or denied.** The candidates' own ``pathwhiz_id`` values
    are reported *as carried* and never compared. **F-043** is the standing reason
    identifier equality is not evidence of sameness -- ``PG``, ``PG phosphate`` and
    ``(PGP)`` all carry PathBank 193, which is UDP-glucose and biologically wrong for
    all three -- and **D-043 §4** forbids this diagnostic drawing that inference in
    either direction. Adjudication happens where it is permitted; this only makes the
    choice **traceable**, which is the ``PRODUCT_CONTRACT`` §3 obligation D-043 §2
    identifies as the actual violation. All 20 adjudicated bindings were biologically
    correct: the contract obligation is to record the choice, not to have been lucky.
    """

    distinct = _distinct_entity_candidates(candidates)
    if len(distinct) < 2:
        return False
    _add_issue(
        report,
        "warning",
        AMBIGUOUS_ENTITY_ROW_REFERENCE,
        f"Process member '{name}' matched {len(distinct)} distinct entity rows "
        f"({', '.join(str(row.get('key')) for row in distinct)}); payload row order "
        f"bound it to '{bound.get('name')}' ({bound.get('key')}).",
        pointer=pointer,
        name=name,
        role=role,
        entity_keys=[row.get("key") for row in distinct],
        entity_types=[row.get("entity_type") for row in distinct],
        entity_names=[row.get("name") for row in distinct],
        entity_pathwhiz_ids=[row.get("pathwhiz_id") for row in distinct],
        bound_entity_key=bound.get("key"),
        bound_entity_type=bound.get("entity_type"),
        bound_entity_name=bound.get("name"),
    )
    return True


def _empty_ir(
    pathway_name: str,
    pathway_subject: str,
    width: int,
    height: int,
) -> Dict[str, Any]:
    return {
        "pathway": {
            "key": "pathway_1",
            "name": pathway_name,
            "subject": pathway_subject,
            "width": int(width),
            "height": int(height),
        },
        "species": [],
        "subcellular_locations": [],
        "cell_types": [],
        "tissues": [],
        "biological_states": [],
        "entities": {
            "compounds": [],
            "proteins": [],
            "nucleic_acids": [],
            "element_collections": [],
            "protein_complexes": [],
            "bounds": [],
        },
        "processes": {
            "reactions": [],
            "reaction_coupled_transports": [],
            "transports": [],
            "interactions": [],
            "sub_pathways": [],
        },
        "locations": [],
        "protein_complex_visualizations": [],
        "bound_visualizations": [],
        "edges": [],
        "process_visualizations": [],
    }


def is_pwml_ir(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    return (
        isinstance(payload.get("pathway"), dict)
        and isinstance(payload.get("entities"), dict)
        and isinstance(payload.get("processes"), dict)
        and isinstance(payload.get("locations"), list)
        and isinstance(payload.get("process_visualizations"), list)
    )


class _KeyFactory:
    def __init__(self) -> None:
        self._counters: Dict[str, int] = defaultdict(int)

    def next(self, prefix: str) -> str:
        self._counters[prefix] += 1
        return f"{prefix}_{self._counters[prefix]}"


def _dedupe_named_rows(
    rows: Iterable[Any],
    *,
    key_prefix: str,
    report: Dict[str, Any],
    pointer_prefix: str,
    refuse_duplicates: bool = False,
    refuse_post_freeze_merges: Optional[Dict[str, List[str]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Group rows by :func:`_norm` and key the survivors.

    ``refuse_duplicates`` selects what a collision means, and the two answers are
    **not** interchangeable -- they sit on opposite sides of the D-035 line.

    ``True`` -- the **entity** call site. A collision there is coincident spelling
    over *conflicting* identifiers: F-039's ``lipid IV A`` / ``lipid IV_A`` carry
    PathBank 40738 and 40982, and dropping either silently repoints a reaction to a
    different molecule after the freeze. Refuse.

    ``False`` (default) -- the **component** call site, which keeps the
    pre-existing warning. ``prefreeze_resolution._canonicalize_species_rows``
    (``:1180-1197``) **deliberately converges a ``_norm`` group onto its leader
    precisely because this dedupe collapses it**; a row that stopped being a
    duplicate would become "a second species in the IR that the exporter never
    emitted", which its docstring correctly calls inventing biology. Those rows
    share a ``taxonomy_id`` -- **proven identity**, which D-035 permits. Refusing
    there would break C-045/D-016 and cause the very harm this guard exists to
    prevent.

    ``refuse_post_freeze_merges`` -- **C-050j / D-050**, and the *only* collision
    class the component branch refuses. ``build_pwml_ir`` runs
    :func:`_apply_create_defaults` over the ``species`` and
    ``subcellular_locations`` rows **after the canonical hash**, and that call
    *renames* rows. When the rename lands one **frozen** row on a ``_norm`` another
    **frozen** row already holds, the collision is the exporter's own: the frozen
    payload has two rows and the dedupe was about to keep one. The mapping is
    ``post-rename _norm -> the distinct pre-rename _norm keys it merged``, built at
    the call site because that is the only place that can see both states.

    **The discriminator is structural and never identifier equality (F-043).** It
    asks *who merged these rows*, not whether they look alike: ``PG``, ``PG
    phosphate`` and ``(PGP)`` all carry PathBank 193 -- UDP-glucose, and wrong for
    all three -- so a shared identifier is evidence, never proof. It equally does
    **not** read ``marker["followed_leader"]``
    (``prefreeze_resolution.py:1242``). That marker is written only on a row that
    followed a leader **inside one ``_norm`` group** (leaders are keyed by ``_norm``
    at ``:1211-1213`` and looked up by the row's own ``_norm`` at ``:1218``), so it
    is structurally confined to a single pre-rename group and can neither confirm
    nor refuse a merge *across* two of them. It is not needed here: a group the
    pre-freeze converger built arrives under **one** pre-rename key and is
    therefore cleared by construction, marker or no marker.

    Rows the exporter itself invented -- ``_hydrate_component_rows_from_biological_states``
    placeholders -- are deliberately **excluded** from that map: the frozen graph
    does not contain them, so collapsing one into a frozen row destroys nothing,
    and refusing it would break a collapse the pipeline depends on.

    The rest of the residual is still named, not silently absorbed: a component
    collision the payload itself authored -- present *before*
    :func:`_apply_create_defaults` ran and not created by it -- still drops
    first-wins with only a warning. That is what remains of **F-046**, and its
    measured live exposure across all 35 committed legs, both production
    ``strict_db`` arms and all nine buckets is **zero**.
    """

    out: List[Dict[str, Any]] = []
    by_norm: Dict[str, Dict[str, Any]] = {}
    # Where each surviving ``_norm`` group was first seen, so a refusal can point
    # at the survivor as well as the intruder. Kept beside ``by_norm`` rather than
    # on the record: nothing here may add a field to a row that reaches the IR.
    first_idx: Dict[str, int] = {}
    idx = 0
    for raw in rows:
        if not isinstance(raw, dict):
            continue
        name = _canonical(raw.get("name"))
        if not name:
            continue
        n = _norm(name)
        if n in by_norm:
            # C-050j: a collision the EXPORTER manufactured, post-freeze, out of
            # two rows the frozen payload kept apart. Everything else on the
            # component side still takes the warning branch below.
            merges = refuse_post_freeze_merges or {}
            manufactured = n in merges
            if not refuse_duplicates and not manufactured:
                # Byte-identical to the pre-C-050i behaviour, deliberately: this
                # is the branch the species converger depends on (F-046).
                _add_issue(
                    report,
                    "warning",
                    "duplicate_named_record",
                    f"Duplicate record for '{name}' ignored in PWML IR.",
                    pointer=f"{pointer_prefix}/{idx}",
                )
                idx += 1
                continue
            # C-050i / F-039. This used to warn and ``continue``, destroying the
            # row after the freeze while every reference to it silently repointed
            # to the survivor (``entity_by_name`` is keyed on this same ``_norm``).
            # It now refuses. See :class:`DuplicateNamedRowError` for why a report
            # issue alone is not sufficient, and why this blocks rather than
            # consolidates.
            survivor = by_norm[n]
            conflicting = [
                {
                    "name": str(survivor.get("name") or ""),
                    "key": str(survivor.get("key") or ""),
                    "pointer": f"{pointer_prefix}/{first_idx[n]}",
                },
                {
                    "name": name,
                    # The intruder never reached the ``record["key"] = ...``
                    # assignment below, so it has no exporter key to name.
                    "key": str(raw.get("key") or ""),
                    "pointer": f"{pointer_prefix}/{idx}",
                },
            ]
            if manufactured:
                # C-050j / D-050. Same harm, different author: the payload did not
                # collide, ``_apply_create_defaults`` collided it after the hash.
                # A subclass, so every existing ``except DuplicateNamedRowError``
                # still catches it.
                error: DuplicateNamedRowError = PostFreezeComponentMergeError(
                    norm_key=n,
                    pointer_prefix=pointer_prefix,
                    rows=conflicting,
                    origin_norm_keys=merges[n],
                )
            else:
                error = DuplicateNamedRowError(
                    norm_key=n, pointer_prefix=pointer_prefix, rows=conflicting
                )
            # The structured diagnostic is preserved, and promoted from warning
            # to error. ``build_pwml_ir`` builds its report locally so the raise
            # carries it away, but a caller that owns the report dict -- and any
            # future caller of this helper -- still sees the machine-readable
            # account under the code it has always had.
            _add_issue(
                report,
                "error",
                "duplicate_named_record",
                str(error),
                pointer=f"{pointer_prefix}/{idx}",
                norm_key=n,
                rows=conflicting,
            )
            raise error
        record = dict(raw)
        record["name"] = name
        record["key"] = f"{key_prefix}_{len(out) + 1}"
        out.append(record)
        by_norm[n] = record
        first_idx[n] = idx
        idx += 1
    return out, by_norm


def _copy_common_entity_fields(record: Dict[str, Any], raw: Dict[str, Any]) -> None:
    for key in [
        "mapped_ids",
        "mapping_meta",
        "generated",
        "generation_reason",
        "raw_name",
        "db_status",
        "db_id",
        "db_row",
        "db_match",
        "chosen_rule",
        "class",
        "confidence",
        "provenance",
        "source_refs",
        "evidence",
        "species",
        "taxonomy_id",
        "species_ref",
        "organism",
        "species_id",
        "pathbank_species_id",
        "pathwhiz_lookup_species",  # D-W24 7c / L8 review F1: the Unknown sentinel's 9659 lookup key, for the writer only
        "pw_protein_id",
        "hmdb_id",
        "kegg_id",
        "chebi_id",
        "pubchem_cid",
        "cas",
        "biocyc_id",
        "chemspider_id",
        "moldb_inchi",
        "moldb_inchikey",
        "short_name",
        "synonyms",
        "type",
        "compound_class",
        "compound_type",
        "uniprot",
        "uniprot_id",
        "drugbank",
        "drugbank_id",
        "gene_name",
        "ec_number",
        "ec_numbers",
        "element_states",
        "components",
        "nucleotide_type_paper",  # D-W20c: only ever present on a flag-on payload
        "nucleotide_type",  # D-W21d: set from an NCBI Gene / RNAcentral record on a flag-on payload; the writer reads it only under the flag
    ]:
        if key in raw:
            record[key] = raw[key]
    # VIS-14: UniProt's own gene names and the accession they were fetched for (the writer draws a short protein label
    # only when PathWhiz's UniProt lookup of that accession will find a gene name too).
    enrichment = raw.get("enrichment") if isinstance(raw.get("enrichment"), dict) else {}
    uni = _safe_dict(_safe_dict(enrichment.get("protein")).get("uniprot"))
    names = [n for n in _safe_list(uni.get("gene_names")) if isinstance(n, str) and n.strip()]
    if uni.get("status") == "ok" and names and uni.get("uniprot_id"):
        record["uniprot_gene_names"] = names
        record["uniprot_gene_acc"] = str(uni["uniprot_id"])
    # VIS-15: KEGG's DBLINKS "PubChem" value is a Substance id (SID), stored as ``pubchem_sid`` (``pubchem_id`` in
    # payloads enriched before VIS-15). The writer never writes one of these as the compound's PubChem CID.
    kegg_refs = _safe_dict(_safe_dict(_safe_dict(enrichment.get("compound")).get("kegg")).get("cross_references"))
    sids = [str(kegg_refs[k]).strip() for k in ("pubchem_sid", "pubchem_id") if str(kegg_refs.get(k) or "").strip()]
    if sids:
        record["kegg_pubchem_sids"] = sids


def _component_record(raw: Dict[str, Any], key: str, db_keys: Sequence[str]) -> Dict[str, Any]:
    record: Dict[str, Any] = {"key": key, "name": _canonical(raw.get("name"))}
    pathwhiz_id = _db_id(raw, db_keys)
    if pathwhiz_id is not None:
        record["pathwhiz_id"] = pathwhiz_id
    aliases = _dedupe_aliases(_safe_list(raw.get("aliases")))
    if aliases:
        record["aliases"] = aliases
    for src, dst in [
        ("taxonomy_id", "taxonomy_id"),
        ("taxonomy-id", "taxonomy_id"),
        ("ontology_id", "ontology_id"),
        ("ontology-id", "ontology_id"),
        ("classification", "classification"),
        ("common_name", "common_name"),
        ("common-name", "common_name"),
    ]:
        value = raw.get(src)
        if value not in (None, ""):
            record[dst] = value
    return record


def _entity_record(
    raw: Dict[str, Any],
    key: str,
    db_keys: Sequence[str],
    db_field: str,
) -> Dict[str, Any]:
    record: Dict[str, Any] = {"key": key, "name": _canonical(raw.get("name"))}
    db_value = _db_id(raw, db_keys)
    if db_value is not None:
        record["pathwhiz_id"] = db_value
        record[db_field] = db_value
    _copy_common_entity_fields(record, raw)
    return record


def _direction(value: Any) -> str:
    text = _canonical(value).casefold()
    if text in {"<", "left", "reverse"}:
        return "<"
    if text in {"<>", "<=>", "both", "reversible"}:
        return "<>"
    return ">"


def _coerce_participants(value: Any) -> List[Dict[str, Any]]:
    items = value if isinstance(value, list) else []
    out: List[Dict[str, Any]] = []
    for item in items:
        if isinstance(item, str):
            name = _canonical(item)
            if name:
                out.append({"name": name, "stoichiometry": 1})
        elif isinstance(item, dict):
            name = _canonical(
                item.get("name")
                or item.get("compound")
                or item.get("protein")
                or item.get("protein_complex")
                or item.get("element")
                or item.get("entity")
            )
            if not name:
                continue
            stoich = _to_int(item.get("stoichiometry") or item.get("coefficient")) or 1
            out.append({"name": name, "stoichiometry": max(1, stoich)})
    return out


def _component_protein_name(component: Any) -> str:
    if isinstance(component, str):
        return _canonical(component)
    if not isinstance(component, dict):
        return ""
    return _canonical(
        component.get("protein")
        or component.get("protein_name")
        or component.get("name")
        or component.get("component")
        or component.get("entity")
    )


def _component_stoichiometry(component: Any) -> Optional[int]:
    return component_stoichiometry(component)


def _actor_name_and_hint(item: Any) -> Tuple[str, str, str]:
    if isinstance(item, str):
        return _canonical(item), "", ""
    if not isinstance(item, dict):
        return "", "", ""
    for field, hint in [
        ("protein_complex", "protein_complex"),
        ("protein-complex", "protein_complex"),
        ("protein", "protein"),
        ("entity", _canonical(item.get("entity_type")).lower()),
        ("name", _canonical(item.get("entity_type")).lower()),
    ]:
        value = _canonical(item.get(field))
        if value:
            return value, hint, _canonical(item.get("role")).lower()
    return "", "", _canonical(item.get("role")).lower()


def _entity_type_from_location_bucket(bucket: str) -> Tuple[str, str]:
    return {
        "compound_locations": ("compound", "compound"),
        "protein_locations": ("protein", "protein"),
        "nucleic_acid_locations": ("nucleic_acid", "nucleic_acid"),
        "element_collection_locations": ("element_collection", "element_collection"),
    }.get(bucket, ("", ""))


# Culture-collection acronyms and strain markers used to detect the
# strain-qualifier suffix on an organism name. Kept deliberately small and
# case-insensitive; the heuristic below only strips a *trailing run* of such
# tokens, so unrelated words in the binomial are never affected.
_STRAIN_MARKERS = {
    "str",
    "str.",
    "strain",
    "substr",
    "substr.",
    "subsp",
    "subsp.",
    "serovar",
    "biovar",
    "pathovar",
    "pv",
    "pv.",
    "var",
    "var.",
    "isolate",
    "clone",
    "type",
}


def _looks_like_strain_token(token: str) -> bool:
    """True when a trailing token is part of a strain/substrain designation."""
    if not token:
        return False
    low = token.casefold().strip(".")
    if low in {marker.strip(".") for marker in _STRAIN_MARKERS}:
        return True
    if any(ch.isdigit() for ch in token):
        return True  # collection numbers, e.g. "15032", "K-12", "MG1655", "S288C"
    # All-caps alphanumeric codes / culture-collection acronyms, e.g. "IAM",
    # "ATCC", "DSM". Require length >= 2 to avoid stripping a stray initial.
    letters = re.sub(r"[^A-Za-z]", "", token)
    if len(token) >= 2 and letters and token == token.upper() and token != token.casefold():
        return True
    return False


# Sub-species / strain rank markers (period-stripped, lowercased). When one of
# these appears *after* the binomial, everything from it onward is a
# strain/sub-species qualifier and is dropped for determinism.
_STRAIN_RANK_MARKERS = frozenset(
    {"str", "strain", "substr", "subsp", "ssp", "serovar", "biovar", "pathovar", "pv", "var"}
)


#: Bracket pairs a species name may legitimately carry. Used only to reject an
#: *unbalanced* truncation, never to strip a balanced group.
_SPECIES_BRACKET_PAIRS = (("(", ")"), ("[", "]"), ("{", "}"))

#: Punctuation that may wrap a rank marker in a parenthesised qualifier, e.g.
#: ``"(strain"``. Stripped for the marker test only; the token itself is not
#: rewritten.
_SPECIES_BRACKET_CHARS = "()[]{}"


def _species_rank_marker_token(token: str) -> str:
    """The rank-marker form of ``token``: bracket punctuation and a trailing
    period removed, case-folded. ``"(strain"`` -> ``"strain"``, ``"subsp."`` ->
    ``"subsp"``. Returns the folded token unchanged when it carries no bracket."""
    return token.strip(_SPECIES_BRACKET_CHARS).casefold().rstrip(".")


def _species_brackets_balanced(text: str) -> bool:
    """True when every bracket opened in ``text`` is also closed in it."""
    return all(text.count(opener) == text.count(closer) for opener, closer in _SPECIES_BRACKET_PAIRS)


def _deterministic_species_name(name: Any) -> str:
    """Return a run-stable canonical species name.

    The LLM/extraction emits the same organism under drifting strain-qualified
    variants (e.g. "Herbaspirillum huttiense IAM 15032" vs "Herbaspirillum
    huttiense" vs "Herbaspirillum huttiense subsp. huttiense IAM 15032"), which
    then collide on import against whichever variant the DB stored first. This
    collapses such variants deterministically by (a) truncating at the first
    sub-species/strain rank marker after the binomial and (b) stripping a
    trailing run of strain-code tokens, always preserving at least the leading
    genus + species epithet. It is a pure function of the input string, so the
    same taxonomy_id yields the same name on every run.
    """
    text = _canonical(name)
    if not text:
        return ""
    tokens = text.split(" ")
    cut = len(tokens)
    # (a) truncate at the first infix strain/sub-species rank marker. The marker
    #     test is bracket-aware (C-120): a parenthesised qualifier writes the
    #     marker as "(strain", which never matched the bare marker set, so the
    #     whole "(strain ...)" family fell through to (b) and was cut mid-bracket.
    for idx in range(2, len(tokens)):
        if _species_rank_marker_token(tokens[idx]) in _STRAIN_RANK_MARKERS:
            cut = idx
            break
    # (b) strip a trailing run of strain-code tokens (collection numbers, codes).
    while cut > 2 and _looks_like_strain_token(tokens[cut - 1]):
        cut -= 1
    # (c) never emit an unbalanced bracket fragment. Any trailing token that
    #     leaves a bracket open is dropped, down to the genus + epithet floor.
    while cut > 2 and not _species_brackets_balanced(" ".join(tokens[:cut])):
        cut -= 1
    return " ".join(tokens[:cut])


_SPECIES_CREATE_DEFAULT_CANON_NORMS = frozenset(
    _norm(entry.get("name"))
    for entry in SPECIES_CREATE_DEFAULTS.values()
    if _norm(entry.get("name"))
)

#: Where the pre-freeze species stage records **what it decided**, on the payload
#: row it decided about. ``DECISIONS.md`` **D-016 (LOCKED)** moves
#: :func:`_canonicalize_species_offline` upstream of the freeze, so the status it
#: returns is no longer produced inside ``build_pwml_ir`` and cannot be read off
#: the call stack there any more. It travels on the row instead, which is the
#: only carrier that survives ``_hydrate_component_rows_from_biological_states``,
#: ``_apply_create_defaults`` and ``_dedupe_named_rows`` intact.
#:
#: It is provenance, not biology: the name is **not** in
#: ``canonical_hash.GRAPH_FIELDS``, so it is stripped from the graph hash, and
#: ``_component_record`` does not copy it, so the emitted IR shape is unchanged --
#: which is what the docstring below has always promised about this function.
SPECIES_CANONICALIZATION_FIELD = "species_canonicalization"

#: The db-identity keys ``build_pwml_ir``'s species ``component_spec`` names.
#: Kept beside the reader so the pre-freeze caller and ``_component_record``
#: project the same id from the same row.
SPECIES_DB_KEYS: Tuple[str, ...] = ("pathbank_species_id", "pw_species_id", "pathwhiz_id")


def _canonicalize_species_offline(
    record: Dict[str, Any],
    *,
    name_index: Optional[PathwhizNameIndex],
    report: Dict[str, Any],
) -> str:
    """Emit a deterministic, preferably-canonical name for a species record.

    Precedence (documented in docs/setup.md -> "Deterministic species names"):
      1. live resolution-DB name (applied upstream in stage-2 hydration; if the
         record already carries a DB-matched name it flows through unchanged);
      2. offline name-index species-by-taxonomy / pathbank-species-id, plus the
         curated ``SPECIES_CREATE_DEFAULTS`` (both are already canonical);
      3. (reserved) a canonical NCBI-taxonomy-id derived name -- no reliable
         offline source is bundled today, so this is a documented follow-up;
      4. a deterministic normalization of the candidate name (strip strain
         qualifiers) for any *taxonomy-identified* species so the same
         taxonomy_id always emits the same name across runs.

    Species uniqueness in PathWhiz is on both ``name`` and ``taxonomy_id``.
    Truly novel organisms (no taxonomy_id) keep their extraction name.

    Returns a status: ``"canonical"`` (covered by the DB/offline index/curated
    default), ``"deterministic"`` (taxonomy-identified but only normalized -- may
    still collide on import), or ``"novel"`` (no taxonomy id, left untouched). The
    record itself is never tagged, so its emitted shape is unchanged.

    **Where this runs (D-016, LOCKED).** It used to be called from inside
    ``build_pwml_ir``, on the output of :func:`_component_record` -- i.e. by the
    exporter, on a payload the freeze had already hashed, which
    ``PRODUCT_CONTRACT`` §5 and permanent merge rule 8 forbid. Its one caller is
    now :func:`t2pw.pwml.prefreeze_resolution.resolve_species_prefreeze`, which
    hands it the **payload** row instead. The ladder below is unchanged; only the
    two identity reads were widened, so that a payload row and the
    ``_component_record`` projection of that same row resolve to the same
    taxonomy id and the same PathBank id. Both widenings are inert on a
    ``_component_record``, which carries neither an alternate spelling nor a
    ``mapping_meta``.
    """
    canon = report.setdefault("name_canonicalization", {}).setdefault("species", [])

    # (2) offline index by taxonomy / pathbank id -- authoritative when present.
    if name_index is not None:
        hit = name_index.species_canonical(
            # ``_component_record`` folds ``taxonomy-id`` onto ``taxonomy_id``
            # and ``_db_id`` reads the PathBank id through ``_first_nonempty``,
            # which also looks inside ``mapping_meta``/``mapped_ids``. A raw
            # payload row has had neither done to it yet.
            #
            # F-6, recorded not fixed: this ``or`` gives ``taxonomy_id``
            # precedence, while ``_component_record`` assigns both spellings in
            # list order and so lets ``taxonomy-id`` win on a row carrying both.
            # It selects which id is *reported*, never whether a rename applies,
            # and no committed payload carries both spellings.
            taxonomy_id=record.get("taxonomy_id") or record.get("taxonomy-id"),
            pathbank_species_id=_first_nonempty(record, SPECIES_DB_KEYS),
            # F-5, recorded not fixed: ``name`` is accepted and ignored by
            # ``PathwhizNameIndex.species_canonical`` (reserved for a future
            # name-based lookup). The pre-freeze equivalence argument for rows
            # hydrated from ``biological_states`` -- they carry only a name, so
            # they always classified ``novel`` -- rests on that. Should the index
            # ever answer on ``name``, those rows become renameable and the
            # equivalence needs re-measuring.
            name=record.get("name"),
        )
        canonical = _canonical(hit.get("name")) if hit else ""
        if canonical:
            extraction_name = _canonical(record.get("name"))
            if extraction_name and _norm(extraction_name) == _norm(canonical):
                return "canonical"
            record.setdefault("raw_name", extraction_name)
            record["name"] = canonical
            if extraction_name:
                aliases = _dedupe_aliases([*_safe_list(record.get("aliases")), extraction_name])
                if aliases:
                    record["aliases"] = aliases
            canon.append(
                {
                    "from": extraction_name,
                    "to": canonical,
                    "taxonomy_id": record.get("taxonomy_id"),
                    "source": "pathwhiz_id_db.json",
                }
            )
            return "canonical"

    # (4) deterministic normalization for taxonomy-identified species only.
    taxonomy_id = _canonical(record.get("taxonomy_id") or record.get("taxonomy-id"))
    if not taxonomy_id:
        return "novel"  # truly novel / unidentified -> keep extraction name verbatim
    extraction_name = _canonical(record.get("name"))
    if not extraction_name:
        return "novel"
    # A curated create-default name is already the canonical, deterministic form.
    if _norm(extraction_name) in _SPECIES_CREATE_DEFAULT_CANON_NORMS:
        return "canonical"
    canonical = _deterministic_species_name(extraction_name)
    if canonical and _norm(canonical) != _norm(extraction_name):
        record.setdefault("raw_name", extraction_name)
        record["name"] = canonical
        aliases = _dedupe_aliases([*_safe_list(record.get("aliases")), extraction_name])
        if aliases:
            record["aliases"] = aliases
        canon.append(
            {
                "from": extraction_name,
                "to": canonical,
                "taxonomy_id": taxonomy_id,
                "source": "deterministic_strain_normalization",
            }
        )
    return "deterministic"


def _emit_canonicalization_preflight(ir: Dict[str, Any], report: Dict[str, Any]) -> None:
    """Loudly warn when names may be non-canonical and will collide on import.

    Silent offline degradation is the root bug: when the live resolution DB was
    never consulted *and* the offline index does not cover an entity, T2PW emits
    the extraction name, which mismatches the DB's canonical name and fails the
    importer's name+id lookup. This surfaces that condition at WARNING level and
    in the run report (``report['preflight']``) instead of hiding it.
    """
    db_resolution = _safe_dict(report.get("db_resolution"))
    db_available = bool(db_resolution.get("available"))

    at_risk_compounds: List[str] = []
    for rec in _safe_list(_safe_dict(ir.get("entities")).get("compounds")):
        if not isinstance(rec, dict):
            continue
        if _canonical(_safe_dict(rec.get("db_row")).get("name")):
            continue  # canonicalized by the live DB or the offline index
        if rec.get("pathwhiz_id") is not None:
            continue  # has a strong DB identity -> importer matches by id, not name
        ids = _compound_external_ids(rec)
        if any(ids.get(key) for key in ("hmdb", "kegg", "chebi", "pubchem", "drugbank")):
            at_risk_compounds.append(_canonical(rec.get("name")))

    # Species at-risk set is computed during canonicalization (a taxonomy-
    # identified species whose name was only deterministically normalized, not
    # confirmed against the DB / offline index).
    at_risk_species = [
        str(name) for name in report.pop("_species_at_risk", []) if str(name).strip()
    ]

    if db_available or (not at_risk_compounds and not at_risk_species):
        return

    detail = {
        "db_available": False,
        "db_reason": str(db_resolution.get("reason") or "db_not_configured"),
        "compounds": at_risk_compounds,
        "species": at_risk_species,
    }
    report["preflight"] = detail
    message = (
        "Resolution DB unavailable ({reason}) and the offline name index does not "
        "cover {nc} compound(s) and {ns} species; their names may be non-canonical "
        "and will collide with existing rows on PathWhiz import. "
        "Configure the resolution DB (see docs/setup.md) or refresh the offline "
        "index. compounds={cn}; species={sn}".format(
            reason=detail["db_reason"],
            nc=len(at_risk_compounds),
            ns=len(at_risk_species),
            cn=at_risk_compounds[:20],
            sn=at_risk_species[:20],
        )
    )
    logger.warning(message)
    _add_issue(
        report,
        "warning",
        "noncanonical_names_collision_risk",
        message,
        db_reason=detail["db_reason"],
        compounds=at_risk_compounds,
        species=at_risk_species,
    )


def _states_with_export_location(states: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """OQ-12: PWML wants a subcellular location on every state; the payload no longer defaults one
    onto a state that already has a tissue or cell type. Give it "cell" here, on a copy, export only."""

    out: List[Dict[str, Any]] = []
    for state in states:
        if (
            isinstance(state, dict)
            and not any(_canonical(state.get(k)) for k in ("subcellular_location", "subcellular-location", "compartment", "compartment_canonical"))
            and any(_canonical(state.get(k)) for k in ("tissue", "cell_type"))
        ):
            state = {**state, "subcellular_location": "cell"}
        out.append(state)
    return out


def build_pwml_ir(
    payload: dict,
    *,
    pathway_name: str = "Generated Pathway",
    pathway_subject: str = "Metabolic",
    strict_db: bool = True,
    db_resolver: Any = None,
    width: int = 6400,
    height: int = 1400,
    name_index: Any = _NAME_INDEX_UNSET,
) -> tuple[dict, dict]:
    report = _new_report()
    if not isinstance(payload, dict):
        ir = _empty_ir(pathway_name, pathway_subject, width, height)
        _add_issue(report, "error", "invalid_payload", "PWML IR input payload must be an object.")
        return ir, report

    # The pre-freeze stage's verdict on DB reachability, carried on the payload
    # (:data:`PREFREEZE_DB_RESOLUTION_FIELD`) and read here. Read-only, and only
    # when the marker is actually there: a payload no pre-freeze stage ever
    # touched keeps exactly the ``db_resolution`` shape ``_new_report`` gives it,
    # so nothing this exporter already emits moves.
    carried_db_resolution = _safe_dict(payload.get(PREFREEZE_DB_RESOLUTION_FIELD))
    if isinstance(carried_db_resolution.get("available"), bool):
        report["db_resolution"]["available"] = carried_db_resolution["available"]
    # An absent reason is defaulted below to ``"db_not_configured"`` -- false of
    # a DB that was configured and down. Carried for the same reason.
    if str(carried_db_resolution.get("reason") or "").strip():
        report["db_resolution"]["reason"] = str(carried_db_resolution["reason"])

    resolved_name_index = default_name_index() if name_index is _NAME_INDEX_UNSET else name_index

    ir = _empty_ir(pathway_name, pathway_subject, width, height)
    keys = _KeyFactory()
    entities = _safe_dict(payload.get("entities"))
    processes = _safe_dict(payload.get("processes"))

    pathway_meta = _safe_dict(payload.get("metadata"))
    if pathway_meta.get("pathway_name") and pathway_name == "Generated Pathway":
        ir["pathway"]["name"] = _canonical(pathway_meta.get("pathway_name"))
    if pathway_meta.get("pathway_subject") and pathway_subject == "Metabolic":
        ir["pathway"]["subject"] = _canonical(pathway_meta.get("pathway_subject"))
    # Final payload (D-W12): only a payload carrying ``final_payload_pathway`` (written under T2PW_FINAL_PAYLOAD) is touched.
    final_pathway = payload.get("final_payload_pathway")
    if isinstance(final_pathway, dict):
        title = _safe_dict(final_pathway.get("title")).get("value")
        if title and pathway_name == "Generated Pathway":
            ir["pathway"]["name"] = _canonical(title)
        ref = _safe_dict(final_pathway.get("reference"))
        if ref.get("text"):
            ir["pathway"]["references"] = [{"pubmed-id": ref.get("pubmed_id"), "text": _canonical(ref["text"])}]

    component_specs = [
        ("species", "species", "sp", ["pathbank_species_id", "pw_species_id", "pathwhiz_id"]),
        (
            "subcellular_locations",
            "subcellular_locations",
            "scl",
            ["pathbank_subcellular_location_id", "pw_subcellular_location_id", "pathwhiz_id"],
        ),
        ("cell_types", "cell_types", "ct", ["pathbank_cell_type_id", "pw_cell_type_id", "pathwhiz_id"]),
        ("tissues", "tissues", "tis", ["pathbank_tissue_id", "pw_tissue_id", "pathwhiz_id"]),
    ]
    component_by_name: Dict[str, Dict[str, Dict[str, Any]]] = {}
    raw_states_for_components = _states_with_export_location(
        [row for row in _safe_list(payload.get("biological_states")) if isinstance(row, dict)]
    )
    for source_key, ir_key, prefix, db_keys in component_specs:
        component_rows = _hydrate_component_rows_from_biological_states(
            _safe_list(entities.get(source_key)),
            source_key=source_key,
            raw_states=raw_states_for_components,
            report=report,
        )
        create_defaults: Optional[Dict[str, Dict[str, Any]]] = None
        if source_key == "species":
            create_defaults = SPECIES_CREATE_DEFAULTS
        elif source_key == "subcellular_locations":
            create_defaults = SUBCELLULAR_LOCATION_CREATE_DEFAULTS

        # C-050j / D-050. ``_apply_create_defaults`` RENAMES a row, and it runs
        # here -- after the canonical hash. Two rows the frozen payload kept apart
        # can therefore be renamed onto one ``_norm`` and silently collapsed by the
        # dedupe below, which drops the second with a warning while
        # ``component_by_name`` repoints every reference to the survivor.
        #
        # The map is built over ``entities[source_key]`` -- the rows the canonical
        # hash actually covers -- and NOT over ``component_rows``. The difference
        # is deliberate: ``_hydrate_component_rows_from_biological_states`` invents
        # placeholder rows the frozen graph does not contain, and collapsing one of
        # those into a frozen row destroys nothing. Refusing it would break a
        # collapse the pipeline depends on, which is the failure D-050 section 3
        # warns about. Reading the payload rows excludes them by construction, with
        # no assumption about hydration order.
        post_freeze_merges: Dict[str, List[str]] = {}
        if create_defaults is not None:
            origin_keys: Dict[str, set] = defaultdict(set)
            for frozen_row in _safe_list(entities.get(source_key)):
                if not isinstance(frozen_row, dict):
                    continue
                before = _norm(frozen_row.get("name"))
                after = _norm(_apply_create_defaults(frozen_row, create_defaults).get("name"))
                if before and after:
                    origin_keys[after].add(before)
            post_freeze_merges = {
                norm: sorted(keys) for norm, keys in origin_keys.items() if len(keys) > 1
            }
            component_rows = [
                _apply_create_defaults(row, create_defaults)
                for row in component_rows
                if isinstance(row, dict)
            ]
        rows, lookup = _dedupe_named_rows(
            component_rows,
            key_prefix=prefix,
            report=report,
            pointer_prefix=f"/entities/{source_key}",
            refuse_post_freeze_merges=post_freeze_merges,
        )
        ir[ir_key] = [_component_record(row, row["key"], db_keys) for row in rows]
        if source_key == "species":
            # D-016 (LOCKED): the canonicalization itself now happens BEFORE the
            # freeze, in ``prefreeze_resolution.resolve_species_prefreeze``. What
            # is left here is a **reader**, not a second pass: it replays the
            # decision the pre-freeze stage recorded on the row so that this
            # report keeps carrying exactly what it carried before -- the
            # ``name_canonicalization["species"]`` log, in row order, and the
            # ``_species_at_risk`` set ``_emit_canonicalization_preflight``
            # consumes below. Nothing is re-derived and no name is rewritten
            # here; a row with no marker (one hydrated from a biological state,
            # which the ladder always classified ``novel``) contributes nothing,
            # exactly as before.
            species_at_risk: List[str] = []
            if ir[ir_key]:
                # The ladder created this key on its first call, so it was
                # present -- as ``{"species": []}`` -- for every payload that had
                # a species row at all, whether or not anything was renamed.
                # ``pwml_ir_report.json`` is a committed artifact and C-040's
                # golden hashes this report, so the empty case is part of the
                # shape, not an accident of it.
                report.setdefault("name_canonicalization", {}).setdefault("species", [])
            for row, record in zip(rows, ir[ir_key]):
                marker = _safe_dict(row.get(SPECIES_CANONICALIZATION_FIELD))
                entry = marker.get("entry")
                if isinstance(entry, dict):
                    report.setdefault("name_canonicalization", {}).setdefault(
                        "species", []
                    ).append(entry)
                if marker.get("status") == "deterministic":
                    species_at_risk.append(_canonical(record.get("name")))
            report["_species_at_risk"] = species_at_risk
        by_name: Dict[str, Dict[str, Any]] = {}
        for row in ir[ir_key]:
            for alias in [row.get("name"), *_safe_list(row.get("aliases"))]:
                norm = _norm(alias)
                if norm:
                    by_name[norm] = row
        component_by_name[source_key] = by_name

    entity_specs = [
        (
            "compounds",
            "compound",
            "cmp",
            ["pathbank_compound_id", "pw_compound_id", "pathwhiz_id"],
            "pathbank_compound_id",
            False,
        ),
        (
            "proteins",
            "protein",
            "prot",
            ["pathbank_protein_id", "pw_protein_id", "pathwhiz_id"],
            "pathbank_protein_id",
            False,
        ),
        (
            "nucleic_acids",
            "nucleic_acid",
            "na",
            ["pathbank_nucleic_acid_id", "pw_nucleic_acid_id", "pathwhiz_id"],
            "pathbank_nucleic_acid_id",
            False,
        ),
        (
            "element_collections",
            "element_collection",
            "ec",
            ["pathbank_element_collection_id", "pw_element_collection_id", "pathwhiz_id"],
            "pathbank_element_collection_id",
            False,
        ),
        (
            "protein_complexes",
            "protein_complex",
            "pc",
            ["pathbank_complex_id", "pathbank_protein_complex_id", "pw_complex_id", "pathwhiz_id"],
            "pathbank_complex_id",
            False,
        ),
    ]

    entity_by_name: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    entity_by_key: Dict[str, Dict[str, Any]] = {}
    #: The payload row behind each entity key, so the interaction loop can judge a bare
    #: protein endpoint with the same predicates the generated-complex gates use.
    source_row_by_key: Dict[str, Dict[str, Any]] = {}
    for source_key, entity_type, prefix, db_keys, db_field, strict_required in entity_specs:
        rows, _ = _dedupe_named_rows(
            _safe_list(entities.get(source_key)),
            key_prefix=prefix,
            report=report,
            pointer_prefix=f"/entities/{source_key}",
            # C-050i: the entity call site refuses EVERY post-freeze name
            # collision. The component call site above deliberately does not: it
            # refuses only the one class C-050j / D-050 names, via
            # ``refuse_post_freeze_merges``, and keeps its warning for the rest --
            # see :func:`_dedupe_named_rows` and F-046.
            refuse_duplicates=True,
        )
        if source_key == "compounds":
            # D-021 (LOCKED) section 1: "C-051 -- assert only. Delete the
            # now-redundant in-IR resolution call and replace it with a
            # fail-closed assertion that every compound row already carries a
            # resolution verdict. C-051 resolves nothing and repairs nothing."
            #
            # The deleted call was ``_resolve_compound_rows(...)``: the exporter
            # resolving compound identity AFTER the canonical graph was frozen,
            # which permanent merge rule 8 and ``PRODUCT_CONTRACT`` section 5
            # forbid. D-015 (LOCKED) put that work in
            # ``prefreeze_resolution.resolve_compounds_prefreeze``, and D-032
            # (LOCKED) wired the pre-freeze sequence at BOTH production export
            # entry points -- ``streamlit_app`` and
            # ``writer.run_pwml_pipeline_export`` -- so by the time the IR is
            # built the verdict is always already on the row.
            #
            # Nothing here constructs, resolves, renames or repairs a row: the
            # only outcomes are "carry on unchanged" and "refuse loudly".
            unresolved_rows = [
                row
                for row in rows
                if not str(row.get(COMPOUND_RESOLUTION_VERDICT_FIELD) or "").strip()
            ]
            if unresolved_rows:
                raise UnresolvedCompoundRowError(
                    unresolved_rows, pointer_prefix=f"/entities/{source_key}"
                )
            # ORCH-787 (D-118 § 2). A row the pre-freeze seam could not prove to be
            # the entity whose canonical name it collided with is marked for the
            # strict quarantine to omit. A path that reaches the IR without that
            # quarantine (``run_pwml_export``'s seam, the writer CLI, research mode)
            # still carries it, and must refuse exactly as the pre-freeze raise did.
            for index, row in enumerate(rows):
                if _safe_dict(row.get(UNPROVEN_DUPLICATE_MARKER_FIELD)):
                    _add_issue(
                        report, "error", UNPROVEN_DUPLICATE_ROW_CODE,
                        f"Compound '{_canonical(row.get('name'))}' collided with another row's "
                        "canonical name and is not proven the same entity; it was marked for "
                        "per-row omission by the strict quarantine, which this path did not run.",
                        pointer=f"/entities/{source_key}/{index}",
                        name=_canonical(row.get("name")),
                    )
        bucket = ENTITY_BUCKETS[entity_type]
        for row in rows:
            rec = _entity_record(row, row["key"], db_keys, db_field)
            if strict_db and strict_required and rec.get("pathwhiz_id") is None:
                issue = {
                    "entity_type": entity_type,
                    "entity_key": rec["key"],
                    "name": rec["name"],
                    "required_fields": list(db_keys),
                }
                report["unresolved"]["db_identities"].append(issue)
                _add_issue(
                    report,
                    "error" if strict_db else "warning",
                    "missing_db_identity",
                    f"{entity_type} '{rec['name']}' has no required DB-backed PWML identity.",
                    pointer=f"/entities/{source_key}",
                    **issue,
                )
            ir["entities"][bucket].append(rec)
            typed = dict(rec)
            typed["entity_type"] = entity_type
            entity_by_key[typed["key"]] = typed
            source_row_by_key[typed["key"]] = row
            for alias in [
                rec.get("name"),
                rec.get("raw_name"),
                rec.get("short_name"),
                rec.get("common_name"),
            ]:
                alias_norm = _norm(alias)
                if alias_norm:
                    entity_by_name[alias_norm].append(typed)
            for alias in _safe_list(rec.get("synonyms")):
                alias_norm = _norm(alias)
                if alias_norm:
                    entity_by_name[alias_norm].append(typed)

    proteins_by_key = {
        str(protein.get("key")): protein
        for protein in ir["entities"]["proteins"]
        if isinstance(protein, dict) and protein.get("key")
    }
    proteins_by_name = {
        _norm(protein.get("name")): protein
        for protein in ir["entities"]["proteins"]
        if isinstance(protein, dict) and _norm(protein.get("name"))
    }
    proteins_by_db_id: Dict[int, Dict[str, Any]] = {}
    proteins_by_uniprot: Dict[str, Dict[str, Any]] = {}
    for protein in ir["entities"]["proteins"]:
        if not isinstance(protein, dict):
            continue
        for db_key in ["pathbank_protein_id", "pw_protein_id", "pathwhiz_id"]:
            db_id = _to_int(protein.get(db_key))
            if db_id is not None:
                proteins_by_db_id[db_id] = protein
        uniprot = _canonical(
            _first_nonempty(
                protein,
                ["uniprot", "uniprot_id", "uniprot-id"],
            )
        ).casefold()
        if uniprot:
            proteins_by_uniprot[uniprot] = protein

    for pc_idx, pc in enumerate(ir["entities"]["protein_complexes"]):
        raw_components = _safe_list(pc.get("components"))
        if not raw_components:
            _add_issue(
                report,
                "warning",
                "protein_complex_missing_components",
                f"Protein complex '{pc.get('name')}' has no protein components.",
                pointer=f"/entities/protein_complexes/{pc_idx}/components",
                entity_key=pc.get("key"),
                entity_name=pc.get("name"),
            )
            pc["components"] = []
            continue

        structured_components: List[Dict[str, Any]] = []
        for comp_idx, component in enumerate(raw_components):
            pointer = f"/entities/protein_complexes/{pc_idx}/components/{comp_idx}"
            protein: Optional[Dict[str, Any]] = None
            if isinstance(component, dict):
                protein_key = _canonical(component.get("protein_key") or component.get("entity_key"))
                if protein_key:
                    protein = proteins_by_key.get(protein_key)
                if protein is None:
                    comp_db_id = _db_id(
                        component,
                        ["pathbank_protein_id", "pw_protein_id", "pathwhiz_id", "protein_id"],
                    )
                    if comp_db_id is not None:
                        protein = proteins_by_db_id.get(comp_db_id)
                if protein is None:
                    comp_uniprot = _canonical(
                        _first_nonempty(
                            component,
                            ["uniprot", "uniprot_id", "uniprot-id"],
                        )
                    ).casefold()
                    if comp_uniprot:
                        protein = proteins_by_uniprot.get(comp_uniprot)
            comp_name = _component_protein_name(component)
            if protein is None and comp_name:
                protein = proteins_by_name.get(_norm(comp_name))

            stoich = _component_stoichiometry(component)
            if stoich is None:
                _add_issue(
                    report,
                    "warning",
                    "component_stoichiometry_unstated",
                    f"Component[{comp_idx}] in complex '{pc.get('name')}' has no stated stoichiometry; leaving it blank.",
                    pointer=pointer,
                    complex_key=pc.get("key"),
                    complex_name=pc.get("name"),
                    component_name=comp_name,
                )
            if protein is None:
                _add_issue(
                    report,
                    "warning",
                    "component_protein_unresolved",
                    f"Component '{comp_name or comp_idx}' in complex '{pc.get('name')}' does not reference an existing protein.",
                    pointer=pointer,
                    complex_key=pc.get("key"),
                    complex_name=pc.get("name"),
                    component_name=comp_name,
                )
                continue

            structured_record: Dict[str, Any] = {"protein_key": str(protein["key"])}
            if stoich is not None:
                structured_record["stoichiometry"] = stoich
            structured_components.append(structured_record)

        pc["components"] = structured_components
        if not structured_components:
            _add_issue(
                report,
                "warning",
                "protein_complex_missing_components",
                f"Protein complex '{pc.get('name')}' has no resolved protein components.",
                pointer=f"/entities/protein_complexes/{pc_idx}/components",
                entity_key=pc.get("key"),
                entity_name=pc.get("name"),
            )

    def resolve_component(source_key: str, value: Any, pointer: str) -> Optional[str]:
        name = _canonical(value)
        if not name:
            return None
        found = component_by_name.get(source_key, {}).get(_norm(name))
        if found:
            return str(found["key"])
        report["unresolved"]["biological_state_references"].append(
            {"component_type": source_key, "name": name, "pointer": pointer}
        )
        _add_issue(
            report,
            "error" if strict_db else "warning",
            "unresolved_biological_state_component",
            f"Biological state component '{name}' was not found in entities.{source_key}.",
            pointer=pointer,
            component_type=source_key,
            name=name,
        )
        return None

    raw_states = _states_with_export_location(
        [row for row in _safe_list(payload.get("biological_states")) if isinstance(row, dict)]
    )
    if not raw_states:
        report["generated_default_state"] = True
        context_exists = any(ir[key] for key in ["species", "subcellular_locations", "cell_types", "tissues"])
        raw_states = [{"name": "Default state"}]
        _add_issue(
            report,
            "warning",
            "generated_default_state",
            "No biological_states records were present; generated a default PWML biological state.",
        )
        if strict_db and not context_exists:
            _add_issue(
                report,
                "warning",
                "default_state_without_context",
                "Generated default biological state has no species, subcellular location, cell type, or tissue context.",
            )

    state_by_name: Dict[str, Dict[str, Any]] = {}
    states_by_location: Dict[str, set] = {}
    for idx, raw in enumerate(raw_states):
        name = _canonical(raw.get("name")) or f"State {idx + 1}"
        state_key = f"bs_{idx + 1}"
        species_key = resolve_component("species", raw.get("species"), f"/biological_states/{idx}/species")
        subcellular_key = resolve_component(
            "subcellular_locations",
            raw.get("subcellular_location")
            or raw.get("subcellular-location")
            or raw.get("compartment")
            or raw.get("compartment_canonical"),
            f"/biological_states/{idx}/subcellular_location",
        )
        cell_type_key = resolve_component("cell_types", raw.get("cell_type"), f"/biological_states/{idx}/cell_type")
        tissue_key = resolve_component("tissues", raw.get("tissue"), f"/biological_states/{idx}/tissue")

        # If the state is named after one component, use that as deterministic context.
        if not species_key:
            species_key = (component_by_name.get("species") or {}).get(_norm(name), {}).get("key")
        if not subcellular_key:
            subcellular_key = (component_by_name.get("subcellular_locations") or {}).get(_norm(name), {}).get("key")
        if not cell_type_key:
            cell_type_key = (component_by_name.get("cell_types") or {}).get(_norm(name), {}).get("key")
        if not tissue_key:
            tissue_key = (component_by_name.get("tissues") or {}).get(_norm(name), {}).get("key")

        state = {
            "key": state_key,
            "name": name,
            "species_key": species_key,
            "subcellular_location_key": subcellular_key,
            "cell_type_key": cell_type_key,
            "tissue_key": tissue_key,
        }
        if not species_key:
            _add_issue(
                report,
                "error",
                "biological_state_missing_species",
                f"Biological state '{name}' has no resolved species reference.",
                pointer=f"/biological_states/{idx}",
                biological_state_key=state_key,
            )
        if not subcellular_key:
            _add_issue(
                report,
                "error",
                "biological_state_missing_subcellular_location",
                f"Biological state '{name}' has no resolved subcellular location reference.",
                pointer=f"/biological_states/{idx}",
                biological_state_key=state_key,
            )
        if not any([species_key, subcellular_key, cell_type_key, tissue_key]):
            _add_issue(
                report,
                "warning",
                "biological_state_without_components",
                f"Biological state '{name}' has no resolved species/location/cell/tissue references.",
                pointer=f"/biological_states/{idx}",
                biological_state_key=state_key,
            )
        ir["biological_states"].append(state)
        earlier = state_by_name.get(_norm(name))
        components = ("species_key", "subcellular_location_key", "cell_type_key", "tissue_key")
        if earlier and all(earlier[c] == state[c] for c in components):
            # An exact repeat (same name, same components; run B2's two "cytosolic state" rows) keeps the first row as the
            # one its name resolves to: the default state is that first row, so the two never get a box each.
            continue
        state_by_name[_norm(name)] = state
        raw_location = _canonical(
            raw.get("subcellular_location") or raw.get("subcellular-location") or raw.get("compartment") or raw.get("compartment_canonical")
        )
        if raw_location:
            states_by_location.setdefault(_norm(raw_location), set()).add(state_key)

    default_bs_key = ir["biological_states"][0]["key"] if ir["biological_states"] else None

    state_by_key = {str(s["key"]): s for s in ir["biological_states"]}

    def _qualified(key: str, qualifiers: Dict[str, Any]) -> bool:
        """The state's species / cell type / tissue are empty or equal to the ones the side itself names (if any)."""
        state = state_by_key[key]
        for field, bucket, comp in (("species", "species", "species_key"), ("cell_type", "cell_types", "cell_type_key"),
                                    ("tissue", "tissues", "tissue_key")):
            given = _canonical(qualifiers.get(field))
            if given and state.get(comp) and state.get(comp) != (component_by_name.get(bucket) or {}).get(_norm(given), {}).get("key"):
                return False
        return True

    def resolve_state(
        value: Any,
        pointer: str,
        *,
        required: bool = False,
        withhold_on_miss: bool = False,
        location_fallback: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """The state key ``value`` names. A name no state carries: the default state with an issue (error when strict or
        required), or, with ``withhold_on_miss``, ``None`` and a warning, so the caller withholds its one row.
        ``location_fallback`` (transport sides only; the side's own species / cell type / tissue, may be empty) lets a
        name that is a location, not a state, resolve to the one state of that location (run B2)."""
        name = _canonical(value)
        if not name:
            if required and default_bs_key:
                return default_bs_key
            return default_bs_key
        found = state_by_name.get(_norm(name))
        if found:
            return str(found["key"])
        # A reference that names a location instead of a state ("extracellular" for "extracellular state", run B2):
        # the one state of that location, or the state named "<name> state". Two candidates are ambiguous: not resolved.
        candidates: set = set()
        if location_fallback is not None:
            candidates = set(states_by_location.get(_norm(name), set()))
            named = state_by_name.get(_norm(f"{name} state"))
            if named:
                candidates.add(str(named["key"]))
            candidates = {key for key in candidates if _qualified(key, location_fallback)}
        if len(candidates) == 1:
            key = next(iter(candidates))
            _add_issue(
                report,
                "warning",
                "biological_state_resolved_by_location",
                f"Biological state '{name}' is not a state name; resolved to the only state of that location ('{key}').",
                pointer=pointer,
                biological_state=name,
                biological_state_key=key,
            )
            return key
        report["unresolved"]["biological_state_references"].append(
            {"component_type": "biological_state", "name": name, "pointer": pointer}
        )
        _add_issue(
            report,
            "warning" if withhold_on_miss else "error" if strict_db or required else "warning",
            "unresolved_biological_state",
            f"Biological state '{name}' was not found.",
            pointer=pointer,
            biological_state=name,
        )
        return None if withhold_on_miss else default_bs_key

    preferred_order = {
        "reaction_member": ["compound", "nucleic_acid", "element_collection", "protein_complex", "protein"],
        "enzyme": ["protein_complex", "protein"],
        "transporter": ["protein_complex", "protein"],
        "interaction": ["protein", "protein_complex", "compound", "nucleic_acid", "element_collection"],
    }

    def resolve_entity(name: Any, role: str, pointer: str, hint: str = "") -> Optional[Dict[str, Any]]:
        clean = _canonical(name)
        if not clean:
            return None
        candidates = entity_by_name.get(_norm(clean), [])
        if not candidates:
            report["unresolved"]["entity_references"].append({"name": clean, "role": role, "pointer": pointer})
            _add_issue(
                report,
                "error",
                "unresolved_entity_reference",
                f"Process member '{clean}' was not found in entity registries.",
                pointer=pointer,
                name=clean,
                role=role,
            )
            return None
        ordered = [hint] if hint in ENTITY_BUCKETS else []
        ordered.extend(preferred_order.get(role, []))
        # C-050k / F-048 / D-043. The preferred-type match below used to ``return``
        # straight out of the loop, so the ambiguity branch underneath it was
        # unreachable for exactly the class where ``preferred_order`` CANNOT
        # disambiguate: every one of the 20 same-type cases the census found returned
        # here, and all 8 affected legs carried an empty issue list. The choice is now
        # made first and RECORDED before it is returned.
        #
        # **The value returned is identical to what this loop returned before**: same
        # ``ordered`` iteration, same first match, same ``candidates[0]``
        # fall-through. D-043 §4 -- payload row order stays authoritative and the
        # exporter reinterprets nothing post-freeze.
        chosen: Optional[Dict[str, Any]] = None
        for wanted in ordered:
            for candidate in candidates:
                if candidate.get("entity_type") == wanted:
                    chosen = candidate
                    break
            if chosen is not None:
                break
        if chosen is None:
            if len(candidates) > 1:
                # PRE-EXISTING and deliberately untouched -- a different claim
                # ("multiple entity TYPES"), a different code, and the only branch it
                # ever reached. Emitted before the row-level diagnostic so nothing
                # already in a report moves relative to anything else already in it.
                _add_issue(
                    report,
                    "warning",
                    "ambiguous_entity_reference",
                    f"Process member '{clean}' matched multiple entity types; using {candidates[0]['entity_type']}.",
                    pointer=pointer,
                    name=clean,
                    entity_types=[c["entity_type"] for c in candidates],
                )
            chosen = candidates[0]
        _note_ambiguous_entity_rows(
            report,
            name=clean,
            role=role,
            pointer=pointer,
            candidates=candidates,
            bound=chosen,
        )
        return chosen

    def ensure_enzyme_complex_entity(entity: Dict[str, Any], pointer: str) -> Dict[str, Any]:
        if entity.get("entity_type") == "protein_complex":
            return entity
        if entity.get("entity_type") != "protein":
            return entity
        protein_name = _canonical(entity.get("name")) or str(entity.get("key") or "<unnamed>")
        _add_issue(
            report,
            "error",
            "reaction_enzyme_must_be_protein_complex",
            f"Reaction enzyme '{protein_name}' is still a bare protein; Stage 6 must create its PathWhiz protein-complex wrapper before export.",
            pointer=pointer,
            protein_key=entity.get("key"),
            protein_name=protein_name,
            entity_type="protein",
        )
        return entity

    location_by_tuple: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

    def ensure_location(
        entity_type: str,
        entity_key: str,
        biological_state_key: Optional[str],
        *,
        x: int,
        y: int,
    ) -> Optional[Dict[str, Any]]:
        if not biological_state_key:
            return None
        entity = entity_by_key.get(entity_key)
        if not entity:
            return None
        cache_key = (entity_type, entity_key, biological_state_key)
        if cache_key in location_by_tuple:
            return location_by_tuple[cache_key]
        location_type = {
            "compound": "compound_location",
            "protein": "protein_location",
            "protein_complex": "protein_complex_location",
            "nucleic_acid": "nucleic_acid_location",
            "element_collection": "element_collection_location",
        }.get(entity_type)
        if not location_type:
            return None
        prefix = {
            "compound": "cl",
            "protein": "pl",
            "protein_complex": "pcl",
            "nucleic_acid": "nal",
            "element_collection": "ecl",
        }[entity_type]
        loc = {
            "key": keys.next(prefix),
            "type": location_type,
            "entity_type": entity_type,
            "entity_key": entity_key,
            "biological_state_key": biological_state_key,
            "x": int(x),
            "y": int(y),
            "zindex": 10 if entity_type == "compound" else 8,
            "visualization_template_id": (
                select_compound_template_id(entity)
                if entity_type == "compound"
                else 2
            ),
            "hidden": False,
        }
        ir["locations"].append(loc)
        location_by_tuple[cache_key] = loc
        return loc

    def add_edge(x1: int, y1: int, x2: int, y2: int) -> Dict[str, Any]:
        edge = {
            "key": keys.next("edge"),
            "path": f"M{x1} {y1} L{x2} {y2}",
            "visualization_template_id": 5,
            "zindex": 18,
            "hidden": False,
        }
        ir["edges"].append(edge)
        return edge

    for idx, state in enumerate(ir["biological_states"]):
        ir["bound_visualizations"].append(
            {
                "key": keys.next("bv"),
                "biological_state_key": state["key"],
                "x": 0,
                "y": max(0, int(idx * (height / max(1, len(ir["biological_states"]))))),
                "width": int(width),
                "height": max(120, int(height / max(1, len(ir["biological_states"])))),
                "zindex": 1,
                "hidden": False,
            }
        )

    # Honor explicit element_locations as visual references without duplicating entities.
    # NOTE: this used to run before reactions, which caused the flat grid to win over the
    # reaction-aware coordinates for every compound. We now build it as a deferred list
    # and only register entities that aren't placed by a reaction/transport later.
    explicit_locations_to_register: List[Tuple[str, str, Optional[str]]] = []
    element_locations = _safe_dict(payload.get("element_locations"))
    for bucket, rows in element_locations.items():
        entity_type, name_field = _entity_type_from_location_bucket(bucket)
        if not entity_type:
            continue
        for row_idx, raw in enumerate(_safe_list(rows)):
            if not isinstance(raw, dict):
                continue
            pointer_field = name_field if raw.get(name_field) else "entity"
            entity_name = _canonical(raw.get(name_field) or raw.get("entity"))
            if entity_name and not entity_by_name.get(_norm(entity_name)):
                _add_issue(
                    report,
                    "warning",
                    "location_entity_not_found",
                    f"Location for '{entity_name}' does not reference an existing entity.",
                    pointer=f"/element_locations/{bucket}/{row_idx}/{pointer_field}",
                    entity_name=entity_name,
                )
                continue
            entity = resolve_entity(
                entity_name,
                "reaction_member",
                f"/element_locations/{bucket}/{row_idx}/{pointer_field}",
                hint=entity_type,
            )
            if not entity:
                continue
            bs_key = resolve_state(raw.get("biological_state"), f"/element_locations/{bucket}/{row_idx}/biological_state")
            explicit_locations_to_register.append((entity["entity_type"], entity["key"], bs_key))

    process_by_name: Dict[str, Dict[str, Any]] = {}
    process_by_key: Dict[str, Dict[str, Any]] = {}

    def process_xy(index: int) -> Tuple[int, int]:
        # Leave enough room on the left for reactant nodes (REACTANT_OFFSET + half a
        # node width + margin) so the leftmost compounds stay on-canvas.
        margin_left = 380
        col_w = 540
        usable_w = max(col_w, width - margin_left - 200)
        cols = max(1, usable_w // col_w)
        col = index % cols
        row = index // cols
        # First reaction sits roughly a third of the way down the canvas so enzymes
        # placed above (rx_y - ~150) don't run off the top.
        return margin_left + col * col_w, max(260, int(height * 0.35)) + row * 240

    allowed_enzyme_entity_types = {"protein", "protein_complex"}
    modifier_steps: List[Dict[str, Any]] = []
    reaction_index = 0
    for ridx, raw in enumerate(_safe_list(processes.get("reactions"))):
        if not isinstance(raw, dict):
            continue
        reaction_index += 1
        rx_key = f"rxn_{reaction_index}"
        bs_key = resolve_state(raw.get("biological_state"), f"/processes/reactions/{ridx}/biological_state", required=True)
        rx_x, rx_y = process_xy(reaction_index - 1)
        reaction = {
            "key": rx_key,
            "type": "reaction",
            "name": _canonical(raw.get("name")) or f"Reaction {reaction_index}",
            "direction": _direction(raw.get("direction")),
            "biological_state_key": bs_key,
            "left": [],
            "right": [],
            "enzymes": [],
            # Spontaneity is not modeled currently; every reaction is exported as non-spontaneous.
            "spontaneous": False,
        }
        members_for_viz: List[Dict[str, Any]] = []

        REACTANT_OFFSET = 240
        PRODUCT_OFFSET = 240
        NODE_SPACING_Y = 95
        NODE_W = 160
        NODE_H = 60

        # Pre-count valid participants per side to center their vertical stacks on rx_y
        side_counts: Dict[str, int] = {}
        for side_name, raw_key in [("left", "inputs"), ("right", "outputs")]:
            n = 0
            for part in _coerce_participants(raw.get(raw_key)):
                if part.get("name"):
                    n += 1
            side_counts[side_name] = n

        for side_name, raw_key, x_offset in [
            ("left", "inputs", -REACTANT_OFFSET),
            ("right", "outputs", PRODUCT_OFFSET),
        ]:
            total = side_counts[side_name]
            y_top = rx_y - ((total - 1) * NODE_SPACING_Y) // 2 - NODE_H // 2
            for midx, part in enumerate(_coerce_participants(raw.get(raw_key))):
                entity = resolve_entity(
                    part["name"],
                    "reaction_member",
                    f"/processes/reactions/{ridx}/{raw_key}/{midx}",
                )
                if not entity:
                    continue
                member_key = f"{rx_key}_{side_name}_{len(reaction[side_name]) + 1}"
                member = {
                    "key": member_key,
                    "entity_type": entity["entity_type"],
                    "entity_key": entity["key"],
                    "stoichiometry": int(part.get("stoichiometry") or 1),
                }
                reaction[side_name].append(member)
                idx_on_side = len(reaction[side_name]) - 1
                node_x = rx_x + x_offset - NODE_W // 2
                node_y = y_top + idx_on_side * NODE_SPACING_Y
                loc = ensure_location(
                    entity["entity_type"],
                    entity["key"],
                    bs_key,
                    x=node_x,
                    y=node_y,
                )
                if loc:
                    # Side-aware edge anchor: reactants exit at the right edge, products
                    # are entered at the left edge.
                    lx = int(loc["x"])
                    ly = int(loc["y"])
                    if side_name == "left":
                        ax, ay = lx + NODE_W, ly + NODE_H // 2
                        edge = add_edge(ax, ay, rx_x, rx_y)
                    else:
                        ax, ay = lx, ly + NODE_H // 2
                        edge = add_edge(rx_x, rx_y, ax, ay)
                    members_for_viz.append(
                        {
                            "process_member_key": member_key,
                            "role": side_name,
                            "member_type": entity["entity_type"],
                            "location_key": loc["key"],
                            "edge_key": edge["key"],
                        }
                    )

        enzyme_sources: List[Tuple[Any, bool]] = []
        # D-W24 (1): a protein is the step's enzyme only when it catalyses it. An activator /
        # inhibitor -- in ``modifiers`` or, should one carry that role, in ``enzymes`` -- becomes
        # an interaction on the step, built after the payload's own interactions (below); the
        # payload row keeps the role.
        for field, is_modifier in (("enzymes", False), ("modifiers", True)):
            for midx, actor in enumerate(_safe_list(raw.get(field))):
                role = _canonical(actor.get("role")).lower() if isinstance(actor, dict) else ""
                if role in MODIFIER_ROLE_INTERACTION_TYPES:
                    modifier_steps.append({"ridx": ridx, "field": field, "midx": midx, "mod": actor, "role": role, "reaction": reaction})
                elif not is_modifier:
                    enzyme_sources.append((actor, False))
                elif isinstance(actor, dict) and role in {"catalyst", "enzyme"}:
                    enzyme_sources.append((actor, True))
        explicit_enzyme_actors: set[Tuple[str, str]] = set()
        for eidx, (actor, is_modifier) in enumerate(enzyme_sources):
            name, hint, role = _actor_name_and_hint(actor)
            if not name:
                if isinstance(actor, dict) and actor.get("evidence"):
                    _add_issue(
                        report,
                        "warning",
                        "enzyme_without_resolvable_actor",
                        "Reaction enzyme/modifier evidence did not include an explicit entity reference.",
                        pointer=f"/processes/reactions/{ridx}/enzymes/{eidx}",
                    )
                continue
            entity = resolve_entity(name, "enzyme", f"/processes/reactions/{ridx}/enzymes/{eidx}", hint=hint)
            if not entity:
                continue
            entity_type = str(entity.get("entity_type") or "").casefold()
            if entity_type not in allowed_enzyme_entity_types:
                _add_issue(
                    report,
                    "warning",
                    "non_protein_catalyst_dropped",
                    f"Reaction enzyme/modifier '{name}' resolved to {entity_type or 'unknown'} and was dropped.",
                    pointer=f"/processes/reactions/{ridx}/enzymes/{eidx}",
                    name=name,
                    entity_type=entity_type,
                    role=role or "catalyst",
                )
                continue
            entity = ensure_enzyme_complex_entity(entity, f"/processes/reactions/{ridx}/enzymes/{eidx}")
            logical_actor = (str(entity.get("key") or ""), role or "catalyst")
            if is_modifier and logical_actor in explicit_enzyme_actors:
                continue
            if not is_modifier:
                explicit_enzyme_actors.add(logical_actor)
            member_key = f"{rx_key}_enzyme_{len(reaction['enzymes']) + 1}"
            reaction["enzymes"].append(
                {"key": member_key, "entity_type": entity["entity_type"], "entity_key": entity["key"], "role": role or "catalyst"}
            )
            enzyme_w = 200
            enzyme_h = 60
            loc = ensure_location(
                entity["entity_type"],
                entity["key"],
                bs_key,
                x=rx_x - enzyme_w // 2,
                y=rx_y - 150 - enzyme_h // 2,
            )
            enzyme_edge_key: Optional[str] = None
            if loc:
                ex = int(loc["x"]) + enzyme_w // 2
                ey = int(loc["y"]) + enzyme_h
                enzyme_edge = add_edge(ex, ey, rx_x, rx_y)
                # Dashed catalysis-style edge
                enzyme_edge["visualization_template_id"] = 83
                enzyme_edge_key = enzyme_edge["key"]
                members_for_viz.append(
                    {
                        "process_member_key": member_key,
                        "role": "enzyme",
                        "member_type": entity["entity_type"],
                        "location_key": loc["key"],
                        "edge_key": enzyme_edge_key,
                    }
                )

        ir["processes"]["reactions"].append(reaction)
        process_by_key[rx_key] = reaction
        process_by_name[_norm(reaction["name"])] = reaction
        ir["process_visualizations"].append(
            {
                "key": keys.next("rv"),
                "type": "reaction_visualization",
                "process_key": rx_key,
                "biological_state_key": bs_key,
                "x": rx_x,
                "y": rx_y,
                "members": members_for_viz,
            }
        )

    transport_index = 0
    for tidx, raw in enumerate(_safe_list(processes.get("transports"))):
        if not isinstance(raw, dict):
            continue
        transport_index += 1
        tr_key = f"tr_{transport_index}"
        tr_x, tr_y = process_xy(reaction_index + transport_index - 1)
        transport = {
            "key": tr_key,
            "type": "transport",
            "name": _canonical(raw.get("name")) or f"Transport {transport_index}",
            "transport_elements": [],
            "transporters": [],
        }
        members_for_viz = []
        cargo_items = _safe_list(raw.get("transport_elements"))
        if not cargo_items:
            cargo_name = _canonical(raw.get("cargo") or raw.get("cargo_complex"))
            cargo_items = [{"element": cargo_name}] if cargo_name else []
        resolved_cargo = []
        for cidx, cargo in enumerate(cargo_items):
            if isinstance(cargo, str):
                cargo = {"element": cargo}
            if not isinstance(cargo, dict):
                continue
            name = _canonical(cargo.get("element") or cargo.get("cargo") or cargo.get("name"))
            entity = resolve_entity(name, "reaction_member", f"/processes/transports/{tidx}/transport_elements/{cidx}")
            if not entity:
                continue
            # The side's own qualifiers, if it carries any: a location-named side only resolves to a state that agrees.
            qualifiers = {f: cargo.get(f) or raw.get(f) for f in ("species", "cell_type", "tissue")}
            sides = {}
            for side, cargo_keys, field in (("left", ("left_biological_state", "from_biological_state"), "from_biological_state"),
                                            ("right", ("right_biological_state", "to_biological_state"), "to_biological_state")):
                value = next((cargo.get(k) for k in cargo_keys if cargo.get(k)), None) or raw.get(field)
                sides[side] = (value, resolve_state(value, f"/processes/transports/{tidx}/{field}", required=True,
                                                    withhold_on_miss=True, location_fallback=qualifiers))
            resolved_cargo.append((cargo, entity, name, sides))
        failed = [{"element": name, "side": side, "biological_state": _canonical(value)}
                  for _c, _e, name, sides in resolved_cargo for side, (value, key) in sides.items() if key is None]
        if failed:
            # A side that names no state: drawing it in the default state would misplace it, and one bad transport must
            # not refuse the whole export (run B2). Only this transport leaves the PWML; it stays in the payload. In
            # strict mode the quarantine omits it per row from this warning (D-114 s2/s3: review_required, listed).
            transport_index -= 1
            held = {"name": transport["name"], "pointer": f"/processes/transports/{tidx}", "payload_index": tidx,
                    "reason": "unresolved_biological_state", "failed_sides": failed}
            report.setdefault("withheld_transports", []).append(held)
            ir.setdefault("withheld_transports", []).append(held)
            named_sides = ", ".join("%s %r" % (f["side"], f["biological_state"]) for f in failed)
            _add_issue(
                report,
                "warning",
                "transport_withheld_from_pwml",
                f"Transport {transport['name']!r} is withheld from the PWML: a side names no biological state ({named_sides}).",
                pointer=f"/processes/transports/{tidx}",
                reason="unresolved_biological_state",
                failed_sides=failed,
            )
            continue
        for cargo, entity, _name, sides in resolved_cargo:
            left_bs, right_bs = sides["left"][1], sides["right"][1]
            member_key = f"{tr_key}_el_{len(transport['transport_elements']) + 1}"
            transport["transport_elements"].append(
                {
                    "key": member_key,
                    "entity_type": entity["entity_type"],
                    "entity_key": entity["key"],
                    "left_biological_state_key": left_bs,
                    "right_biological_state_key": right_bs,
                    "stoichiometry": _to_int(cargo.get("stoichiometry")) or 1,
                }
            )
            left_loc = ensure_location(entity["entity_type"], entity["key"], left_bs, x=tr_x - 145, y=tr_y)
            right_loc = ensure_location(entity["entity_type"], entity["key"], right_bs, x=tr_x + 145, y=tr_y)
            if left_loc:
                edge = add_edge(int(left_loc["x"]) + 60, int(left_loc["y"]) + 20, tr_x, tr_y)
                members_for_viz.append(
                    {
                        "process_member_key": member_key,
                        "role": "left",
                        "member_type": entity["entity_type"],
                        "location_key": left_loc["key"],
                        "edge_key": edge["key"],
                    }
                )
            if right_loc:
                edge = add_edge(tr_x, tr_y, int(right_loc["x"]) + 60, int(right_loc["y"]) + 20)
                members_for_viz.append(
                    {
                        "process_member_key": member_key,
                        "role": "right",
                        "member_type": entity["entity_type"],
                        "location_key": right_loc["key"],
                        "edge_key": edge["key"],
                    }
                )

        for aidx, actor in enumerate(_safe_list(raw.get("transporters"))):
            name, hint, _role = _actor_name_and_hint(actor)
            entity = resolve_entity(name, "transporter", f"/processes/transports/{tidx}/transporters/{aidx}", hint=hint)
            if not entity:
                continue
            member_key = f"{tr_key}_transporter_{len(transport['transporters']) + 1}"
            bs_key = resolve_state(
                actor.get("biological_state") if isinstance(actor, dict) else "",
                f"/processes/transports/{tidx}/transporters/{aidx}/biological_state",
                required=True,
                withhold_on_miss=True,
            )
            if bs_key is None:  # D-114 AMENDMENT 1 s2: a failing transporter costs the transporter, not the transport
                held = {"transport": transport["name"], "transporter": _canonical(name), "payload_index": tidx,
                        "pointer": f"/processes/transports/{tidx}/transporters/{aidx}", "reason": "unresolved_biological_state",
                        "biological_state": _canonical(actor.get("biological_state") if isinstance(actor, dict) else "")}
                report.setdefault("withheld_transporters", []).append(held)
                ir.setdefault("withheld_transporters", []).append(held)
                _add_issue(
                    report,
                    "warning",
                    "transporter_withheld_from_pwml",
                    f"Transporter {held['transporter']!r} of transport {transport['name']!r} is withheld from the PWML: its "
                    f"biological state {held['biological_state']!r} names no state.",
                    pointer=held["pointer"],
                    reason="unresolved_biological_state",
                )
                continue
            if any((t["entity_key"], t["biological_state_key"]) == (entity["key"], bs_key) for t in transport["transporters"]):
                # The same transporter in the same state twice (idx 128: a stated and an inferred TcyJKLMN row); PathWhiz
                # refuses the whole transport ("can't contain duplicate elements"). Written once.
                _add_issue(
                    report,
                    "warning",
                    "duplicate_transporter_written_once",
                    f"Transporter {entity.get('name')!r} of transport {transport['name']!r} is listed twice; written once.",
                    pointer=f"/processes/transports/{tidx}/transporters/{aidx}",
                )
                continue
            transport["transporters"].append(
                {"key": member_key, "entity_type": entity["entity_type"], "entity_key": entity["key"], "biological_state_key": bs_key}
            )
            loc = ensure_location(entity["entity_type"], entity["key"], bs_key, x=tr_x, y=tr_y - 90)
            if loc:
                members_for_viz.append(
                    {
                        "process_member_key": member_key,
                        "role": "transporter",
                        "member_type": entity["entity_type"],
                        "location_key": loc["key"],
                        "edge_key": None,
                    }
                )

        ir["processes"]["transports"].append(transport)
        process_by_key[tr_key] = transport
        process_by_name[_norm(transport["name"])] = transport
        ir["process_visualizations"].append(
            {
                "key": keys.next("tv"),
                "type": "transport_visualization",
                "process_key": tr_key,
                "biological_state_key": default_bs_key,
                "x": tr_x,
                "y": tr_y,
                "members": members_for_viz,
            }
        )

    interaction_index = 0
    #: (type, left entity key, right entity key, biological state) -> key of the interaction drawn
    #: for it (L4). PathWhiz merges an interaction with the same type and the same two elements
    #: into one (``Interaction#generate_signature``; the importer maps the repeat onto the existing
    #: row and still attaches its visualization). A repeat in the SAME state would draw the same
    #: line on the same two nodes again, so it is written once and the others say so; a repeat in
    #: another state is written, because its drawing is the only one in that compartment.
    drawn_interaction_by_signature: Dict[Tuple[str, str, str, str], str] = {}

    def emit_interaction(
        *,
        name: str,
        raw_type: str,
        left_name: str,
        right_name: str,
        left_entity: Optional[Dict[str, Any]],
        right_entity: Optional[Dict[str, Any]],
        bs_key: Optional[str],
        pointer: str,
        evidence: str,
        bucket: str,
        extra: Optional[Dict[str, Any]] = None,
        review_reasons: Sequence[str] = (),
        withhold: str = "",
    ) -> Dict[str, Any]:
        nonlocal interaction_index
        interaction_index += 1
        int_key = f"int_{interaction_index}"
        # Spelling only: "activation" / "activates" -> "Activation", "binds" -> "Binding"
        # (L4, D-W26). A word in no table stays as written and is withheld below.
        interaction_type = pwml_export_interaction_type(raw_type) or raw_type
        interaction = {
            "key": int_key,
            "type": "interaction",
            "name": name or f"Interaction {interaction_index}",
            "interaction_type": interaction_type,
            "biological_state_key": bs_key,
            "left": (
                {"key": f"{int_key}_left", "entity_type": left_entity["entity_type"], "entity_key": left_entity["key"]}
                if left_entity
                else None
            ),
            "right": (
                {"key": f"{int_key}_right", "entity_type": right_entity["entity_type"], "entity_key": right_entity["key"]}
                if right_entity
                else None
            ),
            # D-W24 (6): the paper evidence travels with every interaction, drawn or not.
            "evidence": evidence,
        }
        if extra:
            interaction.update(extra)
        reasons = list(review_reasons)
        if not evidence:
            reasons.insert(0, "no_evidence")
        if reasons:
            # Flagged, never dropped (D-W24 (6)): the row is drawn or withheld exactly as it
            # would be with evidence.
            interaction["review_required"] = True
            interaction["review_reasons"] = reasons
            _add_issue(
                report,
                "warning",
                "interaction_review_required",
                f"Interaction {interaction['name']!r} ({left_name} -{raw_type}-> {right_name}) needs review: {', '.join(reasons)}.",
                pointer=pointer,
                reasons=reasons,
            )
        # ORCH-747. PathWhiz has no interaction member table for a bare protein (only
        # compound, protein complex, nucleic acid, element collection and bound), and stores
        # only the types in ``pwml_export_interaction_type``. Anything else is kept in the
        # IR and reported, but withheld from the PWML: the writer lists every withheld row
        # in a side file next to the export.
        # ORCH-754b / D-104: the rule is :func:`interaction_pwml_verdict`; the exporter
        # never builds a wrapper itself (merge rule 8).
        # The written name, not the row the resolver chose: a protein endpoint whose
        # name also registers a nucleic acid / compound / element collection is not
        # known to be the protein, so it is never drawn as one.
        ambiguous = []
        for side, written in ((left_entity, left_name), (right_entity, right_name)):
            candidate_types = {c["entity_type"] for c in entity_by_name.get(_norm(written), [])}
            # A complex side whose written name also names a protein is judged as the protein
            # side it replaced (L4 exact-complex rule below), so the check stays fail-closed.
            if side and (side["entity_type"] == "protein" or (side["entity_type"] == "protein_complex" and "protein" in candidate_types)):
                kinds = sorted(candidate_types & set(AMBIGUOUS_ENDPOINT_KINDS))
                if kinds:
                    ambiguous.append({"name": written, "also_names": kinds})
        verdict = interaction_pwml_verdict(
            raw_type,
            [(side["entity_type"], source_row_by_key.get(side["key"], side)) for side in (left_entity, right_entity) if side],
            ambiguous,
        )
        withheld_reason = withhold or verdict["reason"]
        unwrappable = verdict["unwrappable_proteins"]
        signature: Optional[Tuple[str, str, str, str]] = None
        if not withheld_reason and bucket == "modifier_interactions" and not (left_entity and right_entity):
            withheld_reason = "step_has_no_element_to_anchor"
        if not withheld_reason and left_entity and right_entity:
            # PathWhiz refuses an interaction whose two sides are one element.
            if (left_entity["entity_type"], left_entity["key"]) == (right_entity["entity_type"], right_entity["key"]):
                withheld_reason = "same_element_both_sides"
            else:
                signature = (interaction_type, str(left_entity["key"]), str(right_entity["key"]), str(bs_key))
                if signature in drawn_interaction_by_signature:
                    withheld_reason = "duplicate_interaction"
        if withheld_reason:
            interaction["export_status"] = "withheld"
            interaction["withheld"] = {
                "reason": withheld_reason,
                "pointer": pointer,
                "raw_interaction_type": raw_type,
                "left": left_name,
                "right": right_name,
                # ORCH-754b: the evidence travels with the verdict, so the record the app
                # persists (``pwml_ir.json``) and the CLI side file are complete on their own.
                "evidence": evidence,
            }
            if withheld_reason == "duplicate_interaction" and signature:
                interaction["withheld"]["duplicate_of"] = drawn_interaction_by_signature[signature]
            if unwrappable:
                interaction["withheld"]["unwrappable_proteins"] = unwrappable
            if verdict.get("ambiguous_endpoints"):
                interaction["withheld"]["ambiguous_endpoints"] = verdict["ambiguous_endpoints"]
            _add_issue(
                report,
                "warning",
                "interaction_withheld_from_pwml",
                f"Interaction {interaction['name']!r} ({left_name} -{raw_type}-> {right_name}) is withheld from the PWML: {withheld_reason}.",
                pointer=pointer,
                reason=withheld_reason,
                raw_interaction_type=raw_type,
            )
        else:
            interaction["export_status"] = "exportable"
            if signature:
                drawn_interaction_by_signature[signature] = int_key
            ix, iy = process_xy(reaction_index + transport_index + interaction_index - 1)
            members_for_viz = []
            if left_entity and right_entity:
                left_loc = ensure_location(left_entity["entity_type"], left_entity["key"], bs_key, x=ix - 145, y=iy)
                right_loc = ensure_location(right_entity["entity_type"], right_entity["key"], bs_key, x=ix + 145, y=iy)
                if left_loc and right_loc:
                    lx, ly = int(left_loc["x"]) + 160, int(left_loc["y"]) + 30
                    rx, ry = int(right_loc["x"]), int(right_loc["y"]) + 30
                    # PathBank draws the pair as two edges spanning the same two
                    # elements in opposite directions: the Right edge carries the
                    # arrow (or T-bar) at the right element, the Left edge is its
                    # reverse and is hidden so the line is not drawn twice. Both take
                    # the type's edge template (PathWhiz t2pw/05 ``edgeTemplates``).
                    template_id = PWML_INTERACTION_EDGE_TEMPLATES.get(interaction_type, 149)
                    left_edge = add_edge(lx, ly, rx, ry)
                    left_edge["hidden"] = True
                    left_edge["visualization_template_id"] = template_id
                    right_edge = add_edge(rx, ry, lx, ly)
                    right_edge["visualization_template_id"] = template_id
                    for role, side, loc, edge in (
                        ("left", interaction["left"], left_loc, left_edge),
                        ("right", interaction["right"], right_loc, right_edge),
                    ):
                        members_for_viz.append(
                            {
                                "process_member_key": side["key"],
                                "role": role,
                                "member_type": side["entity_type"],
                                "location_key": loc["key"],
                                "edge_key": edge["key"],
                            }
                        )
            ir["process_visualizations"].append(
                {
                    "key": keys.next("iv"),
                    "type": "interaction_visualization",
                    "process_key": int_key,
                    "biological_state_key": bs_key,
                    "x": ix,
                    "y": iy,
                    "members": members_for_viz,
                }
            )
        ir["processes"].setdefault(bucket, []).append(interaction)
        process_by_key[int_key] = interaction
        process_by_name[_norm(interaction["name"])] = interaction
        return interaction

    def _exact_complex(entity: Optional[Dict[str, Any]], written: str) -> Optional[Dict[str, Any]]:
        """L4 (D-W24 (4)). The interaction resolver prefers a protein, which can never be drawn.
        When the written name is ALSO the exact name of a protein complex (idx 6: "Cadherin EGF LAG
        seven-pass G-type receptor 1" is a complex's name and a synonym of the protein Celsr1), the
        endpoint is that complex. Only the complex's own name counts, never an alias, so no other
        assembly is borrowed; nothing is built."""
        if not entity or entity.get("entity_type") != "protein":
            return entity
        for candidate in entity_by_name.get(_norm(written), []):
            if candidate.get("entity_type") == "protein_complex" and _norm(candidate.get("name")) == _norm(written):
                return candidate
        return entity

    for iidx, raw in enumerate(_safe_list(processes.get("interactions"))):
        if not isinstance(raw, dict):
            continue
        left_name = _canonical(raw.get("left") or raw.get("entity_1") or raw.get("source"))
        right_name = _canonical(raw.get("right") or raw.get("entity_2") or raw.get("target"))
        left_entity = _exact_complex(resolve_entity(left_name, "interaction", f"/processes/interactions/{iidx}/entity_1"), left_name)
        right_entity = _exact_complex(resolve_entity(right_name, "interaction", f"/processes/interactions/{iidx}/entity_2"), right_name)
        evidence = _canonical(raw.get("evidence"))
        # L4 ruling: a row stating no relationship word reads as "interaction" (Unspecified). It is
        # drawn only with paper evidence, and flagged; without evidence it stays withheld, listed.
        stated = relationship_stated(raw)
        emit_interaction(
            name=_canonical(raw.get("name")),
            raw_type=interaction_relationship_word(raw),
            review_reasons=() if stated or not evidence else (RELATIONSHIP_TYPE_NOT_STATED,),
            withhold="" if stated or evidence else RELATIONSHIP_TYPE_NOT_STATED,
            left_name=left_name,
            right_name=right_name,
            left_entity=left_entity,
            right_entity=right_entity,
            bs_key=resolve_state(raw.get("biological_state"), f"/processes/interactions/{iidx}/biological_state", required=True),
            pointer=f"/processes/interactions/{iidx}",
            evidence=evidence,
            bucket="interactions",
        )

    # D-W24 (1), L4. An activator / inhibitor modifier of a reaction is drawn as an Activation /
    # Inhibition interaction ON THAT STEP, never as its enzyme. A PathWhiz interaction holds
    # exactly one element per side and cannot name a reaction, so the step is represented by its
    # anchor element: the step's first enzyme (other than the modifier itself) -- the modifier acts
    # on the step through the enzyme that runs it -- else its first non-currency substrate, then
    # product, and a currency compound only when nothing else exists. The full modifier -> reaction
    # link is kept on the row (``on_reaction``, in pwml_ir.json), in the IR report's issue pointers,
    # and in our SBML (modifier roles); the text record does not show it. These rows live in
    # their own IR bucket so ``ir.processes.interactions`` stays one row per payload interaction
    # (``app.reaction_evidence`` lines the two up).
    for step in modifier_steps:
        ridx, midx, mod, reaction = step["ridx"], step["midx"], step["mod"], step["reaction"]
        pointer = f"/processes/reactions/{ridx}/{step['field']}/{midx}"
        name, hint, _role = _actor_name_and_hint(mod)
        if not name:
            _add_issue(
                report,
                "warning",
                "enzyme_without_resolvable_actor",
                "Reaction enzyme/modifier evidence did not include an explicit entity reference.",
                pointer=pointer,
            )
            continue
        # Resolved exactly as it was when it was drawn as an enzyme (wrapper complex first).
        left_entity = resolve_entity(name, "enzyme", pointer, hint=hint)
        if not left_entity:
            continue
        # L4 review F4: with no other enzyme, a non-currency substrate (then product) stands for the step;
        # a currency compound (ATP, GTP, NAD(P)H, ...) only when the step has nothing else.
        participants = [m for m in (*reaction["left"], *reaction["right"]) if m.get("entity_key") != left_entity["key"]]
        anchors = [
            *(m for m in reaction["enzymes"] if m.get("entity_key") != left_entity["key"]),
            *(m for m in participants if not _is_currency_anchor(entity_by_key.get(m.get("entity_key")))),
            *(m for m in participants if _is_currency_anchor(entity_by_key.get(m.get("entity_key")))),
        ]
        anchor = anchors[0] if anchors else None
        right_entity = entity_by_key.get(anchor["entity_key"]) if anchor else None
        right_name = _canonical((right_entity or {}).get("name"))
        evidence = _canonical(mod.get("evidence"))
        review = []
        if evidence:
            # D-W24 (6): the quote must name the modifier and something of the step (its name,
            # an enzyme or a participant). A quote that fails is flagged, never dropped.
            # ponytail: substring match on names / aliases (and the name without " complex");
            # a flag only, so a loose hit costs a missed flag, never a drop.
            if not _evidence_names(evidence, left_entity, name):
                review.append("evidence_does_not_name_modifier")
            if not any(
                _evidence_names(evidence, entity_by_key.get(m.get("entity_key")))
                for m in (*reaction["enzymes"], *reaction["left"], *reaction["right"])
                if m.get("entity_key") != left_entity["key"]
            ) and not _evidence_names(evidence, None, reaction["name"]):
                review.append("evidence_does_not_name_step")
        emit_interaction(
            name=f"{name} {MODIFIER_ROLE_VERBS[step['role']]} {reaction['name']}",
            raw_type=MODIFIER_ROLE_INTERACTION_TYPES[step["role"]],
            left_name=name,
            right_name=right_name,
            left_entity=left_entity,
            right_entity=right_entity,
            bs_key=reaction["biological_state_key"],
            pointer=pointer,
            evidence=evidence,
            bucket="modifier_interactions",
            extra={
                "origin": "reaction_modifier",
                "modifier_role": step["role"],
                "on_reaction": {"key": reaction["key"], "name": reaction["name"], "pointer": f"/processes/reactions/{ridx}"},
                "step_anchor": (
                    "enzyme" if anchor in reaction["enzymes"] else "substrate" if anchor in reaction["left"] else "product"
                ) if anchor else "",
            },
            review_reasons=review,
        )

    # L5 (D-W24 3, ruling 2): an interaction the export quarantine left out because an endpoint
    # cannot be written (a complex with no components) is kept as a withheld row with that reason,
    # in its own bucket so ``processes.interactions`` stays one row per payload interaction. Last,
    # so no other row's key moves. Never drawn; listed in the side file.
    for widx, held in enumerate(_safe_list(payload.get("withheld_interactions"))):
        if not isinstance(held, dict):
            continue
        raw = _safe_dict(held.get("row"))
        emit_interaction(
            name=_canonical(held.get("name") or raw.get("name")),
            raw_type=interaction_relationship_word(raw),
            left_name=_canonical(raw.get("left") or raw.get("entity_1") or raw.get("source")),
            right_name=_canonical(raw.get("right") or raw.get("entity_2") or raw.get("target")),
            left_entity=None,
            right_entity=None,
            bs_key=None,
            pointer=_canonical(held.get("pointer")) or f"/withheld_interactions/{widx}",
            evidence=_canonical(raw.get("evidence")),
            bucket="quarantine_withheld_interactions",
            extra={"origin": "export_quarantine", "withheld_endpoint": _canonical(held.get("endpoint"))},
            withhold=_canonical(held.get("reason")) or "endpoint_not_exportable",
        )

    # Fallback grid for entities referenced via explicit element_locations but not
    # placed by any reaction/transport. They use a flat grid below the reaction band.
    orphan_idx = 0
    for entity_type, entity_key, bs_key in explicit_locations_to_register:
        cache_key = (entity_type, entity_key, bs_key)
        if cache_key in location_by_tuple:
            continue
        orphan_idx += 1
        ensure_location(
            entity_type,
            entity_key,
            bs_key,
            x=40 + (orphan_idx % 8) * 200,
            y=int(height * 0.75) + (orphan_idx // 8) * 100,
        )

    # Preserve RCT/sub-pathway records in typed buckets. Full visualization is left
    # explicit so the validator can reject incomplete records before serialization.
    for idx, raw in enumerate(_safe_list(processes.get("reaction_coupled_transports"))):
        if not isinstance(raw, dict):
            continue
        rct = {
            "key": f"rct_{idx + 1}",
            "type": "reaction_coupled_transport",
            "name": _canonical(raw.get("name")) or f"Reaction coupled transport {idx + 1}",
            "left": [],
            "right": [],
            "enzymes": [],
            "source": raw,
        }
        ir["processes"]["reaction_coupled_transports"].append(rct)
    for idx, raw in enumerate(_safe_list(processes.get("sub_pathways"))):
        if not isinstance(raw, dict):
            continue
        ir["processes"]["sub_pathways"].append(
            {
                "key": f"subp_{idx + 1}",
                "type": "sub_pathway",
                "name": _canonical(raw.get("name")) or f"Sub pathway {idx + 1}",
                "sub_pathway_type": _canonical(raw.get("sub_pathway_type") or raw.get("class")),
                "reference_pathway_id": raw.get("reference_pathway_id"),
                "alttext": _canonical(raw.get("alttext") or raw.get("description")),
            }
        )

    # Protein complex visualizations are explicit IR artifacts. PWML represents
    # complexes through visualizations rather than the standard protein-location
    # model, so these carry the location-like fields needed downstream.
    complex_locs = [loc for loc in ir["locations"] if loc.get("type") == "protein_complex_location"]
    for loc in complex_locs:
        ir["protein_complex_visualizations"].append(
            {
                "key": keys.next("pcv"),
                "entity_key": loc["entity_key"],
                "biological_state_key": loc["biological_state_key"],
                "x": int(loc.get("x") or 0),
                "y": int(loc.get("y") or 0),
                "zindex": int(loc.get("zindex") or 10),
                "hidden": bool(loc.get("hidden", False)),
                "visualization_template_id": int(loc.get("visualization_template_id") or 2),
                "location_key": loc["key"],
                "protein_member_location_keys": [],
                "compound_member_location_keys": [],
            }
        )

    _emit_canonicalization_preflight(ir, report)

    validation = validate_pwml_ir(ir)
    report["ir_validation"] = validation
    report["counts"] = {
        "species": len(ir["species"]),
        "subcellular_locations": len(ir["subcellular_locations"]),
        "biological_states": len(ir["biological_states"]),
        "compounds": len(ir["entities"]["compounds"]),
        "proteins": len(ir["entities"]["proteins"]),
        "reactions": len(ir["processes"]["reactions"]),
        "transports": len(ir["processes"]["transports"]),
        "locations": len(ir["locations"]),
        "edges": len(ir["edges"]),
        "process_visualizations": len(ir["process_visualizations"]),
    }
    if validation.get("errors"):
        for err in validation["errors"]:
            _add_issue(
                report,
                "error",
                str(err.get("code", "ir_validation_error")),
                str(err.get("message", "PWML IR validation error.")),
                pointer=str(err.get("pointer", "")),
            )
    return ir, report


def validate_required_pwml_contract(payload_or_ir: Any, *, strict_db: bool = True) -> Dict[str, Any]:
    """
    Pre-export contract validator for the hydrated payload or built IR.

    Checks every required field defined by the PWML-ready contract without
    mutating the input or making any DB calls. Returns a structured report
    with ``errors``, ``warnings``, ``summary``, and ``ok``.
    """
    errors: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []
    error_keys: set[Tuple[str, str]] = set()

    def err(code: str, message: str, pointer: str = "", **extra: Any) -> None:
        issue_key = (code, pointer or message)
        if issue_key in error_keys:
            return
        error_keys.add(issue_key)
        issue: Dict[str, Any] = {"code": code, "message": message}
        if pointer:
            issue["pointer"] = pointer
        issue.update(extra)
        errors.append(issue)

    def warn(code: str, message: str, pointer: str = "", **extra: Any) -> None:
        issue: Dict[str, Any] = {"code": code, "message": message}
        if pointer:
            issue["pointer"] = pointer
        issue.update(extra)
        warnings.append(issue)

    if not isinstance(payload_or_ir, dict):
        err("invalid_input", "Input must be a dict (payload or IR).")
        return {"ok": False, "errors": errors, "warnings": warnings, "summary": {}}

    is_ir = is_pwml_ir(payload_or_ir)

    def db_id(row: Any, keys: Sequence[str]) -> Optional[int]:
        if not isinstance(row, dict):
            return None
        return _db_id(row, keys)

    def resolution_status(row: Any) -> str:
        if not isinstance(row, dict):
            return ""
        status = _safe_dict(row.get("resolution")).get("status")
        if not status:
            status = _safe_dict(_safe_dict(row.get("mapping_meta")).get("resolution")).get("status")
        return _canonical(status).casefold()

    def require_db_identity(
        row: Dict[str, Any],
        keys: Sequence[str],
        *,
        code: str,
        message: str,
        pointer: str,
        **extra: Any,
    ) -> None:
        if not strict_db:
            return
        if db_id(row, keys) is not None:
            return
        err(
            code,
            message,
            pointer,
            required_fields=list(keys),
            resolution_status=resolution_status(row),
            **extra,
        )

    def component_index(bucket: str, keys: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        rows = (
            _safe_list(payload_or_ir.get(bucket))
            if is_ir
            else _safe_list(_safe_dict(payload_or_ir.get("entities")).get(bucket))
        )
        for row in rows:
            if not isinstance(row, dict):
                continue
            for value in [row.get("key"), row.get("name"), row.get("display_name")]:
                norm = _norm(value)
                if norm:
                    out[norm] = row
            ident = db_id(row, keys)
            if ident is not None:
                out[str(ident)] = row
        return out

    def protein_external_id(row: Dict[str, Any]) -> str:
        value = _first_nonempty(
            row,
            [
                "uniprot",
                "uniprot_id",
                "uniprot-id",
                "drugbank",
                "drugbank_id",
                "drugbank-id",
            ],
        )
        return _canonical(value)

    # ── PATHWAY ──────────────────────────────────────────────────────────────
    if is_ir:
        pathway = _safe_dict(payload_or_ir.get("pathway"))
        pw_id = pathway.get("pw_id") or pathway.get("pathbank_pathway_id")
        name = pathway.get("name")
        subject = pathway.get("subject")
        width = pathway.get("width")
        height = pathway.get("height")
        base = "/pathway"
    else:
        meta = _safe_dict(payload_or_ir.get("metadata"))
        pw_id = meta.get("pw_id") or meta.get("pathbank_pathway_id") or meta.get("pathway_id")
        name = meta.get("pathway_name") or meta.get("name")
        subject = meta.get("pathway_subject") or meta.get("subject")
        width = meta.get("width")
        height = meta.get("height")
        base = "/metadata"

    if not pw_id:
        warn("pathway_missing_pw_id", "Pathway has no pw_id / pathbank_pathway_id.", f"{base}/pw_id")
    if not name:
        err("pathway_missing_name", "Pathway is missing a name.", f"{base}/name")
    if not subject:
        err("pathway_missing_subject", "Pathway is missing a subject.", f"{base}/subject")
    if is_ir:
        if not width:
            err("pathway_missing_width", "Pathway IR is missing width.", f"{base}/width")
        if not height:
            err("pathway_missing_height", "Pathway IR is missing height.", f"{base}/height")
    else:
        if not width:
            warn("pathway_missing_width", "Payload metadata has no explicit width (will default at IR build time).", f"{base}/width")
        if not height:
            warn("pathway_missing_height", "Payload metadata has no explicit height (will default at IR build time).", f"{base}/height")

    # ── ENTITY REGISTRIES ─────────────────────────────────────────────────────
    entities = _safe_dict(payload_or_ir.get("entities"))
    all_entity_names: set = set()
    all_entity_keys: set = set()
    entity_type_by_key: Dict[str, str] = {}
    protein_names: set = set()
    proteins_by_key: Dict[str, Dict[str, Any]] = {}
    proteins_by_name: Dict[str, Dict[str, Any]] = {}
    proteins_by_uniprot: Dict[str, Dict[str, Any]] = {}
    proteins_by_drugbank: Dict[str, Dict[str, Any]] = {}
    proteins_by_pathbank_id: Dict[int, Dict[str, Any]] = {}
    protein_complex_names: set = set()

    for bucket in ENTITY_BUCKETS.values():
        for e in _safe_list(entities.get(bucket)):
            if isinstance(e, dict):
                n = _canonical(e.get("name"))
                if n:
                    all_entity_names.add(_norm(n))
                    if bucket == "proteins":
                        protein_names.add(_norm(n))
                    if bucket == "protein_complexes":
                        protein_complex_names.add(_norm(n))
                k = e.get("key")
                if k:
                    all_entity_keys.add(k)
                    entity_type_by_key[str(k)] = next(
                        (entity_type for entity_type, entity_bucket in ENTITY_BUCKETS.items() if entity_bucket == bucket),
                        "",
                    )
                if bucket == "proteins":
                    if k:
                        proteins_by_key[str(k)] = e
                    if n:
                        proteins_by_name[_norm(n)] = e
                    uniprot = _canonical(_first_nonempty(e, ["uniprot", "uniprot_id", "uniprot-id"])).casefold()
                    if uniprot:
                        proteins_by_uniprot[uniprot] = e
                    drugbank = _canonical(_first_nonempty(e, ["drugbank", "drugbank_id", "drugbank-id"])).casefold()
                    if drugbank:
                        proteins_by_drugbank[drugbank] = e
                    pathbank_id = db_id(e, ["pathbank_protein_id", "pw_protein_id", "pathwhiz_id", "protein_id"])
                    if pathbank_id is not None:
                        proteins_by_pathbank_id[pathbank_id] = e

    # ── PROTEINS ─────────────────────────────────────────────────────────────
    for idx, comp in enumerate(_safe_list(entities.get("compounds"))):
        if not isinstance(comp, dict):
            continue
        cname = _canonical(comp.get("name"))
        if not cname:
            err(
                "compound_missing_name",
                "Compound is missing a name.",
                f"/entities/compounds/{idx}/name",
            )

    for idx, prot in enumerate(_safe_list(entities.get("proteins"))):
        if not isinstance(prot, dict):
            continue
        pname = _canonical(prot.get("name"))
        if not pname:
            err(
                "protein_missing_name",
                "Protein is missing a name.",
                f"/entities/proteins/{idx}/name",
            )
        species = _entity_species_context(prot)
        if not species:
            err(
                "protein_missing_species",
                f"Protein '{pname}' is missing species/organism.",
                f"/entities/proteins/{idx}",
                entity_name=pname,
            )
        if not _protein_external_id(prot):
            err(
                "protein_missing_external_identity",
                f"Protein '{pname}' is missing a UniProt or DrugBank identifier.",
                f"/entities/proteins/{idx}",
                entity_name=pname,
                required_fields=["uniprot", "uniprot_id", "drugbank", "drugbank_id"],
            )

    # ── PROTEIN COMPLEXES ────────────────────────────────────────────────────
    for idx, pc in enumerate(_safe_list(entities.get("protein_complexes"))):
        if not isinstance(pc, dict):
            continue
        pcname = _canonical(pc.get("name"))
        species = _entity_species_context(pc)
        if not species:
            err(
                "protein_complex_missing_species",
                f"Protein complex '{pcname}' is missing species.",
                f"/entities/protein_complexes/{idx}",
                entity_name=pcname,
            )
        generated_complex = _is_generated_complex_row(pc)
        components = _safe_list(pc.get("components"))
        if not components:
            (err if generated_complex else warn)(
                "protein_complex_missing_components",
                f"Protein complex '{pcname}' has no protein components.",
                f"/entities/protein_complexes/{idx}/components",
                entity_name=pcname,
            )
        else:
            for cidx, comp in enumerate(components):
                pointer = f"/entities/protein_complexes/{idx}/components/{cidx}"
                protein_key = ""
                if isinstance(comp, dict):
                    protein_key = _canonical(comp.get("protein_key") or comp.get("entity_key"))
                comp_name = _component_protein_name(comp)
                stoich = _component_stoichiometry(comp)
                if stoich is None:
                    # PathWhiz's protein_complex_proteins.stoichiometry is nullable and
                    # validated with allow_nil, so an unstated coefficient is exportable.
                    # Papers routinely omit subunit counts; never block export on it.
                    warn(
                        "component_stoichiometry_unstated",
                        f"Component[{cidx}] in complex '{pcname}' has no stated stoichiometry; exporting it blank.",
                        pointer,
                        complex_name=pcname,
                        component_name=comp_name,
                    )
                matched_protein: Optional[Dict[str, Any]] = None
                if protein_key:
                    matched_protein = proteins_by_key.get(protein_key)
                    if matched_protein is None:
                        (err if generated_complex else warn)(
                            "component_protein_unresolved",
                            f"Component '{protein_key}' in complex '{pcname}' does not reference an existing protein.",
                            pointer,
                            complex_name=pcname,
                            protein_key=protein_key,
                        )
                elif comp_name:
                    matched_protein = proteins_by_name.get(_norm(comp_name))
                    if isinstance(comp, dict):
                        comp_uniprot = _canonical(
                            _first_nonempty(comp, ["uniprot", "uniprot_id", "uniprot-id"])
                        ).casefold()
                        comp_drugbank = _canonical(
                            _first_nonempty(comp, ["drugbank", "drugbank_id", "drugbank-id"])
                        ).casefold()
                        comp_pathbank_id = db_id(
                            comp,
                            ["pathbank_protein_id", "pw_protein_id", "pathwhiz_id", "protein_id"],
                        )
                        if matched_protein is None and comp_uniprot:
                            matched_protein = proteins_by_uniprot.get(comp_uniprot)
                        if matched_protein is None and comp_drugbank:
                            matched_protein = proteins_by_drugbank.get(comp_drugbank)
                        if matched_protein is None and comp_pathbank_id is not None:
                            matched_protein = proteins_by_pathbank_id.get(comp_pathbank_id)
                    if matched_protein is None:
                        (err if generated_complex else warn)(
                            "component_protein_unresolved",
                            f"Component '{comp_name}' in complex '{pcname}' does not reference an existing protein.",
                            pointer,
                            complex_name=pcname,
                            component_name=comp_name,
                        )
                else:
                    (err if generated_complex else warn)(
                        "component_protein_unresolved",
                        f"Component[{cidx}] in complex '{pcname}' does not reference an existing protein.",
                        pointer,
                        complex_name=pcname,
                    )
                if generated_complex and matched_protein is not None:
                    if not _entity_species_context(matched_protein):
                        err(
                            "generated_complex_component_missing_species",
                            f"Generated protein complex '{pcname}' component protein '{matched_protein.get('name')}' is missing species/organism.",
                            pointer,
                            complex_name=pcname,
                            component_name=matched_protein.get("name"),
                        )
                    if not _protein_external_id(matched_protein):
                        err(
                            "generated_complex_component_missing_external_identity",
                            f"Generated protein complex '{pcname}' component protein '{matched_protein.get('name')}' is missing a UniProt or DrugBank identifier.",
                            pointer,
                            complex_name=pcname,
                            component_name=matched_protein.get("name"),
                            required_fields=["uniprot", "uniprot_id", "drugbank", "drugbank_id"],
                        )

    # ── SPECIES ──────────────────────────────────────────────────────────────
    # A species with no reference-DB identity will be created fresh in Rails,
    # which requires a numeric taxonomy-id and a Prokaryote/Eukaryote
    # classification. Missing either is fatal under strict_db so the run stops
    # with the organism named — instead of failing opaquely at PWML upload when
    # Species#save rolls back and cascades into the pathway.
    species_rows = (
        _safe_list(payload_or_ir.get("species"))
        if is_ir
        else _safe_list(_safe_dict(payload_or_ir.get("entities")).get("species"))
    )
    for idx, sp in enumerate(species_rows):
        if not isinstance(sp, dict):
            continue
        if not strict_db:
            continue
        if db_id(sp, ["pathbank_species_id", "pw_species_id", "pathwhiz_id", "species_id"]) is not None:
            continue
        sp_name = _canonical(sp.get("name") or sp.get("display_name") or f"species[{idx}]")
        pointer = f"/species/{idx}" if is_ir else f"/entities/species/{idx}"
        taxonomy_id = _canonical(str(sp.get("taxonomy_id") or sp.get("taxonomy-id") or ""))
        classification = _canonical(str(sp.get("classification") or ""))
        if not (taxonomy_id.isdigit() and int(taxonomy_id) > 0):
            err(
                "species_missing_taxonomy",
                f"No taxonomy ID found for species '{sp_name}' — Rails cannot create it. "
                f"Resolve the organism against NCBI Taxonomy or supply a numeric taxonomy_id.",
                pointer,
                species_name=sp_name,
            )
        if classification not in ("Prokaryote", "Eukaryote"):
            err(
                "species_missing_classification",
                f"Species '{sp_name}' has no valid classification "
                f"(expected 'Prokaryote' or 'Eukaryote').",
                pointer,
                species_name=sp_name,
            )

    # ── BIOLOGICAL STATES ────────────────────────────────────────────────────
    bio_states = _safe_list(payload_or_ir.get("biological_states"))
    if not bio_states:
        err("no_biological_states", "No biological_states defined; export requires an explicit state.")
    for idx, state in enumerate(bio_states):
        if not isinstance(state, dict):
            continue
        sname = state.get("name", f"state[{idx}]")
        if is_ir:
            has_species = bool(state.get("species_key"))
            has_subcell = bool(state.get("subcellular_location_key"))
            species_ref = state.get("species_key")
            subcell_ref = state.get("subcellular_location_key")
            has_other_component = bool(state.get("tissue_key") or state.get("cell_type_key"))
        else:
            species_ref = state.get("species") or state.get("organism") or state.get("taxonomy_id")
            subcell_ref = (
                state.get("subcellular_location")
                or state.get("subcellular-location")
                or state.get("compartment")
                or state.get("compartment_canonical")
            )
            has_species = bool(
                species_ref
                or state.get("species_id")
                or state.get("pathbank_species_id")
            )
            has_subcell = bool(
                subcell_ref
                or state.get("subcellular_location_id")
                or state.get("pathbank_subcellular_location_id")
            )
            has_other_component = bool(
                state.get("tissue")
                or state.get("tissue_id")
                or state.get("cell_type")
                or state.get("cell_type_id")
            )
        # PathWhiz's BiologicalState#has_at_least_one_component requires one of
        # species / tissue / cell_type / subcellular_location — not every one of
        # them. A state carrying any of the four is exportable, so only a fully
        # empty state is fatal; the individual gaps stay visible as warnings.
        if not (has_species or has_subcell or has_other_component):
            err(
                "biological_state_missing_components",
                f"Biological state '{sname}' has no species, tissue, cell type, or subcellular location.",
                f"/biological_states/{idx}",
                state_name=sname,
            )
        else:
            if not has_species:
                warn(
                    "biological_state_missing_species",
                    f"Biological state '{sname}' is missing species.",
                    f"/biological_states/{idx}",
                    state_name=sname,
                )
            if not has_subcell:
                warn(
                    "biological_state_missing_subcellular_location",
                    f"Biological state '{sname}' has no subcellular location.",
                    f"/biological_states/{idx}",
                    state_name=sname,
                )

    # ── REACTIONS ─────────────────────────────────────────────────────────────
    processes = _safe_dict(payload_or_ir.get("processes"))
    for idx, rx in enumerate(_safe_list(processes.get("reactions"))):
        if not isinstance(rx, dict):
            continue
        rname = rx.get("name", f"reaction[{idx}]")

        if is_ir:
            left = _safe_list(rx.get("left"))
            right = _safe_list(rx.get("right"))
            left_key, right_key = "left", "right"
        else:
            left = _safe_list(rx.get("inputs") or rx.get("left") or rx.get("substrates"))
            right = _safe_list(rx.get("outputs") or rx.get("right") or rx.get("products"))
            left_key = "inputs" if rx.get("inputs") else "left"
            right_key = "outputs" if rx.get("outputs") else "right"

        if not left:
            err(
                "reaction_missing_left_participants",
                f"Reaction '{rname}' has no left/input participants.",
                f"/processes/reactions/{idx}/{left_key}",
                reaction_name=rname,
            )
        if not right:
            err(
                "reaction_missing_right_participants",
                f"Reaction '{rname}' has no right/output participants.",
                f"/processes/reactions/{idx}/{right_key}",
                reaction_name=rname,
            )

        for side_label, side in [(left_key, left), (right_key, right)]:
            for midx, part in enumerate(side):
                if isinstance(part, str):
                    warn(
                        "reaction_participant_missing_stoichiometry",
                        f"Reaction '{rname}' {side_label}[{midx}] is a bare string with no explicit stoichiometry (defaults to 1).",
                        f"/processes/reactions/{idx}/{side_label}/{midx}",
                        reaction_name=rname,
                    )
                    continue
                if not isinstance(part, dict):
                    continue
                stoich = part.get("stoichiometry") or part.get("coefficient")
                if stoich is None:
                    warn(
                        "reaction_participant_missing_stoichiometry",
                        f"Reaction '{rname}' {side_label}[{midx}] has no explicit stoichiometry (defaults to 1).",
                        f"/processes/reactions/{idx}/{side_label}/{midx}",
                        reaction_name=rname,
                    )

        # Enzyme references against entity registry.  Stage 6 is the sole
        # wrapper-creation boundary, so every surviving protein catalyst must
        # already reference a declared protein_complex here.
        enzyme_field = "enzymes" if rx.get("enzymes") is not None else "catalysts"
        enzyme_raw = _safe_list(rx.get(enzyme_field))

        actor_sources: List[Tuple[Any, str, bool]] = [
            (actor, f"/processes/reactions/{idx}/{enzyme_field}/{eidx}", False)
            for eidx, actor in enumerate(enzyme_raw)
        ]
        if not is_ir:
            catalytic_modifier_roles = {"catalyst", "activator", "inhibitor", "enzyme"}
            for midx, modifier in enumerate(_safe_list(rx.get("modifiers"))):
                if not isinstance(modifier, dict):
                    continue
                role = _canonical(modifier.get("role")).casefold()
                if role in catalytic_modifier_roles:
                    actor_sources.append(
                        (modifier, f"/processes/reactions/{idx}/modifiers/{midx}", True)
                    )

        # ``modifiers`` is the canonical actor mirror retained alongside
        # ``enzymes`` by Stage 6.  Repeating an actor within either collection
        # is invalid, but the same actor once in each collection represents one
        # logical catalyst and is not an intra-field duplicate.
        seen_enzyme_complexes_by_source: Dict[bool, set[str]] = {
            False: set(),
            True: set(),
        }
        for actor, actor_pointer, is_modifier in actor_sources:
            if is_ir:
                if not isinstance(actor, dict):
                    continue
                entity_key = _canonical(actor.get("entity_key"))
                declared_type = _canonical(actor.get("entity_type") or actor.get("type")).casefold()
                referenced_type = entity_type_by_key.get(entity_key, "")
                if entity_key and entity_key not in all_entity_keys:
                    err(
                        "enzyme_reference_not_found",
                        f"Reaction '{rname}' enzyme entity_key '{entity_key}' not found in entities.",
                        actor_pointer,
                        reaction_name=rname,
                        entity_key=entity_key,
                    )
                if declared_type != "protein_complex" or referenced_type not in {"", "protein_complex"}:
                    err(
                        "reaction_enzyme_must_be_protein_complex",
                        f"Reaction '{rname}' enzyme '{entity_key or '<missing>'}' must reference a protein_complex entity.",
                        actor_pointer,
                        reaction_name=rname,
                        entity_key=entity_key,
                        entity_type=referenced_type or declared_type,
                    )
                continue

            if isinstance(actor, str):
                enzyme_name = _canonical(actor)
                declared_type = ""
            elif isinstance(actor, dict):
                enzyme_name, field_hint, _ = _actor_name_and_hint(actor)
                declared_type = _canonical(actor.get("entity_type") or actor.get("type") or field_hint).casefold()
            else:
                continue

            enzyme_norm = _norm(enzyme_name)
            resolved_type = ""
            if declared_type == "protein_complex" and enzyme_norm in protein_complex_names:
                resolved_type = "protein_complex"
            elif declared_type == "protein" and enzyme_norm in protein_names:
                resolved_type = "protein"
            elif not declared_type:
                if enzyme_norm in protein_complex_names:
                    resolved_type = "protein_complex"
                elif enzyme_norm in protein_names:
                    resolved_type = "protein"

            # Non-protein catalytic modifiers are cofactors/effectors and are
            # intentionally dropped by IR construction; they do not need a
            # protein-complex wrapper.  Explicit enzyme rows have no exemption.
            proteinish_modifier = bool(
                declared_type in {"protein", "protein_complex"}
                or resolved_type in {"protein", "protein_complex"}
                or enzyme_norm in protein_names
                or enzyme_norm in protein_complex_names
            )
            if is_modifier and not proteinish_modifier:
                continue

            if resolved_type != "protein_complex":
                err(
                    "reaction_enzyme_must_be_protein_complex",
                    f"Reaction '{rname}' enzyme/modifier '{enzyme_name}' must reference a protein_complex entity.",
                    actor_pointer,
                    reaction_name=rname,
                    enzyme_name=enzyme_name,
                    entity_type=resolved_type or declared_type,
                )

            if declared_type == "protein_complex" and enzyme_name and enzyme_norm not in protein_complex_names:
                err(
                    "enzyme_reference_not_found",
                    f"Reaction '{rname}' enzyme protein complex '{enzyme_name}' not found in entity registries.",
                    actor_pointer,
                    reaction_name=rname,
                    enzyme_name=enzyme_name,
                )
            elif declared_type == "protein" and enzyme_name and enzyme_norm not in protein_names:
                err(
                    "enzyme_reference_not_found",
                    f"Reaction '{rname}' enzyme protein '{enzyme_name}' not found in entity registries.",
                    actor_pointer,
                    reaction_name=rname,
                    enzyme_name=enzyme_name,
                )
            elif enzyme_name and enzyme_norm not in all_entity_names:
                err(
                    "enzyme_reference_not_found",
                    f"Reaction '{rname}' enzyme '{enzyme_name}' not found in entity registries.",
                    actor_pointer,
                    reaction_name=rname,
                    enzyme_name=enzyme_name,
                )

            if resolved_type == "protein_complex":
                seen_enzyme_complexes = seen_enzyme_complexes_by_source[is_modifier]
                if enzyme_norm in seen_enzyme_complexes:
                    err(
                        "duplicate_reaction_enzyme_complex",
                        f"Reaction '{rname}' assigns protein complex '{enzyme_name}' more than once.",
                        actor_pointer,
                        reaction_name=rname,
                        enzyme_name=enzyme_name,
                    )
                seen_enzyme_complexes.add(enzyme_norm)

    # ── LOCATION / VISUALIZATION REFERENCES (IR only) ────────────────────────
    if not is_ir:
        element_locations = _safe_dict(payload_or_ir.get("element_locations"))
        location_fields = {
            "compound_locations": "compound",
            "protein_locations": "protein",
            "nucleic_acid_locations": "nucleic_acid",
            "element_collection_locations": "element_collection",
        }
        for bucket, name_field in location_fields.items():
            rows = _safe_list(element_locations.get(bucket))
            kept_locations: List[Any] = []
            for lidx, loc in enumerate(rows):
                if not isinstance(loc, dict):
                    kept_locations.append(loc)
                    continue
                entity_name = _canonical(loc.get(name_field) or loc.get("entity"))
                if entity_name and _norm(entity_name) not in all_entity_names:
                    warn(
                        "location_entity_not_found",
                        f"Location for '{entity_name}' does not reference an existing entity.",
                        f"/element_locations/{bucket}/{lidx}/{name_field}",
                        entity_name=entity_name,
                    )
                    continue
                kept_locations.append(loc)
                if not loc.get("biological_state"):
                    err(
                        "visible_entity_missing_location_state",
                        f"Visible entity '{entity_name or lidx}' has no biological_state location.",
                        f"/element_locations/{bucket}/{lidx}/biological_state",
                        entity_name=entity_name,
                    )
            if len(kept_locations) != len(rows):
                element_locations[bucket] = kept_locations

    if is_ir:
        bio_state_keys = {
            s.get("key")
            for s in _safe_list(payload_or_ir.get("biological_states"))
            if isinstance(s, dict)
        }
        process_keys: set = set()
        # L4: modifier-derived interactions (D-W24 (1)) are drawn processes too.
        for bucket in (*PROCESS_BUCKETS.values(), "modifier_interactions"):
            for p in _safe_list(_safe_dict(payload_or_ir.get("processes")).get(bucket)):
                if isinstance(p, dict) and p.get("key"):
                    process_keys.add(p["key"])
        location_keys = {
            loc.get("key")
            for loc in _safe_list(payload_or_ir.get("locations"))
            if isinstance(loc, dict)
        }

        for idx, loc in enumerate(_safe_list(payload_or_ir.get("locations"))):
            if not isinstance(loc, dict):
                continue
            if loc.get("entity_key") not in all_entity_keys:
                err(
                    "location_missing_entity",
                    f"Location '{loc.get('key', idx)}' references unknown entity_key '{loc.get('entity_key')}'.",
                    f"/locations/{idx}",
                )
            if loc.get("biological_state_key") not in bio_state_keys:
                err(
                    "location_missing_biological_state",
                    f"Location '{loc.get('key', idx)}' references unknown biological_state_key '{loc.get('biological_state_key')}'.",
                    f"/locations/{idx}",
                )

        for idx, viz in enumerate(_safe_list(payload_or_ir.get("process_visualizations"))):
            if not isinstance(viz, dict):
                continue
            if viz.get("process_key") not in process_keys:
                err(
                    "visualization_missing_process",
                    f"Process visualization '{viz.get('key', idx)}' references unknown process_key '{viz.get('process_key')}'.",
                    f"/process_visualizations/{idx}",
                )
            if viz.get("biological_state_key") and viz.get("biological_state_key") not in bio_state_keys:
                err(
                    "visualization_missing_biological_state",
                    f"Process visualization '{viz.get('key', idx)}' references unknown biological_state_key.",
                    f"/process_visualizations/{idx}",
                )
            for midx, member in enumerate(_safe_list(viz.get("members"))):
                if not isinstance(member, dict):
                    continue
                if member.get("location_key") and member.get("location_key") not in location_keys:
                    err(
                        "visualization_member_missing_location",
                        f"Visualization member references unknown location_key '{member.get('location_key')}'.",
                        f"/process_visualizations/{idx}/members/{midx}",
                    )

    error_codes = sorted({e["code"] for e in errors})
    warning_codes = sorted({w["code"] for w in warnings})
    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "summary": {
            "error_count": len(errors),
            "warning_count": len(warnings),
            "error_codes": error_codes,
            "warning_codes": warning_codes,
            "checked_as": "ir" if is_ir else "payload",
            "strict_db": bool(strict_db),
        },
    }


def validate_pwml_ir(ir: Dict[str, Any]) -> Dict[str, Any]:
    errors: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []

    def error(code: str, message: str, pointer: str = "", **extra: Any) -> None:
        issue = {"code": code, "message": message}
        if pointer:
            issue["pointer"] = pointer
        issue.update(extra)
        errors.append(issue)

    def warning(code: str, message: str, pointer: str = "", **extra: Any) -> None:
        issue = {"code": code, "message": message}
        if pointer:
            issue["pointer"] = pointer
        issue.update(extra)
        warnings.append(issue)

    if not is_pwml_ir(ir):
        error("invalid_ir_shape", "Input does not look like a PWML IR object.", "/")
        return {"ok": False, "errors": errors, "warnings": warnings, "counts": {}}

    entity_keys_by_type: Dict[str, set] = {entity_type: set() for entity_type in ENTITY_BUCKETS}
    all_entity_keys: set = set()
    for entity_type, bucket in ENTITY_BUCKETS.items():
        for idx, record in enumerate(_safe_list(_safe_dict(ir.get("entities")).get(bucket))):
            if not isinstance(record, dict):
                continue
            key = record.get("key")
            if not key:
                error("missing_entity_key", f"{bucket}[{idx}] is missing key.", f"/entities/{bucket}/{idx}")
                continue
            if key in all_entity_keys:
                error("duplicate_entity_key", f"Duplicate entity key '{key}'.", f"/entities/{bucket}/{idx}")
            entity_keys_by_type[entity_type].add(key)
            all_entity_keys.add(key)

    for idx, record in enumerate(_safe_list(_safe_dict(ir.get("entities")).get("protein_complexes"))):
        if not isinstance(record, dict):
            continue
        components = _safe_list(record.get("components"))
        if not components:
            # A complex with a real, confirmed PathBank complex-level identity
            # may legitimately have zero listed subunits -- reference exports
            # (e.g. reference/PW1.pwml's "alanine aminotransferase (ALT)"
            # complex, pwp-id PW_P000036) carry exactly this shape. Only a
            # complex with no real identity of its own -- which, after Stage
            # 6's PathBank Unknown-sentinel fallback runs, should only be a
            # pipeline-generated wrapper that failed to get even that
            # fallback -- is required to have at least one member.
            has_real_identity = bool(_to_int(record.get("pathbank_complex_id")) or _to_int(record.get("pathwhiz_id")))
            (warning if has_real_identity else error)(
                "protein_complex_missing_components",
                f"Protein complex '{record.get('name') or idx}' has no protein components.",
                f"/entities/protein_complexes/{idx}/components",
            )
            continue
        for cidx, component in enumerate(components):
            pointer = f"/entities/protein_complexes/{idx}/components/{cidx}"
            if not isinstance(component, dict):
                error(
                    "protein_complex_component_not_structured",
                    "Protein complex component must be a structured record.",
                    pointer,
                )
                continue
            protein_key = component.get("protein_key")
            if protein_key not in entity_keys_by_type["protein"]:
                warning(
                    "component_protein_unresolved",
                    f"Protein complex component references unknown protein_key '{protein_key}'.",
                    pointer,
                    protein_key=protein_key,
                )
            if "stoichiometry" in component and _component_stoichiometry(component) is None:
                # A present-but-unusable value is a real defect; an absent one is
                # simply an unstated coefficient, which PathWhiz accepts as nil.
                warning(
                    "component_stoichiometry_unusable",
                    "Protein complex component has a stoichiometry that is not a positive integer; exporting it blank.",
                    pointer,
                    protein_key=protein_key,
                )

    biological_state_keys = {
        state.get("key")
        for state in _safe_list(ir.get("biological_states"))
        if isinstance(state, dict) and state.get("key")
    }
    for idx, state in enumerate(_safe_list(ir.get("biological_states"))):
        if not isinstance(state, dict):
            continue
        pointer = f"/biological_states/{idx}"
        if not state.get("key"):
            error("missing_biological_state_key", f"biological_states[{idx}] is missing key.", pointer)
        if not state.get("species_key"):
            error(
                "biological_state_missing_species",
                f"Biological state '{state.get('name') or idx}' is missing species_key.",
                pointer,
            )
        if not state.get("subcellular_location_key"):
            error(
                "biological_state_missing_subcellular_location",
                f"Biological state '{state.get('name') or idx}' is missing subcellular_location_key.",
                pointer,
            )
    location_keys = {
        loc.get("key")
        for loc in _safe_list(ir.get("locations"))
        if isinstance(loc, dict) and loc.get("key")
    }
    edge_keys = {
        edge.get("key")
        for edge in _safe_list(ir.get("edges"))
        if isinstance(edge, dict) and edge.get("key")
    }

    for idx, loc in enumerate(_safe_list(ir.get("locations"))):
        if not isinstance(loc, dict):
            continue
        ekey = loc.get("entity_key")
        bs_key = loc.get("biological_state_key")
        if ekey not in all_entity_keys:
            error("unresolved_location_entity", f"Location references unknown entity_key '{ekey}'.", f"/locations/{idx}")
        if bs_key not in biological_state_keys:
            error(
                "unresolved_location_biological_state",
                f"Location references unknown biological_state_key '{bs_key}'.",
                f"/locations/{idx}",
            )

    protein_complex_viz_by_entity_state: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for idx, viz in enumerate(_safe_list(ir.get("protein_complex_visualizations"))):
        if not isinstance(viz, dict):
            continue
        pointer = f"/protein_complex_visualizations/{idx}"
        entity_key = viz.get("entity_key")
        bs_key = viz.get("biological_state_key")
        if entity_key not in entity_keys_by_type["protein_complex"]:
            error(
                "protein_complex_visualization_unknown_entity",
                f"Protein complex visualization references unknown entity_key '{entity_key}'.",
                pointer,
                entity_key=entity_key,
            )
        if bs_key not in biological_state_keys:
            error(
                "protein_complex_visualization_unknown_biological_state",
                f"Protein complex visualization references unknown biological_state_key '{bs_key}'.",
                pointer,
                biological_state_key=bs_key,
            )
        for field in ["x", "y", "zindex", "hidden", "visualization_template_id"]:
            if field not in viz:
                error(
                    "protein_complex_visualization_missing_location_field",
                    f"Protein complex visualization is missing required field '{field}'.",
                    pointer,
                    field=field,
                )
        if entity_key and bs_key:
            protein_complex_viz_by_entity_state[(str(entity_key), str(bs_key))] = viz

    process_keys: set = set()
    process_member_keys: set = set()
    process_bucket_by_key: Dict[str, str] = {}
    process_members_by_key: Dict[str, Dict[str, Any]] = {}
    processes = _safe_dict(ir.get("processes"))

    def validate_member(member: Dict[str, Any], pointer: str) -> None:
        mkey = member.get("key")
        entity_type = member.get("entity_type")
        entity_key = member.get("entity_key")
        if not mkey:
            error("missing_process_member_key", "Process member is missing key.", pointer)
        elif mkey in process_member_keys:
            error("duplicate_process_member_key", f"Duplicate process member key '{mkey}'.", pointer)
        else:
            process_member_keys.add(mkey)
            process_members_by_key[mkey] = member
        if entity_type not in ENTITY_BUCKETS:
            error("invalid_member_entity_type", f"Invalid member entity_type '{entity_type}'.", pointer)
        elif entity_key not in entity_keys_by_type[entity_type]:
            error(
                "unresolved_member_entity",
                f"Process member references unknown {entity_type} entity_key '{entity_key}'.",
                pointer,
            )

    for idx, reaction in enumerate(_safe_list(processes.get("reactions"))):
        if not isinstance(reaction, dict):
            continue
        key = reaction.get("key")
        if key:
            process_keys.add(key)
            process_bucket_by_key[key] = "reactions"
        if reaction.get("biological_state_key") not in biological_state_keys:
            error("unresolved_reaction_biological_state", "Reaction has unresolved biological_state_key.", f"/processes/reactions/{idx}")
        left = _safe_list(reaction.get("left"))
        right = _safe_list(reaction.get("right"))
        if not left:
            error("reaction_missing_left", "Reaction must have at least one left member.", f"/processes/reactions/{idx}/left")
        if not right:
            error("reaction_missing_right", "Reaction must have at least one right member.", f"/processes/reactions/{idx}/right")
        for midx, member in enumerate(left):
            if isinstance(member, dict):
                validate_member(member, f"/processes/reactions/{idx}/left/{midx}")
        for midx, member in enumerate(right):
            if isinstance(member, dict):
                validate_member(member, f"/processes/reactions/{idx}/right/{midx}")
        for midx, member in enumerate(_safe_list(reaction.get("enzymes"))):
            if isinstance(member, dict):
                validate_member(member, f"/processes/reactions/{idx}/enzymes/{midx}")
                if member.get("entity_type") != "protein_complex":
                    error(
                        "reaction_enzyme_must_be_protein_complex",
                        "Reaction enzyme must reference a protein_complex entity.",
                        f"/processes/reactions/{idx}/enzymes/{midx}",
                        entity_type=member.get("entity_type"),
                    )
                else:
                    complex_viz = protein_complex_viz_by_entity_state.get(
                        (str(member.get("entity_key")), str(reaction.get("biological_state_key")))
                    )
                    if complex_viz is None:
                        error(
                            "reaction_enzyme_missing_complex_visualization",
                            "Reaction enzyme protein_complex has no visible complex visualization in the reaction biological state.",
                            f"/processes/reactions/{idx}/enzymes/{midx}",
                            entity_key=member.get("entity_key"),
                            biological_state_key=reaction.get("biological_state_key"),
                        )
                    elif complex_viz.get("hidden") is True:
                        error(
                            "reaction_enzyme_hidden_complex_visualization",
                            "Reaction enzyme protein_complex visualization is hidden.",
                            f"/processes/reactions/{idx}/enzymes/{midx}",
                            entity_key=member.get("entity_key"),
                            biological_state_key=reaction.get("biological_state_key"),
                        )

    for idx, transport in enumerate(_safe_list(processes.get("transports"))):
        if not isinstance(transport, dict):
            continue
        key = transport.get("key")
        if key:
            process_keys.add(key)
            process_bucket_by_key[key] = "transports"
        elements = _safe_list(transport.get("transport_elements"))
        if not 1 <= len(elements) <= 3:
            error(
                "transport_element_count",
                "Transport must have 1 to 3 transport elements.",
                f"/processes/transports/{idx}/transport_elements",
                count=len(elements),
            )
        for midx, member in enumerate(elements):
            if not isinstance(member, dict):
                continue
            validate_member(member, f"/processes/transports/{idx}/transport_elements/{midx}")
            if member.get("left_biological_state_key") not in biological_state_keys:
                error("transport_missing_left_state", "Transport element has unresolved left biological state.", f"/processes/transports/{idx}/transport_elements/{midx}")
            if member.get("right_biological_state_key") not in biological_state_keys:
                error("transport_missing_right_state", "Transport element has unresolved right biological state.", f"/processes/transports/{idx}/transport_elements/{midx}")
        for midx, member in enumerate(_safe_list(transport.get("transporters"))):
            if isinstance(member, dict):
                validate_member(member, f"/processes/transports/{idx}/transporters/{midx}")

    for idx, rct in enumerate(_safe_list(processes.get("reaction_coupled_transports"))):
        if not isinstance(rct, dict):
            continue
        key = rct.get("key")
        if key:
            process_keys.add(key)
            process_bucket_by_key[key] = "reaction_coupled_transports"
        if not _safe_list(rct.get("left")):
            error("rct_missing_left", "Reaction-coupled transport must have a left member.", f"/processes/reaction_coupled_transports/{idx}/left")
        if not _safe_list(rct.get("right")):
            error("rct_missing_right", "Reaction-coupled transport must have a right member.", f"/processes/reaction_coupled_transports/{idx}/right")
        if not _safe_list(rct.get("enzymes")):
            error("rct_missing_enzyme", "Reaction-coupled transport must have at least one enzyme.", f"/processes/reaction_coupled_transports/{idx}/enzymes")

    # L4: modifier-derived interactions (D-W24 (1)) are interactions too, in their own bucket.
    for idx, interaction in enumerate(
        _safe_list(processes.get("interactions")) + _safe_list(processes.get("modifier_interactions"))
    ):
        if not isinstance(interaction, dict):
            continue
        key = interaction.get("key")
        if key:
            process_keys.add(key)
            process_bucket_by_key[key] = "interactions"
        if not interaction.get("interaction_type"):
            error("interaction_missing_type", "Interaction must have interaction_type.", f"/processes/interactions/{idx}")
        left = interaction.get("left")
        right = interaction.get("right")
        if not isinstance(left, dict) or not isinstance(right, dict):
            # A modifier row whose step has no element to anchor on is withheld with that
            # reason; it is not a broken interaction (it is never written).
            if not (interaction.get("origin") == "reaction_modifier" and interaction.get("export_status") == "withheld"):
                error("interaction_missing_side", "Interaction must have exactly one left and one right member.", f"/processes/interactions/{idx}")
        else:
            for side_name, side in [("left", left), ("right", right)]:
                entity_type = side.get("entity_type")
                entity_key = side.get("entity_key")
                if entity_type not in ENTITY_BUCKETS or entity_key not in entity_keys_by_type.get(entity_type, set()):
                    error(
                        "unresolved_interaction_entity",
                        f"Interaction {side_name} references unresolved entity.",
                        f"/processes/interactions/{idx}/{side_name}",
                    )
                if side.get("key"):
                    process_member_keys.add(side["key"])
                    process_members_by_key[side["key"]] = side

    for idx, subp in enumerate(_safe_list(processes.get("sub_pathways"))):
        if not isinstance(subp, dict):
            continue
        key = subp.get("key")
        if key:
            process_keys.add(key)
            process_bucket_by_key[key] = "sub_pathways"
        if not subp.get("sub_pathway_type"):
            error("sub_pathway_missing_type", "Sub-pathway has no sub_pathway_type.", f"/processes/sub_pathways/{idx}")
        if not subp.get("reference_pathway_id") and not subp.get("alttext"):
            error(
                "sub_pathway_missing_reference",
                "Sub-pathway needs either reference_pathway_id or alttext.",
                f"/processes/sub_pathways/{idx}",
            )

    expected_bucket_by_viz_type = {
        "reaction_visualization": "reactions",
        "reaction_coupled_transport_visualization": "reaction_coupled_transports",
        "transport_visualization": "transports",
        "interaction_visualization": "interactions",
        "sub_pathway_visualization": "sub_pathways",
    }
    for idx, viz in enumerate(_safe_list(ir.get("process_visualizations"))):
        if not isinstance(viz, dict):
            continue
        process_key = viz.get("process_key")
        viz_type = viz.get("type")
        if process_key not in process_keys:
            error("visualization_unknown_process", f"Visualization references unknown process_key '{process_key}'.", f"/process_visualizations/{idx}")
        elif expected_bucket_by_viz_type.get(viz_type) != process_bucket_by_key.get(process_key):
            warning(
                "visualization_type_process_mismatch",
                "Visualization type does not match process bucket.",
                f"/process_visualizations/{idx}",
                visualization_type=viz_type,
                process_bucket=process_bucket_by_key.get(process_key),
            )
        bs_key = viz.get("biological_state_key")
        if bs_key and bs_key not in biological_state_keys:
            error("visualization_unknown_biological_state", f"Visualization references unknown biological_state_key '{bs_key}'.", f"/process_visualizations/{idx}")
        for midx, member in enumerate(_safe_list(viz.get("members"))):
            if not isinstance(member, dict):
                continue
            pointer = f"/process_visualizations/{idx}/members/{midx}"
            member_key = member.get("process_member_key")
            if member_key not in process_member_keys:
                error("visualization_unknown_member", f"Visualization member references unknown process_member_key '{member_key}'.", pointer)
            loc_key = member.get("location_key")
            if loc_key not in location_keys:
                error("visualization_unknown_location", f"Visualization member references unknown location_key '{loc_key}'.", pointer)
            edge_key = member.get("edge_key")
            if edge_key and edge_key not in edge_keys:
                error("visualization_unknown_edge", f"Visualization member references unknown edge_key '{edge_key}'.", pointer)
            if member.get("role") in {"left", "right"} and not edge_key:
                error("visualization_member_missing_edge", "Left/right visualization members require an edge_key.", pointer)

    counts = {
        "entities": len(all_entity_keys),
        "biological_states": len(biological_state_keys),
        "processes": len(process_keys),
        "process_members": len(process_member_keys),
        "locations": len(location_keys),
        "edges": len(edge_keys),
        "process_visualizations": len(_safe_list(ir.get("process_visualizations"))),
    }
    return {"ok": not errors, "errors": errors, "warnings": warnings, "counts": counts}
