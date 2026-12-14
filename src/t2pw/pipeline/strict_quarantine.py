"""Transactional pre-export quarantine and graph closure for strict PWML export.

Strict export is all-or-nothing today: one hallucinated peripheral reaction whose
participant never got declared fails ``validate_required_pwml_contract`` for the
whole pathway, and the nine good reactions beside it are never written. The
recovery that keeps being reached for -- delete the offending *participant* and
re-run -- is worse than the failure: it turns a reaction the paper described into
a different reaction nobody wrote down, and does it silently.

This module implements the other recovery. Every process is admitted or
quarantined *as a unit*, the surviving graph is closed to a fixpoint, and what was
dropped is written out with the original row and the reason attached. The strict
gates downstream are untouched -- they run on a smaller payload, not a laxer one.

Four rules make this safe to put in front of the gates:

1. **The unit of quarantine is the process, never the participant.** If an
   essential participant cannot be represented, the whole process leaves. See
   :func:`_essential_participant_verdict`.
2. **Closure only removes what nothing references.** Entity removal is driven by
   the surviving processes, so it can never strand a reference it did not
   already have. The loop repeats because one round's removals change what the
   next round considers reachable -- a complex that loses its last referencing
   process is dropped, and the subunits it was keeping alive go with it. It ends
   at a fixpoint, and :func:`_revalidate_surviving_processes` is the backstop
   that catches any future removal which stops being reference-driven.

   Note what this does NOT promise: a payload with nothing *quarantined* is not
   necessarily unchanged. Closure still drops unreferenced compounds, degree-zero
   proteins, nameless rows and species rows nothing names (D-111), because each
   of those is a strict-gate failure on its own. What holds is that it never
   removes a process both gate stacks would have accepted, and never edits a
   surviving one. Everything it does remove is in ``removed_entity_report.json``.
3. **A smaller graph still has to be the requested pathway.** An empty graph, or
   one whose survivors are unrelated to what was asked for, fails
   :func:`evaluate_core_coverage` rather than passing because the invalid
   material is gone. Removing everything is not a way to succeed.
4. **Nothing is deleted without a record.** :func:`write_quarantine_artifacts`
   persists the quarantine decisions, the removed entities, every closure
   iteration, and the coverage summary.

Correctly formed Unknown-backed functional complexes are explicitly valid: a
complex whose component is the PathBank ``Unknown`` sentinel is the sanctioned
representation for an enzyme the databases do not carry, and quarantining it for
"no real UniProt ID" would delete the exact biology the fallback exists to keep.
See :func:`_entity_representability` and ``tests/test_pathbank_unknown_fallback.py``.

This module is core-side and imports nothing from the RAG package, per
``docs/rag/03_separation_invariant.md``.
"""

from __future__ import annotations

import json
import logging
import re
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from t2pw.pipeline import lineage
from t2pw.pipeline.entity_identity import (
    has_protein_external_identity,
    is_generated_complex_wrapper,
    is_pathbank_unknown_protein,
    placeholder_claims_real_identity,
    protein_external_identity,
    protein_species_context,
)
from t2pw.pipeline.export_mode import DEFAULT_EXPORT_MODE, ExportMode, coerce_mode, is_research
from t2pw.pipeline.extraction_diagnostics import payload_hash
from t2pw.pipeline.failure_detail import row_digest, scrub_detail

# Imported rather than reimplemented: registry membership here must agree
# character for character with process_normalizer.validate_registry_references,
# or this module would quarantine a process the gate would have accepted (or,
# worse, admit one it rejects). Its _normalize keeps ':' and '+', which
# entity_identity._normalize strips -- a complex named "A:B" resolves under one
# and not the other.
from t2pw.pipeline.process_normalizer import (  # noqa: E402
    COMPLEX_NAMED_SOURCE_WRAPPER_REASON,
    DEGREE_ZERO_PROTEIN_MESSAGE,
    ISOLATED_LOCATED_PROTEIN_MESSAGE,
    GateValidationError,
    _actor_name_from_row as _actor_name,
    _canonical,
    _entity_name_norms,
    _merge_dicts_keep_existing,
    _normalize,
    row_is_referenced,
    restore_autostates_if_required,
    run_strict_post_normalization_gates,
)

logger = logging.getLogger(__name__)

__all__ = [
    "CORE_ACCEPTED",
    "AUXILIARY_ACCEPTED",
    "QUARANTINED_UNMAPPED_ENTITY",
    "QUARANTINED_OUT_OF_SCOPE",
    "QUARANTINED_WEAK_EVIDENCE",
    "QUARANTINED_BROKEN_REFERENCE",
    "QUARANTINED_DISCONNECTED",
    "ADMISSION_STATES",
    "ACCEPTED_STATES",
    "QUARANTINE_STATES",
    "StrictQuarantineResult",
    "StrictQuarantineInvariantError",
    "QUARANTINE_REPORT_FILENAME",
    "REMOVED_ENTITY_REPORT_FILENAME",
    "CLOSURE_REPORT_FILENAME",
    "COVERAGE_REPORT_FILENAME",
    "COVERAGE_DIAGNOSTICS_FILENAME",
    "QUARANTINE_HISTORY_DIRNAME",
    "clear_quarantine_artifacts",
    "DEFAULT_MAX_CLOSURE_ITERATIONS",
    "DEFAULT_MIN_CORE_PROCESSES",
    "DEFAULT_MIN_CORE_COVERAGE",
    "RCT_NOT_EXPORTABLE_REASON",
    "RESEARCH_DIAGNOSTIC_NOTE",
    "quarantine_and_close",
    "evaluate_core_coverage",
    "collect_requested_core_terms",
    "requested_scope_is_a_single_reaction",
    "largest_connected_core_reactions",
    "write_quarantine_artifacts",
    "admitted_payload_hash",
    "QUARANTINE_POLICY_VERSION",
    "canonical_decision_inputs",
    "decision_input_hash",
    "decision_identifier",
    "decision_inputs_match",
    "decision_matches",
    "quarantine_review_flags",
]


def admitted_payload_hash(payload: Mapping[str, Any]) -> str:
    """The fingerprint a quarantine decision is bound to.

    Canonical, sorted-key JSON via :func:`extraction_diagnostics.payload_hash`, so
    two payloads that differ only in key order hash the same and any content
    change at all hashes differently. Reused rather than reinvented: the
    diagnostics recorder already fingerprints payloads this way, and two hashing
    schemes in one repo is two chances to disagree about whether a payload moved.
    """

    return payload_hash(payload)


# ── Admission states ────────────────────────────────────────────────────────
#
# One vocabulary for "did this process reach the export, and if not, why". A
# reader must never have to infer the answer from which list a row landed in.

#: Survived, and is part of the pathway the user asked for.
CORE_ACCEPTED = "core_accepted"
#: Survived, but is supporting material rather than requested core biology. It
#: exports; it just cannot be what *satisfies* the minimum-core requirement.
AUXILIARY_ACCEPTED = "auxiliary_accepted"
#: An essential participant resolves to nothing declared, or to an entity that
#: strict PWML cannot represent (an unidentified protein, a malformed placeholder).
QUARANTINED_UNMAPPED_ENTITY = "quarantined_unmapped_entity"
#: The extractor gave an explicit ``scope_membership: "out_of_scope"`` verdict.
QUARANTINED_OUT_OF_SCOPE = "quarantined_out_of_scope"
#: Declared confidence below the caller's floor. Off unless a floor is passed.
QUARANTINED_WEAK_EVIDENCE = "quarantined_weak_evidence"
#: Structurally unusable: an empty required side, a non-string participant, a
#: coupled transport naming a process that does not exist, an unresolvable actor.
QUARANTINED_BROKEN_REFERENCE = "quarantined_broken_reference"
#: Admitted, then stranded during closure because an entity it referenced was
#: removed with the process that was keeping that entity alive.
QUARANTINED_DISCONNECTED = "quarantined_disconnected"

ADMISSION_STATES: Tuple[str, ...] = (
    CORE_ACCEPTED,
    AUXILIARY_ACCEPTED,
    QUARANTINED_UNMAPPED_ENTITY,
    QUARANTINED_OUT_OF_SCOPE,
    QUARANTINED_WEAK_EVIDENCE,
    QUARANTINED_BROKEN_REFERENCE,
    QUARANTINED_DISCONNECTED,
)

ACCEPTED_STATES: frozenset[str] = frozenset({CORE_ACCEPTED, AUXILIARY_ACCEPTED})
QUARANTINE_STATES: frozenset[str] = frozenset(ADMISSION_STATES) - ACCEPTED_STATES


QUARANTINE_REPORT_FILENAME = "quarantine_report.json"
REMOVED_ENTITY_REPORT_FILENAME = "removed_entity_report.json"
CLOSURE_REPORT_FILENAME = "graph_closure_iterations.json"
COVERAGE_REPORT_FILENAME = "coverage_summary.json"

#: The D-088 clause 6/7/8 diagnostics, written BESIDE the coverage verdict and
#: never inside it: a record that never enters the object a gate receives cannot
#: become a gate input by accident (C-056c, F-168).
COVERAGE_DIAGNOSTICS_FILENAME = "coverage_diagnostics.json"

#: Where a superseded artifact set is archived, keyed by the full decision
#: identifier (payload hash *and* decision-input hash) it was taken under. One
#: decision per payload version per rule set means several per session, and each
#: is the only record of why that version was admitted under those rules.
QUARANTINE_HISTORY_DIRNAME = "quarantine_history"

#: A closure round can only ever shrink the graph, so the loop terminates on its
#: own. The cap exists to turn a hypothetical non-shrinking round into a loud,
#: recorded failure instead of a hang.
DEFAULT_MAX_CLOSURE_ITERATIONS = 50

#: Minimum surviving ``core_accepted`` processes for strict success. One is not
#: arbitrary: zero is "the graph is empty", which rule 3 above exists to refuse.
DEFAULT_MIN_CORE_PROCESSES = 1

#: Fraction of declared requested-core terms a surviving core process must touch.
DEFAULT_MIN_CORE_COVERAGE = 0.5


#: Bumped whenever a change in this module can change a verdict for an unchanged
#: payload under unchanged controls. It is part of the decision input hash, so a
#: bump invalidates every stored decision instead of letting a report produced by
#: the old rules authorize an export judged by the new ones.
#: 2026-10-25.1 (ORCH-773): per-row export failures are omitted, not refused.
#: 2026-10-26.1 (ORCH-780): the no-support refusal omits its unsupported reactions instead (D-116).
#: 2026-11-15.1 (L5, D-W24 item 3): a reaction is never omitted for its enzyme/modifier. A bare protein
#: enzyme takes the Stage-6 single-protein wrapper; an actor that still cannot be written leaves the
#: reaction, which stays and is flagged.
#: 2026-11-16.1 (L8, D-W24 item 7b): a reaction enzyme with no database identity is written as an Unknown-backed
#: placeholder complex of the same name instead of leaving the reaction; the run is review_required.
QUARANTINE_POLICY_VERSION = "2026-11-16.1"


def _canonical_requested_core(
    requested_core: Optional[Sequence[str]],
    pathway_context: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """The requested-core controls reduced to what can actually change a verdict.

    Only the keys :func:`collect_requested_core_terms` reads are taken from the
    context, normalized and sorted. Hashing the whole ``pathway_context`` would
    invalidate a perfectly good decision because an unrelated field -- the source
    text, a timestamp -- moved, and every spurious invalidation is a re-run the
    reviewer has to wait through. Hashing the derived terms instead is exact:
    those terms are the only route by which either control reaches a verdict.

    ``requested_core=None`` and ``requested_core=[]`` stay distinguishable
    (``None`` vs a list). They are different regimes -- ``None`` falls through to
    the context, ``[]`` explicitly declares no terms and suppresses it.
    """

    explicit: Optional[List[str]] = None
    if requested_core is not None:
        explicit = sorted(
            {
                _normalize(term)
                for term in collect_requested_core_terms({}, requested_core=requested_core)
            }
            - {""}
        )
    context_terms = sorted(
        {
            _normalize(term)
            for term in collect_requested_core_terms({}, pathway_context=pathway_context)
        }
        - {""}
    )
    return {"requested_core": explicit, "pathway_context_core": context_terms}


def canonical_decision_inputs(
    *,
    mode: ExportMode = DEFAULT_EXPORT_MODE,
    strict_db: bool = True,
    requested_core: Optional[Sequence[str]] = None,
    pathway_context: Optional[Mapping[str, Any]] = None,
    confidence_floor: Optional[float] = None,
    min_core_processes: int = DEFAULT_MIN_CORE_PROCESSES,
    min_core_coverage: float = DEFAULT_MIN_CORE_COVERAGE,
    max_iterations: int = DEFAULT_MAX_CLOSURE_ITERATIONS,
    policy_version: str = QUARANTINE_POLICY_VERSION,
) -> Dict[str, Any]:
    """Every control that can change a verdict, in canonical form.

    This is the complete decision input beside the payload. If a control is
    missing from here, a decision taken under one setting can silently authorize
    an export under another -- and the two settings that matter most, ``mode`` and
    ``strict_db``, are precisely the ones that make quarantine stricter or laxer.
    A research decision quarantines nothing; letting it authorize a strict export
    would ship every unmapped process the strict run exists to stop.
    """

    core = _canonical_requested_core(requested_core, pathway_context)
    return {
        "policy_version": str(policy_version),
        "export_mode": coerce_mode(mode),
        "strict_db": bool(strict_db),
        "requested_core": core["requested_core"],
        "pathway_context_core": core["pathway_context_core"],
        "confidence_floor": None if confidence_floor is None else float(confidence_floor),
        "min_core_processes": int(min_core_processes),
        "min_core_coverage": float(min_core_coverage),
        "max_iterations": int(max_iterations),
    }


def decision_input_hash(**controls: Any) -> str:
    """Canonical fingerprint of :func:`canonical_decision_inputs`."""

    return payload_hash(canonical_decision_inputs(**controls))


def decision_identifier(report: Any) -> str:
    """``<admitted payload hash>.<decision input hash>`` -- the full decision id.

    A decision is identified by *what it judged* and *the rules it judged under*,
    never by the payload alone. Two runs over the same payload -- one strict, one
    research -- are different decisions with opposite conclusions, and keying
    history on the payload hash would let the second overwrite the first.
    """

    if not isinstance(report, Mapping):
        return ""
    admitted = str(report.get("admitted_payload_hash") or "")
    inputs = str(report.get("decision_input_hash") or "")
    if not admitted or not inputs:
        return ""
    return f"{admitted}.{inputs}"


def decision_inputs_match(report: Any, **controls: Any) -> bool:
    """Whether ``report`` was decided under exactly ``controls``.

    Separate from :func:`decision_matches` because the two mismatches need
    different handling. A payload that moved is routine -- re-quarantine the new
    version. Controls that moved are not: re-evaluating from the payload in hand
    would judge an *already reduced strict graph* under research rules and call
    the result a research decision, when research mode's contract is that it never
    reduced anything. The caller has to refuse and start a new run instead.
    """

    if not isinstance(report, Mapping):
        return False
    stored = str(report.get("decision_input_hash") or "")
    return bool(stored) and stored == decision_input_hash(**controls)


def decision_matches(report: Any, payload: Mapping[str, Any], **controls: Any) -> bool:
    """Whether ``report``'s decision covers ``payload`` under ``controls``.

    Both halves are required, and each catches a different way of exporting
    material nothing admitted:

    * **Payload.** Compared against ``resulting_payload_hash``, not
      ``admitted_payload_hash``. That distinction is the whole check: the exporter
      holds the graph quarantine *produced*, so matching it against the graph
      quarantine was *given* fails on every run where anything was actually
      quarantined -- which is every run this feature exists for.
      ``admitted_payload_hash`` stays on the report as provenance: it says which
      version was judged, and it is half of the history archive key.
    * **Controls.** Recording the mode, ``strict_db`` and the thresholds on the
      report is not enough; nothing consults a field nobody compares. Without this
      half, flipping the export mode after the boundary reuses a decision taken
      under the other set of rules.

    A report missing either hash is treated as not matching. Deliberate: a report
    that cannot prove what it judged, or under what rules, proves nothing, and
    re-running quarantine is cheap next to shipping an unadmitted payload.
    """

    if not isinstance(report, Mapping):
        return False
    stored = str(report.get("resulting_payload_hash") or "")
    if not stored or stored != admitted_payload_hash(payload):
        return False
    return decision_inputs_match(report, **controls)


#: Reaction sides. Both are required and every named participant on each is
#: essential. Enzymes and modifiers are NOT essential -- a reaction without its
#: catalyst is still that reaction -- but an *unresolvable* actor is still a
#: broken reference and quarantines the row, because "no unknown references" is a
#: strict gate we are not weakening.
_REACTION_SIDES: Tuple[str, ...] = ("inputs", "outputs")

#: Transport cargo, in the order ``pwml/ir.py`` reads it (:1780-1783):
#: ``transport_elements`` first, then a bare ``cargo`` / ``cargo_complex``.
#: Reading only ``cargo``, as this module first did, quarantined every transport
#: written in the primary shape.
_TRANSPORT_ELEMENT_KEYS: Tuple[str, ...] = ("element", "cargo", "name")

#: Interaction endpoint aliases, in the order production resolves them
#: (``process_normalizer.validate_registry_references``:4188-4189 and
#: ``apply_audit_patch._referenced_entity_norms``:939-940). All three spellings
#: are live in payloads on disk; matching only ``entity_1``/``entity_2`` treats a
#: perfectly valid ``left``/``right`` interaction as having no endpoints at all.
_INTERACTION_LEFT_KEYS: Tuple[str, ...] = ("left", "entity_1", "source")
_INTERACTION_RIGHT_KEYS: Tuple[str, ...] = ("right", "entity_2", "target")

_ACTOR_SLOTS: Dict[str, Tuple[str, ...]] = {
    "reactions": ("enzymes", "modifiers"),
    "reaction_coupled_transports": ("enzymes", "modifiers"),
    "transports": ("transporters",),
    "interactions": (),
    "sub_pathways": (),
}

#: Reason attached to every quarantined ``reaction_coupled_transports`` row.
#: ``build_pwml_ir`` (:1934-1946) builds an RCT with ``left``, ``right`` and
#: ``enzymes`` hard-coded to ``[]`` and never fills them from the raw row, and
#: ``validate_pwml_ir`` (:3018-3022) then raises ``rct_missing_left``,
#: ``rct_missing_right`` and ``rct_missing_enzyme`` for it. There is therefore no
#: exportable representation of a coupled transport today, and admitting one
#: would hand the reviewer a payload that is guaranteed to fail IR validation
#: three errors later. Quarantining it says so at the point the decision is made.
RCT_NOT_EXPORTABLE_REASON = "reaction_coupled_transport_has_no_exportable_ir_representation"

#: ORCH-787 (D-118 § 2). A compound row the pre-freeze seam
#: (``prefreeze_resolution.resolve_compounds_prefreeze``) could not prove to be the
#: entity whose canonical name it collided with keeps its extraction name and carries
#: this field. It is unrepresentable here, so admission omits it and every process
#: naming it, per row, with this reason -- never the whole pathway.
PREFREEZE_DUPLICATE_OMISSION_FIELD = "prefreeze_duplicate_omission"
DUPLICATE_ROW_NOT_PROVEN_REASON = "duplicate_canonical_row_identity_not_proven"

#: Stamped on a research-mode report so no reader mistakes it for a strict one.
RESEARCH_DIAGNOSTIC_NOTE = (
    "research mode: quarantine ran diagnostically. Nothing was removed and the "
    "candidate pathway is unchanged; the decisions below are review flags."
)

_PROCESS_KIND_BY_BUCKET: Dict[str, str] = {
    "reactions": "reaction",
    "reaction_coupled_transports": "reaction_coupled_transport",
    "transports": "transport",
    "interactions": "interaction",
    "sub_pathways": "sub_pathway",
}

#: Entity buckets that participate in the process graph and are therefore
#: subject to closure. Species, subcellular_locations, cell_types and tissues are
#: deliberately absent: they are referenced by biological_states rather than by
#: processes, and pruning them on process references would delete the compartment
#: vocabulary the surviving states are built from. Species rows are closed on
#: their own rule instead, :func:`_prune_unreferenced_species` (ORCH-766).
_GRAPH_ENTITY_BUCKETS: Tuple[str, ...] = (
    "compounds",
    "proteins",
    "protein_complexes",
    "nucleic_acids",
    "element_collections",
)

#: Buckets whose rows must not be exported at degree zero.
_DEGREE_ZERO_BUCKETS: Tuple[str, ...] = ("proteins", "protein_complexes")

#: element_locations bucket -> the field naming the entity it locates.
_LOCATION_BUCKETS: Dict[str, str] = {
    "compound_locations": "compound",
    "protein_locations": "protein",
    "nucleic_acid_locations": "nucleic_acid",
    "element_collection_locations": "element_collection",
}

#: element_locations bucket -> the entity buckets its rows locate. A complex is
#: placed through ``protein_locations`` (``process_normalizer`` moves it there).
#: Used by :func:`_prune_locations` to tell when closure removed a row's own-kind
#: entity (ORCH-759c round 1).
_LOCATION_ENTITY_BUCKETS: Dict[str, Tuple[str, ...]] = {
    "compound_locations": ("compounds",),
    "protein_locations": ("proteins", "protein_complexes"),
    "nucleic_acid_locations": ("nucleic_acids",),
    "element_collection_locations": ("element_collections",),
}


# ── Small shared helpers ────────────────────────────────────────────────────


def _safe_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _safe_list(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def _text(value: Any) -> str:
    return _canonical(str(value)) if isinstance(value, str) else ""


def _row_name(row: Any) -> str:
    if isinstance(row, dict):
        return _text(row.get("name"))
    if isinstance(row, str):
        return _canonical(row)
    return ""


def _component_name(component: Any) -> str:
    """The protein a protein_complex component names, in either row shape."""

    if isinstance(component, str):
        return _canonical(component)
    if isinstance(component, dict):
        for key in ("protein", "name", "entity", "component"):
            value = component.get(key)
            if isinstance(value, str) and _canonical(value):
                return _canonical(value)
    return ""


def _participant_names(value: Any) -> List[str]:
    """Every name a participant slot holds, in declaration order.

    Accepts the three shapes the payload actually carries in these slots: a bare
    string, a list of strings, and a list of ``{"name"/"entity": ...}`` rows.
    """

    items = [value] if isinstance(value, (str, dict)) else _safe_list(value)
    out: List[str] = []
    for item in items:
        if isinstance(item, str):
            name = _canonical(item)
        elif isinstance(item, dict):
            name = _text(item.get("name") or item.get("entity") or item.get("compound"))
        else:
            name = ""
        if name:
            out.append(name)
    return out


def _transport_cargo_names(process: Mapping[str, Any]) -> Tuple[List[str], bool]:
    """``(names, malformed)`` for a transport, reading all three supported shapes.

    Mirrors ``pwml/ir.py``:1780-1789 exactly: ``transport_elements`` wins when
    present, and each element may be a bare string or a row keyed
    ``element`` / ``cargo`` / ``name``. Only when there are no elements does the
    top-level ``cargo`` / ``cargo_complex`` apply. ``cargo_complex`` takes
    precedence over ``cargo`` when both are non-blank, matching
    ``validate_registry_references``:4173.
    """

    elements = _safe_list(process.get("transport_elements"))
    if elements:
        names: List[str] = []
        malformed = False
        for element in elements:
            if isinstance(element, str):
                name = _canonical(element)
            elif isinstance(element, dict):
                name = ""
                for key in _TRANSPORT_ELEMENT_KEYS:
                    value = element.get(key)
                    if isinstance(value, str) and _canonical(value):
                        name = _canonical(value)
                        break
            else:
                malformed = True
                continue
            if name:
                names.append(name)
            else:
                malformed = True
        return names, malformed

    cargo_complex = process.get("cargo_complex")
    cargo = (
        cargo_complex
        if isinstance(cargo_complex, str) and _canonical(cargo_complex)
        else process.get("cargo")
    )
    names = _participant_names(cargo)
    return names, _has_malformed_participant(cargo) if cargo not in (None, "", []) else False


def _interaction_endpoints(process: Mapping[str, Any]) -> Tuple[List[str], List[str]]:
    """``(left_names, right_names)`` under every alias production accepts."""

    def first(keys: Tuple[str, ...]) -> List[str]:
        for key in keys:
            value = process.get(key)
            names = _participant_names(value)
            if names:
                return names
        return []

    return first(_INTERACTION_LEFT_KEYS), first(_INTERACTION_RIGHT_KEYS)


def _essential_participants(
    bucket: str, process: Mapping[str, Any]
) -> List[Tuple[str, List[str], bool]]:
    """``[(slot_label, names, malformed)]`` for the slots a process needs.

    One function rather than a per-bucket slot table, because the three process
    kinds do not share a shape: a reaction has two lists, a transport has one
    slot spelled three ways, and an interaction has two endpoints spelled three
    ways each. The table this replaced read ``cargo`` and ``entity_1``/
    ``entity_2`` only, so every transport written with ``transport_elements`` and
    every interaction written with ``left``/``right`` was quarantined as having no
    participants -- a false negative on a completely valid row.
    """

    if bucket == "reactions":
        return [
            (side, _participant_names(process.get(side)), _has_malformed_participant(process.get(side)))
            for side in _REACTION_SIDES
        ]
    if bucket == "transports":
        names, malformed = _transport_cargo_names(process)
        return [("cargo", names, malformed)]
    if bucket == "interactions":
        left, right = _interaction_endpoints(process)
        return [("entity_1", left, False), ("entity_2", right, False)]
    return []


def _has_malformed_participant(value: Any) -> bool:
    """True when a slot holds an entry that carries no usable name at all.

    A blank string or a nameless dict is not a participant the export can place;
    it is a hole the extractor left, and dropping it quietly would change the
    reaction's stoichiometry without saying so.
    """

    items = [value] if isinstance(value, (str, dict)) else _safe_list(value)
    for item in items:
        if isinstance(item, str):
            if not _canonical(item):
                return True
        elif isinstance(item, dict):
            if not _text(item.get("name") or item.get("entity") or item.get("compound")):
                return True
        elif item is not None:
            return True
    return False


# ── Entity registry ─────────────────────────────────────────────────────────


@dataclass
class _Registry:
    """Every declared entity, keyed the way the strict gate keys them."""

    by_norm: Dict[str, Tuple[str, Dict[str, Any]]] = field(default_factory=dict)
    norms: Set[str] = field(default_factory=set)
    proteins_by_identity: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    display_by_norm: Dict[str, str] = field(default_factory=dict)
    #: Names declared under more than one *primary* bucket. A reference to one of
    #: these resolves to whichever declaration was registered first, which is an
    #: arbitrary answer to a question the payload does not actually answer.
    buckets_by_norm: Dict[str, Set[str]] = field(default_factory=dict)
    #: The strict final gate's actor registry, built exactly as it builds it
    #: (``process_normalizer.run_strict_post_normalization_gates``:
    #: ``protein_registry_norms``). See :func:`_actor_verdict` (ORCH-769b).
    protein_norms: Set[str] = field(default_factory=set)

    def resolve(self, name: str) -> Optional[Tuple[str, Dict[str, Any]]]:
        return self.by_norm.get(_normalize(_canonical(name)))

    def declared(self, name: str) -> bool:
        return _normalize(_canonical(name)) in self.norms

    def ambiguous(self, name: str) -> Tuple[str, ...]:
        """The buckets a name is primarily declared in, when there is more than one."""

        buckets = self.buckets_by_norm.get(_normalize(_canonical(name)), set())
        return tuple(sorted(buckets)) if len(buckets) > 1 else ()


def _build_registry(payload: Mapping[str, Any]) -> _Registry:
    entities = _safe_dict(payload.get("entities"))
    registry = _Registry()
    for bucket in _GRAPH_ENTITY_BUCKETS:
        rows = _safe_list(entities.get(bucket))
        # Synonyms count, exactly as validate_registry_references counts them: a
        # reaction that says "NAD" resolves against a compound named "NAD+" that
        # lists "NAD" as a synonym.
        for row in rows:
            if not isinstance(row, dict):
                continue
            name = _row_name(row)
            if not name:
                continue
            for norm in _entity_name_norms([row]):
                if norm:
                    registry.by_norm.setdefault(norm, (bucket, row))
                    registry.norms.add(norm)
                    registry.display_by_norm.setdefault(norm, name)
            # Ambiguity is tracked on the row's own name only. Two entities that
            # merely share a *synonym* are a naming overlap the registry is built
            # to tolerate; two entities that share a NAME are two answers to
            # "what is this", and resolve() would silently pick the earlier bucket.
            registry.buckets_by_norm.setdefault(_normalize(name), set()).add(bucket)
            if bucket == "proteins":
                identity = protein_external_identity(row)
                if identity:
                    registry.proteins_by_identity.setdefault(identity.casefold(), row)
    registry.protein_norms = _entity_name_norms(
        _safe_list(entities.get("proteins"))
    ) | _entity_name_norms(_safe_list(entities.get("protein_complexes")))
    return registry


def _rename_same_name_wrappers(working: Dict[str, Any]) -> None:
    """F21: name a one-component complex that wraps its same-named protein ``"<name> complex"``.

    PathBank matches a protein to its one-component complex under the protein's own name ("Chalcone
    synthase"), and every later gate refuses one name declared as protein and protein_complex
    (``ambiguous_entity_type``, ``entity_type_overlap``, ``process_normalizer`` "entity types must be
    disjoint"), which dropped the enzyme from every kept reaction. Edits ``working`` in place, before the
    registry is built, as :func:`_split_gene_protein_names` does for genes: the complex takes the generated
    wrapper's name (``map_ids._wrapper_complex_name``) and the actor slots and interaction endpoints that
    named it follow. The protein keeps the bare name, its locations and its inputs/outputs. Only a complex
    the pipeline built or matched (``generated`` or a PathBank complex id) with exactly one component,
    stoichiometry 1, named like itself and not carrying another UniProt id than the protein is renamed;
    anything else (paper-declared, several components, another protein) stays and is still flagged.
    """

    from t2pw.mapping.map_ids import _wrapper_complex_name

    entities = _safe_dict(working.get("entities"))
    proteins = {
        _normalize(_row_name(r)): r for r in _safe_list(entities.get("proteins")) if isinstance(r, dict)
    }
    complexes = [r for r in _safe_list(entities.get("protein_complexes")) if isinstance(r, dict)]
    taken = {_normalize(_row_name(r)) for r in complexes}

    def uniprot(row: Mapping[str, Any]) -> str:
        value = _text(row.get("uniprot") or _safe_dict(row.get("mapped_ids")).get("uniprot")).upper()
        return "" if value == "UNKNOWN" else value

    renamed: Dict[str, str] = {}
    for row in complexes:
        name = _row_name(row)
        norm = _normalize(name)
        protein = proteins.get(norm) if norm else None
        components = _safe_list(row.get("components"))
        if (
            protein is None
            or norm in renamed
            or sum(1 for r in complexes if _normalize(_row_name(r)) == norm) != 1
            or not (row.get("generated") or row.get("pathbank_complex_id") or row.get("pathbank_protein_complex_id"))
            or len(components) != 1
            or not isinstance(components[0], dict)
            or components[0].get("stoichiometry") != 1
            or isinstance(components[0].get("stoichiometry"), bool)
            or _normalize(_component_name(components[0])) != norm
            or (uniprot(components[0]) and uniprot(protein) and uniprot(components[0]) != uniprot(protein))
        ):
            continue
        new = _wrapper_complex_name(name)
        if _normalize(new) in taken or _normalize(new) in proteins:
            continue
        row["name"] = new
        renamed[norm] = new
        taken.add(_normalize(new))
    if not renamed:
        return

    def follow(actor: Any) -> Any:
        if isinstance(actor, str):
            return renamed.get(_normalize(_canonical(actor)), actor)
        if isinstance(actor, dict):
            if _text(actor.get("entity_type")).casefold() == "protein":
                return actor
            for key in ("entity", "name"):
                if isinstance(actor.get(key), str) and _normalize(_canonical(actor[key])) in renamed:
                    actor[key] = renamed[_normalize(_canonical(actor[key]))]
        return actor

    for bucket, rows in _safe_dict(working.get("processes")).items():
        for process in _safe_list(rows):
            if not isinstance(process, dict):
                continue
            for slot in _ACTOR_SLOTS.get(bucket, ()):
                if isinstance(process.get(slot), list):
                    process[slot] = [follow(a) for a in process[slot]]
            if bucket == "interactions":
                for key in _INTERACTION_LEFT_KEYS + _INTERACTION_RIGHT_KEYS:
                    if isinstance(process.get(key), str):
                        process[key] = follow(process[key])


def _resolve_component(name: str, registry: _Registry) -> Optional[Tuple[str, Dict[str, Any]]]:
    """The row a complex component names: by registry name, else by external identity."""

    resolved = registry.resolve(name)
    if resolved is None:
        identity_row = registry.proteins_by_identity.get(_canonical(name).casefold())
        if identity_row is not None:
            resolved = ("proteins", identity_row)
    return resolved


def _entity_representability(
    bucket: str,
    row: Mapping[str, Any],
    registry: _Registry,
    *,
    strict_db: bool,
    _seen: Optional[Set[str]] = None,
) -> Tuple[bool, str]:
    """Whether strict PWML can represent this entity, and why not when it cannot.

    Every rule here is one the required-field contract already enforces, matched
    to its own error code and to the *severity* the contract gives it. That
    alignment is the whole point of the function: a rule stricter than the
    contract quarantines a process that would have exported (a false negative on
    real biology), and a rule looser than it lets a row through to a failure that
    was predictable at this point.

    The severity split matters most on protein complexes. The contract makes
    component resolution, component species and component identity ERRORS only
    for a *generated* wrapper (``ir.py``:2246 ``generated_complex``) and mere
    warnings otherwise, because a hand-declared multi-subunit complex legitimately
    names subunits the payload does not carry as separate protein rows. Treating
    those as blocking, as this function first did, would quarantine every reaction
    catalysed by a real complex.

    The Unknown-backed functional complex is the deliberate exception and needs no
    special case: its component IS the PathBank ``Unknown`` protein, which
    :func:`is_pathbank_unknown_protein` accepts as a sanctioned identity, so the
    generic component walk admits it. A placeholder that *forges* an accession is
    still refused, by :func:`placeholder_claims_real_identity`.
    """

    if not _row_name(row):
        return False, f"{bucket.rstrip('s')}_missing_name"

    if _safe_dict(row.get(PREFREEZE_DUPLICATE_OMISSION_FIELD)):
        return False, DUPLICATE_ROW_NOT_PROVEN_REASON

    claim = placeholder_claims_real_identity(row)
    if claim:
        return False, f"malformed_placeholder:{claim}"

    if bucket == "proteins":
        if not strict_db:
            return True, ""
        if not protein_species_context(row):
            return False, "protein_missing_species"
        if is_pathbank_unknown_protein(row):
            return True, ""
        if has_protein_external_identity(row):
            return True, ""
        return False, "protein_missing_external_identity"

    if bucket == "protein_complexes":
        if strict_db and not protein_species_context(row):
            return False, "protein_complex_missing_species"
        generated = is_generated_complex_wrapper(row)
        components = _safe_list(row.get("components"))
        if not components:
            # Blocking only for a generated wrapper, exactly as the contract has
            # it: a declared complex with no listed subunits is a warning there.
            return (False, "protein_complex_missing_components") if generated else (True, "")
        if not generated:
            return True, ""
        seen = set(_seen or ())
        self_norm = _normalize(_row_name(row))
        if self_norm in seen:
            # A complex listed among its own components. Refusing rather than
            # recursing keeps this total; the cycle is itself a broken shape.
            return False, "protein_complex_component_cycle"
        seen.add(self_norm)
        for component in components:
            name = _component_name(component)
            if not name:
                return False, "protein_complex_component_unnamed"
            resolved = _resolve_component(name, registry)
            if resolved is None:
                return False, f"protein_complex_component_unresolved:{name}"
            component_bucket, component_row = resolved
            ok, reason = _entity_representability(
                component_bucket,
                component_row,
                registry,
                strict_db=strict_db,
                _seen=seen,
            )
            if not ok:
                return False, f"protein_complex_component_unrepresentable:{name}:{reason}"
        return True, ""

    return True, ""


# ── Requested-pathway core ──────────────────────────────────────────────────


def collect_requested_core_terms(
    payload: Mapping[str, Any],
    *,
    requested_core: Optional[Sequence[str]] = None,
    pathway_context: Optional[Mapping[str, Any]] = None,
) -> List[str]:
    """The terms that define "the pathway the user asked for".

    Priority: an explicit ``requested_core`` argument, then the Stage-0
    ``pathway_context`` the caller passed, then whatever the payload happens to
    carry. ``key_compounds`` and ``key_proteins`` are what the preprocessor
    produced when it read the request, before any extraction could bias them --
    the only description of the goal that is independent of the result.

    **Production must pass the context explicitly.** Payload-only discovery is
    not sufficient and was the bug: the final mapped payload that reaches the
    quarantine boundary commonly carries neither ``metadata`` nor
    ``pathway_context``, so the search finds nothing, ``requested_core_declared``
    comes back False, and :func:`evaluate_core_coverage` drops to the regime where
    only emptiness is refused -- letting an unrelated survivor pass on exactly the
    runs the check exists for.

    Never derived from the surviving graph. Terms taken from what survived would
    match whatever survived, which is not a test.
    """

    out: List[str] = []
    seen: Set[str] = set()

    def add_all(value: Any) -> None:
        for item in _safe_list(value):
            term = _canonical(item) if isinstance(item, str) else _row_name(item)
            norm = _normalize(term)
            if term and norm and norm not in seen:
                seen.add(norm)
                out.append(term)

    if requested_core is not None:
        add_all(list(requested_core))
        return out

    containers = [
        _safe_dict(pathway_context),
        _safe_dict(payload.get("metadata")),
        _safe_dict(payload.get("pathway_context")),
        _safe_dict(_safe_dict(payload.get("metadata")).get("pathway_context")),
    ]
    for container in containers:
        add_all(container.get("requested_core"))
        add_all(container.get("key_compounds"))
        add_all(container.get("key_proteins"))
    return out


def requested_scope_is_a_single_reaction(
    pathway_context: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Whether the REQUEST itself asks for a one-reaction pathway (C-074 arm A).

    The connected-pathway floor in :func:`~t2pw.pipeline.release_status.classify_release_status`
    refuses ``release_ready`` to a payload of fewer than
    ``MIN_CONNECTED_CORE_REACTIONS`` connected reactions. This is its ONE
    exemption, and everything about how it is derived is the point:

    * **From the request, never from what survived.** A floor a payload can
      satisfy by being small is not a floor. Nothing here reads ``payload``,
      ``admissions`` or the reduced graph -- the same rule
      :func:`collect_requested_core_terms` states for the core terms, for the
      same reason.
    * **Never from a paper identifier.** No PMC id, no benchmark pathway name and
      no gold value appears here or anywhere else this floor reads.
      ``tests/test_c074_strict_core_floor.py`` asserts that over ``src/``.
    * **Only a STATED request can state a scope.** A context that names no
      pathway asked for nothing (F-100, arm B), so it cannot have asked for one
      reaction either, and this returns ``False`` -- which leaves the floor in
      force rather than exempting the very legs arm B refuses.

    What counts as asking for one step is the Stage-0 context's own
    ``main_subprocesses``: the list of steps the request implies, produced when
    the request was read and before any extraction could bias it. Exactly one
    named step is a single-step request. Measured over all 38 committed
    ``quarantine_report.json`` legs, every one names three or more, so this
    exemption fires on none of them -- it is a carve-out for a request shape the
    corpus does not yet contain, not a hole in the floor.

    An explicit ``requested_core`` argument is deliberately NOT consulted and is
    NOT a scope statement. It is a list of anchors, and a one-anchor list
    (one end product) is the most ordinary way to ask for a long pathway; reading it as
    "one reaction" would exempt the commonest request there is.
    """

    context = _safe_dict(pathway_context)
    if not str(context.get("pathway_name") or "").strip():
        return False
    subprocesses = [
        str(step).strip()
        for step in _safe_list(context.get("main_subprocesses"))
        if isinstance(step, str) and str(step).strip()
    ]
    return len(subprocesses) == 1


def largest_connected_core_reactions(semantic_report: Any) -> Optional[int]:
    """The connected-core size the production semantic pass ALREADY measured.

    ``semantic_production.evaluate_production_semantics`` computes
    ``report.graph = _connected_core(processes, _cofactor_names())`` on every run
    (``semantic_production.py:468``) and that graph carries ``largest_core_size``:
    the number of reactions joined into one chain through shared non-cofactor
    metabolites. C-074 reuses that number and computes NOTHING of its own -- a
    second connectivity implementation could disagree with the one the semantic
    record reports, and then the release status and its own evidence would be
    describing different graphs.

    INTERACTIONS CANNOT REACH THIS NUMBER, which is the 3-vs-1 discrepancy F-101
    was registered from: ``_connected_core`` walks ``bench.semantic._processes``,
    whose bucket list is ``("reactions", "transports",
    "reaction_coupled_transports")``. ``interactions`` is not in it.

    ``None`` when the report carries no measurable graph -- a run that produced no
    payload, or a record read back from a version that did not have one. Not
    measured is never a demotion: the cap treats ``None`` as "no floor was
    evaluated" exactly as ``semantic_production._check_connected_core`` treats a
    ``minimum`` of ``None``.
    """

    graph = getattr(semantic_report, "graph", None)
    if not isinstance(graph, Mapping) or "largest_core_size" not in graph:
        return None
    try:
        return int(graph.get("largest_core_size"))
    except (TypeError, ValueError):
        return None


def _process_core_terms(bucket: str, process: Mapping[str, Any]) -> Set[str]:
    """Normalized names a process touches, for matching against the core terms."""

    terms: Set[str] = set()
    name = _row_name(process)
    if name:
        terms.add(_normalize(name))
    for _slot, names, _malformed in _essential_participants(bucket, process):
        for participant in names:
            terms.add(_normalize(participant))
    for actor_slot in _ACTOR_SLOTS.get(bucket, ()):
        for actor in _safe_list(process.get(actor_slot)):
            actor_name = _actor_name(actor) if not isinstance(actor, str) else _canonical(actor)
            if actor_name:
                terms.add(_normalize(actor_name))
    terms.discard("")
    return terms


def _term_matches(term_norm: str, process_terms: Set[str]) -> bool:
    """Whether a requested-core term is touched by a process.

    Substring either way, because a request says "glutathione" and the payload
    says "glutathione synthetase" / "reduced glutathione". Exact-only matching
    scored real pathways at zero coverage and would have failed every run.
    """

    if not term_norm:
        return False
    # ORCH-797a: re-keyed, so an archived report's pre-D-120 core terms compare in the D-120 key too (idempotent).
    keyed = {_normalize(other) for other in process_terms}
    return any(term_norm == other or term_norm in other or other in term_norm for other in keyed if other)


def _scored_term_matches(term: str, process_terms: Set[str]) -> bool:
    """:func:`_term_matches` for the coverage SCORE (``evaluate_core_coverage`` and its D-088 diagnostics), which can
    read an archived report: the D-120 key, or the pre-D-120 quarantine fold (Greek letters stripped, not spelled).

    ORCH-797a. An archived report's core terms were keyed with Greek letters STRIPPED (``3β-ol`` -> ``3ol``); the
    D-120 key spells them (``3betaol``), so those terms stopped matching on replay. Either fold matching keeps every
    pre-D-120 match and adds the D-120 ones: never narrower than base, never wider than base plus D-120 § 1. Not a
    reference key: it decides no entity row.
    """

    legacy = re.sub(r"[^a-z0-9:+]+", "", re.sub(r"\s+", " ", str(term or "").strip().casefold()))
    return _term_matches(_normalize(term), process_terms) or _term_matches(legacy, process_terms)


# ── D-088 diagnostics — RECORDED BESIDE THE VERDICT, NEVER INSIDE IT ────────
#: Stamped on every document: the MEASUREMENT RULE these rows came from
#: (``evidence/f167_history_census.py``, G11 ``T-108/13``), NOT a truth.
_D088_DIAGNOSTICS_RULE = "f167_census_v1"

#: Where :func:`evaluate_core_coverage` parks the diagnostics on the verdict it
#: returns: an INSTANCE ATTRIBUTE on a ``dict`` subclass, so ``json.dumps``, ``dict()``,
#: ``==`` and every consumer keep seeing the 15-key mapping they always saw.
_D088_DIAGNOSTICS_ATTR = "d088_diagnostics"

#: Generic words carrying no biological identity. VERBATIM from the ``standard``
#: stoplist of ``evidence/d088_subprocess_recall_ab.py`` (``STOP_MINIMAL`` plus the
#: standard additions, in order) -- the A/B that measured this rule over all 83 legs at
#: three stoplist strengths, identical at every one (G11 ``ORCH-719/01``). **DO NOT
#: TUNE IT**: comparability to the committed census depends on it staying identical.
_D088_SUBPROCESS_STOPWORDS: frozenset = frozenset({
    # STOP_MINIMAL -- English structure only
    "a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "of", "on",
    "onto", "or", "the", "to", "via", "with", "its", "their",
    # the STANDARD additions -- verbs and nouns that describe ANY enzymatic step
    "reaction", "reactions", "step", "steps", "pathway", "pathways", "process",
    "processes", "subprocess", "conversion", "synthesis", "formation", "production",
    "complex", "cycle", "cycles", "activity", "mediated", "catalyzed", "catalysed",
    "dependent", "final", "first", "second", "third", "last", "initial", "terminal",
})


def _d088_content_tokens(phrase: Any) -> Set[str]:
    """Alphanumeric runs >= 3 chars minus stopwords; the probe's rule unchanged."""

    return {
        token
        for token in re.split(r"[^a-z0-9]+", str(phrase).lower())
        if len(token) >= 3 and token not in _D088_SUBPROCESS_STOPWORDS
    }


def _d088_payload_entity_names(payload: Mapping[str, Any]) -> List[str]:
    """Every ``payload["entities"][<bucket>][*]["name"]``, bucket then row order."""

    names: List[str] = []
    for bucket in _safe_dict(_safe_dict(payload).get("entities")).values():
        for row in _safe_list(bucket):
            name = _row_name(row)
            if name:
                names.append(name)
    return names


def _d088_subprocess_list(pathway_context: Optional[Mapping[str, Any]]) -> List[str]:
    """Stage-0's own ``main_subprocesses``, verbatim; non-empty strings only."""

    return [
        str(step)
        for step in _safe_list(_safe_dict(pathway_context).get("main_subprocesses"))
        if isinstance(step, str) and str(step).strip()
    ]


def _d088_anchor_diagnostics(
    unmatched_terms: Sequence[str],
    *,
    payload: Mapping[str, Any],
    core: Sequence[Mapping[str, Any]],
    subprocesses: Sequence[str],
) -> List[Dict[str, Any]]:
    """The three shapes an unmatched anchor can have, kept apart (D-088 clause 8).

    Rules copied from the corpus census (``evidence/f167_history_census.py``, G11
    ``T-108/13``) and deliberately NOT improved: they keep these rows comparable to its
    committed 374 / 60 / 90 totals. ``in_payload`` uses this module's :func:`_normalize`,
    which agrees with the census's ``norm`` on all 374 anchors of all 83 legs.

    **``in_payload`` IS A CENSUS-RULE RESULT, NOT A CLAIM THAT THE ENTITY WAS NEVER
    EXTRACTED.** A synonym defeats its normalised substring test: on one archived leg
    an anchor recorded ``in_payload: false`` is present under its spelled-out name AND
    wired into an admitted ``core_accepted`` reaction -- BOTH HALVES of that row are
    false. The rule is kept so the totals stay comparable, which is exactly why every
    document carries ``diagnostics_rule``: clause 7 protects EVIDENCE, and a preserved
    falsehood is not evidence. Read a row as *what ``f167_census_v1`` said*, never as
    *what the pipeline extracted*; that matcher gap is classified elsewhere, NOT fixed
    here. ``wired_to_admitted_core`` is ``False`` by construction (it re-asks
    :func:`_term_matches` what produced that term's own unmatched verdict) and recorded
    anyway, so the day it returns ``True`` the matcher bug is visible.
    """

    core_term_sets = [set(_safe_list(row.get("core_terms"))) for row in core]
    normalized_names = [(name, _normalize(name)) for name in _d088_payload_entity_names(payload)]
    blob = " | ".join(subprocesses).lower()

    rows: List[Dict[str, Any]] = []
    for term in unmatched_terms:
        term_norm = _normalize(term)
        payload_names = sorted(
            {name for name, name_norm in normalized_names if term_norm and term_norm in name_norm}
        )
        lowered = str(term).lower()
        rows.append({
            "term": term,
            "in_payload": bool(payload_names),
            "payload_names": payload_names,
            "wired_to_admitted_core": any(
                _scored_term_matches(term, term_set) for term_set in core_term_sets
            ),
            "subprocess_aligned": bool(lowered) and bool(blob) and lowered in blob,
            "aligned_subprocesses": [
                step for step in subprocesses if lowered and lowered in step.lower()
            ],
        })
    return rows


def _d088_subprocess_coverage(
    subprocesses: Sequence[str],
    core: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Which Stage-0-named steps are represented among the ADMITTED core processes.

    ``covered``: some ``core_accepted`` admission's ``core_terms`` shares a content
    token with the subprocess phrase. NOT claimed equivalent to
    ``d088_subprocess_recall_ab.subprocess_covered`` -- that probe also unions each
    admission's ``label``, and no equivalence holds in general; what was MEASURED is
    narrower, that the two agreed on all 73 testable legs (REV-114). A subprocess with
    no content tokens shares nothing and records ``covered: false`` with no covering
    process -- *untestable* to the A/B, but a record here, not a gate, so no third state.
    """

    process_tokens: List[Tuple[str, Set[str]]] = []
    for row in core:
        tokens: Set[str] = set()
        for term in _safe_list(row.get("core_terms")):
            tokens |= _d088_content_tokens(term)
        process_tokens.append((_row_name(row), tokens))

    rows: List[Dict[str, Any]] = []
    for step in subprocesses:
        step_tokens = _d088_content_tokens(step)
        covering: List[str] = []
        for label, tokens in process_tokens:
            if step_tokens & tokens and label not in covering:
                covering.append(label)
        rows.append({
            "subprocess": step,
            "covered": bool(covering),
            "covering_processes": covering,
        })
    return rows


def _d088_diagnostics_document(coverage: Mapping[str, Any]) -> Dict[str, Any]:
    """The diagnostics document for a coverage verdict. ALWAYS returns one.

    A verdict from :func:`evaluate_core_coverage` carries its diagnostics on
    :data:`_D088_DIAGNOSTICS_ATTR`; that is the whole seam. One from anywhere else -- a
    hand-built mapping, an archived document replayed off disk -- has none, and this
    records THAT rather than inventing rows: ``diagnostics_computed`` false, the four
    computed fields ``null``, which is not what ``[]`` would say. ``unmatched_terms`` is
    copied VERBATIM either way, so this can always be cross-checked against the verdict
    beside it -- two files CAN disagree, and this is what makes that detectable.
    """

    attached = _safe_dict(getattr(coverage, _D088_DIAGNOSTICS_ATTR, None))
    document: Dict[str, Any] = {
        "d088_diagnostics_version": 1,
        "diagnostics_rule": _D088_DIAGNOSTICS_RULE,
        "diagnostics_computed": bool(attached),
        "unmatched_terms": list(_safe_list(_safe_dict(coverage).get("unmatched_terms"))),
    }
    for key in ("unmatched_anchor_diagnostics", "subprocess_coverage",
                "subprocess_coverage_ratio", "subprocess_source_declared"):
        document[key] = attached.get(key) if attached else None
    return document


def evaluate_core_coverage(
    payload: Mapping[str, Any],
    admissions: Sequence[Mapping[str, Any]],
    *,
    requested_core: Optional[Sequence[str]] = None,
    pathway_context: Optional[Mapping[str, Any]] = None,
    min_core_processes: int = DEFAULT_MIN_CORE_PROCESSES,
    min_core_coverage: float = DEFAULT_MIN_CORE_COVERAGE,
) -> "t2pw.pipeline.release_status.CoverageVerdict":
    """Decide whether what survived is still the pathway that was requested.

    Two independent failures are refused here, and they are the reason this check
    exists at all:

    * **An empty graph.** Quarantining every process leaves a payload that
      violates no gate, because there is nothing left to violate one. Strict
      success has to mean "the pathway exported", not "nothing invalid remained".
    * **A graph of survivors that are not the request.** Coverage is measured
      only against processes marked :data:`CORE_ACCEPTED`, so ten surviving
      reactions from an unrelated part of the paper score zero and cannot carry
      the run to success.

    When no core was declared, relevance is unjudgeable and only the emptiness
    rule applies -- ``requested_core_declared`` says which regime was in force.

    Returns a :class:`~t2pw.pipeline.release_status.CoverageVerdict`, which IS a
    ``dict`` -- same keys, same values, same JSON bytes, same ``==`` against a
    plain dict -- so every existing consumer and every pinned coverage document
    is untouched. What the type adds is a stable shape for the consumers named in
    ``MASTER_PLAN.md:230``: semantic accessors (``below_coverage_minimum``,
    ``has_surviving_core``, ``missing_anchors``, ``completeness``) that answer the
    D-002 questions without string-matching ``reasons``, and one place where
    "undeclared" stops being reported as coverage ``0.0``.

    The import is function-local on purpose: this module is imported by the
    pipeline at large, and the coverage verdict is the only thing here that needs
    the classification vocabulary.

    **D-088 DIAGNOSTICS: COMPUTED HERE, CARRIED BESIDE THE VERDICT, NEVER READ.**
    Clauses 6/7/8 want the unmatched-anchor evidence preserved in SEPARATE
    populations. They are computed in this call from the same ``terms``,
    ``unmatched_terms``, ``core`` and ``payload``, and ATTACHED to the returned
    verdict on :data:`_D088_DIAGNOSTICS_ATTR` -- an instance attribute invisible to
    ``json.dumps``, ``dict()`` and ``==``. THE RETURNED MAPPING IS UNCHANGED: same
    15 keys, same order, same bytes. Added as KEYS they broke two byte-pinned
    consumers, one of which correctly detected request-derived content entering the
    verdict outside ``requested_context``, its one designated request echo.

    NOTHING here reads them -- not ``reasons``, ``minimum_core_satisfied``,
    ``coverage_ratio``, either threshold, nor any release status. C-056c's
    ``semantic_check_evaluability`` precedent exactly: *a carrier that could move a
    verdict would be a second gate wearing a record's name.* F-168 is why that is
    not optional -- ``subprocess_coverage``'s input, Stage-0's
    ``main_subprocesses``, is itself an LLM DRAW: of 14 archived paper/mode pairs
    with 2+ draws ZERO named an identical set every time, and on 3 of 7 archived
    draws of the one paper whose missing upstream arm is invariant, Stage 0 did not
    name that arm. A gate keyed to it would have a random denominator; a record of
    what varied is exactly what a varying list is good for, which is why this is one.
    """

    from t2pw.pipeline.release_status import CoverageVerdict

    terms = collect_requested_core_terms(
        payload, requested_core=requested_core, pathway_context=pathway_context
    )
    declared = bool(terms)

    # Which input actually produced the terms. "payload" is the one worth
    # noticing in a production report: it means nobody passed the Stage-0
    # context and the check is running on whatever the payload happened to keep.
    if requested_core is not None:
        source = "explicit_argument"
    elif not declared:
        source = "none"
    elif collect_requested_core_terms(
        {}, requested_core=None, pathway_context=pathway_context
    ):
        source = "pathway_context"
    else:
        source = "payload"

    accepted = [row for row in admissions if row.get("state") in ACCEPTED_STATES]
    core = [row for row in accepted if row.get("state") == CORE_ACCEPTED]
    auxiliary = [row for row in accepted if row.get("state") == AUXILIARY_ACCEPTED]

    matched_terms: List[str] = []
    unmatched_terms: List[str] = []
    if declared:
        core_term_sets = [set(_safe_list(row.get("core_terms"))) for row in core]
        for term in terms:
            term_norm = _normalize(term)
            if any(_scored_term_matches(term, term_set) for term_set in core_term_sets):
                matched_terms.append(term)
            else:
                unmatched_terms.append(term)

    coverage_ratio = (len(matched_terms) / len(terms)) if declared and terms else 0.0

    reasons: List[str] = []
    if not accepted:
        reasons.append("no_surviving_process")
    # Which survivors count toward the minimum depends on the regime, and getting
    # this wrong is a false negative on a clean pathway. With a declared core it
    # has to be core_accepted only -- that is what stops ten unrelated survivors
    # from carrying the run. With no declared core the split is not meaningful:
    # every accepted process falls to AUXILIARY unless it is a reaction, so a
    # pathway of four interactions and no reactions scored zero and was refused
    # despite failing no gate and having nothing quarantined
    # (runs/2026-07-28_2122 PMC12624714/strict, found by replaying real legs).
    # Undeclared means "relevance unjudgeable", and the only rule left is
    # "not empty".
    countable = core if declared else accepted
    if len(countable) < int(min_core_processes):
        reasons.append(
            f"core_process_count_below_minimum:{len(countable)}<{int(min_core_processes)}"
        )
    if declared and coverage_ratio < float(min_core_coverage):
        reasons.append(
            f"requested_core_coverage_below_minimum:{coverage_ratio:.3f}<{float(min_core_coverage):.3f}"
        )

    verdict = CoverageVerdict({
        "schema_version": 1,
        "requested_core_terms": terms,
        "requested_core_declared": declared,
        # The context exactly as production handed it over, unedited. The terms
        # above are derived; this is the evidence they were derived from, and it
        # is the only way a reviewer can tell "the request had no anchors" from
        # "the anchors were dropped on the way here".
        "requested_context": deepcopy(dict(pathway_context)) if isinstance(pathway_context, Mapping) else None,
        "requested_core_source": source,
        "matched_terms": matched_terms,
        "unmatched_terms": unmatched_terms,
        "coverage_ratio": round(coverage_ratio, 6),
        "core_accepted_processes": len(core),
        "auxiliary_accepted_processes": len(auxiliary),
        "surviving_processes": len(accepted),
        "quarantined_processes": len(admissions) - len(accepted),
        "thresholds": {
            "min_core_processes": int(min_core_processes),
            "min_core_coverage": float(min_core_coverage),
        },
        "minimum_core_satisfied": not reasons,
        "reasons": reasons,
    })

    # D-088 clauses 6/7/8. Computed AFTER `reasons` is final, read by nothing above it,
    # ATTACHED not inserted so the verdict still serializes to the exact bytes it did
    # before this card. write_quarantine_artifacts writes them out.
    subprocesses = _d088_subprocess_list(pathway_context)
    subprocess_rows = _d088_subprocess_coverage(subprocesses, core)
    covered = sum(1 for row in subprocess_rows if row["covered"])
    setattr(verdict, _D088_DIAGNOSTICS_ATTR, {
        "unmatched_anchor_diagnostics": _d088_anchor_diagnostics(
            unmatched_terms, payload=payload, core=core, subprocesses=subprocesses
        ),
        "subprocess_coverage": subprocess_rows,
        "subprocess_coverage_ratio": (
            round(covered / len(subprocess_rows), 6) if subprocess_rows else 0.0
        ),
        # Absent and empty both False -- the census's own ``has_ctx``.
        "subprocess_source_declared": bool(subprocesses),
    })
    return verdict


# ── Admission ───────────────────────────────────────────────────────────────


def _essential_participant_verdict(
    bucket: str,
    process: Mapping[str, Any],
    registry: _Registry,
    *,
    strict_db: bool,
) -> Optional[Tuple[str, str, str]]:
    """First essential-participant problem in this process, or ``None``.

    Returns ``(state, reason, participant)``. The whole process is the unit: the
    caller quarantines on any non-``None`` result and never edits the slot. This
    is requirement 2 in the module docstring, and it is the difference between
    "we could not export this reaction" and "we exported a reaction the paper
    does not contain".
    """

    for slot, names, malformed in _essential_participants(bucket, process):
        if malformed:
            return (
                QUARANTINED_BROKEN_REFERENCE,
                f"malformed_participant_in_{slot}",
                "",
            )
        if not names:
            return (
                QUARANTINED_BROKEN_REFERENCE,
                f"missing_{slot}",
                "",
            )
        for name in names:
            ambiguous = registry.ambiguous(name)
            if ambiguous:
                return (
                    QUARANTINED_BROKEN_REFERENCE,
                    f"ambiguous_entity_type:{'+'.join(ambiguous)}",
                    name,
                )
            resolved = registry.resolve(name)
            if resolved is None:
                return (QUARANTINED_UNMAPPED_ENTITY, f"undeclared_entity_in_{slot}", name)
            entity_bucket, row = resolved
            ok, reason = _entity_representability(
                entity_bucket, row, registry, strict_db=strict_db
            )
            if not ok:
                return (QUARANTINED_UNMAPPED_ENTITY, reason, name)
    return None


def _actor_verdict(
    bucket: str,
    process: Mapping[str, Any],
    registry: _Registry,
    *,
    strict_db: bool,
) -> Optional[Tuple[str, str, str]]:
    """First unusable enzyme/modifier/transporter, or ``None``.

    Actors are not essential -- their absence does not change what the reaction
    is -- but an actor the strict final gate cannot find is its "unknown
    protein/modifier reference" (or "unknown transporter reference") abort, so
    the process still leaves. Quarantining one reaction beats failing the export.

    ORCH-769b. Declared is not enough: the gate looks a dict actor up in
    ``proteins`` and ``protein_complexes`` only (names and synonyms,
    ``process_normalizer.run_strict_post_normalization_gates``:
    ``protein_registry_norms``; reactions' ``enzymes``/``modifiers`` and
    transports' ``transporters``). An actor declared only as a gene, compound or
    element collection used to resolve here and be admitted, then fail that gate.
    ``non_protein_actor_in_<slot>`` is that predicate, no wider: a bare-string
    actor is skipped because the gate skips it, and a
    ``reaction_coupled_transports`` row, which the gate does not read, never gets
    here (admission quarantines it first and closure revalidates accepted rows
    only).
    """

    for _slot, _position, verdict in _failing_actors(bucket, process, registry, strict_db=strict_db):
        return verdict
    return None


def _failing_actors(
    bucket: str,
    process: Mapping[str, Any],
    registry: _Registry,
    *,
    strict_db: bool,
) -> List[Tuple[str, int, Tuple[str, str, str]]]:
    """Every unusable actor as ``(slot, position, verdict)``, in slot order; ``_actor_verdict`` is the first."""

    failing: List[Tuple[str, int, Tuple[str, str, str]]] = []
    for slot in _ACTOR_SLOTS.get(bucket, ()):
        for position, actor in enumerate(_safe_list(process.get(slot))):
            verdict: Optional[Tuple[str, str, str]] = None
            name = _actor_name(actor) if not isinstance(actor, str) else _canonical(actor)
            ambiguous = registry.ambiguous(name) if name else ()
            resolved = registry.resolve(name) if name else None
            if not name:
                verdict = (QUARANTINED_BROKEN_REFERENCE, f"unnamed_actor_in_{slot}", "")
            elif ambiguous:
                verdict = (
                    QUARANTINED_BROKEN_REFERENCE,
                    f"ambiguous_entity_type:{'+'.join(ambiguous)}",
                    name,
                )
            elif resolved is None:
                verdict = (QUARANTINED_BROKEN_REFERENCE, f"unresolved_actor_in_{slot}", name)
            elif isinstance(actor, dict) and _normalize(name) not in registry.protein_norms:
                verdict = (QUARANTINED_BROKEN_REFERENCE, f"non_protein_actor_in_{slot}", name)
            else:
                ok, reason = _entity_representability(
                    resolved[0], resolved[1], registry, strict_db=strict_db
                )
                if not ok:
                    verdict = (QUARANTINED_UNMAPPED_ENTITY, reason, name)
            if verdict is not None:
                failing.append((slot, position, verdict))
    return failing


def _scope_is_out_of_scope(process: Mapping[str, Any]) -> bool:
    """Only an explicit ``out_of_scope`` verdict counts.

    Deliberately identical to ``pipeline.filter_out_of_scope_reactions``: an
    absent label means nobody classified the row, not that the row is off-pathway,
    and every RAG-imported and Stage-2-added reaction arrives unlabelled. Read
    that function's docstring before loosening this.
    """

    scope = process.get("scope_membership")
    if isinstance(scope, str):
        return scope.strip().casefold() == "out_of_scope"
    if isinstance(scope, dict):
        verdict = scope.get("membership") or scope.get("verdict") or scope.get("status")
        return isinstance(verdict, str) and verdict.strip().casefold() == "out_of_scope"
    return False


def _weak_evidence_verdict(
    process: Mapping[str, Any],
    *,
    confidence_floor: Optional[float],
) -> Optional[str]:
    """Reason string when the row falls below the caller's confidence floor.

    Off by default (``confidence_floor=None``). A missing ``confidence`` is never
    weak evidence: most payloads in this repo carry none, and treating absence as
    zero would quarantine every reaction the moment a caller set a floor.
    """

    if confidence_floor is None:
        return None
    value = process.get("confidence")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if float(value) >= float(confidence_floor):
        return None
    return f"confidence_below_floor:{float(value):.3f}<{float(confidence_floor):.3f}"


# ── PRODUCT_CONTRACT section 3 attribution ──────────────────────────────────
#
# THIS STAGE IS A FILTER, NOT A SOURCE. It introduces no content, grounds
# nothing and repairs nothing, so the only section 3 category it can populate is
# the sixth -- "unresolved or excluded", which ``lineage.CONTRACT_CATEGORIES``
# maps to ``("unresolved", "excluded")``. Attributing a SURVIVING row to this
# stage would name quarantine as the provenance of content it did not create,
# which inverts the clause's stated purpose ("so that false content can be
# attributed empirically to Stage 1, RAG, inference, audit, mapping, gap
# resolution or another stage"), and section 3's per-element sentence binds
# "every EXTERNALLY ADDED entity and process". The closed ``lineage.ORIGINS``
# vocabulary has no member meaning "retained unchanged", and ``lineage.py`` is
# frozen: an honest attribution of a survivor is not available, and inventing
# one would be worse than none.
#
# WHERE IT LANDS, AND WHY THAT IS THE ONLY REACHABLE TARGET. A quarantined
# process row is physically deleted from the payload by
# :func:`_drop_quarantined_processes`, so an entry written onto it reaches no
# reader *through the payload*. It reaches one through the audit artifact:
# :func:`quarantine_and_close` deep-copies each admitted row into ``originals``
# AFTER this function returns, and files every quarantined row's copy under
# ``quarantine_report["quarantined"][*]["original_process"]``, which
# :func:`write_quarantine_artifacts` writes to ``quarantine_report.json``. That
# is precisely the row a reviewer restores, so the reason it left rides with it
# in one typed vocabulary instead of seven spellings of a free string. Rule 4 of
# this module already guaranteed the removal was RECORDED; what this adds is the
# six-fact form section 3 requires.
#
# WHAT IS DELIBERATELY NOT ATTRIBUTED, and why each is a product question rather
# than an omission:
#
# * The three closure prunes discard the row object itself and keep only a
#   summary dict (:func:`_prune_entities` replaces the bucket with ``kept``, and
#   the sibling prunes do the same). The only carrier that survives them is a
#   fixed-shape record inside ``removed_entity_report.json`` /
#   ``graph_closure_iterations.json``. Growing that record is a REPORT-SCHEMA
#   change, not a lineage write, and this module's own house rule bumps a
#   schema_version for exactly that -- so it is not taken here.
# * A process quarantined during closure rather than at admission
#   (``QUARANTINED_DISCONNECTED``) is attributed by neither: its row was already
#   deep-copied into ``originals`` while it was still accepted, and the only
#   site that could write it, :func:`_revalidate_surviving_processes`, is
#   outside this card's boundary.

#: The origin for every decision this stage makes. C-015 splits section 3's
#: sixth category in two: ``unresolved`` is "could not be grounded" and
#: ``excluded`` is "deliberately removed". Every row this stage touches leaves
#: because a strict rule removed it, so every entry is ``excluded``. The thing
#: that "could not be grounded" is the PARTICIPANT, which this stage neither
#: removes nor attributes -- reading its failure onto the process's record would
#: attribute one row's fact to another.
_QUARANTINE_LINEAGE_ORIGIN = "excluded"

#: What is still uncertain once a process has been excluded, by admission state.
#: Deliberately carries no pointer, index, counter or timestamp: :func:`_record_once`
#: recognizes a repeat by CONTENT, so the same fact has to rebuild to an equal entry.
_QUARANTINE_UNCERTAINTY: Dict[str, str] = {
    QUARANTINED_UNMAPPED_ENTITY: (
        "an essential participant resolved to nothing strict PWML can represent, so "
        "the biology this process described is absent from the exported pathway"
    ),
    QUARANTINED_OUT_OF_SCOPE: (
        "removed on the extractor's own scope verdict, which nothing at this stage "
        "re-examined"
    ),
    QUARANTINED_WEAK_EVIDENCE: (
        "removed on a declared confidence below the caller's floor, not on any "
        "finding that the process is wrong"
    ),
    QUARANTINED_BROKEN_REFERENCE: (
        "the row could not be serialized as strict PWML, so whether the biology it "
        "named is real was never decided"
    ),
}

#: For an admission state the map above does not name. Reachable only if a state
#: is added without one, which is why it says less rather than guessing.
_QUARANTINE_UNCERTAINTY_FALLBACK = (
    "excluded from the exported pathway by strict quarantine; what it described "
    "survives only in the quarantine artifact"
)


def _quarantine_lineage_entry(record: Mapping[str, Any]) -> lineage.LineageEntry:
    """The section 3 attribution for one quarantined admission record.

    ``support="unsupported"`` with no sources is what an unevidenced removal
    looks like: nothing here retrieved a record stating this process is wrong,
    and ``excluded`` is not one of ``lineage.SOURCED_ORIGINS``, so naming a
    source would be inventing one. ``paper_explicit="not_evaluated"`` for the
    same reason -- this stage never asks what the paper said, and C-015's
    three-valued rule is that ``not_evaluated`` is never ``not_explicit``.

    ``review_required`` is always true, and the ``uncertainty`` beside it says
    what is open. Excluded biology is precisely the content section 3 exists to
    make auditable; a reviewer who cannot see it cannot tell a correct removal
    from a lost reaction.
    """

    state = str(record.get("state") or "")
    reason = str(record.get("reason") or "") or state or "quarantined"
    kind = str(record.get("process_kind") or "process")
    return lineage.LineageEntry(
        stage="quarantine",
        origin=_QUARANTINE_LINEAGE_ORIGIN,
        support="unsupported",
        paper_explicit="not_evaluated",
        reason=(
            f"strict quarantine excluded this {kind} from the frozen graph "
            f"({state or 'quarantined'}: {reason})"
        ),
        review_required=True,
        uncertainty=_QUARANTINE_UNCERTAINTY.get(state, _QUARANTINE_UNCERTAINTY_FALLBACK),
        sources=(),
    )


def _record_once(row: Dict[str, Any], entry: lineage.LineageEntry) -> bool:
    """Append ``entry`` to ``row``'s lineage unless an equal entry is there.

    Idempotent, additive and never fatal -- the three properties every merged
    lineage writer carries, and all three have to live in the writer:

    * **Idempotent.** :class:`lineage.Lineage` keeps duplicates by design (dedup
      removes, and removal is what its append-only rule forbids) and
      ``lineage.record`` re-emits everything it read, so one duplicate written
      persists forever. A caller feeding a reduced graph back through quarantine
      -- or a payload settled twice -- would otherwise stack identical entries.
    * **Additive.** Any attribution an earlier stage wrote is re-emitted intact;
      this stage can never erase another's.
    * **Non-fatal.** A row carrying malformed stored lineage makes
      ``lineage.read`` raise. Letting that escape would abort a quarantine that
      had already reached a valid verdict -- a decision change this card is not
      entitled to make -- so it is logged against the row and attribution for
      that row alone is skipped.

    Returns whether an entry was written.
    """

    try:
        if entry in lineage.read(row).entries:
            return False
        lineage.record(row, entry)
        return True
    except lineage.LineageError as exc:
        logger.warning(
            "strict_quarantine: leaving %r unattributed, its stored %s is malformed: %s",
            _row_name(row) or "<unnamed>",
            lineage.LINEAGE_KEY,
            exc,
        )
        return False


def _attribute_quarantined_processes(
    processes: Mapping[str, Any], records: Sequence[Mapping[str, Any]]
) -> int:
    """Write this stage's section 3 attribution onto every row it quarantined.

    Runs LAST, after every record in ``records`` is built, for two reasons. The
    admission decisions are final by then, so this pass can only describe them:
    it admits nothing, quarantines nothing, removes nothing and reorders
    nothing. And ``row_digest`` is a DENYLIST projection that copies every key it
    finds, so a row written before its digest was taken would move
    ``admissions[*]["detail"]["row"]`` -- an existing report field this card may
    not touch.

    Accepted rows are deliberately left alone. They survive into the payload,
    and this stage has nothing true to say about where they came from.

    Returns the number of entries written. The caller discards it: attribution
    is an OUTPUT of the decisions and never an input to them.
    """

    written = 0
    for record in records:
        if record.get("state") not in QUARANTINE_STATES:
            continue
        rows = _safe_list(processes.get(str(record.get("bucket") or "")))
        index = int(record.get("index") or 0)
        if not (0 <= index < len(rows)) or not isinstance(rows[index], dict):
            continue
        if _record_once(rows[index], _quarantine_lineage_entry(record)):
            written += 1
    return written


def _admit_processes(
    payload: Mapping[str, Any],
    registry: _Registry,
    *,
    strict_db: bool,
    core_terms: Sequence[str],
    confidence_floor: Optional[float],
    forced: Optional[Mapping[Tuple[str, int], Tuple[str, str, str]]] = None,
    actor_drops: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """One admission record per process, in payload order.

    ``forced`` maps ``(bucket, index)`` to a verdict decided before admission
    (ORCH-782: :func:`_split_gene_protein_names`); it only ever quarantines.

    ``actor_drops`` (a list, strict mode; ``None`` in research, which applies
    nothing): D-W24 item 3. A reaction that passes every other check but names
    an enzyme or modifier :func:`_actor_verdict` refuses is kept, and loses only
    those actors; each is appended there as a removed-entity record carrying the
    actor verbatim. Otherwise it writes no payload row's biology: it neither
    adds, removes nor reorders a row, and edits no field any gate, hash or
    exporter reads. Its one other write is the PRODUCT_CONTRACT section 3
    attribution the block above describes -- ``provenance_lineage`` on the rows
    it quarantines, appended by a final pass once every record here is final.
    """

    processes = _safe_dict(payload.get("processes"))
    core_term_norms = [_normalize(term) for term in core_terms if _normalize(term)]
    records: List[Dict[str, Any]] = []

    for bucket, kind in _PROCESS_KIND_BY_BUCKET.items():
        for index, process in enumerate(_safe_list(processes.get(bucket))):
            pointer = f"/processes/{bucket}/{index}"
            if not isinstance(process, dict):
                records.append(
                    {
                        "process_kind": kind,
                        "bucket": bucket,
                        "index": index,
                        "pointer": pointer,
                        "name": "",
                        "state": QUARANTINED_BROKEN_REFERENCE,
                        "reason": "process_row_not_an_object",
                        "essential_participant": "",
                        "iteration": 0,
                        "core_terms": [],
                        "detail": scrub_detail({"found_type": type(process).__name__}),
                    }
                )
                continue

            name = _row_name(process)
            process_terms = _process_core_terms(bucket, process)
            base: Dict[str, Any] = {
                "process_kind": kind,
                "bucket": bucket,
                "index": index,
                "pointer": pointer,
                "name": name,
                "essential_participant": "",
                "iteration": 0,
                "core_terms": sorted(process_terms),
            }

            verdict: Optional[Tuple[str, str, str]] = None

            if _scope_is_out_of_scope(process):
                verdict = (QUARANTINED_OUT_OF_SCOPE, "explicit_out_of_scope_verdict", "")

            if verdict is None:
                weak = _weak_evidence_verdict(process, confidence_floor=confidence_floor)
                if weak:
                    verdict = (QUARANTINED_WEAK_EVIDENCE, weak, "")

            if verdict is None and bucket == "reaction_coupled_transports":
                # Unconditional, and it does not depend on this row's contents.
                # See RCT_NOT_EXPORTABLE_REASON: the IR cannot represent one at
                # all, so "does its reaction reference resolve?" is a question
                # about a row that could not have shipped either way.
                verdict = (
                    QUARANTINED_BROKEN_REFERENCE,
                    RCT_NOT_EXPORTABLE_REASON,
                    _text(process.get("reaction")),
                )

            if verdict is None and forced:
                verdict = forced.get((bucket, index))

            if verdict is None:
                verdict = _essential_participant_verdict(
                    bucket, process, registry, strict_db=strict_db
                )

            if verdict is None and bucket == "reactions" and actor_drops is not None:
                failing = _failing_actors(bucket, process, registry, strict_db=strict_db)
                for slot, position, (_state, reason, _name) in failing:
                    actor_drops.append(
                        _actor_drop_record(pointer, name, slot, _safe_list(process.get(slot))[position], reason,
                                           "strict_quarantine_admission")
                    )
                for slot in dict.fromkeys(slot for slot, _position, _verdict in failing):
                    gone = {position for s, position, _verdict in failing if s == slot}
                    process[slot] = [a for i, a in enumerate(_safe_list(process.get(slot))) if i not in gone]

            if verdict is None:
                verdict = _actor_verdict(bucket, process, registry, strict_db=strict_db)

            if verdict is not None:
                state, reason, participant = verdict
                records.append(
                    {
                        **base,
                        "state": state,
                        "reason": reason,
                        "essential_participant": participant,
                        "detail": scrub_detail(
                            {
                                "row": row_digest(process, pointer=pointer),
                                "participant": participant,
                            }
                        ),
                    }
                )
                continue

            is_core = (
                any(_term_matches(term, process_terms) for term in core_term_norms)
                if core_term_norms
                else bucket == "reactions"
            )
            records.append(
                {
                    **base,
                    "state": CORE_ACCEPTED if is_core else AUXILIARY_ACCEPTED,
                    "reason": "admitted",
                    "detail": {},
                }
            )
    # Deliberately last, and deliberately after every record is built: the
    # admission decisions are final, so this pass can only describe them. Its
    # census is discarded for the same reason -- see the section 3 note above.
    _attribute_quarantined_processes(processes, records)
    return records


# ORCH-782 (KI-011). Wording that makes an interaction's target the gene.
# ponytail: quote-level, not symbol-local; "transcriptional" (a protein's activity) is
# deliberately not a cue. Tighten to a symbol-adjacent match if a leg mis-assigns one.
_GENE_ROLE_CUE = re.compile(r"\b(?:express\w*|promoters?\b|transcription\b|transcribed\b)", re.IGNORECASE)
GENE_PROTEIN_SPLIT_REASON = "ambiguous_entity_type:nucleic_acids+proteins"


def _split_gene_protein_names(working: Dict[str, Any]) -> Dict[Tuple[str, int], Tuple[str, str, str]]:
    """Name a gene ``"<SYMBOL> gene"`` where it clashes with a protein; resolve references by role.

    ORCH-782, the product-owner ruling on KI-011. Stage 1 declares a gene row and a
    protein row with the same bare symbol (chlorophyll: HEMA1, CAO, GUN4, PORB), and
    a process names only the symbol, so admission quarantined EVERY process naming
    it. Edits ``working`` in place, before the registry is built; no gate changes and
    ``ambiguous_entity_type`` still backstops any clash this leaves.

    * The gene row and its ``nucleic_acid_locations`` rows take the new name.
    * An interaction target (right endpoint) whose name or evidence speaks of
      expression, a promoter or transcription becomes the gene.
    * Every other reference keeps the bare symbol, which is now the protein's alone:
      enzymes, modifiers, transporters, complex components, reaction inputs and
      outputs, transport cargo, and an interaction's regulator (left endpoint).
    * An interaction target with no such wording, or not a plain string, cannot be
      decided: that one row is returned as a forced ``GENE_PROTEIN_SPLIT_REASON``
      quarantine (KI-011 in the text record), never the symbol's other rows.
    """

    entities = _safe_dict(working.get("entities"))
    protein_norms = {_normalize(_row_name(row)) for row in _safe_list(entities.get("proteins"))}
    genes: Dict[str, str] = {}
    for row in _safe_list(entities.get("nucleic_acids")):
        name = _row_name(row)
        # A tRNA is never a gene: it keeps its nucleic-acid row (D-120 § 4, :func:`_keep_one_kind_per_name`).
        if isinstance(row, dict) and name and _normalize(name) in protein_norms and not _TRNA_WORDING.search(name):
            genes[_normalize(name)] = row["name"] = f"{name} gene"
    if not genes:
        return {}
    for location in _safe_list(_safe_dict(working.get("element_locations")).get("nucleic_acid_locations")):
        if isinstance(location, dict):
            gene = genes.get(_normalize(_text(location.get("nucleic_acid"))))
            if gene:
                location["nucleic_acid"] = gene

    forced: Dict[Tuple[str, int], Tuple[str, str, str]] = {}
    interactions = _safe_list(_safe_dict(working.get("processes")).get("interactions"))
    for index, process in enumerate(interactions):
        if not isinstance(process, dict):
            continue
        cue = _GENE_ROLE_CUE.search(f"{_text(process.get('name'))} {_text(process.get('evidence'))}")
        for key in _INTERACTION_RIGHT_KEYS:
            value = process.get(key)
            clashing = [name for name in _participant_names(value) if _normalize(name) in genes]
            if not clashing:
                continue
            if cue and isinstance(value, str):
                process[key] = genes[_normalize(clashing[0])]
            else:
                forced.setdefault(
                    ("interactions", index),
                    (QUARANTINED_BROKEN_REFERENCE, GENE_PROTEIN_SPLIT_REASON, clashing[0]),
                )
    return forced


# ORCH-794 (D-119 § 3). One name declared as two kinds outside the gene/protein pair.
#: Reason on the removed row, ``same_name_declared_as_another_kind:<kept bucket>`` (KI-051).
CROSS_KIND_DROP_REASON = "same_name_declared_as_another_kind"
_PROTEIN_KINDS: Tuple[str, ...] = ("proteins", "protein_complexes")
#: Slots only a protein kind can fill (``process_normalizer`` gate: ``protein_registry_norms``). Modifiers are
#: left out on purpose: a compound cofactor is often written there (KI-005), so they decide nothing.
_PROTEIN_ONLY_SLOTS: Tuple[str, ...] = ("enzymes", "transporters")
#: The name itself says what it is. ponytail: name-local word lists; widen only on a leg that needs it.
_NUCLEIC_ACID_WORDING = re.compile(r"(?<![A-Za-z])(?:[tmr]|sn|mi)?(?:RNA|DNA)")
_PROTEIN_WORDING = re.compile(r"\b(?:receptor|channel|transporter|pump|kinase)s?\b", re.IGNORECASE)
#: D-120 § 4: a tRNA, charged or not (``tRNA^Glu``, ``Glu-tRNAGlu``, ``L-glutamyl-tRNA(Glu)``), is a nucleic acid.
_TRNA_WORDING = re.compile(r"(?<![A-Za-z])tRNA", re.IGNORECASE)
_DB_ID_FIELDS: Tuple[str, ...] = (
    "pathbank_compound_id", "pathbank_nucleic_acid_id", "pw_nucleic_acid_id", "pathwhiz_id",
    "chebi_id", "kegg_id", "hmdb_id", "pubchem_cid",
)


def _has_db_identity(bucket: str, row: Mapping[str, Any]) -> bool:
    if bucket in _PROTEIN_KINDS:
        return has_protein_external_identity(row)
    return any(row.get(key) for key in _DB_ID_FIELDS) or any(_safe_dict(row.get("mapped_ids")).values())


def _paper_kind(name: str, by_bucket: Mapping[str, List[Dict[str, Any]]], role_norms: Set[str]) -> Tuple[str, str]:
    """``(kept bucket, rule)`` for one name declared in two kinds, or ``("", "")`` when nothing decides it."""

    if "nucleic_acids" in by_bucket and _TRNA_WORDING.search(name):
        return "nucleic_acids", "trna_is_nucleic_acid"  # D-120 § 4: before any identity (KEGG files charged tRNAs as compounds)
    with_id = [b for b, rows in by_bucket.items() if any(_has_db_identity(b, r) for r in rows)]
    if len(with_id) == 1:
        return with_id[0], "db_identity"
    if with_id:
        return "", ""  # two kinds, two identities: a conflict, not a choice
    protein = [b for b in by_bucket if b in _PROTEIN_KINDS]
    if protein and _normalize(name) in role_norms:
        return protein[0], "protein_only_role"
    worded = [
        b for b in by_bucket
        if (b == "nucleic_acids" and _NUCLEIC_ACID_WORDING.search(name))
        or (b in _PROTEIN_KINDS and _PROTEIN_WORDING.search(name))
    ]
    return (worded[0], "name_wording") if len(worded) == 1 else ("", "")


def _keep_one_kind_per_name(working: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Keep the kind the paper supports when one name is declared as two kinds; drop the other row.

    D-119 § 3 (ORCH-789 C7): chlorophyll declares ``Glu-tRNAGlu`` / ``tRNAGlu`` as compound AND nucleic acid,
    Wnt/Ca2+ declares ``InsP3R`` as compound AND protein, so admission quarantined every process naming them
    (``ambiguous_entity_type``). Edits ``working`` in place, before the registry is built. In order:

    1. exactly one kind carries a database identity -> that kind;
    2. the paper writes the name as an enzyme, a transporter or a complex component (a role only a protein
       can fill), and never as a reaction participant or transport cargo -> the protein kind;
    3. the name's own wording: ``tRNA`` / ``RNA`` / ``DNA`` -> nucleic acid; receptor, channel, transporter,
       pump, kinase -> protein.

    The other kind's row and its own-kind location rows are removed and returned (removed entities, removed
    locations), reason :data:`CROSS_KIND_DROP_REASON`. Nothing decides it -> both rows stay and admission omits
    each process naming the name, per row, as ``ambiguous_entity_type`` (KI-011), never the pathway. The
    nucleic-acid/protein pair is :func:`_split_gene_protein_names`'s, and two protein kinds are one class:
    neither is touched here. No gate changes.
    """

    entities = _safe_dict(working.get("entities"))
    kinds: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for bucket in _GRAPH_ENTITY_BUCKETS:
        for row in _safe_list(entities.get(bucket)):
            if isinstance(row, dict) and _row_name(row):
                kinds.setdefault(_normalize(_row_name(row)), {}).setdefault(bucket, []).append(row)
    clashes = {
        norm: by_bucket for norm, by_bucket in kinds.items()
        if len(by_bucket) == 2 and set(by_bucket) != set(_PROTEIN_KINDS)
        and (set(by_bucket) != {"nucleic_acids", "proteins"} or _TRNA_WORDING.search(_row_name(by_bucket["proteins"][0])))
    }
    if not clashes:
        return [], []
    role_norms = {
        _normalize(_actor_name(actor) if not isinstance(actor, str) else _canonical(actor))
        for rows in _safe_dict(working.get("processes")).values()
        for process in _safe_list(rows) if isinstance(process, dict)
        for slot in _PROTEIN_ONLY_SLOTS
        for actor in _safe_list(process.get(slot))
    } | {
        _normalize(_component_name(component))
        for row in _safe_list(entities.get("protein_complexes")) if isinstance(row, dict)
        for component in _safe_list(row.get("components"))
    }
    # A name the paper ALSO writes as a reaction participant or transport cargo is not settled by its role
    # (``OPC-8:0-CoA`` as its own reaction's substrate and catalyst): the role rule abstains for it.
    role_norms -= {
        _normalize(name)
        for bucket in ("reactions", "transports")
        for process in _safe_list(_safe_dict(working.get("processes")).get(bucket)) if isinstance(process, dict)
        for _slot, names, _malformed in _essential_participants(bucket, process)
        for name in names
    }
    removed: List[Dict[str, Any]] = []
    removed_locations: List[Dict[str, Any]] = []
    element_locations = _safe_dict(working.get("element_locations"))
    for norm, by_bucket in clashes.items():
        name = _row_name(next(iter(by_bucket.values()))[0])
        kept, rule = _paper_kind(name, by_bucket, role_norms)
        if not kept:
            continue
        for bucket, rows in by_bucket.items():
            if bucket == kept:
                continue
            entities[bucket] = [r for r in _safe_list(entities.get(bucket)) if not any(r is x for x in rows)]
            removed.extend(
                {"bucket": bucket, "name": _row_name(row), "reason": f"{CROSS_KIND_DROP_REASON}:{kept}",
                 "had_external_identity": None, "detail": {"kept_kind": kept, "decided_by": rule}}
                for row in rows
            )
            for loc_bucket, name_field in _LOCATION_BUCKETS.items():
                owners = _LOCATION_ENTITY_BUCKETS[loc_bucket]
                rows_here = element_locations.get(loc_bucket)
                if bucket not in owners or kept in owners or not isinstance(rows_here, list):
                    continue
                gone = [r for r in rows_here
                        if isinstance(r, dict) and _normalize(_text(r.get(name_field) or r.get("entity"))) == norm]
                element_locations[loc_bucket] = [r for r in rows_here if not any(r is g for g in gone)]
                removed_locations.extend(
                    {"bucket": f"element_locations/{loc_bucket}", "name": _text(r.get(name_field) or r.get("entity")),
                     "reason": f"{CROSS_KIND_DROP_REASON}:{kept}", "biological_state": _text(r.get("biological_state"))}
                    for r in gone
                )
    # Every reference to a decided name is respelled as the kept row by :func:`_spell_references_canonically`.
    return removed, removed_locations


#: Free-text fields of a process or location row: never an entity reference, never rewritten.
_NOT_A_REFERENCE = frozenset({
    "evidence", "provenance", "provenance_lineage", "reason", "relationship", "interaction_type", "class",
    "biological_state", "from_biological_state", "to_biological_state", "side", "role", "entity_type",
    "locked_reaction_id", "scope_membership", "notes", "description", "pointer", "json_pointer",
})


def _spell_references_canonically(working: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Spell every reference that names an entity row only under the shared key as that row's exact name.

    D-120 § 1 (ORCH-797a; generalises ORCH-794b). ``tRNAGlu`` against the row ``tRNA^Glu``, ``5-HT 3 receptor``
    against ``5-HT3 receptor``: one entity, so the reference takes the row's spelling and every later stage
    (IR, writer) sees one name. Pre-freeze only. A key held by rows of two kinds is left alone: admission omits
    each process naming it, per row (``ambiguous_entity_type``, KI-011). Within one kind the first row is the
    one the IR keeps (``_dedupe_named_rows``).

    Two rows of ONE kind spelled differently under one key would reach the IR's post-freeze duplicate refusal
    (``DuplicateNamedRowError``: the whole pathway). They are settled here instead and returned as removed rows:
    identities that agree -> one row (the first, blanks filled from the others), the rest removed as
    ``same_entity_name_form:<bucket>`` (KI-039); identities that conflict -> every member is omitted per row
    (``duplicate_canonical_row_identity_not_proven``, KI-015), never a pick between two identities.
    """

    owners: Dict[str, Tuple[str, str]] = {}
    clashing: Set[str] = set()
    entities = _safe_dict(working.get("entities"))
    removed: List[Dict[str, Any]] = []
    for bucket in _GRAPH_ENTITY_BUCKETS:
        rows = _safe_list(entities.get(bucket))
        groups: Dict[str, List[Dict[str, Any]]] = {}
        for row in rows:
            name = _row_name(row) if isinstance(row, dict) else ""
            norm = _normalize(name)
            if norm:
                groups.setdefault(norm, []).append(row)
                if owners.setdefault(norm, (bucket, name))[0] != bucket:
                    clashing.add(norm)
        for norm, members in groups.items():
            if len({_row_name(r) for r in members}) < 2:
                continue  # identical names: unchanged from before D-120
            if _identities_conflict(bucket, members):
                for row in members:
                    row[PREFREEZE_DUPLICATE_OMISSION_FIELD] = {
                        "reason": DUPLICATE_ROW_NOT_PROVEN_REASON, "canonical_key": norm,
                        "group": [_row_name(r) for r in members]}
                continue
            kept = members[0]
            for row in members[1:]:
                kept.update(_merge_dicts_keep_existing(kept, row))
                removed.append({"bucket": bucket, "name": _row_name(row),
                                "reason": f"{NAME_FORM_MERGE_REASON}:{bucket}", "had_external_identity": None,
                                "detail": {"kept": _row_name(kept)}})
            entities[bucket] = [r for r in _safe_list(entities.get(bucket)) if not any(r is x for x in members[1:])]
    names = {norm: name for norm, (_bucket, name) in owners.items() if norm not in clashing}
    if names:
        _spell_references_as(working, names)
    return removed


#: D-120 § 1 (ORCH-797a): a row folded into another of its kind spelled differently under one key (KI-039).
NAME_FORM_MERGE_REASON = "same_entity_name_form"


def _identity_values(bucket: str, row: Mapping[str, Any]) -> Dict[str, str]:
    values = {key: str(row.get(key)).strip() for key in _DB_ID_FIELDS if row.get(key)}
    values.update({f"mapped:{k}": str(v).strip() for k, v in _safe_dict(row.get("mapped_ids")).items() if v})
    if bucket in _PROTEIN_KINDS and protein_external_identity(row):
        values["protein"] = protein_external_identity(row)
    return values


def _identities_conflict(bucket: str, rows: Sequence[Mapping[str, Any]]) -> bool:
    """Whether two rows carry different values for one identity field (an id one has and the other lacks agrees)."""

    seen: Dict[str, str] = {}
    for row in rows:
        for key, value in _identity_values(bucket, row).items():
            if seen.setdefault(key, value) != value:
                return True
    return False


def _spell_references_as(working: Dict[str, Any], names: Mapping[str, str]) -> None:
    """Rewrite every process, location and complex-component reference whose name key is in ``names`` to its name."""

    rewritten: Set[int] = set()

    def walk(value: Any, top: bool, row: Any) -> None:
        items = enumerate(value) if isinstance(value, list) else (
            ((k, v) for k, v in value.items() if k not in _NOT_A_REFERENCE and not (top and k == "name"))
            if isinstance(value, dict) else ())
        for key, item in list(items):
            if isinstance(item, str):
                name = names.get(_normalize(_canonical(item)))
                if name and item != name:
                    value[key] = name
                    rewritten.add(id(row))
            else:
                walk(item, False, row)

    for rows in _safe_dict(working.get("processes")).values():
        for row in _safe_list(rows):
            walk(row, True, row)
    element_locations = _safe_dict(working.get("element_locations"))
    for bucket, rows in element_locations.items():
        if not isinstance(rows, list):
            continue
        for row in rows:
            walk(row, True, row)
        unique: List[Any] = []
        for row in rows:  # two spellings of one placement are now one row; other rows untouched
            if row not in unique or id(row) not in rewritten:
                unique.append(row)
        element_locations[bucket] = unique
    for row in _safe_list(_safe_dict(working.get("entities")).get("protein_complexes")):
        if isinstance(row, dict):
            walk(row.get("components"), False, row)


# ── Graph closure ───────────────────────────────────────────────────────────


class StrictQuarantineInvariantError(RuntimeError):
    """An admission record did not address the payload it was written against.

    Indices are assigned by enumerating the process lists, so an accepted record
    that stops resolving means the lists moved underneath the decision. Skipping
    it deletes a surviving process's edges silently, which reads downstream as a
    degree-zero entity and refuses an export nothing was wrong with.
    """


def _surviving_processes(
    payload: Mapping[str, Any],
    admissions: Sequence[Mapping[str, Any]],
    *,
    strict: bool = False,
) -> List[Tuple[str, Dict[str, Any]]]:
    """The rows the accepted admission records point at.

    ``strict`` decides what an unresolvable ``(bucket, index)`` means. Skipping is
    right where a row is *expected* to have gone: closure quarantines it through
    :func:`_revalidate_surviving_processes`, which records
    ``process_row_vanished_during_closure`` instead. Where the caller believes
    every record resolves, a skip is an invariant break and must say so.
    """

    processes = _safe_dict(payload.get("processes"))
    out: List[Tuple[str, Dict[str, Any]]] = []
    for record in admissions:
        if record.get("state") not in ACCEPTED_STATES:
            continue
        bucket = str(record.get("bucket") or "")
        rows = _safe_list(processes.get(bucket))
        index = int(record.get("index") or 0)
        if 0 <= index < len(rows) and isinstance(rows[index], dict):
            out.append((bucket, rows[index]))
        elif strict:
            raise StrictQuarantineInvariantError(
                f"admission record {record.get('pointer') or f'/processes/{bucket}/{index}'} "
                f"({record.get('state')}) does not resolve: bucket {bucket!r} holds "
                f"{len(rows)} row(s). The process lists moved after admission."
            )
    return out


def _process_references(bucket: str, process: Mapping[str, Any]) -> List[Tuple[str, str]]:
    """``[(slot, name)]`` for every entity name one process reaches: participants, then actors."""

    out = [
        (slot, name)
        for slot, names, _malformed in _essential_participants(bucket, process)
        for name in names
    ]
    for slot in _ACTOR_SLOTS.get(bucket, ()):
        for actor in _safe_list(process.get(slot)):
            name = _actor_name(actor) if not isinstance(actor, str) else _canonical(actor)
            if name:
                out.append((slot, name))
    return out


def _referenced_entity_norms(
    payload: Mapping[str, Any], admissions: Sequence[Mapping[str, Any]]
) -> Set[str]:
    """Every entity name the surviving processes reach, normalized."""

    found = {
        _normalize(name)
        for bucket, process in _surviving_processes(payload, admissions)
        for _slot, name in _process_references(bucket, process)
    }
    found.discard("")
    return found


def _complex_component_norms(payload: Mapping[str, Any], surviving_complex_norms: Set[str]) -> Set[str]:
    """Components of the complexes that survive.

    Requirement 3: a component protein is kept even at degree zero. It has no
    edge of its own by construction -- the complex carries the edge -- so pruning
    it on connectivity would gut every surviving complex.
    """

    entities = _safe_dict(payload.get("entities"))
    out: Set[str] = set()
    for row in _safe_list(entities.get("protein_complexes")):
        if not isinstance(row, dict):
            continue
        if _normalize(_row_name(row)) not in surviving_complex_norms:
            continue
        for component in _safe_list(row.get("components")):
            norm = _normalize(_component_name(component))
            if norm:
                out.add(norm)
    return out


def _prune_entities(
    payload: Dict[str, Any],
    keep_norms: Set[str] | Mapping[str, Set[str]],
) -> List[Dict[str, Any]]:
    """Drop graph entities nothing in ``keep_norms`` reaches. Returns removals.

    ``keep_norms`` is one set for every bucket, or a ``bucket -> set`` mapping in
    which an omitted bucket keeps nothing. The closure loop passes the mapping
    (ORCH-759c) so that a complex-component name keeps ``proteins`` rows only.
    """

    entities = _safe_dict(payload.get("entities"))
    removed: List[Dict[str, Any]] = []
    for bucket in _GRAPH_ENTITY_BUCKETS:
        rows = entities.get(bucket)
        if not isinstance(rows, list):
            continue
        bucket_keep = keep_norms.get(bucket, set()) if isinstance(keep_norms, Mapping) else keep_norms
        kept: List[Any] = []
        for row in rows:
            if not isinstance(row, dict) or not _row_name(row):
                # A row with no usable name cannot be referenced, cannot be
                # exported, and is a guaranteed `*_missing_name` from the
                # required-field contract, which walks every declared row rather
                # than only the reachable ones. Keeping it, as this loop first
                # did, meant closure reported success and the contract then
                # failed on something closure had already looked at.
                removed.append(
                    {
                        "bucket": bucket,
                        "name": _row_name(row) or "<unnamed>",
                        "reason": "malformed_entity_row",
                        "had_external_identity": None,
                    }
                )
                continue
            name = _row_name(row)
            if row_is_referenced(row, bucket_keep):
                kept.append(row)
                continue
            reason = (
                "degree_zero_after_quarantine"
                if bucket in _DEGREE_ZERO_BUCKETS
                else "unreferenced_after_quarantine"
            )
            removed.append(
                {
                    "bucket": bucket,
                    "name": name,
                    "reason": reason,
                    "had_external_identity": (
                        has_protein_external_identity(row) if bucket == "proteins" else None
                    ),
                }
            )
        if len(kept) != len(rows):
            entities[bucket] = kept
    return removed


def _own_kind_location_norms(payload: Mapping[str, Any]) -> Dict[str, Set[str]]:
    """``element_locations`` bucket -> every name its own entity kinds declare."""

    entities = _safe_dict(payload.get("entities"))
    return {
        bucket: {
            norm
            for entity_bucket in owners
            for row in _safe_list(entities.get(entity_bucket))
            if _row_name(row)
            for norm in _entity_name_norms([row])
            if norm
        }
        for bucket, owners in _LOCATION_ENTITY_BUCKETS.items()
    }


def _prune_locations(
    payload: Dict[str, Any],
    declared_norms: Set[str],
    own_norms_at_input: Mapping[str, Set[str]],
) -> List[Dict[str, Any]]:
    """Drop element_locations rows whose entity is gone.

    "Gone" has two cases. In the first, no kind declares the name any more. In
    the second (ORCH-759c round 1), closure removed the row's OWN-kind entity
    (``own_norms_at_input`` holds it, the payload no longer does) while another
    kind still declares the name. Without the second case, a gene's ``nucleus``
    row outlived the gene because a same-named protein kept the name in
    ``declared_norms``, and the IR then placed the PROTEIN in the nucleus.

    A row whose own kind never declared its name is a separate, pre-existing
    misfiling (e.g. a complex's location in ``element_collection_locations``).
    It is untouched here, exactly as before.
    """

    element_locations = payload.get("element_locations")
    if not isinstance(element_locations, dict):
        return []
    own_norms_now = _own_kind_location_norms(payload)
    removed: List[Dict[str, Any]] = []
    for bucket, name_field in _LOCATION_BUCKETS.items():
        rows = element_locations.get(bucket)
        if not isinstance(rows, list):
            continue
        kept: List[Any] = []
        for row in rows:
            if not isinstance(row, dict):
                kept.append(row)
                continue
            name = _text(row.get(name_field) or row.get("entity"))
            norm = _normalize(name)
            own_entity_removed = (
                norm in own_norms_at_input.get(bucket, ()) and norm not in own_norms_now[bucket]
            )
            if name and (norm not in declared_norms or own_entity_removed):
                removed.append(
                    {
                        "bucket": f"element_locations/{bucket}",
                        "name": name,
                        "reason": "location_entity_removed",
                        "biological_state": _text(row.get("biological_state")),
                    }
                )
                continue
            kept.append(row)
        if len(kept) != len(rows):
            element_locations[bucket] = kept
    return removed


def _referenced_state_names(
    payload: Mapping[str, Any], admissions: Sequence[Mapping[str, Any]]
) -> Set[str]:
    """Biological-state names anything surviving still points at.

    Walks the ADMITTED processes, not the process lists. Quarantined rows are
    still physically present until the final compaction, so reading the lists
    directly would let a state be kept alive by the very reaction that is on its
    way out -- and the second run of closure over the same payload would then
    remove it, which means the first run never reached a fixpoint.
    """

    found: Set[str] = set()
    for _bucket, row in _surviving_processes(payload, admissions):
        for key in (
            "biological_state",
            "from_biological_state",
            "to_biological_state",
        ):
            name = _text(row.get(key))
            if name:
                found.add(_normalize(name))
        for element in _safe_list(row.get("elements_with_states")):
            if isinstance(element, dict):
                name = _text(element.get("biological_state"))
                if name:
                    found.add(_normalize(name))
    for bucket in _LOCATION_BUCKETS:
        for row in _safe_list(_safe_dict(payload.get("element_locations")).get(bucket)):
            if isinstance(row, dict):
                name = _text(row.get("biological_state"))
                if name:
                    found.add(_normalize(name))
    found.discard("")
    return found


def _prune_biological_states(
    payload: Dict[str, Any], admissions: Sequence[Mapping[str, Any]]
) -> List[Dict[str, Any]]:
    """Drop states nothing surviving references.

    Left last in the round: it reads the post-prune processes and locations, so a
    state only disappears once every row that pointed at it has already gone.

    **The removal policy is CORRECT and does not move.** A state removed here
    genuinely was unreferenced, and ``C-121`` changed nothing about which rows
    this drops.

    **F-192 falsified this docstring's former claim, which said the coverage check
    backstops ``no_biological_states`` -- "a payload with no surviving process
    fails there first."** It does not. The two are independent: coverage counts
    surviving PROCESSES, this counts referenced STATES, and a payload can have
    plenty of the first and none of the second. One archived leg reached the
    required-field gate with **10** surviving reactions and zero states, and a
    second with **4** -- both refused on ``no_biological_states``, both with
    ``removed_locations: []``, so there was never a row for the coverage check to
    notice. Paper identifiers are deliberately absent: no PMC id and no benchmark
    pathway name belongs in ``src/``, and the five legs are enumerated in
    ``DECISIONS.md`` D-099 section 5. Their ``__auto_state__`` was created by
    :func:`~t2pw.pipeline.process_normalizer.ensure_autostates` with
    ``n_entities_assigned_to_autostate: 0`` and swept here, correctly, for being
    exactly as unreferenced as that number says.

    What backstops it instead is
    :func:`~t2pw.pipeline.process_normalizer.restore_autostates_if_required`, run
    once by :func:`quarantine_and_close` after the closure loop converges and
    before the freeze -- not a re-run of the sweep, and not a weakening of it.
    """

    states = payload.get("biological_states")
    if not isinstance(states, list):
        return []
    referenced = _referenced_state_names(payload, admissions)
    kept: List[Any] = []
    removed: List[Dict[str, Any]] = []
    for row in states:
        if not isinstance(row, dict):
            kept.append(row)
            continue
        name = _row_name(row)
        if name and _normalize(name) not in referenced:
            removed.append(
                {
                    "bucket": "biological_states",
                    "name": name,
                    "reason": "state_unreferenced_after_quarantine",
                }
            )
            continue
        kept.append(row)
    if removed:
        payload["biological_states"] = kept
    return removed


# ── Species closure (ORCH-766, D-111 section 1) ────────────────────────────
#
# No process names a species, so ``species`` stays out of _GRAPH_ENTITY_BUCKETS and
# process references cannot decide it. A row is kept if ANY scalar of the pathway
# names it: every entity bucket but ``species`` itself, every state, location and
# other top-level field, every SURVIVING process, and the requested context. That
# is a superset of every field the IR, the writer and the required-field gate read
# as a species reference (``ORCH-766-RESULT.md`` lists them), so a referenced row is
# never removed; over-matching only keeps one. An id (taxonomy, PathBank) counts
# only under a key path naming a species, taxonomy or organism, so a counter that
# happens to equal a PathBank species id does not keep a row alive.

#: The ids a species row answers to: ``ir._component_record``'s ``pathwhiz_id`` and
#: ``taxonomy_id``, and the writer's ``species_id_by_external_id`` keys.
_SPECIES_ID_KEYS: Tuple[str, ...] = (
    "taxonomy_id",
    "taxonomy-id",
    "pathbank_species_id",
    "pw_species_id",
    "pathwhiz_id",
    "species_id",
)
_SPECIES_FIELD_RE = re.compile(r"species|taxon|organism", re.IGNORECASE)


def _species_ref_keys(value: Any) -> Set[str]:
    """Match keys for one scalar: casefolded text, and its alphanumerics alone.

    Coarser than both ``ir._norm`` and the writer's ``strip().casefold()``, so any
    value either one equates with a row also matches here.
    """

    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return set()
    text = _canonical(str(value)).casefold()
    keys = {text, re.sub(r"[^0-9a-z]+", "", text)}
    try:
        # ir._to_int is int(float(text)): it truncates, so "77.0" and "77.9" are id 77.
        keys.add(str(int(float(text))))
    except (OverflowError, ValueError):
        pass
    return {key for key in keys if key}


def _species_references(
    payload: Mapping[str, Any],
    admissions: Sequence[Mapping[str, Any]],
    pathway_context: Optional[Mapping[str, Any]],
) -> Tuple[Set[str], Set[str]]:
    """``(every scalar's keys, the keys of scalars under a species-naming path)``."""

    names: Set[str] = set()
    ids: Set[str] = set()

    def walk(value: Any, species_field: bool) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                walk(child, species_field or bool(_SPECIES_FIELD_RE.search(str(key))))
        elif isinstance(value, list):
            for child in value:
                walk(child, species_field)
        else:
            found = _species_ref_keys(value)
            names.update(found)
            if species_field:
                ids.update(found)

    for key, value in payload.items():
        if key == "processes":
            continue  # quarantined rows are still in the lists; survivors below
        if key == "entities" and isinstance(value, dict):
            for bucket, rows in value.items():
                if bucket != "species":
                    walk(rows, False)
            continue
        walk(value, bool(_SPECIES_FIELD_RE.search(str(key))))
    for _bucket, row in _surviving_processes(payload, admissions):
        walk(row, False)
    walk(pathway_context or {}, False)
    return names, ids


def _species_row_keys(row: Mapping[str, Any]) -> Tuple[Set[str], Set[str]]:
    """The names and ids one species row answers to, as the IR resolves it."""

    # Function-local: layering, as in stage_one_ensemble. The IR renames a row
    # through these defaults, after the freeze, and resolves it under both names.
    from t2pw.pwml.ir import SPECIES_CREATE_DEFAULTS, _apply_create_defaults

    names: Set[str] = set()
    ids: Set[str] = set()
    for source in (row, _apply_create_defaults(dict(row), SPECIES_CREATE_DEFAULTS)):
        for key in ("name", "display_name", "raw_name"):
            names |= _species_ref_keys(source.get(key))
        for key in ("aliases", "synonyms"):
            for alias in _safe_list(source.get(key)):
                names |= _species_ref_keys(alias)
        meta = _safe_dict(source.get("mapping_meta"))
        candidates = _safe_list(meta.get("candidates"))
        top = _safe_dict(candidates[0]) if candidates else {}
        for holder in (source, meta, _safe_dict(source.get("mapped_ids")), top):
            for key in _SPECIES_ID_KEYS:
                ids |= _species_ref_keys(holder.get(key))
    return names, ids


def _prune_unreferenced_species(
    payload: Dict[str, Any],
    admissions: Sequence[Mapping[str, Any]],
    pathway_context: Optional[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Drop species rows nothing names (D-111 section 1). Returns removals.

    Never a candidate: a row without a string name (left as it was), and the
    first named row, which the writer emits as the pathway's species and gives to
    every complex and every protein whose species it cannot resolve.
    """

    rows = _safe_dict(payload.get("entities")).get("species")
    if not isinstance(rows, list):
        return []
    first = next(
        (i for i, row in enumerate(rows) if isinstance(row, dict) and _canonical(str(row.get("name") or ""))),
        None,
    )
    references: Optional[Tuple[Set[str], Set[str]]] = None
    kept: List[Any] = []
    removed: List[Dict[str, Any]] = []
    for index, row in enumerate(rows):
        name = _row_name(row) if isinstance(row, dict) else ""
        if not name or index == first:
            kept.append(row)
            continue
        if references is None:
            references = _species_references(payload, admissions, pathway_context)
        row_names, row_ids = _species_row_keys(row)
        if row_names & references[0] or row_ids & references[1]:
            kept.append(row)
            continue
        removed.append(
            {
                "bucket": "species",
                "name": name,
                "reason": "unreferenced_after_quarantine",
                "had_external_identity": None,
            }
        )
    if removed:
        payload["entities"]["species"] = kept
    return removed


def _revalidate_surviving_processes(
    payload: Mapping[str, Any],
    admissions: List[Dict[str, Any]],
    registry: _Registry,
    *,
    strict_db: bool,
    iteration: int,
    actor_drops: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Re-check every surviving process against the shrunken graph.

    ``actor_drops`` (strict mode; ``None`` in research): D-W24 3, as at admission. A
    surviving reaction whose only failure is an enzyme or modifier keeps itself and
    loses those actors, each appended there as a removed-entity record; it is never
    ``stranded_by_closure`` for an actor (L5 review F6).

    This is requirement 3's "validate every process reference; repeat until no
    new orphan is produced", and it is a BACKSTOP rather than a routine step.
    Entity removal is driven entirely by what the surviving processes reference,
    so a surviving process's entities are kept by construction and this pass is
    expected to find nothing -- ``quarantined_disconnected`` should stay at zero
    on every real payload.

    It is kept, and its state is kept in the vocabulary, because that guarantee
    is a property of the *current* pruning rules rather than of the design. The
    moment any removal stops being reference-driven -- a contract rule that
    deletes an unexportable row, a future pass that prunes on something other
    than references -- the choice is between a process leaving with a recorded
    reason and a dangling reference reaching the strict gate. This pass makes it
    the former. ``tests/test_strict_quarantine.py`` exercises it directly by
    removing an entity behind closure's back.
    """

    newly_quarantined: List[Dict[str, Any]] = []
    processes = _safe_dict(payload.get("processes"))
    for record in admissions:
        if record.get("state") not in ACCEPTED_STATES:
            continue
        bucket = str(record.get("bucket") or "")
        rows = _safe_list(processes.get(bucket))
        index = int(record.get("index") or 0)
        if not (0 <= index < len(rows)) or not isinstance(rows[index], dict):
            record["state"] = QUARANTINED_DISCONNECTED
            record["reason"] = "process_row_vanished_during_closure"
            record["iteration"] = iteration
            newly_quarantined.append(record)
            continue
        process = rows[index]
        verdict = _essential_participant_verdict(bucket, process, registry, strict_db=strict_db)
        if verdict is None and bucket == "reactions" and actor_drops is not None:
            failing = _failing_actors(bucket, process, registry, strict_db=strict_db)
            for slot, position, (_state, reason, _name) in failing:
                actor_drops.append(_actor_drop_record(
                    str(record.get("pointer") or ""), str(record.get("name") or ""), slot,
                    _safe_list(process.get(slot))[position], reason, "strict_quarantine_closure",
                ))
            for slot in dict.fromkeys(slot for slot, _position, _verdict in failing):
                gone = {position for s, position, _verdict in failing if s == slot}
                process[slot] = [a for i, a in enumerate(_safe_list(process.get(slot))) if i not in gone]
        verdict = verdict or _actor_verdict(bucket, process, registry, strict_db=strict_db)
        if verdict is None:
            continue
        _state, reason, participant = verdict
        record["state"] = QUARANTINED_DISCONNECTED
        record["reason"] = f"stranded_by_closure:{reason}"
        record["essential_participant"] = participant
        record["iteration"] = iteration
        record["detail"] = scrub_detail(
            {
                "row": row_digest(process, pointer=str(record.get("pointer") or "")),
                "participant": participant,
            }
        )
        newly_quarantined.append(record)
    return newly_quarantined


def _drop_quarantined_processes(
    payload: Dict[str, Any], admissions: Sequence[Mapping[str, Any]]
) -> None:
    """Rewrite the process buckets to hold only the accepted rows.

    Indices in the admission records address the ORIGINAL lists, so this runs
    exactly once, at the end, after every state is final.
    """

    processes = payload.get("processes")
    if not isinstance(processes, dict):
        return
    keep_by_bucket: Dict[str, Set[int]] = {}
    for record in admissions:
        if record.get("state") in ACCEPTED_STATES:
            keep_by_bucket.setdefault(str(record.get("bucket") or ""), set()).add(
                int(record.get("index") or 0)
            )
    for bucket in _PROCESS_KIND_BY_BUCKET:
        rows = processes.get(bucket)
        if not isinstance(rows, list):
            continue
        keep = keep_by_bucket.get(bucket, set())
        processes[bucket] = [row for index, row in enumerate(rows) if index in keep]


def _entity_type_overlaps(payload: Mapping[str, Any]) -> List[Dict[str, str]]:
    """Names declared in more than one graph bucket.

    Requirement 6's "no entity type overlaps" gate, reported rather than
    repaired: closure cannot pick which declaration is the real one, and guessing
    would be exactly the silent edit this module exists to avoid.
    """

    entities = _safe_dict(payload.get("entities"))
    seen: Dict[str, str] = {}
    overlaps: List[Dict[str, str]] = []
    for bucket in _GRAPH_ENTITY_BUCKETS:
        for row in _safe_list(entities.get(bucket)):
            if not isinstance(row, dict):
                continue
            name = _row_name(row)
            norm = _normalize(name)
            if not norm:
                continue
            previous = seen.get(norm)
            if previous is None:
                seen[norm] = bucket
            elif previous != bucket:
                overlaps.append({"name": name, "buckets": f"{previous}+{bucket}"})
    return overlaps


def _unexportable_entities(
    payload: Mapping[str, Any], registry: _Registry, *, strict_db: bool
) -> List[Dict[str, str]]:
    """Surviving entity rows the required-field contract will reject.

    Closure removes what nothing references and admission quarantines the
    processes that reach an unrepresentable entity, so between them almost every
    such row is gone by now. What is left is the case neither can fix: a row kept
    alive as a *component* of a surviving complex. The contract walks every
    declared protein and demands name, species and an accession from each
    (``ir.py``:2206-2231) whether or not a process references it, so a subunit
    without species fails the export while nothing upstream flagged it.

    Reported and refused rather than removed. Deleting a subunit silently
    rewrites what the complex IS, which is the same class of edit as deleting a
    reaction participant -- the thing this module exists to stop.
    """

    entities = _safe_dict(payload.get("entities"))
    out: List[Dict[str, str]] = []
    for bucket in _GRAPH_ENTITY_BUCKETS:
        for row in _safe_list(entities.get(bucket)):
            if not isinstance(row, dict):
                continue
            ok, reason = _entity_representability(bucket, row, registry, strict_db=strict_db)
            if not ok:
                out.append({"bucket": bucket, "name": _row_name(row) or "<unnamed>", "reason": reason})
    return out


def _lock_id(row: Any) -> str:
    """The locked-reaction id on a reaction row or a quarantine record."""

    if not isinstance(row, dict):
        return ""
    value = row.get("locked_reaction_id")
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    return ""


def _reconcile_locked_reactions(
    payload: Dict[str, Any],
    admissions: Sequence[Mapping[str, Any]],
    originals: Mapping[Tuple[str, int], Any],
) -> Dict[str, Any]:
    """Fold quarantined locked reactions into the canonical lock accounting.

    A locked reaction is one the run promised to preserve. Quarantining one is
    permitted -- an unexportable locked reaction is still unexportable -- but
    letting it vanish while ``locked_reaction_filter_report`` goes on reporting it
    under ``exported_locked_reactions`` is not: that report is what
    ``run_strict_post_normalization_gates`` reads (:4510-4546) to decide whether
    every lock is accounted for, and a stale count makes the gate agree that a
    reaction which is no longer in the payload was exported.

    So the report is recomputed from the two sets that exist after closure --
    active locked ids and quarantined locked ids -- in the same shape and by the
    same rule ``dedupe_processes`` uses (:4061-4085). ``locked_reactions_found``
    only ever grows, so a lock this stage never saw still shows up as
    ``unaccounted`` rather than being quietly forgotten.
    """

    processes = _safe_dict(payload.get("processes"))
    active_ids = {
        _lock_id(row)
        for row in _safe_list(processes.get("reactions"))
        if _lock_id(row)
    }

    existing_records = _safe_list(payload.get("quarantined_locked_reactions"))
    known = {_lock_id(record) for record in existing_records if _lock_id(record)}
    new_records: List[Dict[str, Any]] = []
    for record in admissions:
        if record.get("state") not in QUARANTINE_STATES:
            continue
        original = originals.get(
            (str(record.get("bucket") or ""), int(record.get("index") or 0))
        )
        locked_id = _lock_id(original)
        if not locked_id or locked_id in known:
            continue
        known.add(locked_id)
        new_records.append(
            {
                "locked_reaction_id": locked_id,
                "reaction_name": str(record.get("name") or "<unnamed>"),
                # The same two fields the pipeline's own quarantine records carry,
                # so a reader does not have to know which stage wrote the row.
                "reason": str(record.get("reason") or record.get("state") or ""),
                "missing_entities": (
                    [str(record.get("essential_participant"))]
                    if record.get("essential_participant")
                    else []
                ),
                "original_reaction": original,
                "quarantine_stage": "pre_export_strict_quarantine",
                "admission_state": str(record.get("state") or ""),
            }
        )

    all_records = [*existing_records, *new_records]
    quarantined_ids = {_lock_id(record) for record in all_records if _lock_id(record)}

    prior = _safe_dict(payload.get("locked_reaction_filter_report"))
    had_accounting = bool(prior) or bool(all_records) or bool(active_ids)
    if not had_accounting:
        return {"enabled": False, "locked_reactions_found": 0, "unaccounted_locked_reactions": 0}

    if all_records or isinstance(payload.get("quarantined_locked_reactions"), list):
        payload["quarantined_locked_reactions"] = all_records

    locked_found = max(
        int(prior.get("locked_reactions_found") or 0),
        len(active_ids | quarantined_ids),
    )
    unaccounted = max(0, locked_found - len(active_ids | quarantined_ids))
    report = {
        "locked_reactions_found": locked_found,
        "exported_locked_reactions": len(active_ids),
        "quarantined_locked_reactions": len(quarantined_ids),
        "unaccounted_locked_reactions": unaccounted,
    }
    if locked_found:
        payload["locked_reaction_filter_report"] = report
    return {
        "enabled": True,
        "newly_quarantined": [record["locked_reaction_id"] for record in new_records],
        **report,
    }


def _degree_zero_exports(
    payload: Mapping[str, Any],
    admissions: Sequence[Mapping[str, Any]],
    *,
    process_snapshot: Mapping[str, Any],
) -> List[Dict[str, str]]:
    """Surviving proteins/complexes with no surviving reference.

    Components of a surviving complex are exempt -- they have no edge by
    construction, and requirement 3 says to preserve them.

    Two sources, deliberately. Entity rows come from ``payload`` -- the post-drop
    graph, the rows an export would carry. REFERENCES come from
    ``process_snapshot``, the buckets as they were before
    :func:`_drop_quarantined_processes` compacted them, because admission indices
    address the original lists and resolving them against the compacted ones
    silently drops surviving reactions and reports their enzymes as degree-zero.
    ``strict=True``: every accepted record resolves against that snapshot by
    construction, so one that does not makes this answer wrong, not incomplete.

    **A row is resolved through ``_entity_name_norms`` -- name UNION synonyms --
    exactly as :func:`_prune_entities` resolves it against ``keep_norms`` and
    :func:`_build_registry` indexes it.** Resolving on the primary name alone
    made this the only consumer in the module that could not see a synonym
    reference. ``referenced | exempt`` here is the set the closure loop keeps
    ``proteins`` rows by. Every other bucket, complexes included, is kept by
    ``referenced`` alone (ORCH-759c), so a complex that survived closure is
    referenced and only a protein can owe its survival to ``exempt``. So on a
    converged run every row this saw had already survived a fixpoint prune
    against at least this test: a row whose primary name
    was absent from that set had matched under a SYNONYM, was therefore reached
    by a surviving process, and was reported degree-zero anyway. Two production
    legs refused export over the identical protein that way. Now the two agree,
    which makes this empty by construction after convergence -- the residual
    assertion it is documented as -- and a non-empty answer denotes a real
    invariant break, still refusing exactly as before.

    **The rule "no protein is exported at degree zero" is not weakened.** It is
    enforced where it always was, by the pruner, which deletes the row. This only
    stops a second, narrower name test from contradicting that one.
    """

    reference = {**payload, "processes": process_snapshot}
    _surviving_processes(reference, admissions, strict=True)
    referenced = _referenced_entity_norms(reference, admissions)
    # The MEMBERSHIP test widens to name-union-synonyms; the set still holds the
    # primary-name norm, because _complex_component_norms matches its complexes
    # by that key. Widening what is stored would silently stop it matching.
    surviving_complex_norms = {
        _normalize(_row_name(row))
        for row in _safe_list(_safe_dict(payload.get("entities")).get("protein_complexes"))
        if isinstance(row, dict) and row_is_referenced(row, referenced)
    }
    exempt = _complex_component_norms(payload, surviving_complex_norms)
    out: List[Dict[str, str]] = []
    for bucket in _DEGREE_ZERO_BUCKETS:
        for row in _safe_list(_safe_dict(payload.get("entities")).get(bucket)):
            if not isinstance(row, dict):
                continue
            name = _row_name(row)
            norm = _normalize(name)
            # An unnamed row is still skipped rather than reported: it cannot be
            # named in the answer, and _prune_entities has already removed it as
            # malformed_entity_row. Unchanged, deliberately -- widening the guard
            # to "has some synonym" would report a row with no name to print.
            if not norm:
                continue
            if row_is_referenced(row, referenced) or row_is_referenced(row, exempt):
                continue
            out.append({"bucket": bucket, "name": name})
    return out


# ── Per-row omission (ORCH-773, D-114 section 2) ─────────────────────────────
#
# A process that fails a PER-ROW export requirement leaves the PWML and is
# recorded; it no longer refuses the whole pathway. Nothing here is a gate and
# no gate changes: each check below RUNS the gate the frozen graph will meet --
# this module's own unexportable-entity invariant, then, in the order the export
# meets them, the final pre-export gate (freeze), the Stage-8 contract, the
# required-field gate and the IR -- on the graph this module is about to hand
# over, and maps every error that names ONE row back to that row. An error that
# names no row (pathway metadata, species, a validator exception) maps to
# nothing and still refuses exactly as before. "No reaction has support" maps
# to the reactions the support gate's own row predicate calls unsupported
# (D-116 s1, ``_unsupported_reactions``): they leave, and the rest exports.
#
# The unit is the process (rule 1 above): an entity a gate refuses leaves with
# every process that resolves a reference to it, and a complex that resolves a
# component to it leaves whole, because dropping the row alone would rewrite
# what the complex is. Three narrower cases leave the process in place: a
# protein the final gate calls attached to nothing leaves on its own (no process
# attaches to it, by that gate's own test); D-113 section 1's inferred wrapper
# leaves its reaction's actor list while the paper's catalyst and the reaction
# stay; and a transport whose transporter fails keeps the transport and loses
# only that transporter (D-114 AMENDMENT 1 section 2). A reaction whose enzyme or
# modifier fails keeps itself and loses only that actor, flagged (D-W24 item 3: the
# quarantine never deletes a correct reaction). An interaction with a failing
# endpoint still leaves whole.
#
# An omission is kept only when it buys a PWML. Strict mode only (research
# applies nothing); and if the rounds end on a refusal that names no row, on a
# check that could not run, or on an empty graph, every round is rolled back and
# the pathway is refused exactly as before this pass existed.

_GATE_QUARANTINE = "strict_quarantine_unexportable_entity"
_GATE_FINAL = "final_pre_export_stage3_gates"
_GATE_STAGE8 = "pre_export_stage3_revalidation"
_GATE_REQUIRED = "required_field_gate"
_GATE_IR = "pwml_ir_validation"

#: On ``review_reasons`` and the release whenever the frozen record omits a
#: process (whenever it was quarantined) or dropped an actor: such a PWML is
#: ``review_required``, never ``release_ready`` (D-114 s2, orchestrator reading).
#: An entity-only removal does not count.
OMITTED_FROM_PWML_REASON = "omitted_from_pwml"

#: D-114 AMENDMENT 1 section 2: the one actor slot whose failure costs the actor,
#: not the process.
_TRANSPORTER_SLOT = "transporters"

#: ``<prefix><component>:<its reason>``: a complex (and its processes) left because
#: one of its components was omitted.
_COMPONENT_OMITTED_PREFIX = "protein_complex_component_omitted:"


def _cap_release_for_omissions(release: Dict[str, Any], reason: str) -> Dict[str, Any]:
    """D-114 s2 on the frozen record: monotone, ``release_ready`` -> ``review_required`` only.

    The shape of ``release_status.cap_release_for_prefreeze_declination``:
    ``strict_acceptance_eligible`` is only ever set False, and the reason is
    recorded whatever the status.
    """

    from t2pw.pipeline.release_status import RELEASE_READY, REVIEW_REQUIRED

    if not reason:
        return release
    record = dict(release)
    record["reasons"] = list(dict.fromkeys([*_safe_list(record.get("reasons")), reason]))
    if record.get("status") == RELEASE_READY:
        record["status"] = REVIEW_REQUIRED
        record["strict_acceptance_eligible"] = False
    return record


#: D-W24 item 3: the slots whose failure costs a reaction the actor, never the reaction.
_REACTION_ACTOR_SLOTS: Tuple[str, ...] = _ACTOR_SLOTS["reactions"]
REACTION_ACTOR_DECISION = "D-W24 3"
#: L5 (D-W24 3, orchestrator ruling 2): a payload-level list of the interactions the per-row
#: pass left out because an endpoint entity cannot be written (idx 76/77: a complex with no
#: components). The IR emits each as a withheld row with its reason, as L4 withholds rows, so
#: pwml_ir.json and the withheld side file keep it; it is never drawn.
WITHHELD_INTERACTIONS_FIELD = "withheld_interactions"
#: L5 review F4: every enzyme/modifier a kept reaction lost (D-W24 3), as a payload-level record so it stays in
#: final_mapped.json (and the clean model / our SBML) and not only in removed_entity_report.json. Written only
#: when non-empty, so a payload that lost no actor is unchanged.
WITHHELD_REACTION_ACTORS_FIELD = "withheld_reaction_actors"


def _actor_drop_record(
    pointer: str, process_name: str, slot: str, actor: Any, reason: str, gate: str
) -> Dict[str, Any]:
    """A removed-entity record for one actor a kept reaction lost (D-W24 3), the actor verbatim."""

    name = (_actor_name(actor) if not isinstance(actor, str) else _canonical(actor)) or "<unnamed>"
    removed_from = {"process": pointer, "process_name": process_name, "slots": [slot],
                    "decision": REACTION_ACTOR_DECISION}
    return {
        "bucket": slot,
        "name": name,
        "reason": reason,
        "had_external_identity": None,
        "detail": {
            **scrub_detail({"gate": gate, "omission": "reaction_actor_dropped_reaction_kept",
                            "actor_removed_from": [removed_from]}),
            "actor": deepcopy(actor),
        },
    }


def _wrap_bare_reaction_enzymes(working: Dict[str, Any]) -> List[Dict[str, Any]]:
    """D-W24 3: give a bare-protein reaction enzyme its PathWhiz complex instead of losing the reaction.

    PathWhiz takes a ProteinComplex as a reaction enzyme, never a bare protein
    (``reaction_enzyme_must_be_protein_complex``). Stage 6 normally wraps every
    one; a payload that reaches this boundary with one still bare (an older
    payload, or a protein identified after Stage 6's wrapper ran) is wrapped here
    by that same Stage-6 function, offline (no DB, no cache: a single-protein
    wrapper, ``generated``/``single_protein_pathwhiz_wrapper``), and only for a
    protein with a database identity, the one kind that wrapper accepts. Anything
    it leaves bare is dropped from the reaction by the per-actor rule, never the
    reaction. Upstream of the freeze, so PRODUCT_CONTRACT section 5 holds.

    Returns one record per protein asked to wrap (protein, the complex its actors now
    name, the reactions that named it, its section 3 facts), for
    ``quarantine_report["enzyme_wrappers"]`` (L5 review F7). No lineage entry is written on the
    wrapper row: on a payload with no lineage anywhere that one entry would switch on the
    reaction-support gate's archival guard (``reaction_support.lineage_carrier_active``) and could
    turn an ``indeterminate`` support verdict into a refusal.
    """

    from t2pw.mapping import map_ids

    bare = wrappable_bare_enzymes(working)
    if not bare:
        return []
    named_by: Dict[str, List[str]] = {norm: [] for norm in bare}
    for reaction in _safe_list(_safe_dict(working.get("processes")).get("reactions")):
        if isinstance(reaction, dict):
            for slot in _REACTION_ACTOR_SLOTS:
                for actor in _safe_list(reaction.get(slot)):
                    norm = map_ids._normalize_name(map_ids._reaction_actor_name_and_type(
                        actor if isinstance(actor, dict) else {"entity": actor})[0])
                    if norm in named_by and _row_name(reaction) not in named_by[norm]:
                        named_by[norm].append(_row_name(reaction))
    complexes_before = {
        id(row) for row in _safe_list(_safe_dict(working.get("entities")).get("protein_complexes"))
    }
    map_ids._rewrite_reaction_protein_enzymes_to_complexes(
        working,
        db=None,
        cache=map_ids.MappingCache(Path("."), enabled=False),  # disabled: never read or written
        global_organism="",
        only_proteins=set(bare),
    )
    complexes = {
        map_ids._normalize_name(_row_name(row)): row
        for row in _safe_list(_safe_dict(working.get("entities")).get("protein_complexes"))
        if isinstance(row, dict)
    }
    records: List[Dict[str, Any]] = []
    for norm, name in sorted(bare.items(), key=lambda item: item[1]):
        wrapper = complexes.get(map_ids._normalize_name(map_ids._wrapper_complex_name(name)))
        records.append({
            "protein": name,
            "protein_complex": _row_name(wrapper) if wrapper is not None else "",
            "built_here": wrapper is not None and id(wrapper) not in complexes_before,
            "reactions": named_by[norm],
            # PRODUCT_CONTRACT section 3, in the audit record (as Stage 6's own wrapper carries none on the
            # row): the stage, why, the record it rests on, and that the paper did not state the complex.
            "stage": "quarantine",
            "origin": "inferred",
            "source": "the protein's own database identity (single_protein_pathwhiz_wrapper, offline)",
            "paper_explicit": "not_evaluated",
            "decision": REACTION_ACTOR_DECISION,
        })
    return records


def wrappable_bare_enzymes(working: Mapping[str, Any]) -> Dict[str, str]:
    """``{normalized name: name}`` of every reaction enzyme/modifier the quarantine will wrap (D-W24 3).

    The one predicate: a bare protein (not also a complex name) with a database identity that is not
    the PathBank Unknown sentinel. :func:`_wrap_bare_reaction_enzymes` wraps exactly these; lane L6's
    final-payload merge (``final_payload_merge``), which runs before the quarantine, accepts exactly
    these as actors that will be written.
    """

    from t2pw.mapping import map_ids

    entities = _safe_dict(working.get("entities"))
    protein_rows = {
        map_ids._normalize_name(_row_name(row)): row
        for row in _safe_list(entities.get("proteins"))
        if isinstance(row, dict) and _row_name(row)
    }
    complex_norms = {
        map_ids._normalize_name(_row_name(row))
        for row in _safe_list(entities.get("protein_complexes"))
        if isinstance(row, dict)
    }
    bare: Dict[str, str] = {}
    for reaction in _safe_list(_safe_dict(working.get("processes")).get("reactions")):
        if not isinstance(reaction, dict):
            continue
        for slot in _REACTION_ACTOR_SLOTS:
            for actor in _safe_list(reaction.get(slot)):
                name, actor_type, _role = map_ids._reaction_actor_name_and_type(
                    actor if isinstance(actor, dict) else {"entity": actor}
                )
                norm = map_ids._normalize_name(name)
                row = protein_rows.get(norm)
                if (
                    row is not None
                    and actor_type in {"protein", ""}
                    and norm not in complex_norms
                    and has_protein_external_identity(row)
                    and not is_pathbank_unknown_protein(row)
                ):
                    bare.setdefault(norm, name)
    return bare


#: D-W24 7b (L8): a reaction enzyme with no database identity keeps its reaction AND its name, as the Unknown-backed
#: placeholder complex the Stage-6 fallback ships elsewhere; the run is ``review_required`` with this reason.
PLACEHOLDER_ENZYME_DECISION = "D-W24 7b"
PLACEHOLDER_ENZYME_REASON = "placeholder_enzyme_without_identity"
_UNUSABLE_ENZYME_NAMES = frozenset({"", "unknown", "uncharacterized", "uncharacterised", "hypothetical", "unnamed",
                                    "enzyme", "protein", "catalyst", "complex"})


def placeholder_enzymes(working: Mapping[str, Any]) -> Dict[str, str]:
    """``{normalized name: name}`` of reaction enzymes the quarantine gives an Unknown-backed placeholder (D-W24 7b).

    A bare protein (not also a complex or compound name) named as a reaction enzyme, or as a catalyst-role modifier, that
    has no database identity and is not the sentinel itself. Left out: a protein that is also a reaction substrate or
    product, transport cargo or a complex component (slots a complex cannot fill), and a name that says nothing.
    """

    from t2pw.mapping import map_ids

    entities = _safe_dict(working.get("entities"))
    proteins = {
        map_ids._normalize_name(_row_name(row)): row
        for row in _safe_list(entities.get("proteins"))
        if isinstance(row, dict) and _row_name(row)
    }
    taken = {
        map_ids._normalize_name(_row_name(row))
        for bucket in ("protein_complexes", "compounds", "nucleic_acids", "element_collections")
        for row in _safe_list(entities.get(bucket))
        if isinstance(row, dict)
    }
    processes = _safe_dict(working.get("processes"))
    structural: Set[str] = set()
    for reaction in _safe_list(processes.get("reactions")):
        if isinstance(reaction, dict):
            structural.update(map_ids._normalize_name(n) for n in _participant_names(reaction.get("inputs")))
            structural.update(map_ids._normalize_name(n) for n in _participant_names(reaction.get("outputs")))
    for transport in _safe_list(processes.get("transports")):
        if isinstance(transport, dict):
            structural.update(map_ids._normalize_name(n) for n in _transport_cargo_names(transport)[0])
    for row in _safe_list(entities.get("protein_complexes")):
        if isinstance(row, dict):
            structural.update(map_ids._normalize_name(_component_name(c)) for c in _safe_list(row.get("components")))
    out: Dict[str, str] = {}
    for reaction in _safe_list(processes.get("reactions")):
        if not isinstance(reaction, dict):
            continue
        for slot in _REACTION_ACTOR_SLOTS:
            for actor in _safe_list(reaction.get(slot)):
                name, actor_type, role = map_ids._reaction_actor_name_and_type(
                    actor if isinstance(actor, dict) else {"entity": actor})
                if slot == "modifiers" and _canonical(role).casefold() not in {"", "catalyst", "enzyme"}:
                    continue
                norm = map_ids._normalize_name(name)
                row = proteins.get(norm)
                if (
                    row is not None
                    and actor_type in {"protein", ""}
                    and norm not in taken
                    and norm not in structural
                    and norm not in _UNUSABLE_ENZYME_NAMES
                    and not has_protein_external_identity(row)
                    and not is_pathbank_unknown_protein(row)
                    and not placeholder_claims_real_identity(row)
                    and protein_species_context(row)  # the complex takes its species; none = still unwritable
                ):
                    out.setdefault(norm, name)
    return out


def _catalyst_role(slot: str, role: Any) -> bool:
    return slot == "enzymes" or _canonical(str(role or "")).casefold() in {"", "catalyst", "enzyme"}


def _named_outside_catalysis(working: Mapping[str, Any], norm: str) -> bool:
    """Whether an interaction, a transporter or a non-catalyst reaction modifier names this protein."""

    from t2pw.mapping import map_ids

    def hit(names: Sequence[str]) -> bool:
        return any(map_ids._normalize_name(n) == norm for n in names)

    processes = _safe_dict(working.get("processes"))
    for row in _safe_list(processes.get("interactions")):
        if isinstance(row, dict) and (hit([n for side in _interaction_endpoints(row) for n in side])
                                      or hit(_participant_names(row.get("participants")))):
            return True
    for row in _safe_list(processes.get("transports")):
        if isinstance(row, dict) and hit(_participant_names(row.get("transporters"))):
            return True
    for row in _safe_list(processes.get("reactions")):
        if not isinstance(row, dict):
            continue
        for slot in _REACTION_ACTOR_SLOTS:
            for actor in _safe_list(row.get(slot)):
                name, _type, role = map_ids._reaction_actor_name_and_type(actor)
                if map_ids._normalize_name(name) == norm and not _catalyst_role(slot, role):
                    return True
    return False


def _placeholder_unidentified_enzymes(working: Dict[str, Any]) -> List[Dict[str, Any]]:
    """D-W24 7b: each :func:`placeholder_enzymes` protein becomes a one-component complex holding PathBank's Unknown protein
    (9659), as ``map_ids._apply_pathbank_unknown_enzyme_fallback`` builds it, and the reaction's catalyst slots name it.
    Named nowhere else, the complex takes the protein's name and the protein row (and its location rows) goes. Also named
    by an interaction, a transporter or a regulator modifier, the complex is "<name> complex" and the protein row stays
    for those references, which are judged exactly as before (a newly admitted interaction could reach an endpoint the
    quarantine cannot write: a real-artifact lipid A leg, FtsH). The sentinel is the payload's own when it
    has one, else added with no species (D-W24 7c). The complex keeps the protein's species and evidence, and it and each
    reaction naming it carry ``review_required``. Returns one record per placeholder for ``enzyme_wrappers``.
    """

    from t2pw.mapping import map_ids
    from t2pw.pipeline.entity_identity import (
        IDENTITY_PLACEHOLDER,
        PATHBANK_UNKNOWN_FALLBACK_RULE,
        PATHBANK_UNKNOWN_LOOKUP_SPECIES,
        SENTINEL_LOOKUP_SPECIES_FIELD,
        PATHBANK_UNKNOWN_PROTEIN_ID,
        PATHBANK_UNKNOWN_PROTEIN_NAME,
        PATHBANK_UNKNOWN_PROTEIN_UNIPROT,
    )

    targets = placeholder_enzymes(working)
    if not targets:
        return []
    entities = working.setdefault("entities", {})
    proteins = entities.setdefault("proteins", [])
    complexes = entities.setdefault("protein_complexes", [])
    if not any(is_pathbank_unknown_protein(row) for row in proteins):
        # Review F1: the PWML's lookup key for record 9659 needs its species row, as Stage 6 adds it
        # (map_ids._ensure_unknown_species); the sentinel itself asserts no species.
        species_rows = entities.setdefault("species", [])
        key = PATHBANK_UNKNOWN_LOOKUP_SPECIES
        if not any(isinstance(r, dict) and (_text(r.get("name")) == key["name"]
                                            or str(r.get("taxonomy_id") or "") == key["taxonomy_id"]) for r in species_rows):
            species_rows.append({"name": key["name"], "taxonomy_id": key["taxonomy_id"],
                                 "pathbank_species_id": key["pathbank_species_id"], "species_id": key["pathbank_species_id"],
                                 "mapping_meta": {"species_resolution": dict(key)}})
        proteins.append({
            SENTINEL_LOOKUP_SPECIES_FIELD: {
                **key, "role": "PathWhiz lookup key binding PathBank record 9659; not the enzyme's species (D-W24 7c, L8)"},
            "name": PATHBANK_UNKNOWN_PROTEIN_NAME,
            "pathbank_protein_id": PATHBANK_UNKNOWN_PROTEIN_ID,
            "pw_protein_id": PATHBANK_UNKNOWN_PROTEIN_ID,
            "uniprot_id": PATHBANK_UNKNOWN_PROTEIN_UNIPROT,
            "mapped_ids": {"uniprot": PATHBANK_UNKNOWN_PROTEIN_UNIPROT, "pathbank_protein_id": PATHBANK_UNKNOWN_PROTEIN_ID},
            "identity_status": IDENTITY_PLACEHOLDER,
            "species_not_asserted": "D-W24 7c, L8: PathBank's Unknown record stands for an unidentified enzyme; no species "
                                    "is asserted for it",
            "mapping_meta": {"provider": "PathBankDB", "source": "db", "chosen_rule": PATHBANK_UNKNOWN_FALLBACK_RULE,
                             "identity_status": IDENTITY_PLACEHOLDER, "pathbank_protein_id": PATHBANK_UNKNOWN_PROTEIN_ID,
                             "cross_species_placeholder": True, "confidence": 0.0, "fallback_used": True,
                             "fallback_reason": "protein_missing_external_identity"},
        })
    reason = "the paper's enzyme has no database identity; written as an Unknown-backed placeholder (D-W24 7b, L8)"
    records: List[Dict[str, Any]] = []
    by_norm = {map_ids._normalize_name(_row_name(r)): r for r in proteins if isinstance(r, dict) and _row_name(r)}
    complex_names = {map_ids._normalize_name(_row_name(r)) for r in complexes if isinstance(r, dict)}
    for norm, name in sorted(targets.items(), key=lambda item: item[1]):
        protein = by_norm[norm]
        # Named elsewhere (an interaction, a transporter, a regulator modifier): those references keep the protein and
        # are judged exactly as before; the catalyst slots take "<name> complex" (L5's wrapper naming). Otherwise the
        # complex takes the enzyme's own name and the protein row goes, as the Stage-6 fallback ships it (idx 9 MenI).
        shared = _named_outside_catalysis(working, norm)
        complex_name = map_ids._wrapper_complex_name(_row_name(protein)) if shared else _row_name(protein)
        if shared and map_ids._normalize_name(complex_name) in complex_names:
            continue
        complex_names.add(map_ids._normalize_name(complex_name))
        complex_row: Dict[str, Any] = {
            "name": complex_name,
            **{k: deepcopy(protein[k]) for k in ("species", "organism", "species_id", "pathbank_species_id", "taxonomy_id",
                                                 "species_ref", "evidence", "provenance", "source_refs",
                                                 "provenance_lineage", "synonyms") if k in protein},
            "generated": True,
            "generation_reason": "single_protein_pathwhiz_wrapper",
            "components": [{"name": PATHBANK_UNKNOWN_PROTEIN_NAME, "stoichiometry": 1,
                            "pathbank_protein_id": PATHBANK_UNKNOWN_PROTEIN_ID,
                            "mapped_ids": {"uniprot": PATHBANK_UNKNOWN_PROTEIN_UNIPROT,
                                           "pathbank_protein_id": PATHBANK_UNKNOWN_PROTEIN_ID}}],
            "identity_status": IDENTITY_PLACEHOLDER,
            "review_required": True,
            "review_reasons": [f"{PLACEHOLDER_ENZYME_REASON}: {reason}"],
            "mapping_meta": {"provider": "PathBankDB", "source": "db", "chosen_rule": PATHBANK_UNKNOWN_FALLBACK_RULE,
                             "confidence": 0.0, "identity_status": IDENTITY_PLACEHOLDER, "fallback_used": True,
                             "fallback_reason": "protein_missing_external_identity", "functional_enzyme_name": name,
                             "sentinel_pathbank_protein_id": PATHBANK_UNKNOWN_PROTEIN_ID,
                             "decision": PLACEHOLDER_ENZYME_DECISION},
        }
        complexes.append(complex_row)
        if not shared:
            proteins.remove(protein)
        named_by: List[str] = []
        for reaction in _safe_list(_safe_dict(working.get("processes")).get("reactions")):
            if not isinstance(reaction, dict):
                continue
            hit = False
            for slot in _REACTION_ACTOR_SLOTS:
                actors = _safe_list(reaction.get(slot))
                for position, actor in enumerate(actors):
                    actor_name, _type, role = map_ids._reaction_actor_name_and_type(actor)
                    if map_ids._normalize_name(actor_name) != norm or not _catalyst_role(slot, role):
                        continue
                    if isinstance(actor, dict):
                        actor.pop("protein", None)
                        actor.pop("protein-complex", None)
                        actor.pop("protein_complex", None)
                        actor.pop("name", None)
                        actor.update({"entity": complex_row["name"], "entity_type": "protein_complex"})
                    else:
                        actors[position] = {"entity": complex_row["name"], "entity_type": "protein_complex",
                                            "role": "catalyst"}
                    hit = True
            if hit:
                reaction["review_required"] = True
                reasons = reaction.setdefault("review_reasons", [])
                line = f"{PLACEHOLDER_ENZYME_REASON}: {name}: {reason}"
                if line not in reasons:
                    reasons.append(line)
                named_by.append(_row_name(reaction))
        locations = _safe_dict(working.get("element_locations"))
        if not shared and isinstance(locations.get("protein_locations"), list):
            locations["protein_locations"] = [
                row for row in locations["protein_locations"]
                if map_ids._normalize_name(_row_name(row) or _text(_safe_dict(row).get("protein"))) != norm
            ]
        records.append({
            "protein": name,
            "protein_complex": complex_row["name"],
            "built_here": True,
            "reactions": named_by,
            "kind": "pathbank_unknown_placeholder",
            "stage": "quarantine",
            "origin": "inferred",
            "source": "the paper's enzyme name; PathBank's Unknown protein 9659 as its component (no database identity)",
            "paper_explicit": "not_evaluated",
            "decision": PLACEHOLDER_ENZYME_DECISION,
        })
    return records


#: IR warnings for a transport / transporter withheld from the PWML (``ir.build_pwml_ir``): per-row omissions.
IR_WITHHELD_TRANSPORT_CODES = frozenset({"transport_withheld_from_pwml", "transporter_withheld_from_pwml"})
_ROW_POINTER =re.compile(r"^/(processes|entities)/([a-z_]+)/(\d+)(?:/([a-z_]+)/(\d+))?")
_STATE_POINTER = re.compile(r"^/biological_states/(\d+)$")
#: ORCH-788: the IR code (``ir.build_pwml_ir`` / ``ir.validate_pwml_ir``) for a state with no location.
STATE_MISSING_LOCATION_REASON = "biological_state_missing_subcellular_location"
_LOCATED_PROTEIN_POINTER = re.compile(r"^/element_locations/protein_locations/(\d+)/protein$")
#: The final gate's two messages for a protein attached to nothing, from the gate's own module.
_UNATTACHED_PROTEIN_MESSAGES: Tuple[str, ...] = (DEGREE_ZERO_PROTEIN_MESSAGE, ISOLATED_LOCATED_PROTEIN_MESSAGE)
_ACTOR_SLOT_NAMES = frozenset(slot for slots in _ACTOR_SLOTS.values() for slot in slots)


def _freeze_candidate(
    working: Mapping[str, Any],
    admissions: Sequence[Mapping[str, Any]],
    originals: Mapping[Tuple[str, int], Any],
) -> Tuple[Dict[str, Any], Dict[str, List[Mapping[str, Any]]]]:
    """The graph :func:`quarantine_and_close` would return now, and its rows' records.

    The same three steps, in the same order, it runs after the loop, on a copy.
    ``by_position[bucket][k]`` is the record of the k-th row left in ``bucket``.
    """

    candidate = deepcopy(dict(working))
    _drop_quarantined_processes(candidate, admissions)
    _reconcile_locked_reactions(candidate, admissions, originals)
    restore_autostates_if_required(candidate)
    by_position: Dict[str, List[Mapping[str, Any]]] = {}
    for record in sorted(
        (r for r in admissions if r.get("state") in ACCEPTED_STATES),
        key=lambda r: int(r.get("index") or 0),
    ):
        by_position.setdefault(str(record.get("bucket") or ""), []).append(record)
    return candidate, by_position


def _issues(report: Any, pointer_key: str, reason_key: str) -> List[Tuple[str, str]]:
    return [
        (str(issue.get(pointer_key) or ""), str(issue.get(reason_key) or ""))
        for issue in _safe_list(_safe_dict(report).get("errors"))
        if isinstance(issue, dict)
    ]


#: ``run_pwml_export`` sets these on the metadata before the required-field gate
#: (the batch and app session defaults); without them every payload Stage 6
#: rebuilt would fail on a pathway name it gets at export.
_EXPORT_METADATA_DEFAULTS: Tuple[Tuple[str, Any], ...] = (
    ("pathway_name", "Generated Pathway"),
    ("name", "Generated Pathway"),
    ("pathway_subject", "Metabolic"),
    ("subject", "Metabolic"),
    ("description", ""),
    ("width", 3200),
    ("height", 1400),
)


def _downstream_gate_errors(candidate: Dict[str, Any], *, strict_db: bool):
    """``(gate, [(pointer, reason)] or None, ir)`` per gate, in export order, each on a copy.

    A generator, so a gate runs only if every earlier one passed: what the first
    refusing gate says is what that export would have stopped on. ``None`` means
    the gate could not judge the payload at all.
    """

    from t2pw.pipeline.stage_contracts import (
        StageContractError,
        validate_post_normalization,
        validate_pre_export,
    )
    from t2pw.pwml.ir import build_pwml_ir, validate_pwml_ir
    from t2pw.pwml.writer import blocking_pwml_ir_errors

    try:
        final = {
            "ok": True,
            **run_strict_post_normalization_gates(
                deepcopy(candidate), enforce_all_proteins_connected=True, require_db_identity=bool(strict_db)),
        }
    except GateValidationError as exc:
        final = {"ok": False, **_safe_dict(exc.details)}
    yield _GATE_FINAL, _issues(final, "path", "reason"), None
    try:
        stage8 = validate_post_normalization(deepcopy(candidate), final)
    except StageContractError:
        stage8 = None
    yield _GATE_STAGE8, None if stage8 is None else _issues(stage8, "pointer", "code"), None
    gate_payload = deepcopy(candidate)
    metadata = gate_payload.setdefault("metadata", {})
    if isinstance(metadata, dict):
        for key, value in _EXPORT_METADATA_DEFAULTS:
            metadata.setdefault(key, value)
    try:
        required = validate_pre_export(gate_payload, strict_db=bool(strict_db))
    except StageContractError as exc:
        required = _safe_dict(exc.report)
    contract = required.get("pwml_contract_report")
    yield _GATE_REQUIRED, _issues(contract, "pointer", "code") if isinstance(contract, dict) else None, None
    ir, ir_report = build_pwml_ir(deepcopy(candidate), strict_db=bool(strict_db), width=3200)
    errors = [*blocking_pwml_ir_errors(ir_report), *_safe_list(validate_pwml_ir(ir).get("errors"))]
    # pwml/import-fixes: a transport (or transporter) the IR withholds from the PWML is an omission (D-114 s2/s3,
    # AMENDMENT 1 s2): map it to its row like an error, so it is listed and the release capped.
    # F25: only for a PWML export (strict_db). A drawing / SBML run keeps the transport; the drawing model marks its unstated side.
    errors += [i for i in _safe_list(ir_report.get("warnings"))
               if strict_db and isinstance(i, dict) and i.get("code") in IR_WITHHELD_TRANSPORT_CODES]
    yield _GATE_IR, _issues({"errors": errors}, "pointer", "code"), ir


def _row_failures(
    pointer: str,
    reason: str,
    gate: str,
    candidate: Mapping[str, Any],
    by_position: Mapping[str, Sequence[Mapping[str, Any]]],
    working: Mapping[str, Any],
    ir: Any,
) -> List[Dict[str, Any]]:
    """The rows one gate error names, as omission requests. ``[]`` = names no row."""

    from t2pw.pipeline.reaction_support import CODE_NO_DEFENSIBLE_REACTION_SUPPORT

    if gate == _GATE_REQUIRED and reason == CODE_NO_DEFENSIBLE_REACTION_SUPPORT:
        return _unsupported_reactions(candidate, by_position, gate)
    entities = _safe_dict(working.get("entities"))

    def rows_named(bucket: str, name: str) -> List[Dict[str, Any]]:
        norm = _normalize(name)
        return [
            r for r in _safe_list(entities.get(bucket))
            if isinstance(r, dict) and norm and _normalize(_row_name(r)) == norm
        ]

    def entity(bucket: str, row: Dict[str, Any], attached: bool) -> Dict[str, Any]:
        return {"kind": "entity", "bucket": bucket, "row": row, "reason": reason, "gate": gate, "attached": attached}

    if ir is not None and reason not in IR_WITHHELD_TRANSPORT_CODES:  # a withheld transport maps as a process row, below
        # ORCH-788: a state the IR could place in no resolved subcellular location
        # (the IR already uses a location the state is named after). The state is
        # omitted; it maps back by name, IR state i being payload state i.
        state = _STATE_POINTER.match(pointer)
        if state and reason == STATE_MISSING_LOCATION_REASON:
            records = _safe_list(_safe_dict(ir).get("biological_states"))
            index = int(state.group(1))
            norm = _normalize(_row_name(records[index])) if index < len(records) else ""
            return [
                {"kind": "state", "row": row, "reason": reason, "gate": gate}
                for row in _safe_list(working.get("biological_states"))
                if isinstance(row, dict) and norm and _normalize(_row_name(row)) == norm
            ]
        # IR pointers address the IR's own lists; an entity maps back by name.
        match = _ROW_POINTER.match(pointer)
        if not match or match.group(1) != "entities" or match.group(2) not in ("proteins", "protein_complexes"):
            return []
        records = _safe_list(_safe_dict(_safe_dict(ir).get("entities")).get(match.group(2)))
        index = int(match.group(3))
        name = _row_name(records[index]) if index < len(records) else ""
        return [entity(match.group(2), row, True) for row in rows_named(match.group(2), name)]

    attached = not reason.startswith(_UNATTACHED_PROTEIN_MESSAGES)
    located = _LOCATED_PROTEIN_POINTER.match(pointer)
    if located and not attached:
        rows = _safe_list(_safe_dict(candidate.get("element_locations")).get("protein_locations"))
        index = int(located.group(1))
        name = _text(_safe_dict(rows[index]).get("protein")) if index < len(rows) else ""
        return [entity("proteins", row, False) for row in rows_named("proteins", name)]

    match = _ROW_POINTER.match(pointer)
    if not match:
        return []
    group, bucket, index = match.group(1), match.group(2), int(match.group(3))
    if group == "processes":
        records = by_position.get(bucket) or []
        if index >= len(records):
            return []
        slot, name, position = match.group(4) or "", "", None
        if slot and match.group(5) is not None:
            row = _safe_dict(_safe_list(_safe_dict(candidate.get("processes")).get(bucket))[index])
            items = _safe_list(row.get(slot))
            position = int(match.group(5))
            item = items[position] if position < len(items) else None
            name = _actor_name(item) if isinstance(item, dict) else (_canonical(item) if isinstance(item, str) else "")
        return [{"kind": "process", "record": records[index], "slot": slot, "position": position, "name": name,
                 "reason": reason, "gate": gate}]
    if bucket not in _GRAPH_ENTITY_BUCKETS:
        return []
    rows = _safe_list(entities.get(bucket))
    candidate_rows = _safe_list(_safe_dict(candidate.get("entities")).get(bucket))
    if index >= min(len(rows), len(candidate_rows)) or _row_name(rows[index]) != _row_name(candidate_rows[index]):
        return []
    return [entity(bucket, rows[index], attached)]


def _unsupported_reactions(
    candidate: Mapping[str, Any], by_position: Mapping[str, Sequence[Mapping[str, Any]]], gate: str
) -> List[Dict[str, Any]]:
    """D-116 s1 (ORCH-780): the rows behind the support gate's whole-pathway refusal.

    ``no_defensible_reaction_support`` names ``/processes/reactions``, no row. Its rows
    are the reactions the gate's own row predicate,
    ``reaction_support.reaction_support_class(row) is None``, calls unsupported: on a
    payload the gate refuses that is every reaction. The gate and its verdict are
    untouched, and a reaction is judged only when the gate refuses (D-116 s2: "only
    the whole-pathway refusal goes").
    """

    from t2pw.pipeline.reaction_support import CODE_NO_DEFENSIBLE_REACTION_SUPPORT, reaction_support_class

    rows = _safe_list(_safe_dict(candidate.get("processes")).get("reactions"))
    return [
        {"kind": "process", "record": record, "slot": "", "position": None, "name": "",
         "reason": CODE_NO_DEFENSIBLE_REACTION_SUPPORT, "gate": gate}
        for record, row in zip(by_position.get("reactions") or [], rows)
        if isinstance(row, Mapping) and reaction_support_class(row) is None
    ]


def _per_row_failures(
    working: Dict[str, Any],
    admissions: Sequence[Mapping[str, Any]],
    originals: Mapping[Tuple[str, int], Any],
    *,
    strict_db: bool,
) -> Tuple[List[Dict[str, Any]], bool]:
    """``(rows the first refusing check names, blocked)``. Reads; never writes.

    ``blocked`` is True when no PWML would be written and no row is to blame: a
    refusal that names no row, a check that could not run, a type overlap, or
    nothing left at all.
    """

    if not any(record.get("state") in ACCEPTED_STATES for record in admissions):
        return [], True
    if _entity_type_overlaps(working):
        return [], True
    registry = _build_registry(working)
    unexportable = _unexportable_entities(working, registry, strict_db=strict_db)
    if unexportable:
        failures: List[Dict[str, Any]] = []
        for item in unexportable:
            for row in _safe_list(_safe_dict(working.get("entities")).get(item["bucket"])):
                if isinstance(row, dict) and _row_name(row) == item["name"]:
                    ok, reason = _entity_representability(item["bucket"], row, registry, strict_db=strict_db)
                    if not ok:
                        failures.append(
                            {"kind": "entity", "bucket": item["bucket"], "row": row, "reason": reason,
                             "gate": _GATE_QUARANTINE, "attached": True}
                        )
        return failures, not failures
    candidate, by_position = _freeze_candidate(working, admissions, originals)
    try:
        for gate, errors, ir in _downstream_gate_errors(candidate, strict_db=strict_db):
            if errors is None:
                return [], True
            failures = [
                failure
                for pointer, reason in errors
                for failure in _row_failures(pointer, reason, gate, candidate, by_position, working, ir)
            ]
            if failures or errors:
                return failures, not failures
    except Exception as exc:  # noqa: BLE001 -- a check that cannot run blames no row
        logger.debug("quarantine_and_close: per-row omission check raised %s: %s", type(exc).__name__, exc)
        return [], True
    return [], False


def _invented_wrapper_slots(
    bucket: str, process: Mapping[str, Any], complex_row: Mapping[str, Any], registry: _Registry
) -> Tuple[List[str], List[str]]:
    """D-113 section 1: ``(slots holding the wrapper, extracted catalysts kept)``, or two empty lists.

    Only for a reaction whose every actor resolving to an inferred complex-named
    wrapper is itself marked ``inferred``, and which keeps an ``extracted`` enzyme.
    """

    if (
        bucket != "reactions"
        or not is_generated_complex_wrapper(complex_row)
        or complex_row.get("generation_reason") != COMPLEX_NAMED_SOURCE_WRAPPER_REASON
    ):
        return [], []
    slots: Set[str] = set()
    kept: List[str] = []
    for slot in ("enzymes", "modifiers"):
        for actor in _safe_list(process.get(slot)):
            name = _actor_name(actor) if not isinstance(actor, str) else _canonical(actor)
            resolved = registry.resolve(name) if name else None
            inferred = isinstance(actor, dict) and _text(actor.get("provenance")).casefold() == "inferred"
            extracted = isinstance(actor, dict) and _text(actor.get("provenance")).casefold() == "extracted"
            if resolved is not None and resolved[1] is complex_row:
                if not inferred:
                    return [], []
                slots.add(slot)
            elif slot == "enzymes" and extracted:
                kept.append(name)
    return (sorted(slots), kept) if slots and kept else ([], [])


def _apply_per_row_failures(
    failures: Sequence[Mapping[str, Any]],
    working: Dict[str, Any],
    admissions: Sequence[Dict[str, Any]],
    *,
    iteration: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
    """Omit what ``failures`` name.

    Returns ``(omitted process records, removed rows, actors dropped from a kept process)``.
    """

    registry = _build_registry(working)
    processes = _safe_dict(working.get("processes"))
    entities = _safe_dict(working.get("entities"))
    omitted: List[Dict[str, Any]] = []
    removed: List[Dict[str, Any]] = []
    dropped: Set[int] = set()
    actor_drops = 0

    def resolves_to(actor: Any, row: Mapping[str, Any]) -> bool:
        ref = _actor_name(actor) if not isinstance(actor, str) else _canonical(actor)
        resolved = registry.resolve(ref) if ref else None
        return resolved is not None and resolved[1] is row

    def process_row(record: Mapping[str, Any]) -> Dict[str, Any]:
        rows = _safe_list(processes.get(str(record.get("bucket") or "")))
        index = int(record.get("index") or 0)
        return rows[index] if 0 <= index < len(rows) and isinstance(rows[index], dict) else {}

    def omit(record: Dict[str, Any], state: str, reason: str, slot: str, name: str, gate: str, failing: Any = None) -> None:
        if record.get("state") not in ACCEPTED_STATES:
            return
        cause = {"gate": gate, "cause": "actor" if slot in _ACTOR_SLOT_NAMES else "process", "slot": slot, "name": name}
        if failing:
            cause["failing_entity"] = failing
        record.update(
            state=state,
            reason=reason,
            essential_participant=name,
            iteration=iteration,
            detail=scrub_detail(
                {
                    "row": row_digest(process_row(record), pointer=str(record.get("pointer") or "")),
                    "participant": name,
                    "omission": cause,
                }
            ),
        )
        omitted.append(record)

    def removal(record: Mapping[str, Any], slots: List[str], decision: str, **extra: Any) -> Dict[str, Any]:
        return {"process": str(record.get("pointer") or ""), "process_name": str(record.get("name") or ""),
                "slots": slots, **extra, "decision": decision}

    def drop_entity(bucket: str, row: Dict[str, Any], reason: str, gate: str, attached: bool) -> None:
        nonlocal actor_drops
        rows = _safe_list(entities.get(bucket))
        if id(row) in dropped or not any(r is row for r in rows):
            return
        dropped.add(id(row))
        name = _row_name(row) or "<unnamed>"
        failing = {"bucket": bucket, "name": name}
        # A complex resolving a component to this row leaves whole, with its
        # processes: the component was omitted, so the complex cannot be drawn
        # as declared (not a verdict of _entity_representability on the complex).
        for complex_row in list(_safe_list(entities.get("protein_complexes"))):
            if complex_row is row or not isinstance(complex_row, dict):
                continue
            for component in _safe_list(complex_row.get("components")):
                component_name = _component_name(component)
                resolved = _resolve_component(component_name, registry) if component_name else None
                if resolved is not None and resolved[1] is row:
                    drop_entity(
                        "protein_complexes", complex_row,
                        f"{_COMPONENT_OMITTED_PREFIX}{name}:{reason}", gate, True,
                    )
                    break
        actor_removals: List[Dict[str, Any]] = []
        if attached:
            for record in admissions:
                if record.get("state") not in ACCEPTED_STATES:
                    continue
                process_bucket = str(record.get("bucket") or "")
                process = process_row(record)
                hits = [
                    (slot, ref)
                    for slot, ref in _process_references(process_bucket, process)
                    if (resolved := registry.resolve(ref)) is not None and resolved[1] is row
                ]
                if not hits:
                    continue
                slots, kept = (
                    _invented_wrapper_slots(process_bucket, process, row, registry)
                    if bucket == "protein_complexes" and all(slot in ("enzymes", "modifiers") for slot, _ in hits)
                    else ([], [])
                )
                if slots:
                    for slot in slots:
                        process[slot] = [a for a in _safe_list(process.get(slot)) if not resolves_to(a, row)]
                    actor_removals.append(removal(record, slots, "D-113 s1", catalysts_kept=kept))
                    actor_drops += 1
                    continue
                if process_bucket == "transports" and all(slot == _TRANSPORTER_SLOT for slot, _ in hits):
                    process[_TRANSPORTER_SLOT] = [
                        a for a in _safe_list(process.get(_TRANSPORTER_SLOT)) if not resolves_to(a, row)
                    ]
                    actor_removals.append(removal(record, [_TRANSPORTER_SLOT], "D-114 AMENDMENT 1 s2"))
                    actor_drops += 1
                    continue
                if process_bucket == "reactions" and all(slot in _REACTION_ACTOR_SLOTS for slot, _ in hits):
                    slots = list(dict.fromkeys(slot for slot, _ in hits))
                    for slot in slots:
                        process[slot] = [a for a in _safe_list(process.get(slot)) if not resolves_to(a, row)]
                    actor_removals.append(removal(record, slots, REACTION_ACTOR_DECISION))
                    actor_drops += 1
                    continue
                slot, ref = next((hit for hit in hits if hit[0] not in _ACTOR_SLOT_NAMES), hits[0])
                if process_bucket == "interactions":
                    working.setdefault(WITHHELD_INTERACTIONS_FIELD, []).append(
                        {"name": str(record.get("name") or ""), "pointer": str(record.get("pointer") or ""),
                         "reason": reason, "endpoint": name, "slot": slot, "gate": gate,
                         "row": deepcopy(process)}
                    )
                omit(record, QUARANTINED_UNMAPPED_ENTITY, reason, slot, ref, gate, failing)
        # Re-read: the recursion above may already have rewritten this bucket.
        entities[bucket] = [r for r in _safe_list(entities.get(bucket)) if r is not row]
        detail: Dict[str, Any] = {"gate": gate, "omission": "entity_omitted_per_row"}
        if actor_removals:
            detail["actor_removed_from"] = actor_removals
        removed.append(
            {
                "bucket": bucket,
                "name": name,
                "reason": reason,
                "had_external_identity": has_protein_external_identity(row) if bucket == "proteins" else None,
                "detail": scrub_detail(detail),
            }
        )

    def names_state(value: Any, norm: str) -> bool:
        """Any ``*biological_state`` field, at any depth, naming the state."""

        if isinstance(value, dict):
            return any(
                (key.endswith("biological_state") and _normalize(_text(item)) == norm) or names_state(item, norm)
                for key, item in value.items()
            )
        return isinstance(value, list) and any(names_state(item, norm) for item in value)

    def drop_state(row: Dict[str, Any], reason: str, gate: str) -> None:
        """ORCH-788: omit a state with no location, and what is placed in it.

        A process placed in it leaves whole: the IR would put it in the default
        state instead, a location the paper never gave it. An element placed in
        it loses that one placement. Nothing is moved to another location.
        """

        name = _row_name(row) or "<unnamed>"
        norm = _normalize(name)
        for record in admissions:
            if record.get("state") in ACCEPTED_STATES and names_state(process_row(record), norm):
                omit(record, QUARANTINED_BROKEN_REFERENCE, reason, "biological_state", name, gate)
        element_locations = _safe_dict(working.get("element_locations"))
        for bucket, name_field in _LOCATION_BUCKETS.items():
            rows = element_locations.get(bucket)
            if not isinstance(rows, list):
                continue
            gone = [r for r in rows if isinstance(r, dict) and _normalize(_text(r.get("biological_state"))) == norm]
            element_locations[bucket] = [r for r in rows if not any(r is g for g in gone)]
            removed.extend(
                {"bucket": f"element_locations/{bucket}", "name": f"{_text(r.get(name_field))} in {name}",
                 "reason": reason, "had_external_identity": None,
                 "detail": scrub_detail({"gate": gate, "omission": "placement_in_omitted_state"})}
                for r in gone
            )
        working["biological_states"] = [r for r in _safe_list(working.get("biological_states")) if r is not row]
        removed.append(
            {"bucket": "biological_states", "name": name, "reason": reason, "had_external_identity": None,
             "detail": scrub_detail({"gate": gate, "omission": "biological_state_omitted_per_row"})}
        )

    by_record: Dict[int, List[Mapping[str, Any]]] = {}
    for failure in failures:
        if failure["kind"] == "process":
            by_record.setdefault(id(failure["record"]), []).append(failure)
    for group in by_record.values():
        record = group[0]["record"]
        if record.get("state") not in ACCEPTED_STATES:
            continue
        if record.get("bucket") == "transports" and all(
            f["slot"] == _TRANSPORTER_SLOT and f.get("position") is not None for f in group
        ):
            # D-114 AMENDMENT 1 section 2: the transport stays, the failing transporters go.
            process = process_row(record)
            actors = _safe_list(process.get(_TRANSPORTER_SLOT))
            first_by_position: Dict[int, Mapping[str, Any]] = {}
            for f in group:
                if f["position"] < len(actors):
                    first_by_position.setdefault(f["position"], f)
            for position, f in sorted(first_by_position.items()):
                removed.append(
                    {
                        "bucket": _TRANSPORTER_SLOT,
                        "name": f["name"] or "<unnamed>",
                        "reason": f["reason"],
                        "had_external_identity": None,
                        # The dropped actor verbatim, as ``original_process`` keeps an omitted
                        # process verbatim: it is what a reviewer adds back by hand.
                        "detail": {
                            **scrub_detail(
                                {"gate": f["gate"], "omission": "transporter_dropped_per_row",
                                 "actor_removed_from": [removal(record, [_TRANSPORTER_SLOT], "D-114 AMENDMENT 1 s2")]}
                            ),
                            "actor": deepcopy(actors[position]),
                        },
                    }
                )
            process[_TRANSPORTER_SLOT] = [a for i, a in enumerate(actors) if i not in first_by_position]
            actor_drops += len(first_by_position)
            continue
        if record.get("bucket") == "reactions" and all(
            f["slot"] in _REACTION_ACTOR_SLOTS and f.get("position") is not None for f in group
        ):
            # D-W24 3: the reaction stays; the enzymes/modifiers that cannot be written go, flagged.
            process = process_row(record)
            first_by_actor: Dict[Tuple[str, int], Mapping[str, Any]] = {}
            for f in group:
                if f["position"] < len(_safe_list(process.get(f["slot"]))):
                    first_by_actor.setdefault((f["slot"], f["position"]), f)
            for (slot, position), f in sorted(first_by_actor.items()):
                removed.append(_actor_drop_record(
                    str(record.get("pointer") or ""), str(record.get("name") or ""), slot,
                    _safe_list(process.get(slot))[position], f["reason"], f["gate"],
                ))
            for slot in dict.fromkeys(slot for slot, _position in sorted(first_by_actor)):
                process[slot] = [
                    a for i, a in enumerate(_safe_list(process.get(slot))) if (slot, i) not in first_by_actor
                ]
            actor_drops += len(first_by_actor)
            continue
        first = group[0]
        omit(record, QUARANTINED_BROKEN_REFERENCE, first["reason"], first["slot"], first["name"], first["gate"])
    for failure in failures:
        if failure["kind"] == "entity":
            drop_entity(failure["bucket"], failure["row"], failure["reason"], failure["gate"], failure["attached"])
    for failure in failures:
        if failure["kind"] == "state" and id(failure["row"]) not in dropped:
            dropped.add(id(failure["row"]))
            drop_state(failure["row"], failure["reason"], failure["gate"])
    return omitted, removed, actor_drops


# ── Result ──────────────────────────────────────────────────────────────────


@dataclass
class StrictQuarantineResult:
    """The closed payload plus every artifact explaining how it got that way."""

    payload: Dict[str, Any]
    quarantine_report: Dict[str, Any]
    removed_entity_report: Dict[str, Any]
    closure_report: Dict[str, Any]
    coverage: Dict[str, Any]

    @property
    def ok(self) -> bool:
        return bool(self.quarantine_report.get("ok"))

    @property
    def admissions(self) -> List[Dict[str, Any]]:
        return _safe_list(self.quarantine_report.get("admissions"))

    def states(self) -> Dict[str, str]:
        """``process name -> admission state``, for tests and the UI panel."""

        return {
            str(row.get("name") or row.get("pointer")): str(row.get("state"))
            for row in self.admissions
        }

    @property
    def refusal_reasons(self) -> List[str]:
        """Why this refused, one entry per distinct failure. Empty when ``ok``."""

        return _safe_list(self.quarantine_report.get("refusal_reasons"))

    def quarantined_names(self, state: Optional[str] = None) -> List[str]:
        return [
            str(row.get("name") or "")
            for row in self.admissions
            if row.get("state") in QUARANTINE_STATES
            and (state is None or row.get("state") == state)
        ]


def quarantine_and_close(
    payload: Mapping[str, Any],
    *,
    strict_db: bool = True,
    requested_core: Optional[Sequence[str]] = None,
    pathway_context: Optional[Mapping[str, Any]] = None,
    confidence_floor: Optional[float] = None,
    min_core_processes: int = DEFAULT_MIN_CORE_PROCESSES,
    min_core_coverage: float = DEFAULT_MIN_CORE_COVERAGE,
    max_iterations: int = DEFAULT_MAX_CLOSURE_ITERATIONS,
    mode: ExportMode = DEFAULT_EXPORT_MODE,
) -> StrictQuarantineResult:
    """Quarantine unexportable processes, then close the graph to a fixpoint.

    The input is never mutated: everything happens on a deep copy, and the caller
    gets the reduced payload back only alongside the record of what changed. That
    is what makes this transactional -- a caller that does not like the coverage
    verdict still holds the original.

    ``mode="research"`` runs every decision and **applies none of them**. Research
    mode exists for a human reading a novel multi-paper pathway, and its whole
    contract is that findings annotate rather than block (``export_mode.py``). A
    destructive quarantine there would delete the exact rows that mode was built
    to keep -- a genuinely new enzyme has no accession yet, so it is
    ``quarantined_unmapped_entity`` by construction -- and would hand the reviewer
    a smaller strict graph in place of the candidate they asked for. So the
    payload comes back untouched, ``ok`` is True regardless of coverage, and the
    decisions are available as review flags via :func:`quarantine_review_flags`.

    ``pathway_context`` is the Stage-0 context, and production must pass it. The
    final mapped payload that reaches this stage routinely carries no ``metadata``
    and no ``pathway_context`` of its own -- Stage 6 rebuilds rows from field
    whitelists that do not include either -- so payload-only discovery finds
    nothing and the coverage check silently degrades to the undeclared-core
    regime, where an unrelated survivor passes. See
    :func:`collect_requested_core_terms`.

    ``strict_db=False`` drops the protein-identity requirement, matching
    ``validate_required_pwml_contract``'s own switch, so a DB-less run does not
    quarantine every enzyme in the pathway.

    **A coverage shortfall is not a refusal** (D-002, PRODUCT_CONTRACT 7, both
    LOCKED). ``ok`` used to be "no reason of any kind fired", which made a
    surviving core that was merely *smaller than the request* end the run with no
    PWML at all -- the "valid pathway core suppressed because optional peripheral
    material is unresolved" that PRODUCT_CONTRACT 1 lists as an unacceptable
    terminal blocker. It now means "this graph may be frozen": the five
    structural reasons still refuse exactly as before, and a subthreshold graph
    that is structurally valid, internally connected and serializable without
    guessing is classified ``review_required`` on ``quarantine_report["release"]``
    -- exported, flagged, never counted as strict success -- with the shortfall
    recorded under ``review_reasons``. An EMPTY graph is not a shortfall and is
    still refused. Nothing here admits content or raises coverage; the threshold
    value is untouched and no argument can move it.
    """

    working: Dict[str, Any] = deepcopy(dict(payload))
    _rename_same_name_wrappers(working)
    split_omissions = _split_gene_protein_names(working)
    kind_removed, kind_removed_locations = _keep_one_kind_per_name(working)
    kind_removed.extend(_spell_references_canonically(working))
    # D-W24 3, strict only (research applies nothing and its flags stay as they were).
    admission_actor_drops: Optional[List[Dict[str, Any]]] = None
    enzyme_wrappers: List[Dict[str, Any]] = []
    if not is_research(mode):
        admission_actor_drops = []
        # D-W24 7b (L8): first, so a protein with no identity is a placeholder complex before anything else reads it.
        # strict_db only (review F4): without the DB the identity rule does not apply and the bare protein is admitted as is.
        enzyme_wrappers = (_placeholder_unidentified_enzymes(working) if strict_db else []) \
            + _wrap_bare_reaction_enzymes(working)
        if enzyme_wrappers:
            logger.info("quarantine_and_close: wrapped bare reaction enzymes (D-W24 3): %s",
                        ", ".join(row["protein"] for row in enzyme_wrappers))
    registry = _build_registry(working)
    core_terms = collect_requested_core_terms(
        working, requested_core=requested_core, pathway_context=pathway_context
    )

    # L5 review F5: admission now edits accepted reaction rows (D-W24 3 actor drops), so their originals are
    # snapshotted BEFORE it. A row admission quarantines is never edited there except for its section 3 lineage
    # entry, which its original keeps (taken after admission, as before).
    before_admission = {
        bucket: deepcopy(_safe_list(_safe_dict(working.get("processes")).get(bucket)))
        for bucket in _PROCESS_KIND_BY_BUCKET
    }
    admissions = _admit_processes(
        working,
        registry,
        strict_db=strict_db,
        core_terms=core_terms,
        confidence_floor=confidence_floor,
        forced=split_omissions,
        actor_drops=admission_actor_drops,
    )
    kind_removed.extend(admission_actor_drops or [])
    # The audit artifact keeps the row itself, not a digest: requirement 2 says
    # the original process is retained, and a reviewer restoring one needs the
    # participants back, not a summary of them.
    originals: Dict[Tuple[str, int], Any] = {}
    processes_in = _safe_dict(working.get("processes"))
    for record in admissions:
        bucket = str(record.get("bucket") or "")
        index = int(record.get("index") or 0)
        rows = (
            _safe_list(processes_in.get(bucket))
            if record.get("state") in QUARANTINE_STATES
            else before_admission.get(bucket) or []
        )
        if 0 <= index < len(rows):
            originals[(bucket, index)] = deepcopy(rows[index])

    # Which names each location bucket's own kinds declared before closure removed
    # anything, so _prune_locations can tell "own-kind entity removed" from "never
    # declared in its own kind" (ORCH-759c round 1).
    locations_own_kind_at_input = _own_kind_location_norms(working)
    iterations: List[Dict[str, Any]] = []
    all_removed_entities: List[Dict[str, Any]] = [{**row, "iteration": 0} for row in kind_removed]
    all_removed_locations: List[Dict[str, Any]] = [{**row, "iteration": 0} for row in kind_removed_locations]
    all_removed_states: List[Dict[str, Any]] = []
    converged = False
    # ORCH-773: once closure settles, a per-row omission round (see the section
    # above _freeze_candidate). ``rollback`` is the state before the first one.
    # Admission's and closure's own actor drops (D-W24 3) are not part of any per-row round, so a rollback keeps
    # every drop made before it was taken.
    actor_drop_count = len(admission_actor_drops or [])
    rollback_drop_count = actor_drop_count
    rollback: Optional[Tuple[Any, ...]] = None

    for iteration in range(1, int(max_iterations) + 1):
        referenced = _referenced_entity_norms(working, admissions)
        # F-083. A complex is recognised as surviving through name UNION synonyms,
        # the same test _prune_entities applies to the complex row itself. Resolving
        # on the primary name alone made the two disagree and DELETED BIOLOGY: a
        # complex referenced only under a synonym was kept by the pruner, was not
        # recognised here, contributed no components to keep_norms, and every
        # component protein it carries was then pruned as
        # degree_zero_after_quarantine -- the exact rows requirement 3 exists to
        # preserve, removed because the complex that carries their edge was named
        # a second way.
        #
        # The MEMBERSHIP test widens; the STORED value stays the primary-name norm,
        # because _complex_component_norms:1483 keys its lookup on it. Widening what
        # is stored would break that lookup and trade one silent deletion for
        # another.
        surviving_complex_norms = {
            _normalize(_row_name(row))
            for row in _safe_list(_safe_dict(working.get("entities")).get("protein_complexes"))
            if isinstance(row, dict) and row_is_referenced(row, referenced)
        }
        # ORCH-759c. A component names a PROTEIN: ``_component_name``, ``ir.py``
        # (``proteins_by_name``) and ``writer.py`` (``_protein_complex_members``)
        # resolve it against proteins and nothing else. So a component name keeps
        # a ``proteins`` row only; every other row survives by reference alone.
        # Applying it to every bucket kept a same-named GENE alive that no
        # surviving process reached, and _entity_type_overlaps then refused the
        # run (chlorophyll-strict: HEMA1, CAO, GUN4, PORB). That gate is unchanged.
        component_norms = _complex_component_norms(working, surviving_complex_norms)
        keep_norms = {
            bucket: (referenced | component_norms) if bucket == "proteins" else referenced
            for bucket in _GRAPH_ENTITY_BUCKETS
        }

        removed_entities = _prune_entities(working, keep_norms)
        registry = _build_registry(working)
        removed_locations = _prune_locations(working, set(registry.norms), locations_own_kind_at_input)
        closure_drops: Optional[List[Dict[str, Any]]] = None if is_research(mode) else []
        newly_quarantined = _revalidate_surviving_processes(
            working, admissions, registry, strict_db=strict_db, iteration=iteration, actor_drops=closure_drops
        )
        removed_entities.extend(closure_drops or [])
        actor_drop_count += len(closure_drops or [])
        removed_states = _prune_biological_states(working, admissions)
        # ORCH-766 / D-111 section 1. Last: it reads what every prune above left.
        # Recorded with the entity removals, the degree-zero rows' own record.
        removed_entities.extend(_prune_unreferenced_species(working, admissions, pathway_context))

        changed = bool(removed_entities or removed_locations or removed_states or newly_quarantined)
        all_removed_entities.extend(
            {**row, "iteration": iteration} for row in removed_entities
        )
        all_removed_locations.extend(
            {**row, "iteration": iteration} for row in removed_locations
        )
        all_removed_states.extend({**row, "iteration": iteration} for row in removed_states)
        iterations.append(
            {
                "iteration": iteration,
                "changed": changed,
                "removed_entities": removed_entities,
                "removed_locations": removed_locations,
                "removed_biological_states": removed_states,
                "quarantined_processes": [
                    {
                        "pointer": row.get("pointer"),
                        "name": row.get("name"),
                        "state": row.get("state"),
                        "reason": row.get("reason"),
                    }
                    for row in newly_quarantined
                ],
            }
        )
        if not changed and not is_research(mode):
            failures, blocked = _per_row_failures(working, admissions, originals, strict_db=strict_db)
            if failures and iteration < int(max_iterations):
                if rollback is None:
                    rollback = deepcopy(
                        (working, admissions, iterations, all_removed_entities,
                         all_removed_locations, all_removed_states)
                    )
                    rollback_drop_count = actor_drop_count
                omitted, removed, drops = _apply_per_row_failures(failures, working, admissions, iteration=iteration)
                actor_drop_count += drops
                changed = bool(omitted or removed)
                all_removed_entities.extend({**row, "iteration": iteration} for row in removed)
                iterations[-1]["changed"] = changed
                iterations[-1]["removed_entities"] = removed
                iterations[-1]["quarantined_processes"] = [
                    {key: row.get(key) for key in ("pointer", "name", "state", "reason")} for row in omitted
                ]
            if (blocked or (failures and not changed)) and rollback is not None:
                # The omissions did not buy a PWML: undo every round.
                (working, admissions, iterations, all_removed_entities,
                 all_removed_locations, all_removed_states) = rollback
                actor_drop_count = rollback_drop_count
                changed = False
        if not changed:
            converged = True
            break

    if not converged and rollback is not None:
        # The iteration cap ran out after an omission round: undo every round.
        (working, admissions, iterations, all_removed_entities,
         all_removed_locations, all_removed_states) = rollback
        actor_drop_count = rollback_drop_count
        converged = True

    if not converged:
        logger.warning(
            "quarantine_and_close: graph closure did not converge in %d iterations",
            int(max_iterations),
        )

    # The buckets as closure left them, taken BEFORE the compaction that
    # invalidates every admission index. Deep-copied so the compaction cannot
    # reach it, never written to after: it is the only surviving record of which
    # row each accepted record was written for.
    process_snapshot: Dict[str, Any] = deepcopy(_safe_dict(working.get("processes")))
    # F4: only for a reaction that is still drawn; one that left later keeps its actors in its original_process.
    kept_pointers = {str(r.get("pointer") or "") for r in admissions if r.get("state") in ACCEPTED_STATES}
    withheld_actors = [
        {
            "reaction": removed_from.get("process_name"),
            "pointer": removed_from.get("process"),
            "slots": removed_from.get("slots"),
            "actor": _safe_dict(row.get("detail")).get("actor", row.get("name")),
            "name": row.get("name"),
            "reason": row.get("reason"),
            "gate": _safe_dict(row.get("detail")).get("gate"),
            "decision": REACTION_ACTOR_DECISION,
        }
        for row in all_removed_entities
        for removed_from in _safe_list(_safe_dict(row.get("detail")).get("actor_removed_from"))
        if isinstance(removed_from, dict) and removed_from.get("decision") == REACTION_ACTOR_DECISION
        and removed_from.get("process") in kept_pointers
    ]
    if withheld_actors and not is_research(mode):
        # A payload quarantined again (an edit after review) keeps the records of its first pass.
        held = _safe_list(working.get(WITHHELD_REACTION_ACTORS_FIELD))
        working[WITHHELD_REACTION_ACTORS_FIELD] = held + [row for row in withheld_actors if row not in held]
    _drop_quarantined_processes(working, admissions)
    lock_accounting = _reconcile_locked_reactions(working, admissions, originals)

    # ── F-192: re-establish the compartment placeholder the sweep orphaned ────
    #
    # THE RESTORATION POINT (C-121, D-099). Here and nowhere else: the closure
    # loop has converged, ``_drop_quarantined_processes`` has run so
    # ``working["processes"]`` holds the SURVIVING processes and nothing else, and
    # the coverage check, the invariant block and the semantic pass below have not
    # read the payload yet. It is upstream of ``freeze_canonical_payload``, so
    # PRODUCT_CONTRACT 5 and merge rule 8 hold by construction -- no exporter
    # repairs biology after the canonical graph is frozen, because this is not the
    # exporter and the graph is not yet frozen.
    #
    # It could not go in ``run_quarantine_boundary``: that lives in
    # ``streamlit_app.py``, which is PROTECTED under D-097.
    #
    # WHAT IT IS NOT. Not a second sweep and not a change to the sweep: the
    # removal policy above is correct and drops exactly what it dropped before.
    # Not a relaxation of ``no_biological_states`` or
    # ``visible_entity_missing_location_state`` -- both still refuse, which is why
    # this raises no PWML count by making a gate quieter (merge rule 6). Not
    # unconditional: an unguarded re-run would perturb 40 archived legs, six of
    # them legs that export today, and the guard inside the callee is the entire
    # difference. Not biology: the placeholder admits no process and adds no
    # entity, and the five firing legs' reaction counts are identical to their
    # archived payloads.
    #
    # Nothing is recorded on ``quarantine_report`` for it, deliberately. That
    # report's ``schema_version`` bumps on every additive key by house rule, and
    # a version move is a wider blast radius than this seam owns; the effect is
    # already visible in ``resulting_payload_hash``, and the log line below names
    # it for a reader of the run log. C-074 arm A set the same precedent.
    if restore_autostates_if_required(working):
        logger.info(
            "quarantine_and_close: re-established the compartment placeholder "
            "after closure (F-192); states now %d",
            len(_safe_list(working.get("biological_states"))),
        )

    coverage = evaluate_core_coverage(
        working,
        admissions,
        requested_core=requested_core,
        pathway_context=pathway_context,
        min_core_processes=min_core_processes,
        min_core_coverage=min_core_coverage,
    )

    registry = _build_registry(working)
    overlaps = _entity_type_overlaps(working)
    degree_zero = _degree_zero_exports(working, admissions, process_snapshot=process_snapshot)
    unexportable = _unexportable_entities(working, registry, strict_db=strict_db)
    unaccounted_locks = int(lock_accounting.get("unaccounted_locked_reactions") or 0)
    invariants = {
        "entity_type_overlaps": overlaps,
        "degree_zero_exports": degree_zero,
        "unexportable_entities": unexportable,
        "unaccounted_locked_reactions": unaccounted_locks,
        "closure_converged": converged,
        "ok": not overlaps
        and not degree_zero
        and not unexportable
        and not unaccounted_locks
        and converged,
    }

    # One reason per distinct failure, never a single "quarantine failed". A run
    # refused for empty coverage and a run refused for a stranded lock need
    # different fixes, and a caller that renders only "issues: 3" tells the
    # reviewer nothing about which.
    #
    # D-002 and PRODUCT_CONTRACT 7 (both LOCKED) split these six into two kinds,
    # and this is the only place the split is drawn.
    #
    # Five of them say the graph is WRONG or UNSERIALIZABLE: a type
    # contradiction, an export with no connectivity, an entity that cannot be
    # written without inventing it, a stranded lock, a closure that never
    # settled. Every one of those still refuses, unchanged and untouched.
    #
    # The sixth says only that the surviving core is SMALLER than the request. A
    # shortfall in SIZE is not a defect in CORRECTNESS, and the locked decision
    # is that "the threshold blocks release-ready status, not PWML production" --
    # so a subthreshold but structurally valid, internally connected,
    # serializable-without-guessing graph stops being refused here and is
    # recorded as a REVIEW reason instead. Nothing is admitted to make that
    # happen: ``working``, ``admissions`` and ``coverage`` are all already final
    # above this line and no code below touches them, so the exported graph for
    # any payload is byte for byte the graph the strict rules produced. The
    # threshold value does not move and nothing here can move it.
    #
    # The one coverage reason that still REFUSES is the one that is not a
    # shortfall at all: nothing survived. An empty graph has no defensible
    # connected core to review, so it stays diagnostic_only -- exactly the
    # distinction ``release_status.py`` already draws between
    # ``COVERAGE_REASON_EMPTY`` and ``COVERAGE_REASON_BELOW_MINIMUM``. That test
    # is consumed from there (``has_surviving_core``) rather than re-derived, so
    # this seam and the classifier can never disagree about what "defensible"
    # means.
    #
    # Function-local for the same reason ``evaluate_core_coverage``'s is: this
    # module is imported by the pipeline at large and the classification
    # vocabulary is needed at this seam only.
    from t2pw.pipeline.release_status import (
        classify_release_status,
        coverage_verdict,
        semantic_verdict,
    )

    coverage_reasons = [
        f"minimum_core:{reason}" for reason in _safe_list(coverage.get("reasons"))
    ]
    structural_reasons: List[str] = []
    if overlaps:
        structural_reasons.append(f"entity_type_overlap:{len(overlaps)}")
    if degree_zero:
        structural_reasons.append(f"degree_zero_export:{len(degree_zero)}")
    if unexportable:
        structural_reasons.append(f"unexportable_entity:{len(unexportable)}")
    if unaccounted_locks:
        structural_reasons.append(f"unaccounted_locked_reactions:{unaccounted_locks}")
    if not converged:
        structural_reasons.append(f"closure_not_converged:{int(max_iterations)}")

    verdict = coverage_verdict(coverage)
    defensible_core = bool(verdict is not None and verdict.has_surviving_core)
    # ``refusal_reasons`` keeps meaning exactly what its name and its docstring
    # say -- why this REFUSED -- so ``ok`` and it stay in exact agreement. A
    # reason that no longer blocks is therefore not silently left in it: it moves
    # to ``review_reasons``, same string, same class prefix, recorded either way.
    review_reasons: List[str] = coverage_reasons if defensible_core else []
    refusal_reasons: List[str] = (
        [] if defensible_core else list(coverage_reasons)
    ) + structural_reasons
    # What the STRICT rules would have refused before D-002 was applied, in the
    # pre-D-002 order. Research mode reports exactly this and is otherwise
    # untouched by any of the above.
    would_have_refused: List[str] = coverage_reasons + structural_reasons
    # D-114 s2, orchestrator reading: any process the frozen record omits (whenever it
    # was quarantined) or any actor dropped from a kept process makes the PWML
    # review_required. Research applies nothing, so it omits nothing; and a refused
    # graph has no PWML to cap, so its review and release reasons do not move.
    omitted_processes = 0 if is_research(mode) else sum(
        1 for record in admissions if record.get("state") in QUARANTINE_STATES
    )
    omission_reason = (
        f"{OMITTED_FROM_PWML_REASON}:{omitted_processes}_processes+{actor_drop_count}_actors"
        if (omitted_processes or actor_drop_count) and not refusal_reasons
        else ""
    )
    if omission_reason:
        review_reasons = [*review_reasons, omission_reason]
    # D-W24 7b (L8): a PWML that writes an enzyme as an Unknown-backed placeholder is review_required.
    placeholders = sum(1 for row in enzyme_wrappers if row.get("decision") == PLACEHOLDER_ENZYME_DECISION)
    placeholder_reason = (
        f"{PLACEHOLDER_ENZYME_REASON}:{placeholders}" if placeholders and not refusal_reasons else ""
    )
    if placeholder_reason:
        review_reasons = [*review_reasons, placeholder_reason]

    # D-002's required record, built through C-041's factory rather than beside
    # it: the invariant ``strict_acceptance_eligible == (status ==
    # release_ready)`` lives only in that factory (FINDINGS M-8), so going
    # through it is the only way this seam cannot contradict it. ``unexportable``
    # is passed as the SERIALIZATION input rather than folded into the technical
    # gates because that is precisely what it means -- the entity cannot be
    # written without inventing it -- and it makes the recorded reason say so.
    quarantined_reason_counts: Dict[str, int] = {}
    for record in admissions:
        if record.get("state") in QUARANTINE_STATES:
            key = str(record.get("state") or "quarantined")
            quarantined_reason_counts[key] = quarantined_reason_counts.get(key, 0) + 1
    # What retrieval this seam can actually SEE. No retrieval-round counter
    # reaches here -- the gap and audit round counts live in
    # ``extraction_diagnostics`` and are never written onto the payload -- so
    # what is recorded is the retrieval provenance carried by the surviving rows,
    # and it is labelled by its source so a reader can never read it as a round
    # count.
    retrieval_rows = 0
    for _group in ("entities", "processes"):
        for _rows in _safe_dict(working.get(_group)).values():
            for _row in _safe_list(_rows):
                if isinstance(_row, dict) and _row.get("rag_provenance"):
                    retrieval_rows += 1
    unmatched = _safe_list(coverage.get("unmatched_terms"))
    expansion_blocked_parts: List[str] = []
    if unmatched:
        expansion_blocked_parts.append(
            f"{len(unmatched)} requested-core anchor(s) matched no admitted process: "
            + ", ".join(str(term) for term in unmatched[:12])
        )
    if quarantined_reason_counts:
        expansion_blocked_parts.append(
            "candidate processes withheld by strict admission ("
            + ", ".join(
                f"{state}:{count}"
                for state, count in sorted(quarantined_reason_counts.items())
            )
            + "); admitting them would require unsupported biology"
        )
    if not expansion_blocked_parts:
        expansion_blocked_parts.append(
            "no further supported content remained at the freeze seam"
        )
    # ── Semantic evaluation reaches the runtime release_status ───────────────
    # PRODUCT_CONTRACT 11: "Semantic checks must affect the runtime
    # ``release_status``. Wiring them only into benchmark denominators is
    # insufficient." Until here nothing in ``src/`` produced ``SEMANTIC_FAILED``
    # and ``semantic_evaluation`` was hardcoded, so a run could ship
    # ``release_ready`` having never been semantically evaluated at all.
    #
    # LAYERING INVERSION, authorized narrowly by D-039 section 6 and NOT to be
    # "fixed" by restructuring packages. This is the FIRST ``t2pw.pipeline`` ->
    # ``t2pw.bench`` import in the codebase (measured: zero before it) and it
    # inverts the layering ``bench/__init__.py`` declares, where bench sits above
    # every layer and may import anything. It is authorized because the semantic
    # vocabulary is needed at THIS seam only, and it is function-local for exactly
    # the reason the ``release_status`` import above it is. It is not a cycle: the
    # forward chain was traced and nothing under ``bench/`` or ``rag/`` imports
    # ``strict_quarantine``.
    from t2pw.bench.semantic_production import evaluate_production_semantics

    # PINNED DERIVATION (D-042 section 2). The request is read through
    # ``entity_admission.pathway_context_from_stage_zero`` and through nothing
    # else. This matters more than it looks: the semantic verdict is a property of
    # HOW the request is derived, not only of the payload. That factory is the
    # codebase's single-sourced derivation (``pathway_name`` /
    # ``likely_organism``|``organism``), it is already ``t2pw.pipeline`` so it
    # costs no cross-layer import, and reusing it is what stops this seam, the
    # eligibility screen and the admission gate reading the same run's request
    # three different ways. ``metadata.pathway_subject`` is NOT a legitimate
    # source -- it is a PathWhiz CATEGORY ("Metabolic"), not a pathway name, and
    # deriving anchors from it fails CHECK_ANCHORS on essentially every payload.
    # ``tests/test_semantic_release_gating.py`` locks this choice.
    from t2pw.pipeline.entity_admission import pathway_context_from_stage_zero

    requested = pathway_context_from_stage_zero(pathway_context)
    # ``working`` is the reduced strict graph and is already final here -- the same
    # object the coverage verdict above was computed from -- so the semantic
    # verdict and the coverage verdict describe one graph, never two. No
    # ``admission`` report exists at this seam (D-042 section 4), so
    # CHECK_RAG_REINTRODUCTION is structurally inapplicable and reports itself as
    # not evaluated rather than as a pass.
    semantic_report = evaluate_production_semantics(
        working,
        requested_pathway=requested.requested_pathway,
        requested_organism=requested.organism,
        mode=coerce_mode(mode),
        min_connected_reactions=min_core_processes,
    )
    # ``semantic_evaluable`` is F-053's carrier (C-056c): per gating check, whether
    # it was applicable here and, when not, the reason the check itself gave. At
    # THIS seam that is never four of four -- the comment above says why
    # CHECK_RAG_REINTRODUCTION cannot be evaluated without an admission report --
    # so the record travels rather than the shortfall staying invisible behind a
    # bare ``passed``. Nothing below branches on it.
    semantic_state, semantic_reason, semantic_failed, semantic_evaluable = semantic_verdict(
        semantic_report
    )

    # C-074 arm A (F-101). The connected-core size the semantic pass above just
    # measured on THIS graph, handed to the classifier as an input rather than
    # re-derived there: ``release_status`` is ``t2pw.pipeline`` and must not reach
    # into ``t2pw.bench`` to learn it, and this seam is the one place already
    # authorized to hold both. ``None`` means the graph carried no measurable
    # size, and an unmeasured floor never demotes.
    #
    # ``single_reaction_scope_requested`` is read from ``pathway_context`` -- the
    # REQUEST -- and from nothing else. Not from ``working``, not from ``coverage``,
    # not from any identifier of the paper.
    connected_core_reactions = largest_connected_core_reactions(semantic_report)
    single_reaction_scope = requested_scope_is_a_single_reaction(pathway_context)

    release = classify_release_status(
        coverage,
        pipeline_executed=True,
        strict_gates_passed=(
            not overlaps and not degree_zero and not unaccounted_locks and converged
        ),
        serializable_without_invention=not unexportable,
        retrieval_attempts=retrieval_rows,
        expansion_blocked_reason="; ".join(expansion_blocked_parts),
        semantic_evaluation=semantic_state,
        semantic_not_evaluated_reason=semantic_reason,
        semantic_failed_checks=semantic_failed,
        semantic_check_evaluability=semantic_evaluable,
        connected_core_reactions=connected_core_reactions,
        single_reaction_scope_requested=single_reaction_scope,
    )

    # ── Research mode: decide, then apply nothing ────────────────────────────
    # Everything above ran, so the flags are real findings against the real
    # payload. What changes here is only whether they are acted on. The reduced
    # graph is discarded and the caller gets its candidate back byte for byte;
    # refusal reasons become review flags rather than a block.
    research = is_research(mode)
    if research:
        research_flags = [
            {
                "pointer": record.get("pointer"),
                "name": record.get("name"),
                "process_kind": record.get("process_kind"),
                "state": record.get("state"),
                "reason": record.get("reason"),
                "essential_participant": record.get("essential_participant"),
                "research_mode": "review_flag",
                "effect": "annotate_only",
            }
            for record in admissions
            if record.get("state") in QUARANTINE_STATES
        ]
        working = deepcopy(dict(payload))
        all_removed_entities = []
        all_removed_locations = []
        all_removed_states = []
    else:
        research_flags = []

    counts = {state: 0 for state in ADMISSION_STATES}
    for record in admissions:
        state = str(record.get("state") or "")
        if state in counts:
            counts[state] += 1

    quarantined_records: List[Dict[str, Any]] = []
    accepted_records: List[Dict[str, Any]] = []
    for record in admissions:
        if record.get("state") in QUARANTINE_STATES:
            quarantined_records.append(
                {
                    **record,
                    "original_process": originals.get(
                        (str(record.get("bucket") or ""), int(record.get("index") or 0))
                    ),
                }
            )
        else:
            accepted_records.append(dict(record))

    decision_inputs = canonical_decision_inputs(
        mode=mode,
        strict_db=strict_db,
        requested_core=requested_core,
        pathway_context=pathway_context,
        confidence_floor=confidence_floor,
        min_core_processes=min_core_processes,
        min_core_coverage=min_core_coverage,
        max_iterations=max_iterations,
    )
    quarantine_report = {
        # 4: a coverage shortfall stopped being a refusal (D-002) and the report
        # grew ``review_reasons`` and the ``release`` classification beside the
        # ``ok`` it can no longer be read off. Additive: every schema-3 key keeps
        # its name, its type and its meaning.
        #
        # 5 (C-056b, D-039 section 5): ``release`` grew ONE key,
        # ``semantic_failed_checks`` -- a list, empty unless
        # ``semantic_evaluation == "failed"``. Additive in exactly the same sense:
        # no schema-4 key changed name, type or meaning, and ``decision_id``
        # (``decision_identifier``, hashing only ``admitted_payload_hash`` +
        # ``decision_input_hash``) does not move. The version still bumps, because
        # the house rule that produced 4 for an additive change is what lets a
        # reader trust the number at all.
        #
        # 6 (C-056c, F-053 / D-054 section 8): ``release`` grew ONE key,
        # ``semantic_check_evaluability`` -- a list of one record per gating
        # check, empty only when no evaluation ran. Additive in exactly the same
        # sense again: no schema-5 key changed name, type or meaning, and
        # ``decision_id`` does not move, because it hashes only
        # ``admitted_payload_hash`` + ``decision_input_hash`` and neither is a
        # function of this key. The bump is the house rule above applied a third
        # time: an additive change still bumps, or the number stops meaning
        # anything. What it buys: ``semantic_evaluation: "passed"`` on this
        # report could not previously be told apart from a four-of-four pass,
        # and here it is never four of four.
        #
        # 7 (L5, D-W24 3, review F7): ONE key, ``enzyme_wrappers`` -- a list, empty unless the
        # quarantine wrapped a bare-protein reaction enzyme. Additive as 4-6 were.
        "schema_version": 7,
        "enzyme_wrappers": enzyme_wrappers,
        "stage": "pre_export_strict_quarantine",
        "strict_db": bool(strict_db),
        "export_mode": coerce_mode(mode),
        "policy_version": QUARANTINE_POLICY_VERSION,
        # The payload this decision was made ABOUT, not the one it produced.
        # Reuse is gated on the caller's current payload hashing to the RESULTING
        # hash and on the inputs below hashing to decision_input_hash; see
        # decision_matches for why one decision per payload version *under one set
        # of rules*, and not one per session, is the invariant.
        "admitted_payload_hash": admitted_payload_hash(payload),
        "resulting_payload_hash": admitted_payload_hash(working),
        # Every control that can change this verdict, and its fingerprint. Both
        # are on the report: the hash is what reuse compares, the expansion is
        # what tells a reviewer *which* control moved when reuse is refused.
        "decision_inputs": decision_inputs,
        "decision_input_hash": payload_hash(decision_inputs),
        # Research mode annotates and never blocks, so the run continues; the
        # refusal reasons stay recorded below as flags rather than as a verdict.
        "ok": True if research else not refusal_reasons,
        "counts": counts,
        "admissions": [dict(record) for record in admissions],
        "quarantined": quarantined_records,
        "accepted": accepted_records,
        "strict_invariants": invariants,
        "refusal_reasons": [] if research else refusal_reasons,
        # Recorded, never blocking. Empty in research mode for the same reason
        # ``refusal_reasons`` is: research applies nothing, and its findings live
        # under ``research_mode`` where they cannot be read as a verdict.
        "review_reasons": [] if research else review_reasons,
        # The D-002 classification, so no consumer has to re-derive "is there
        # anything releasable?" from ``ok``, from an exit status or from a
        # filename. ``ok`` says whether the graph may be frozen; this says what
        # the run IS -- and ``strict_acceptance_eligible`` is False for every
        # review_required run, so a below-threshold export can never be counted
        # as strict success (TRAP-1 / PRODUCT_CONTRACT 13).
        "release": {
            **_cap_release_for_omissions(_cap_release_for_omissions(release.to_dict(), omission_reason),
                                         placeholder_reason),
            # Research decides and applies nothing, so there this is a FINDING,
            # exactly like ``research_mode.would_have_refused`` -- not a verdict
            # anything acted on.
            "applied": not research,
            "review_reasons": list(review_reasons),
            # Named by its source. This is NOT a retrieval-round counter; see
            # where it is computed.
            "retrieval_attempts_source": "surviving_rows_carrying_rag_provenance",
        },
        "locked_reactions": lock_accounting,
        "coverage": coverage,
        "closure": {
            "iterations": len(iterations),
            "converged": converged,
            "max_iterations": int(max_iterations),
        },
    }
    quarantine_report["decision_id"] = decision_identifier(quarantine_report)
    if research:
        quarantine_report["research_mode"] = {
            "note": RESEARCH_DIAGNOSTIC_NOTE,
            "applied": False,
            "review_flags": research_flags,
            "would_have_quarantined": len(research_flags),
            # The pre-D-002 strict list, in the pre-D-002 order. Research mode's
            # observable contract is unchanged by this card: it reports what the
            # strict rules would have refused, including the coverage shortfall
            # that no longer refuses a strict run.
            "would_have_refused": would_have_refused,
        }

    removed_entity_report = {
        # 2 (ORCH-773): a row removed by per-row omission carries ``detail``
        # (which gate, and any D-113 actor removal). Additive.
        "schema_version": 2,
        "stage": "pre_export_strict_quarantine",
        "removed_entities": all_removed_entities,
        "removed_locations": all_removed_locations,
        "removed_biological_states": all_removed_states,
        "counts": {
            "entities": len(all_removed_entities),
            "locations": len(all_removed_locations),
            "biological_states": len(all_removed_states),
        },
    }

    closure_report = {
        "schema_version": 1,
        "stage": "pre_export_strict_quarantine",
        "converged": converged,
        "stable_after": len(iterations) if converged else None,
        "iteration_count": len(iterations),
        "max_iterations": int(max_iterations),
        "iterations": iterations,
    }

    return StrictQuarantineResult(
        payload=working,
        quarantine_report=quarantine_report,
        removed_entity_report=removed_entity_report,
        closure_report=closure_report,
        coverage=coverage,
    )


def quarantine_review_flags(report: Any) -> List[Dict[str, Any]]:
    """Research-mode review flags from a report, or ``[]`` for a strict one."""

    if not isinstance(report, Mapping):
        return []
    return [
        dict(flag)
        for flag in _safe_list(_safe_dict(report.get("research_mode")).get("review_flags"))
        if isinstance(flag, dict)
    ]


def write_quarantine_artifacts(
    result: StrictQuarantineResult,
    out_dir: Path | str,
) -> Dict[str, str]:
    """Persist the artifact set; return ``name -> path`` for the four named ones.

    All four are always written, including when nothing was quarantined: an
    absent ``quarantine_report.json`` is indistinguishable from a run that never
    reached this stage, and "nothing was dropped" is the answer a reviewer most
    often needs recorded.

    A pre-existing set is not overwritten but **archived** first, into
    ``quarantine_history/<decision id>/``. There is one decision per payload
    version *per set of rules* and a session can legitimately produce several --
    the boundary's, then one after refinement edits the graph, then one after
    grounding rewrites identifiers -- and each is the only record of why that
    version was admitted. Overwriting would leave the artifacts describing the
    last payload while the reviewer is still asking about the one they approved.

    Keyed on the full decision identifier, not on ``admitted_payload_hash`` alone.
    A strict and a research decision over the *same* payload share that hash and
    reach opposite conclusions, so a payload-keyed archive would file the second
    on top of the first and lose the one that said "this would not export".
    """

    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    payloads = {
        QUARANTINE_REPORT_FILENAME: result.quarantine_report,
        REMOVED_ENTITY_REPORT_FILENAME: result.removed_entity_report,
        CLOSURE_REPORT_FILENAME: result.closure_report,
        COVERAGE_REPORT_FILENAME: result.coverage,
        # FIFTH -- same function, same loop, same archive block, so "verdict
        # written, diagnostics absent" is UNREACHABLE (D-088 clauses 6/7/8).
        COVERAGE_DIAGNOSTICS_FILENAME: _d088_diagnostics_document(result.coverage),
    }

    existing = directory / QUARANTINE_REPORT_FILENAME
    if existing.exists():
        try:
            prior = json.loads(existing.read_text(encoding="utf-8"))
        except (OSError, ValueError):  # pragma: no cover - unreadable prior report
            prior = {}
        prior_id = decision_identifier(_safe_dict(prior))
        new_id = decision_identifier(result.quarantine_report)
        if prior_id and prior_id != new_id:
            archive = directory / QUARANTINE_HISTORY_DIRNAME / prior_id.replace(":", "_")
            archive.mkdir(parents=True, exist_ok=True)
            for filename in payloads:
                source = directory / filename
                if source.exists():
                    (archive / filename).write_text(
                        source.read_text(encoding="utf-8"), encoding="utf-8"
                    )

    written: Dict[str, str] = {}
    for filename, document in payloads.items():
        path = directory / filename
        path.write_text(
            json.dumps(document, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        # The RETURNED map stays the four-name set two unowned pinned consumers
        # assert by equality; the diagnostics are a record on disk, not a member.
        if filename != COVERAGE_DIAGNOSTICS_FILENAME:
            written[filename] = str(path)
    return written


def clear_quarantine_artifacts(out_dir: Path | str) -> List[str]:
    """Delete the current artifact set. Returns the paths removed.

    Called when a new pipeline run starts. A stale ``quarantine_report.json`` on
    disk outlives the session that wrote it, so a run that dies before reaching
    the boundary would otherwise display -- and a careless caller could export
    under -- the previous run's decision about a completely different pathway.
    History under ``quarantine_history/`` is left alone; that is the archive.
    """

    directory = Path(out_dir)
    removed: List[str] = []
    for filename in (
        QUARANTINE_REPORT_FILENAME,
        REMOVED_ENTITY_REPORT_FILENAME,
        CLOSURE_REPORT_FILENAME,
        COVERAGE_REPORT_FILENAME,
    ):
        path = directory / filename
        if path.exists():
            path.unlink()
            removed.append(str(path))
    return removed
