"""F3 core-A: the source router's frame. Three stages of the OQ-02 seam, one writer, one gap record, one gate. Offline, no model call.

What is built here (brief ``docs/output_quality/briefs/F3-source-router.md`` v2 plus Opus review 2, C1 / C2 / C9):

* the GAP RECORD ``{id, kind, element, step, why, state, tries}`` and a finder for all six kinds (no lookup: those are core-B): ``missing_id`` (incl.
  the PathBank Unknown wrapper and "no ChEBI, has <db>"), ``missing_participant`` (Rhea-judged steps), ``missing_step`` (disconnected parts of the step
  graph, plus ``open_ends``), ``missing_place_or_transport`` (OQ-42's ``find_gaps``, run time), ``missing_direction`` (listed only) and
  ``unsourced_element`` (F2's ``db_sources``, run time). A finder whose branch is absent is recorded in ``kinds_not_built``, never as "nothing found";
* the LOOKUP STATUS list: a lookup ends in ``found``, ``searched_nothing`` or ``not_checked`` (with a reason), never a blur of the last two;
* the GATE (``ctx["_source_router"]``): lookups run only with a fetcher and a non-zero ``T2PW_FINAL_PAYLOAD_BUDGET_S``; per-gap and per-source request
  caps, a host that errors three times in a row stops being asked, "searched nothing" only after a known-good query to that host answered;
* ``write``: the ONLY door into the payload. It raises without a source (a database name and accession, a quote verified in a given text with its
  PMID or file, or a rule name; a model's guess is never one). Carriers (review 2, C2): ``source_route`` only on a row the router created or labelled
  as added; an id put on a paper's row goes in ``router_ids``; a conflict in ``source_conflicts``; a participant added to a stated step in
  ``router_added``; a paper row a record matched gets ``corroborated_by``. Nothing but a created row changes ``provenance``;
* ``sources_of(row)``: the one definition of "what sources stand behind this row" that F2 reads; ``ADDED_MARKERS`` / ``MARKER_ACTION``: what the
  PWML copy (row 8) does per marker;
* the three stage registrations (``install_stages``), run-time detection of the stages of the other OQ branches, ``T2PW_SOURCE_ROUTER`` (OFF),
  report mode with an idempotent, merging report (C1), tier labels for what OQ-40 and OQ-42 added, and the restore of the report after a refusing
  pre-freeze resolver (``rolled_back_section``).

Not here (core-B / outer): UniProt, KEGG, Reactome and PathBank lookups, bridges, transports, tiers 4 and 5 rules, the label readers, the default flip.
This module imports no OQ-18 / 41 / 42 / 50 / F1 / F2 code at load; ``find_gaps`` is imported at run time and its absence is recorded.
"""
from __future__ import annotations

import copy
import datetime
import hashlib
import importlib.util
import os
import re
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

from t2pw.pipeline import entity_identity as EI
from t2pw.pipeline import lineage as LIN
from t2pw.service import final_payload as FP

SWITCH = "T2PW_SOURCE_ROUTER"            # OFF in code. The flip is its own commit, after row 8 (brief section 9, review C9)
MODE_SWITCH = "T2PW_SOURCE_ROUTER_MODE"  # "report" (default) | "add"; core-A has no lookup, so "add" behaves as "report" and says so
STAGE_IDS, STAGE_FILL, STAGE_REPORT = "source_router_ids", "source_router_fill", "source_router_report"
ROUTER_STAGES = (STAGE_IDS, STAGE_FILL, STAGE_REPORT)
SECTION_KEY = "source_router"
CTX_KEY = "_source_router"
SCHEMA = 1

TIER_NAMES = {1: "user_input", 2: "local_data", 3: "online_database", 4: "searched_paper", 5: "named_rule"}
PROVENANCE_OF_TIER = {1: "literature", 2: "db", 3: "db", 4: "literature", 5: "inferred"}  # what the two writers read; "literature" is added to the readers by outer
SOURCE_TIER = {"rhea": 3, "chebi": 3, "uniprot": 3, "kegg": 3, "reactome": 3, "go": 3, "hmdb": 3, "pubchem": 3, "pathbank": 2, "user": 1}
NOT_A_SOURCE = {"", "llm", "model", "gpt", "claude", "guess", "inferred", "inference", "unknown", "none", "null", "paper", "default"}
MIN_QUOTE = 20  # = vision.extend.literature.MIN_QUOTE

# one lookup ends in exactly one of these
FOUND, SEARCHED_NOTHING, NOT_CHECKED = "found", "searched_nothing", "not_checked"
STATUSES = (FOUND, SEARCHED_NOTHING, NOT_CHECKED)
NOT_CHECKED_REASONS = ("offline", "no_fetcher", "source_down", "budget_spent", "partial", "cap_reached", "circuit_open", "organism_not_in_source",
                       "organism_unknown", "source_not_built", "source_unreliable", "no_user_texts", "no_query_possible")

# caps (brief section 5)
CAP_REQUESTS_PER_GAP = 8
CAP_REQUESTS_PER_SOURCE_PER_GAP = 4
CAP_FITTING_RECORDS = 6
CAP_CONSIDERED_RECORDS = 8
HOST_ERRORS_STOP = 3
V4_SECONDS = 120.0   # each V4 source gets its own limit of this (review 2, should-fix 6)

KINDS = ("missing_id", "missing_participant", "missing_step", "missing_place_or_transport", "missing_direction", "unsourced_element")

# carriers (review 2, C2): the marker and what row 8 (the PWML copy) does with it
ADDED_MARKERS = ("source_route", "router_added", "db_added", "completion.participants[added]", "inferred_transport", "corroborated_by",
                 "router_ids", "source_conflicts")
MARKER_ACTION = {"source_route": "drop_row", "db_added": "drop_row", "inferred_transport": "drop_row",
                 "router_added": "drop_listed_participants", "completion.participants[added]": "drop_listed_participants",
                 "router_ids": "clear_listed_ids", "corroborated_by": "leave", "source_conflicts": "leave"}

_REASONS_SEARCHED = {"no_fitting_record", "no_candidate_record", "several_fitting_records", "enzymes_disagree", "no_main_participant_on_a_side"}
_UNSEARCHED_RHEA = {"direction_not_evidenced", "spontaneous_reaction"}   # a step whose direction nothing backs gets no chemistry from any source
_PLACEHOLDER_IDS = {"", "unknown", "none", "null", "n/a", "na", "unmapped", "unresolved", "nan", "-"}
_COMPOUND_ID_FIELDS = ("chebi_id", "kegg_id", "hmdb_id", "pubchem_cid", "cas", "drugbank_id")
_MAPPED_ALIASES = {"chebi": "chebi_id", "kegg": "kegg_id", "hmdb": "hmdb_id", "pubchem": "pubchem_cid", "pubchem_id": "pubchem_cid", "cas": "cas",
                   "drugbank": "drugbank_id", "drugbank_id": "drugbank_id"}
_RULE_NAME = re.compile(r"^[a-z][a-z0-9_]*$")


class SourceError(ValueError):
    """``write`` was given no usable source (or a model's guess in its place)."""


class WriteRefused(ValueError):
    """``write`` was given a source but the write would break a rule (a duplicate, a filled slot, a step that already has its one source)."""


# ---- switches -------------------------------------------------------------------------------------------------------------------

def enabled() -> bool:
    return os.environ.get(SWITCH, "").strip().casefold() in ("1", "true", "yes", "on")


def mode() -> str:
    return "add" if os.environ.get(MODE_SWITCH, "").strip().casefold() == "add" else "report"


def _off_report() -> Dict[str, Any]:
    return {"skipped": "switch_off", "switch": SWITCH}


# ---- small helpers --------------------------------------------------------------------------------------------------------------

def _d(v: Any) -> Dict[str, Any]:
    return v if isinstance(v, dict) else {}


def _l(v: Any) -> List[Any]:
    return v if isinstance(v, list) else []


def _s(v: Any) -> str:
    return re.sub(r"\s+", " ", str(v if v is not None else "")).strip()


def _key(v: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", _s(v).casefold())


def _real(v: Any) -> bool:
    return bool(_s(v)) and _s(v).casefold() not in _PLACEHOLDER_IDS


def _rows(payload: Dict[str, Any], section: str) -> List[Dict[str, Any]]:
    return [r for r in _l(_d(payload.get("entities")).get(section)) if isinstance(r, dict)]


def _reactions(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [r for r in _l(_d(payload.get("processes")).get("reactions")) if isinstance(r, dict)]


def _transports(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [r for r in _l(_d(payload.get("processes")).get("transports")) if isinstance(r, dict)]


def compound_ids(row: Dict[str, Any]) -> Dict[str, str]:
    """{field: id} of every real compound id on the row (own fields and ``mapped_ids``)."""
    out = {f: _s(row.get(f)) for f in _COMPOUND_ID_FIELDS if _real(row.get(f))}
    for k, v in _d(row.get("mapped_ids")).items():
        f = _MAPPED_ALIASES.get(str(k).casefold())
        if f and f not in out and _real(v):
            out[f] = _s(v)
    return out


def protein_id(row: Dict[str, Any]) -> str:
    """A real UniProt / DrugBank id of a protein or one component, else "" (the PathBank Unknown sentinel is not one)."""
    ident = EI.protein_external_identity(row)
    return ident if _real(ident) else ""


# ---- the gap record -------------------------------------------------------------------------------------------------------------

def gap_id(kind: str, element: Any, step: Any = "", variant: str = "") -> str:
    """Stable across passes: the kind, the element and the step by name (no index); ``variant`` only where one element has two gaps of one kind."""
    return f"{kind}|{_key(element)}|{_key(step)}" + (f"|{variant}" if variant else "")


def make_gap(kind: str, element: Any, why: str, step: Any = "", variant: str = "", **extra: Any) -> Dict[str, Any]:
    if kind not in KINDS:
        raise ValueError(f"unknown gap kind {kind!r}")
    g: Dict[str, Any] = {"id": gap_id(kind, element, step, variant), "kind": kind, "element": _s(element), "step": _s(step), "why": why, "state": "open", "tries": []}
    g.update(extra)
    return g


def make_try(tier: int, source: str, status: str, reason: str = "", query: str = "") -> Dict[str, Any]:
    """One lookup outcome. ``not_checked`` needs a reason from ``NOT_CHECKED_REASONS``; ``found`` / ``searched_nothing`` may carry one as a note."""
    if status not in STATUSES:
        raise ValueError(f"unknown lookup status {status!r}")
    if status == NOT_CHECKED and reason not in NOT_CHECKED_REASONS:
        raise ValueError(f"not_checked needs a reason from {NOT_CHECKED_REASONS}, got {reason!r}")
    if tier not in TIER_NAMES:
        raise ValueError(f"unknown router tier {tier!r}")
    return {"tier": tier, "source": source, "status": status, "reason": reason, "query": query[:160]}


def gap_status(gap: Dict[str, Any]) -> str:
    """Readable state of a gap: closed / open_partly_not_checked / open_nothing_found / open_not_looked. Any ``not_checked`` try with no ``found`` is
    "partly not checked", never "nothing found"."""
    if gap.get("state") in ("closed", "rolled_back"):
        return str(gap["state"])
    tries = _l(gap.get("tries"))
    if any(t.get("status") == FOUND for t in tries):
        return "closed"
    if any(t.get("status") == NOT_CHECKED for t in tries):
        return "open_partly_not_checked"
    return "open_nothing_found" if tries else "open_not_looked"


# ---- the gate -------------------------------------------------------------------------------------------------------------------

class Gate:
    """Lookup permission and caps for one pass of the stages (``ctx["_source_router"]``). Builds no fetcher of its own: it only reads ``ctx["fetcher"]``
    and the offline switch. ``ctx["offline"]`` means "no model call" and is not read here."""

    def __init__(self, ctx: Optional[Dict[str, Any]] = None) -> None:
        ctx = ctx if isinstance(ctx, dict) else {}
        self.fetcher = ctx.get("fetcher")
        self.budget0 = FP._env_budget() == 0
        self.per_gap: Dict[str, int] = {}
        self.per_source: Dict[Tuple[str, str], int] = {}
        self.host_errors: Dict[str, int] = {}
        self.canary: Dict[str, bool] = {}

    @property
    def closed_reason(self) -> Optional[str]:
        """Why no lookup may run now (a ``NOT_CHECKED_REASONS`` word), or None."""
        if self.budget0:
            return "offline"
        if self.fetcher is None:
            return "no_fetcher"
        if getattr(self.fetcher, "circuit_open", False):
            return "circuit_open"
        if getattr(self.fetcher, "exhausted", False):
            return "budget_spent"
        return None

    def ask(self, gap: str, source: str, host: str = "") -> Optional[str]:
        """None and one request counted when the lookup may run; else the ``not_checked`` reason."""
        why = self.closed_reason
        if why:
            return why
        if host and self.host_errors.get(host, 0) >= HOST_ERRORS_STOP:
            return "source_down"
        if self.per_gap.get(gap, 0) >= CAP_REQUESTS_PER_GAP or self.per_source.get((gap, source), 0) >= CAP_REQUESTS_PER_SOURCE_PER_GAP:
            return "cap_reached"
        self.per_gap[gap] = self.per_gap.get(gap, 0) + 1
        self.per_source[(gap, source)] = self.per_source.get((gap, source), 0) + 1
        return None

    def note_error(self, host: str) -> None:
        self.host_errors[host] = self.host_errors.get(host, 0) + 1

    def note_ok(self, host: str) -> None:
        self.host_errors[host] = 0

    def note_canary(self, host: str, ok: bool) -> None:
        self.canary[host] = bool(ok)

    def empty_answer(self, host: str) -> Tuple[str, str]:
        """The status of an empty answer / 404: "searched nothing" only when a known-good query to the same host answered in this run."""
        return (SEARCHED_NOTHING, "") if self.canary.get(host) else (NOT_CHECKED, "source_down")

    def v4_seconds(self, state: Any = None) -> float:
        """Deadline of one V4 source: ``min(120 s, job deadline - margin)``; 0 (already spent: cache only) when the gate is closed."""
        if self.closed_reason:
            return 0.0
        left = V4_SECONDS
        dl = _d(state).get(FP.DEADLINE_STATE_KEY) if hasattr(state, "get") else None
        if isinstance(dl, (int, float)) and not isinstance(dl, bool):
            left = min(left, dl - time.time() - FP.DEADLINE_MARGIN_S)
        return max(0.0, left)


def get_gate(ctx: Optional[Dict[str, Any]], *, fresh: bool = False) -> Gate:
    if not isinstance(ctx, dict):
        return Gate(None)
    if fresh or not isinstance(ctx.get(CTX_KEY), Gate):
        ctx[CTX_KEY] = Gate(ctx)
    return ctx[CTX_KEY]


# ---- the writer -----------------------------------------------------------------------------------------------------------------

def _quote_span(quote: str, text: str) -> Optional[str]:
    from t2pw.vision.extend import literature as LIT  # the one matcher until F1's lands; lazy, the router imports no vision code at load
    return LIT.source_span(quote, text)


def _route(tier: int, source: str, accession: str, gap: Optional[str], checks: Optional[Dict[str, Any]], retrieved: str, rule: str, quote: str,
           pmid: str, file: str, text: Optional[str]) -> Dict[str, Any]:
    """Validate the source and build ``source_route``. Raises ``SourceError``."""
    if tier not in TIER_NAMES:
        raise SourceError(f"tier must be 1 to 5, got {tier!r}")
    source, accession, rule, quote = _s(source), _s(accession), _s(rule), _s(quote)
    pmid, file = _s(pmid), _s(file)
    route: Dict[str, Any] = {"tier": tier, "tier_name": TIER_NAMES[tier], "gap": gap, "retrieved": retrieved,
                             "checks": {"organism": "not_checked", "cross_check": "not_checked", "not_duplicate": "not_checked", **(checks or {})}}
    if tier == 5:
        if not _RULE_NAME.match(rule):
            raise SourceError("tier 5 needs a rule name (lower-case words with underscores)")
        route.update(source="rule", accession=f"rule:{rule}", rule=rule)
    elif quote:
        if tier not in (1, 4):
            raise SourceError("a paper quote is a source for tier 1 or 4 only")
        if not (pmid or file):
            raise SourceError("a quote needs its PMID or file name")
        if not isinstance(text, str) or not text.strip():
            raise SourceError("a quote is a source only when it is found in the text it is said to come from: no text given")
        span = _quote_span(quote, text)
        if span is None:
            raise SourceError("the quote is not a verbatim substring of the given text (or is shorter than %d characters)" % MIN_QUOTE)
        route.update(source="paper", accession=pmid or file, quote_sha256=hashlib.sha256(span.encode("utf-8")).hexdigest(), quote_verified=True)
        route["pmid" if pmid else "file"] = pmid or file
    else:
        if tier not in (1, 2, 3):
            raise SourceError("tier 4 needs a verified quote with its PMID or file name")
        if source.casefold() in NOT_A_SOURCE or not accession:
            raise SourceError(f"a source is a database name and an accession; got {source!r} / {accession!r}")
        route.update(source=source.casefold(), accession=accession)
    return route


def _lineage_entry(route: Dict[str, Any], reason: str) -> Dict[str, Any]:
    if route.get("rule"):
        origin, support, src = "inferred", "derived", LIN.LineageSource(source_id=route["accession"], source_type="named_rule", locator=str(route.get("gap") or ""))
    elif route["source"] == "paper":
        origin, support = "rag_literature", "direct"
        src = LIN.LineageSource(source_id=route["accession"], source_type="pmid" if route.get("pmid") else "user_file", locator="quote_sha256:" + route["quote_sha256"])
    else:
        origin, support = "database_grounded", "direct"
        src = LIN.LineageSource(source_id=route["accession"], source_type=route["source"], locator=str(route.get("gap") or ""))
    return LIN.LineageEntry(stage="gap_resolution", origin=origin, support=support, paper_explicit="not_explicit", reason=reason, review_required=False,
                            sources=(src,)).as_dict()


def _add_lineage(row: Dict[str, Any], route: Dict[str, Any], reason: str) -> None:
    LIN.record(row, _lineage_entry(route, reason))


def _public(route: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in route.items() if k in ("tier", "source", "accession", "rule", "pmid", "file", "quote_sha256")}


def _same(a: Any, b: Any) -> bool:
    return _key(a) == _key(b) and bool(_key(a))


def write(payload: Dict[str, Any], target: Dict[str, Any], *, mode: str, tier: int, source: str = "", accession: str = "", gap: Optional[str] = None,
          checks: Optional[Dict[str, Any]] = None, retrieved: Optional[str] = None, rule: str = "", quote: str = "", pmid: str = "", file: str = "",
          text: Optional[str] = None) -> bool:
    """The only door into the payload. Returns True when the payload changed (False: the same thing was already written). Raises ``SourceError`` without
    a usable source and ``WriteRefused`` when the write itself is not allowed. ``target["op"]``:

    * ``new_row`` (``list``: an ``entities`` section, ``row``) / ``new_reaction`` / ``new_transport`` (``row``): a row the router creates (mode "added");
      it gets ``tier``, ``provenance`` (by tier), ``source_route`` and a lineage entry.
    * ``participant`` (``reaction``, ``side``, ``name``, optional ``chebi_id``, ``coefficient``): a molecule added to a step the paper stated (mode "added"):
      one ``router_added`` entry with its own source; the name joins ``inputs`` / ``outputs``. Never on a step that already has a Rhea completion.
    * ``id`` (``row``, ``field``, ``value``): an id on an existing row whose slot is empty (mode "added"): ``router_ids``; ``provenance`` is not touched.
    * ``corroborate`` (``row``): a record matched a paper row (mode "corroborated"): ``corroborated_by`` and a lineage entry, no new row.
    * ``conflict`` (``row``, ``conflict`` = {field, paper_value, db_value, ...}): a record disagrees (mode "corroborated"): ``source_conflicts``; the paper's
      value stays.
    * ``label`` (``row``): tier label for something another stage already added and sourced (OQ-40 / OQ-42): ``tier`` and ``source_route`` only.
    """
    if mode not in ("added", "corroborated"):
        raise ValueError(f"mode must be 'added' or 'corroborated', got {mode!r}")
    op = target.get("op")
    wants = "corroborated" if op in ("corroborate", "conflict") else "added"
    if op not in ("new_row", "new_reaction", "new_transport", "participant", "id", "corroborate", "conflict", "label") or mode != wants:
        raise ValueError(f"op {op!r} cannot be written in mode {mode!r}")
    when = retrieved or datetime.date.today().isoformat()
    route = _route(tier, source, accession, gap, checks, when, rule, quote, pmid, file, text)
    why = f"{route['source']} {route['accession']} fills gap {gap}" if gap else f"{route['source']} {route['accession']}"
    if op in ("new_row", "new_reaction", "new_transport"):
        row = target["row"]
        if not isinstance(row, dict) or not _s(row.get("name")):
            raise WriteRefused("a new row needs a name")
        pool = _pool(payload, op, target.get("list"))
        if any(_same(r.get("name"), row["name"]) for r in pool if isinstance(r, dict)):
            raise WriteRefused(f"a row named {row['name']!r} already exists: reuse it, never add twice")
        row = copy.deepcopy(row)
        row.update(tier=tier, provenance=PROVENANCE_OF_TIER[tier], source_route=route)
        _add_lineage(row, route, why)
        pool.append(row)
        return True
    row = target.get("row")
    if op == "participant":
        rx = target["reaction"]
        comp = _d(rx.get("completion"))
        if comp.get("source") in ("rhea", "rhea_generic"):
            raise WriteRefused("the step already has an anchored Rhea completion: one source per step")
        side, name = target["side"], _s(target["name"])
        if side not in ("input", "output") or not name:
            raise WriteRefused("a participant needs a side (input / output) and a name")
        names = rx.setdefault("inputs" if side == "input" else "outputs", [])
        if any(_same(n, name) for n in names):
            if any(_same(e.get("name"), name) and e.get("side") == side for e in _l(rx.get("router_added"))):
                return False
            raise WriteRefused(f"{name!r} is already a stated participant of the step: reused, never added twice")
        names.append(name)
        entry = {"side": side, "slot": len(names) - 1, "name": name, "name_at_anchoring": name, "chebi_id": target.get("chebi_id"), "tier": tier,
                 **_public(route)}
        if target.get("coefficient") is not None:
            entry["coefficient"] = target["coefficient"]
        rx.setdefault("router_added", []).append(entry)
        return True
    if not isinstance(row, dict):
        raise WriteRefused("this write needs the row it is about")
    if op == "id":
        f, v = target["field"], _s(target["value"])
        if any(e.get("field") == f and _s(e.get("value")) == v for e in _l(row.get("router_ids"))):
            return False  # the same write again
        if not v or _real(row.get(f)):
            raise WriteRefused(f"{f} is already filled or the value is empty: an id never overwrites")
        row[f] = v
        row.setdefault("router_ids", []).append({"field": f, "value": v, "tier": tier, "checks": route["checks"], "retrieved": when, **_public(route)})
        _add_lineage(row, route, why)
        return True
    if op == "corroborate":
        if any(e.get("source") == route["source"] and e.get("accession") == route["accession"] for e in _l(row.get("corroborated_by"))):
            return False
        row.setdefault("corroborated_by", []).append(_public(route))
        _add_lineage(row, route, why)
        return True
    if op == "conflict":
        c = dict(_d(target.get("conflict")))
        if not c.get("field"):
            raise WriteRefused("a conflict names the field")
        c.update(kept="paper", tier=tier, db_source=route["source"], db_accession=route["accession"])
        if any(e.get("field") == c["field"] and e.get("db_value") == c.get("db_value") and e.get("db_accession") == c["db_accession"] for e in _l(row.get("source_conflicts"))):
            return False
        row.setdefault("source_conflicts", []).append(c)
        row["source_conflict"] = True
        return True
    # label
    if "source_route" in row:
        return False
    row["tier"], row["source_route"] = tier, route
    return True


def _pool(payload: Dict[str, Any], op: str, section: Optional[str]) -> List[Any]:
    if op == "new_row":
        if not section:
            raise WriteRefused("a new entity row needs its entities section")
        return payload.setdefault("entities", {}).setdefault(section, [])
    return payload.setdefault("processes", {}).setdefault("reactions" if op == "new_reaction" else "transports", [])


# ---- what stands behind a row ---------------------------------------------------------------------------------------------------

def _src(entry: Dict[str, Any], scope: str, via: str, **extra: Any) -> Dict[str, Any]:
    """One source dict in the shape F2 counts: ``{type, db | rule | quote, id, tier, verified, via}`` plus ``scope`` (row / participant / id)."""
    tier = int(entry.get("tier") or 0)
    if entry.get("rule"):
        d: Dict[str, Any] = {"type": "rule", "rule": entry["rule"], "tier": 5, "verified": True, "via": via}
    elif entry.get("source") == "paper":
        d = {"type": "quote", "id": entry.get("pmid") or entry.get("file") or entry.get("accession"), "quote_sha256": entry.get("quote_sha256"), "tier": tier,
             "verified": bool(entry.get("quote_verified", True)), "via": via}
    else:
        d = {"type": "db", "db": entry.get("source"), "id": entry.get("accession"), "tier": tier, "verified": True, "via": via}
    d.update(scope=scope, **extra)
    return d


def sources_of(row: Any) -> List[Dict[str, Any]]:
    """Every source the router put behind ``row``: ``source_route`` (the row), ``corroborated_by`` (the row), ``router_ids`` (one id), ``router_added``
    (one participant: ``scope == "participant"``, it does not source the step). An empty list for a row the router did not touch."""
    if not isinstance(row, dict):
        return []
    out: List[Dict[str, Any]] = []
    sr = row.get("source_route")
    if isinstance(sr, dict) and sr.get("source"):
        out.append(_src(dict(sr, tier=sr.get("tier") or row.get("tier")), "row", "source_route"))
    out += [_src(e, "row", "corroborated_by") for e in _l(row.get("corroborated_by")) if isinstance(e, dict) and e.get("source")]
    out += [_src(e, "id", "router_ids", field=e.get("field")) for e in _l(row.get("router_ids")) if isinstance(e, dict) and e.get("source")]
    out += [_src(e, "participant", "router_added", participant=e.get("name")) for e in _l(row.get("router_added")) if isinstance(e, dict) and e.get("source")]
    return out


def markers_of(row: Any) -> List[str]:
    """The ``ADDED_MARKERS`` a row carries (for the PWML copy and the tests)."""
    if not isinstance(row, dict):
        return []
    found = [m for m in ADDED_MARKERS if "." not in m and row.get(m)]
    if any(isinstance(p, dict) and p.get("added") for p in _l(_d(row.get("completion")).get("participants"))):
        found.append("completion.participants[added]")
    return found


# ---- the finder -----------------------------------------------------------------------------------------------------------------

def _dedupe(gaps: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen: Dict[str, Dict[str, Any]] = {}
    for g in gaps:
        seen.setdefault(g["id"], g)
    return list(seen.values())


def find_missing_ids(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """A compound with none of ChEBI / KEGG / HMDB / PubChem (nor CAS / DrugBank), a protein with no real UniProt or DrugBank id,
    and a complex with a component that has none (the generated PathBank "Unknown" wrapper: review 2, C5). A compound with another id but no ChEBI is
    listed (``why`` "no_chebi_has_other_id", ``listed_only``: the fill skips it, a ChEBI exact-name lookup would repeat nothing)."""
    gaps: List[Dict[str, Any]] = []
    for c in _rows(payload, "compounds"):
        name = c.get("name")
        if not _s(name) or c.get("no_database_id"):
            continue
        ids = compound_ids(c)
        if not ids:
            gaps.append(make_gap("missing_id", name, "no_compound_id", kind_of="compound"))
        elif "chebi_id" not in ids:
            gaps.append(make_gap("missing_id", name, "no_chebi_has_other_id", variant="no_chebi", kind_of="compound_no_chebi", listed_only=True, has=sorted(ids)))
    for p in _rows(payload, "proteins"):
        if _s(p.get("name")) and not p.get("no_database_id") and not protein_id(p) and not EI.is_pathbank_unknown_protein(p):  # the sentinel row is not an element: its wrapper is the gap
            gaps.append(make_gap("missing_id", p["name"], "no_uniprot_id", kind_of="protein"))
    for cx in _rows(payload, "protein_complexes"):
        comps = [c for c in _l(cx.get("components")) if isinstance(c, dict)]
        missing = [c for c in comps if not protein_id(c)]
        if _s(cx.get("name")) and missing:
            gaps.append(make_gap("missing_id", cx["name"], "complex_components_without_uniprot", kind_of="protein_complex",
                                 components_without_id=len(missing), components=len(comps), identity_status=cx.get("identity_status")))
    return _dedupe(gaps)


def _rhea_try(comp: Dict[str, Any]) -> Dict[str, Any]:
    reason = str(comp.get("reason") or "")
    detail = _s(comp.get("detail"))
    if reason in _REASONS_SEARCHED:
        return make_try(3, "rhea", SEARCHED_NOTHING, reason, detail)
    if reason == "no_query_possible":
        return make_try(3, "rhea", NOT_CHECKED, "no_query_possible", detail)
    return make_try(3, "rhea", NOT_CHECKED, "partial", f"{reason}: {detail}")


def find_missing_participants(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """A step Rhea anchoring judged and left with ``completion.source == "none"``, for a reason other than ``direction_not_evidenced`` /
    ``spontaneous_reaction``. The Rhea outcome is its first try."""
    gaps = []
    for rx in _reactions(payload):
        comp = _d(rx.get("completion"))
        if comp.get("source") == "none" and comp.get("reason") not in _UNSEARCHED_RHEA and _s(rx.get("name")):
            g = make_gap("missing_participant", rx["name"], str(comp.get("reason") or "none"), rx["name"])
            g["tries"].append(_rhea_try(comp))
            gaps.append(g)
    return _dedupe(gaps)


def find_missing_directions(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """LISTED ONLY (brief section 3): a step with no ``reversible`` / ``direction`` evidence. The paper's direction is never overridden; no lookup exists."""
    return _dedupe(make_gap("missing_direction", rx["name"], "no_direction_evidence", rx["name"], listed_only=True)
                   for rx in _reactions(payload) if _s(rx.get("name")) and rx.get("reversible") is None and not _s(rx.get("direction")))


def _molecule_keys(payload: Dict[str, Any]) -> Dict[str, str]:
    """name key -> one canonical key per molecule: the ChEBI id when a compound row has one, else the first name key; synonyms / raw names join."""
    canon: Dict[str, str] = {}
    for c in _rows(payload, "compounds"):
        names = [c.get("name"), c.get("raw_name")] + [x for x in _l(c.get("synonyms")) + _l(c.get("aliases"))]
        ids = compound_ids(c)
        rep_key = ("id:" + ids["chebi_id"].upper().removeprefix("CHEBI:")) if "chebi_id" in ids else _key(c.get("name"))
        for n in names:
            if _key(n) and _key(n) not in canon:
                canon[_key(n)] = rep_key
    return canon


def find_missing_steps(payload: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """(gaps, open_ends). The graph has the main (non-currency) molecules as nodes and each step and transport as edges between everything it joins. One
    ``missing_step`` gap per pair of disconnected parts (review 2, C8; found with no candidate, so it has tries even when nothing fits). ``open_ends``:
    main molecules a step uses that no step makes and no transport brings: reported, never counted as gaps."""
    from t2pw.vision import currency as CUR  # lazy: the router imports no vision code at load
    canon = _molecule_keys(payload)

    def node(n: Any) -> Optional[str]:
        return None if (not _s(n) or CUR.is_currency(_s(n))) else canon.get(_key(n)) or _key(n)

    parent: Dict[str, str] = {}
    shown: Dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    used, made = set(), set()
    for rx in _reactions(payload):
        ins = [n for n in (node(x) for x in _l(rx.get("inputs"))) if n]
        outs = [n for n in (node(x) for x in _l(rx.get("outputs"))) if n]
        for raw in _l(rx.get("inputs")) + _l(rx.get("outputs")):
            if node(raw):
                shown.setdefault(node(raw), _s(raw))
        used.update(ins), made.update(outs)
        for a, b in zip(ins + outs, (ins + outs)[1:]):
            parent[find(a)] = find(b)
        for n in ins + outs:
            find(n)
    for t in _transports(payload):
        cargo = node(t.get("cargo") or t.get("molecule") or t.get("name"))
        if cargo:
            find(cargo)
            made.add(cargo)
            shown.setdefault(cargo, _s(t.get("cargo") or t.get("molecule")))
    comps: Dict[str, List[str]] = {}
    for n in list(parent):
        comps.setdefault(find(n), []).append(n)
    reps = sorted(min(shown.get(n, n) for n in ns) for ns in comps.values())
    gaps = [make_gap("missing_step", f"{a} / {b}", "disconnected_parts_of_the_step_graph", parts=[a, b]) for i, a in enumerate(reps) for b in reps[i + 1:]]
    ends = [{"element": shown.get(n, n)} for n in sorted(used - made, key=lambda k: shown.get(k, k))]
    return _dedupe(gaps), ends


def find_unsourced(payload: Dict[str, Any], paper_text: Optional[str]) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """``unsourced_element`` (review 2, C7): a reaction or transport for which F2's ``db_sources`` (and the router's own ``sources_of``) is empty AND whose
    quotes (the step's and its actors', as F2 reads them) are not found in the paper text. F2 is imported at run time: absent, or no paper text, gives ([], why_not)."""
    try:
        from t2pw.vision.checks import source_count as SC
        db_sources, PaperText, quote_status = SC.db_sources, SC.PaperText, SC.quote_status
    except Exception as exc:  # absent on this tree: recorded, not an error
        return [], f"source_not_built ({type(exc).__name__})"
    if not (isinstance(paper_text, str) and paper_text.strip()):
        return [], "not_checked: no paper text"
    text = PaperText(paper_text, "paper text")
    gaps = []
    for kind, rows in (("reaction", _reactions(payload)), ("transport", _transports(payload))):
        for r in rows:
            if not _s(r.get("name")) or db_sources(r, kind) or [x for x in sources_of(r) if x["scope"] != "participant"]:
                continue
            quotes = [r.get("evidence")] + [a.get("evidence") for f in ("enzymes", "modifiers", "transporters") for a in _l(r.get(f)) if isinstance(a, dict)]
            if any(quote_status(q, text) in ("verbatim", "fragments") for q in quotes if isinstance(q, str) and q.strip()):  # F2's own reading of a step quote
                continue
            gaps.append(make_gap("unsourced_element", r["name"], "no_database_source_and_no_verified_quote", r["name"], kind_of=kind))
    return _dedupe(gaps), None


def find_place_gaps(payload: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """OQ-42's ``find_gaps(payload, None)`` (no lookup is made) when that branch is merged. (gaps, None) or ([], why_not)."""
    try:
        from t2pw.service.final_payload_compartment_gaps import find_gaps
    except Exception as exc:  # absent on this tree: recorded, not an error
        return [], f"{type(exc).__name__}: {str(exc)[:100]}"
    try:
        found, _stats = find_gaps(payload, None)
    except Exception as exc:  # noqa: BLE001 - the router never stops the others
        return [], f"find_gaps raised {type(exc).__name__}: {str(exc)[:100]}"
    gaps = []
    for g in found:
        if isinstance(g, dict) and _s(g.get("molecule")):
            used = g.get("used_by")
            gaps.append(make_gap("missing_place_or_transport", g["molecule"], str(g.get("reason") or "no_transport_stated"),
                                 " + ".join(used) if isinstance(used, list) else _s(used), made_in=g.get("made_in"), used_in=g.get("used_in")))
    return _dedupe(gaps), None


# lookups planned per kind; tiers 4 and 5 belong to the outer package. (tier, source, reason while nothing is built)
_PLANNED = {
    "missing_id:compound": [(3, "kegg", "source_not_built"), (3, "hmdb", "source_unreliable"), (3, "pubchem", "source_not_built")],
    "missing_id:compound_no_chebi": [],
    "missing_step": [(3, "reactome", "source_not_built"), (2, "pathbank", "source_not_built")],
    "unsourced_element": [(3, "reactome", "source_not_built"), (2, "pathbank", "source_not_built")],
    "missing_id:protein": [(3, "uniprot", "source_not_built")],
    "missing_id:protein_complex": [(3, "uniprot", "source_not_built")],
    "missing_participant": [(3, "reactome", "source_not_built"), (2, "pathbank", "source_not_built"), (4, "europe_pmc", "source_not_built"),
                            (5, "named_rule", "source_not_built")],
    "missing_place_or_transport": [(3, "reactome", "source_not_built"), (2, "pathbank", "source_not_built")],
    "missing_direction": [],
}


def plan_tries(gap: Dict[str, Any], gate: Gate) -> List[Dict[str, Any]]:
    """The gap's tries: what it already holds, plus every planned lookup as ``not_checked`` with the reason (the closed gate's, or "source not built"; an
    unreliable source stays unreliable). No lookup exists in core-A, so nothing here claims "nothing found"."""
    tries = [t for t in gap.get("tries", [])]
    have = {(t["tier"], t["source"]) for t in tries}
    plan_key = gap["kind"] + (":" + str(gap.get("kind_of")) if gap["kind"] == "missing_id" else "")
    for tier, source, reason in _PLANNED.get(plan_key, []):
        if (tier, source) in have:
            continue
        why = reason if reason == "source_unreliable" else (gate.closed_reason or reason)
        tries.append(make_try(tier, source, NOT_CHECKED, why))
    return sorted(tries, key=lambda t: (t["tier"], t["source"]))


# ---- the report (idempotent and merging: review 2, C1) -------------------------------------------------------------------------

def _merge_tries(old: List[Dict[str, Any]], new: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = {(t["tier"], t["source"]): t for t in new}
    for t in old:
        k = (t["tier"], t["source"])
        if t.get("status") == FOUND or k not in out:
            out[k] = t
    return sorted(out.values(), key=lambda t: (t["tier"], t["source"]))


def merge_gaps(previous: List[Dict[str, Any]], now: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep every earlier record by id: a gap found again is refreshed (its found tries kept); a gap no longer found that was open becomes closed
    ("no_longer_a_gap"); one already closed or rolled back stays. Running it again on its own output changes nothing."""
    prev = {g["id"]: g for g in previous if isinstance(g, dict) and g.get("id")}
    out: Dict[str, Dict[str, Any]] = {}
    for g in now:
        old = prev.get(g["id"])
        out[g["id"]] = dict(g, tries=_merge_tries(_l(old.get("tries")) if old else [], g["tries"]))
    for gid, old in prev.items():
        if gid not in out:
            out[gid] = old if old.get("state") != "open" else dict(old, state="closed", closed_by="no_longer_a_gap")
    return [out[k] for k in sorted(out)]


def _tier_of_source(source: Any) -> int:
    s = str(source or "").casefold()
    return 2 if s.startswith("pathbank") else SOURCE_TIER.get(s, 0)


def label_external_additions(payload: Dict[str, Any], today: str) -> Dict[str, Any]:
    """Tier labels for what OQ-40 and OQ-42 added (brief 3.1 item 7, review C4): a compound row with ``db_added``, a ``completion.participants[]`` entry with
    ``added``, a transport with ``db_added``. The source is the one the stage recorded; ``provenance`` is left as it is. A transport with only
    ``inferred_transport`` and no ``db_added`` has no source: it is listed in ``unsourced_added``, never given one."""
    n, unsourced = 0, []

    def label(item: Dict[str, Any], source: Any, accession: Any, what: str, when: str) -> None:
        nonlocal n
        tier = _tier_of_source(source)
        if not tier or not _s(accession):
            unsourced.append({"element": what, "why": "the stage that added it recorded no usable source"})
            return
        n += bool(write(payload, {"op": "label", "row": item}, mode="added", tier=tier, source=str(source), accession=str(accession), retrieved=when))

    for c in _rows(payload, "compounds"):
        if isinstance(c.get("db_added"), dict) and "source_route" not in c:
            label(c, c["db_added"].get("source"), c["db_added"].get("accession"), _s(c.get("name")), today)
    for rx in _reactions(payload):
        comp = _d(rx.get("completion"))
        if comp.get("source") in ("rhea", "rhea_generic"):
            for p in _l(comp.get("participants")):
                if isinstance(p, dict) and p.get("added") and "source_route" not in p:
                    label(p, "rhea", comp.get("rhea_id"), f"{_s(p.get('name'))} in {_s(rx.get('name'))}", str(comp.get("retrieved") or today))
    for t in _transports(payload):
        if "source_route" in t:
            continue
        if isinstance(t.get("db_added"), dict):
            label(t, t["db_added"].get("source"), t["db_added"].get("accession"), _s(t.get("name")), today)
        elif t.get("inferred_transport"):
            unsourced.append({"element": _s(t.get("name")), "why": "inferred transport with no database record (db_added)"})
    return {"labelled": n, "unsourced_added": unsourced}


def _labelled_counts(payload: Dict[str, Any]) -> Dict[str, int]:
    """Items that carry a tier, by tier name, counted from the payload (so a second pass counts the same)."""
    c: Dict[str, int] = {}

    def bump(tier: Any) -> None:
        if tier in TIER_NAMES:
            c[TIER_NAMES[tier]] = c.get(TIER_NAMES[tier], 0) + 1

    pools = [_rows(payload, s) for s in ("compounds", "proteins", "protein_complexes")] + [_reactions(payload), _transports(payload)]
    for rows in pools:
        for r in rows:
            if isinstance(r.get("source_route"), dict):
                bump(r["source_route"].get("tier"))
            for e in _l(r.get("router_added")) + _l(r.get("router_ids")) + _l(r.get("corroborated_by")):
                bump(_d(e).get("tier"))
            for p in _l(_d(r.get("completion")).get("participants")):
                if isinstance(p, dict) and isinstance(p.get("source_route"), dict):
                    bump(p["source_route"].get("tier"))
    return dict(sorted(c.items()))


def detect_plugins() -> Dict[str, Any]:
    """Which stages of the other OQ branches are registered, found at run time (the router imports none of them)."""
    from t2pw.service import final_payload_stages as ST
    names = {n for n, _ in ST.STAGES}
    plug = {n: n in names for n in ("resolve_states", "chebi_crosscheck", "reaction_anchoring", "reaction_consolidation", "compartment_gaps", "quote_gate")}
    plug["outer"] = importlib.util.find_spec("t2pw.service.final_payload_router_outer") is not None
    return plug


def build_section(payload: Dict[str, Any], gate: Gate, today: str, paper_text: Optional[str] = None) -> Dict[str, Any]:
    """The whole ``payload["source_router"]`` for the payload as it is now, merged with the one already there."""
    labelled = label_external_additions(payload, today)
    ids = find_missing_ids(payload)
    place, place_why = find_place_gaps(payload)
    steps, open_ends = find_missing_steps(payload)
    unsourced, unsourced_why = find_unsourced(payload, paper_text)
    found = ids + find_missing_participants(payload) + steps + find_missing_directions(payload) + place + unsourced
    for g in found:
        g["tries"] = plan_tries(g, gate)
    prev = _d(payload.get(SECTION_KEY))
    gaps = merge_gaps(_l(prev.get("gaps")), found)
    not_built = ([f"missing_place_or_transport: {place_why}"] if place_why else []) + ([f"unsourced_element: {unsourced_why}"] if unsourced_why else [])
    by_state: Dict[str, int] = {}
    by_kind: Dict[str, int] = {}
    for g in gaps:
        by_state[gap_status(g)] = by_state.get(gap_status(g), 0) + 1
        if g["state"] == "open":
            by_kind[g["kind"]] = by_kind.get(g["kind"], 0) + 1
    return {"schema": SCHEMA, "mode": mode(), "mode_note": "core-A has no lookup: add mode behaves as report" if mode() == "add" else "",
            "lookups": gate.closed_reason or "open", "plugins": detect_plugins(), "kinds_not_built": not_built,
            "gaps": gaps, "open_by_kind": dict(sorted(by_kind.items())), "by_status": dict(sorted(by_state.items())),
            "tiers": _labelled_counts(payload), "unsourced_added": labelled["unsourced_added"], "open_ends": open_ends}


def rolled_back_section(report: Any) -> Optional[Dict[str, Any]]:
    """What ``payload["source_router"]`` becomes after the pre-freeze resolver refused and the stages were rolled back: the report the report stage kept in
    ``report["output_stages"]``, every closed gap set to ``rolled_back``. None when there is no router report."""
    sec = _d(_d(_d(report).get("output_stages")).get(STAGE_REPORT))
    if not sec.get("gaps") and sec.get("schema") != SCHEMA:
        return None
    out = copy.deepcopy(sec)
    out["rolled_back"] = True
    out["gaps"] = [dict(g, state="rolled_back") if g.get("state") == "closed" else g for g in _l(out.get("gaps"))]
    out["open_gaps"] = [g for g in out["gaps"] if g.get("state") == "open"]
    return out


# ---- the three stages -----------------------------------------------------------------------------------------------------------

def source_router_ids(payload: Dict[str, Any], ctx: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Stage 2: opens the gate and finds the id gaps. Core-A runs no id lookup (UniProt by gene, KEGG: core-B); it changes nothing."""
    if not enabled():
        return _off_report()
    gate = get_gate(ctx, fresh=True)
    ids = find_missing_ids(payload)
    return {"mode": mode(), "lookups": gate.closed_reason or "open", "id_gaps": len(ids), "written": 0,
            "note": "no id lookup is built yet (core-B)"}


def source_router_fill(payload: Dict[str, Any], ctx: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Stage 6: participants, bridge steps and transports (core-B). Core-A finds the gaps for those kinds and writes nothing."""
    if not enabled():
        return _off_report()
    gate = get_gate(ctx)
    place, place_why = find_place_gaps(payload)
    return {"mode": mode(), "lookups": gate.closed_reason or "open", "participant_gaps": len(find_missing_participants(payload)),
            "direction_listed": len(find_missing_directions(payload)), "step_gaps": len(find_missing_steps(payload)[0]), "place_gaps": len(place), "place_gaps_unavailable": place_why, "written": 0,
            "note": "no participant, bridge or transport lookup is built yet (core-B)"}


def source_router_report(payload: Dict[str, Any], ctx: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Stage 9, last: a report on the final state. Labels what OQ-40 / OQ-42 added, merges the gap list into ``payload["source_router"]`` (a second run on
    its own output changes nothing), and ends the pass (the shared gate is deleted, so a second pass starts fresh). Returns the same section."""
    if not enabled():
        return _off_report()
    ctx = ctx if isinstance(ctx, dict) else {}
    gate = ctx.pop(CTX_KEY, None)
    gate = gate if isinstance(gate, Gate) else Gate(ctx)
    pt = ctx.get("paper_text")
    section = build_section(payload, gate, str(ctx.get("today") or datetime.date.today().isoformat()), pt if isinstance(pt, str) else None)
    if payload.get(SECTION_KEY) != section:
        payload[SECTION_KEY] = section
    return copy.deepcopy(section)


# ---- registration ---------------------------------------------------------------------------------------------------------------

def install_stages(stages: List[Tuple[str, Any]]) -> None:
    """Put the router's three stages into ``stages`` (in place), positioned by the names of the stages present, so the relative order holds with any subset
    of the other branches' stages registered (brief section 6): ``resolve_states`` < IDS < ``chebi_crosscheck`` < ``reaction_anchoring`` <
    ``reaction_consolidation`` < FILL < ``compartment_gaps`` < ``quote_gate`` < REPORT. Re-running it changes nothing. Call it LAST in the stages file."""
    fns = {STAGE_IDS: source_router_ids, STAGE_FILL: source_router_fill, STAGE_REPORT: source_router_report}
    stages[:] = [s for s in stages if s[0] not in fns]
    names = [n for n, _ in stages]

    def at(*cands: str, after: bool = False) -> Optional[int]:
        ix = [names.index(c) for c in cands if c in names]
        return (max(ix) + 1 if after else min(ix)) if ix else None

    def put(name: str, i: Optional[int]) -> None:
        stages.insert(len(stages) if i is None else i, (name, fns[name]))
        names.insert(len(names) if i is None else i, name)

    i = at("chebi_crosscheck", "reaction_anchoring")
    put(STAGE_IDS, i if i is not None else (at("resolve_states", after=True) or 0))
    i = at("compartment_gaps", "quote_gate")
    put(STAGE_FILL, i if i is not None else at("reaction_consolidation", "reaction_anchoring", after=True))
    put(STAGE_REPORT, None)
