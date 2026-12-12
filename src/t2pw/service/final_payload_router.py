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
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Tuple

from t2pw.pipeline import entity_identity as EI
from t2pw.pipeline import lineage as LIN
from t2pw.service import final_payload as FP

SWITCH = "T2PW_SOURCE_ROUTER"            # OFF in code. The flip is its own commit, after row 8 (brief section 9, review C9)
MODE_SWITCH = "T2PW_SOURCE_ROUTER_MODE"  # unset or "add": the plug-ins (core-B, outer) may write; "report": nobody writes (review 3, D5)
PLUGIN_MODULES = ("t2pw.service.final_payload_router_lookups", "t2pw.service.final_payload_router_outer")  # core-B, then outer: tier order
PLUGIN_FILL_IDS, PLUGIN_FILL = "fill_ids", "fill"  # the two functions a plug-in module may define: fn(payload, ctx, gate) -> dict
STAGE_IDS, STAGE_FILL, STAGE_REPORT = "source_router_ids", "source_router_fill", "source_router_report"
ROUTER_STAGES = (STAGE_IDS, STAGE_FILL, STAGE_REPORT)
SECTION_KEY = "source_router"
CTX_KEY = "_source_router"
SCHEMA = 1

TIER_NAMES = {1: "user_input", 2: "local_data", 3: "online_database", 4: "searched_paper", 5: "named_rule"}
PROVENANCE_OF_TIER = {1: "literature", 2: "db", 3: "db", 4: "literature", 5: "inferred"}  # what the two writers read; "literature" is added to the readers by outer
SOURCE_TIER = {"rhea": 3, "chebi": 3, "uniprot": 3, "kegg": 3, "reactome": 3, "go": 3, "hmdb": 3, "pubchem": 3, "pathbank": 2, "user": 1}  # the only database names write accepts
_UNIPROT_AC = r"(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?:-\d+)?"
ACCESSION = {"rhea": r"(?:RHEA:)?\d+", "chebi": r"(?:CHEBI:)?\d+", "uniprot": _UNIPROT_AC, "kegg": r"[CDGKMR]\d{5}", "reactome": r"R-[A-Z]{3}-\d+",
             "go": r"GO:\d{7}", "hmdb": r"HMDB\d{5,10}", "pubchem": r"\d+", "pathbank": r"[A-Za-z0-9_.:\-]+", "user": r"\S.*"}  # the shape of an id per source
MIN_QUOTE = 20  # = vision.extend.literature.MIN_QUOTE

# one lookup ends in exactly one of these
FOUND, SEARCHED_NOTHING, NOT_CHECKED = "found", "searched_nothing", "not_checked"
STATUSES = (FOUND, SEARCHED_NOTHING, NOT_CHECKED)
NOT_CHECKED_REASONS = ("offline", "no_fetcher", "source_down", "budget_spent", "partial", "cap_reached", "circuit_open", "organism_not_in_source",
                       "organism_unknown", "source_not_built", "source_unreliable", "no_user_texts", "no_query_possible", "source_off", "no_answer")

# caps (brief section 5)
CAP_REQUESTS_PER_GAP = 8
CAP_REQUESTS_PER_SOURCE_PER_GAP = 4
CAP_FITTING_RECORDS = 6
CAP_CONSIDERED_RECORDS = 8
HOST_ERRORS_STOP = 3
V4_SECONDS = 120.0   # each V4 source gets its own limit of this (review 2, should-fix 6)
V4_SECONDS_PATHBANK = 150.0

KINDS = ("missing_id", "missing_participant", "missing_step", "missing_place_or_transport", "missing_direction", "unsourced_element")

# carriers (review 2, C2): the marker and what row 8 (the PWML copy) does with it
ADDED_MARKERS = ("source_route", "router_added", "db_added", "completion.participants[added]", "inferred_transport", "corroborated_by",
                 "router_ids", "source_conflicts")
MARKER_ACTION = {"source_route": "drop_row", "db_added": "drop_row", "inferred_transport": "drop_row",
                 "router_added": "drop_listed_participants", "completion.participants[added]": "drop_listed_participants",
                 "router_ids": "clear_listed_ids", "corroborated_by": "leave", "source_conflicts": "leave"}

_REASONS_SEARCHED = {"no_fitting_record", "no_candidate_record", "several_fitting_records", "enzymes_disagree", "no_main_participant_on_a_side"}
_UNSEARCHED_RHEA = {"direction_not_evidenced", "spontaneous_reaction"}   # a step whose direction nothing backs gets no chemistry from any source
_PLACEHOLDER_IDS = {"", "unknown", "none", "null", "n/a", "na", "unmapped", "unresolved", "nan", "-", "0", "tbd", "?"}
_LEAD_SIGN = re.compile(r"\(([+-])\)")
_GREEK = {"\u03b1": "alpha", "\u03b2": "beta", "\u03b3": "gamma", "\u03b4": "delta", "\u03c9": "omega", "\u03b5": "epsilon", "\u03bb": "lambda", "\u03ba": "kappa"}
_COMPOUND_ID_FIELDS = ("chebi_id", "kegg_id", "hmdb_id", "pubchem_cid", "cas", "drugbank_id")
_MAPPED_ALIASES = {"chebi": "chebi_id", "kegg": "kegg_id", "hmdb": "hmdb_id", "pubchem": "pubchem_cid", "pubchem_id": "pubchem_cid", "cas": "cas",
                   "drugbank": "drugbank_id", "drugbank_id": "drugbank_id"}
# the id fields ``write`` may fill: field -> (database whose accession it holds, or None; pattern)
ID_FIELDS = {"chebi_id": ("chebi", ACCESSION["chebi"]), "kegg_id": ("kegg", ACCESSION["kegg"]), "hmdb_id": ("hmdb", ACCESSION["hmdb"]),
             "pubchem_cid": ("pubchem", ACCESSION["pubchem"]), "uniprot": ("uniprot", ACCESSION["uniprot"]), "cas": (None, r"\d{2,7}-\d{2}-\d"),
             "drugbank_id": (None, r"DB\d{5}")}
_RULE_NAME = re.compile(r"^[a-z][a-z0-9_]*$")


class SourceError(ValueError):
    """``write`` was given no usable source (or a model's guess in its place)."""


class WriteRefused(ValueError):
    """``write`` was given a source but the write would break a rule (a duplicate, a filled slot, a step that already has its one source)."""


# ---- switches -------------------------------------------------------------------------------------------------------------------

def enabled() -> bool:
    return os.environ.get(SWITCH, "").strip().casefold() in ("1", "true", "yes", "on")


def mode() -> str:
    """"add" unless ``T2PW_SOURCE_ROUTER_MODE=report`` (review 3, D5: with the flags on the router must be able to write). What "add" does in core-A: nothing
    by itself, it lets the plug-ins (core-B, outer) write; without a plug-in module the report says so."""
    return "report" if os.environ.get(MODE_SWITCH, "").strip().casefold() == "report" else "add"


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
    """A name key: case, spaces and punctuation folded; Greek letters and the (+) / (-) of a stereo name kept as words (alpha- and beta-D-glucose are two)."""
    t = unicodedata.normalize("NFKC", _s(v)).casefold().replace("\u2212", "-").strip()
    for g, w in _GREEK.items():
        t = t.replace(g, w)
    lead = _LEAD_SIGN.match(t)  # "(+)-catechin" is not "(-)-catechin"; "NAD(+)" is "NAD+" is "NAD" (Rhea writes the first, papers the second)
    sign = ("plus" if lead.group(1) == "+" else "minus") if lead else ""
    return sign + re.sub(r"[^a-z0-9]+", "", t[lead.end():] if lead else t)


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


def make_try(tier: int, source: str, status: str, reason: str = "", query: str = "", candidates: Optional[List[Any]] = None) -> Dict[str, Any]:
    """One lookup outcome. ``found`` = a candidate was ACCEPTED and written. ``searched_nothing`` = the service answered and no candidate was accepted
    (``reason`` says why; ``candidates``, at most 8, are the records seen and not accepted). ``not_checked`` needs a reason from ``NOT_CHECKED_REASONS``."""
    if status not in STATUSES:
        raise ValueError(f"unknown lookup status {status!r}")
    if status == NOT_CHECKED and reason not in NOT_CHECKED_REASONS:
        raise ValueError(f"not_checked needs a reason from {NOT_CHECKED_REASONS}, got {reason!r}")
    if tier not in TIER_NAMES:
        raise ValueError(f"unknown router tier {tier!r}")
    t = {"tier": tier, "source": source, "status": status, "reason": reason, "query": query[:160]}
    if candidates:
        t["candidates"] = list(candidates)[:CAP_CONSIDERED_RECORDS]
    return t


def gap_status(gap: Dict[str, Any]) -> str:
    """Readable state of a gap, following ``state``: closed / rolled_back / open_found_not_written / open_partly_not_checked / open_nothing_found /
    open_not_looked. A ``found`` try does not close a gap that is still open. Any ``not_checked`` try is "partly not checked", never "nothing found"."""
    if gap.get("state") in ("closed", "rolled_back"):
        return str(gap["state"])
    tries = _l(gap.get("tries"))
    if gap.get("handled_by") and not tries:
        return "open_handled_by_" + str(gap["handled_by"])
    if any(t.get("status") == FOUND for t in tries):
        return "open_found_not_written"
    if any(t.get("status") == NOT_CHECKED for t in tries):
        return "open_partly_not_checked"
    if any(t.get("status") == SEARCHED_NOTHING and t.get("candidates") for t in tries):
        return "open_candidates_refused"  # seen and not accepted: not the same as "nothing found"
    return "open_nothing_found" if tries else "open_not_looked"


# ---- the gate -------------------------------------------------------------------------------------------------------------------

class Gate:
    """Lookup permission, caps and the LEDGER for one pass of the stages (``ctx["_source_router"]``). Builds no fetcher of its own: it only reads
    ``ctx["fetcher"]`` and the offline switch. ``ctx["offline"]`` means "no model call" and is not read here. A dead host closes only that host
    (the fetcher's own rule, D-W23 c); the time budget is global.

    The ledger ``{gap id: gap}`` is how a plug-in tells the report what it did: ``entry(gap)`` registers a gap (a finder's record), ``add_try`` adds a
    lookup outcome, ``close`` marks it closed after its ``write``. The report merges the ledger first."""

    def __init__(self, ctx: Optional[Dict[str, Any]] = None) -> None:
        ctx = ctx if isinstance(ctx, dict) else {}
        self.fetcher = ctx.get("fetcher")
        self.budget0 = FP._env_budget() == 0
        self.mode = mode()
        self.per_gap: Dict[str, int] = {}
        self.per_source: Dict[Tuple[str, str], int] = {}
        self.host_errors: Dict[str, int] = {}
        self.canary: Dict[str, bool] = {}
        self.ledger: Dict[str, Dict[str, Any]] = {}
        self.plugin_log: Dict[str, str] = {}

    @property
    def closed_reason(self) -> Optional[str]:
        """Why no lookup to ANY host may run now (a ``NOT_CHECKED_REASONS`` word), or None."""
        if self.budget0:
            return "offline"
        f = self.fetcher
        if f is None:
            return "no_fetcher"
        deadline = getattr(f, "deadline", None)
        if isinstance(deadline, (int, float)) and not isinstance(deadline, bool):
            if time.monotonic() >= deadline:
                return "budget_spent"
        elif getattr(f, "exhausted", False) and not hasattr(f, "open_hosts"):
            return "budget_spent"
        if getattr(f, "circuit_open", False) and not hasattr(f, "open_hosts"):  # a fetcher that cannot say which host: all of them
            return "circuit_open"
        return None

    def closed_for(self, host: str = "") -> Optional[str]:
        """``closed_reason``, or "circuit_open" when the fetcher's circuit for THIS host is open, or "source_down" after three errors from it."""
        why = self.closed_reason
        if why:
            return why
        if host and host.casefold() in {str(h).casefold() for h in getattr(self.fetcher, "open_hosts", ())}:
            return "circuit_open"
        if host and self.host_errors.get(host, 0) >= HOST_ERRORS_STOP:
            return "source_down"
        return None

    def ask(self, gap: str, source: str, host: str = "") -> Optional[str]:
        """None and one request counted when the lookup may run; else the ``not_checked`` reason."""
        why = self.closed_for(host)
        if why:
            return why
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

    def v4_seconds(self, state: Any = None, source: str = "reactome") -> float:
        """Deadline of one V4 source: ``min(120 s (PathBank 150 s), job deadline - margin)``; 0 (already spent: cache only) when the gate is closed."""
        if self.budget0 or self.fetcher is None:  # V4 does not use the shared fetcher: its 300 s and its circuits do not close it (review 4, 7)
            return 0.0
        left = V4_SECONDS_PATHBANK if source == "pathbank" else V4_SECONDS
        dl = _d(state).get(FP.DEADLINE_STATE_KEY) if hasattr(state, "get") else None
        if isinstance(dl, (int, float)) and not isinstance(dl, bool):
            left = min(left, dl - time.time() - FP.DEADLINE_MARGIN_S)
        return max(0.0, left)

    # -- the ledger (plug-ins) --
    def entry(self, gap: Any) -> Dict[str, Any]:
        """The ledger record of a gap (a gap dict, or just its id: then a stub that the finder's own record fills in at report time)."""
        if isinstance(gap, str):
            return self.ledger.setdefault(gap, {"id": gap, "kind": gap.split("|", 1)[0], "element": "", "step": "", "why": "", "state": "open", "tries": []})
        return self.ledger.setdefault(gap["id"], copy.deepcopy(gap))

    def record(self, gap: Any, t: Dict[str, Any]) -> None:
        """A lookup adds its outcome (``make_try``) to a gap (brief 10.1: ``gate.record(gap_id, try)``)."""
        e = self.entry(gap)
        e["tries"] = _merge_tries(e.get("tries", []), [t])

    add_try = record

    def close(self, gap: Any, by: str = "") -> None:
        """Set ``state: closed`` after the lookup's ``write``."""
        e = self.entry(gap)
        e["state"] = "closed"
        if by:
            e["closed_by"] = by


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
    if isinstance(tier, bool) or not isinstance(tier, int) or tier not in TIER_NAMES:
        raise SourceError(f"tier must be the integer 1 to 5, got {tier!r}")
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
        name = source.casefold()
        base = name  # exact names only: "pathbank_gpt-4o-mini" is not PathBank
        if base not in SOURCE_TIER:  # a whitelist: any other word ("gpt-4o-mini", "pubmed search") is not a source
            raise SourceError(f"{source!r} is not a database the router may write from: {sorted(SOURCE_TIER)}")
        if SOURCE_TIER[base] != tier:
            raise SourceError(f"{name} is a tier {SOURCE_TIER[base]} source, not tier {tier}")
        if not _real(accession) or not re.fullmatch(ACCESSION[base], accession, re.I if base in ("rhea", "chebi") else 0):
            raise SourceError(f"{accession!r} is not a {name} accession")
        route.update(source=name, accession=accession)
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
        carried = [k for k in ("tier", "source_route", "router_added", "router_ids", "corroborated_by", "source_conflicts", "db_added", "inferred_transport")
                   if k in row]
        if carried:
            raise WriteRefused(f"a new row must not bring its own source carriers: {carried}")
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
        f, v = target.get("field"), _s(target.get("value"))
        if f not in ID_FIELDS:
            raise WriteRefused(f"{f!r} is not an id field the router fills: {sorted(ID_FIELDS)}")
        db, pat = ID_FIELDS[f]
        if any(e.get("field") == f and _idnorm(e.get("value")) == _idnorm(v) for e in _l(row.get("router_ids"))):
            return False  # the same write again ("15422" and "CHEBI:15422" are one id)
        if not _real(v) or not re.fullmatch(pat, v, re.I):
            raise WriteRefused(f"{v!r} is not a {f}")
        if db == route["source"] and _idnorm(v) != _idnorm(route["accession"]):
            raise WriteRefused(f"the id {v!r} is not the accession {route['accession']!r} of its own source")
        if _slot_filled(row, f):
            raise WriteRefused(f"{f} is already filled (own field or mapped_ids): an id never overwrites")
        if _refused_id(row, db or f, f, v):
            raise WriteRefused(f"{v!r} was refused for this row by the cross-check: the router never writes it back")
        new = copy.deepcopy(row)  # all or nothing: the lineage is built first, a broken one leaves the row as it was
        new[f] = v
        new.setdefault("router_ids", []).append({"field": f, "value": v, "tier": tier, "checks": route["checks"], "retrieved": when, **_public(route)})
        _add_lineage(new, route, why)
        row.clear()
        row.update(new)
        return True
    if op == "corroborate":
        if any(e.get("source") == route["source"] and e.get("accession") == route["accession"] for e in _l(row.get("corroborated_by"))):
            return False
        new = copy.deepcopy(row)
        new.setdefault("corroborated_by", []).append(_public(route))
        _add_lineage(new, route, why)
        row.clear()
        row.update(new)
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
    if not (isinstance(row.get("db_added"), dict) or row.get("added")):
        raise WriteRefused("only a row another stage added (db_added) or a participant it added may be labelled, never a row of the paper")
    if "source_route" in row:
        return False
    row["tier"], row["source_route"] = tier, route
    return True


def _refused_id(row: Dict[str, Any], db: str, field: str, value: str) -> bool:
    """The value is one the ChEBI cross-check (``rejected_mapped_ids``) refused for this row."""
    keys = {db.casefold(), field.casefold(), field.casefold().removesuffix("_id")}
    for k, val in _d(row.get("rejected_mapped_ids")).items():
        if str(k).casefold() in keys:
            for x in (val if isinstance(val, (list, tuple, set)) else [val]):
                if _idnorm(x) and _idnorm(x) == _idnorm(value):
                    return True
    return False


def _live_ids(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    """``router_ids`` entries whose id is still in the row (a cross-check may have dropped it again: review P4)."""
    return [e for e in _l(row.get("router_ids")) if isinstance(e, dict) and _idnorm(row.get(e.get("field"))) and _idnorm(row.get(e.get("field"))) == _idnorm(e.get("value"))]


def _idnorm(v: Any) -> str:
    return re.sub(r"^(?:chebi|rhea):", "", _s(v).casefold())


def _slot_filled(row: Dict[str, Any], field: str) -> bool:
    """The id slot is taken: the own field, or the matching key of ``mapped_ids`` (what ``_plan`` calls mapped_ids_filled), or a real UniProt/DrugBank id."""
    if _real(row.get(field)):
        return True
    mapped = {str(k).casefold(): v for k, v in _d(row.get("mapped_ids")).items()}
    keys = {field, field.removesuffix("_id")} | {k for k, v in _MAPPED_ALIASES.items() if v == field}
    if any(_real(mapped.get(k)) for k in keys):
        return True
    return field.startswith(("uniprot", "drugbank")) and bool(protein_id(row))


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
    out += [_src(e, "id", "router_ids", field=e.get("field")) for e in _live_ids(row) if e.get("source")]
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
    """One gap per id; steps or rows that share a name share the gap, and ``count`` says how many there were (review S6)."""
    seen: Dict[str, Dict[str, Any]] = {}
    for g in gaps:
        old = seen.get(g["id"])
        if old is None:
            seen[g["id"]] = dict(g, count=1)
        elif g.get("state") == "open" and old.get("state") != "open":  # one open record keeps the shared gap open
            seen[g["id"]] = dict(g, count=old["count"] + 1)
        else:
            old["count"] += 1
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
    """The Rhea outcome of an anchored-nothing step. ``found`` is for an accepted record only (review 3, D1 d). No main participant on a side: no query was
    possible (not checked). Several records fit / the enzymes disagree: Rhea answered and none was accepted, the candidates are kept."""
    reason = str(comp.get("reason") or "")
    detail = _s(comp.get("detail"))
    cands = [c for c in _l(comp.get("candidates")) if isinstance(c, dict)]
    if reason in ("no_query_possible", "no_main_participant_on_a_side"):
        return make_try(3, "rhea", NOT_CHECKED, "no_query_possible", detail or reason)
    if reason in _REASONS_SEARCHED:
        return make_try(3, "rhea", SEARCHED_NOTHING, reason, detail, candidates=cands)
    return make_try(3, "rhea", NOT_CHECKED, "partial", f"{reason}: {detail}")


def find_missing_participants(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """A step Rhea anchoring judged and left with ``completion.source == "none"``, for a reason other than ``direction_not_evidenced`` /
    ``spontaneous_reaction``. The Rhea outcome is its first try."""
    gaps = []
    for rx in _reactions(payload):
        comp = _d(rx.get("completion"))
        added = [e for e in _l(rx.get("router_added")) if isinstance(e, dict) and e.get("source")]
        if added and _s(rx.get("name")):  # the router filled this step: a closed gap with the sources that did it (review 3, D1)
            g = make_gap("missing_participant", rx["name"], "participant_added_by_router", rx["name"], closed_by="router_added")
            g["state"] = "closed"
            g["tries"] = _merge_tries([], [make_try(int(e.get("tier") or 3), str(e["source"]), FOUND, "", _s(e.get("accession"))) for e in added])
            gaps.append(g)
            continue
        if comp.get("source") == "none" and comp.get("reason") not in _UNSEARCHED_RHEA and _s(rx.get("name")):
            g = make_gap("missing_participant", rx["name"], str(comp.get("reason") or "none"), rx["name"])
            g["tries"].append(_rhea_try(comp))
            gaps.append(g)
    return _dedupe(gaps)


def find_missing_directions(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """LISTED ONLY (brief section 3, review S4): a step with no ``reversible`` / ``direction`` key AND with flags saying no quote of the paper backs it
    (Rhea anchoring's ``_unevidenced_direction``). The paper's direction is never overridden; no lookup exists."""
    from t2pw.service import final_payload_reactions as FR  # lazy: the same test the anchoring stage uses
    out = []
    for rx in _reactions(payload):
        if not _s(rx.get("name")) or rx.get("reversible") is not None or _s(rx.get("direction")):
            continue
        flags = FR._unevidenced_direction(rx)
        if flags:
            out.append(make_gap("missing_direction", rx["name"], f"direction_not_evidenced: {flags}", rx["name"], listed_only=True))
    return _dedupe(out)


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
            made = g.get("made_in")
            place = "_".join(x for x in (_key(g.get("used_in")), _key("+".join(map(str, made)) if isinstance(made, list) else made)) if x)  # the place is in the id
            gaps.append(make_gap("missing_place_or_transport", g["molecule"], str(g.get("reason") or "no_transport_stated"),
                                 " + ".join(used) if isinstance(used, list) else _s(used), variant=place, made_in=made, used_in=g.get("used_in")))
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
    "missing_place_or_transport": [],  # OQ-42's stage does its own PathBank search (brief 4.4 is cut); the router plans nothing and says who searched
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
        t = make_try(tier, source, NOT_CHECKED, why)
        t["planned"] = True  # made up by the router, not recorded by a lookup: a recorded try is never replaced by it (review P2)
        tries.append(t)
    return sorted(tries, key=lambda t: (t["tier"], t["source"]))


# ---- the report (idempotent and merging: review 2, C1) -------------------------------------------------------------------------

def _merge_tries(old: List[Dict[str, Any]], new: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One try per (tier, source). An old ``found`` stays; a new ``not_checked`` never replaces an old real outcome (found / searched_nothing); a PLANNED
    row (``planned: True``) never replaces a recorded one, so the reason and query a lookup recorded survive a later pass or a report-mode pass."""
    out = {(t["tier"], t["source"]): t for t in new}
    for t in old:
        k = (t["tier"], t["source"])
        cur = out.get(k)
        if cur is None or t.get("status") == FOUND or (cur.get("planned") and not t.get("planned")) \
                or (cur.get("status") == NOT_CHECKED and t.get("status") == SEARCHED_NOTHING):
            out[k] = t
    return sorted(out.values(), key=lambda t: (t["tier"], t["source"]))


def merge_gaps(previous: List[Dict[str, Any]], now: List[Dict[str, Any]], ran: Optional[Iterable[str]] = None,
               keep: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
    """Keep every earlier record by id: a gap found again is refreshed (its found tries kept); a gap no longer found that was open becomes closed
    ("no_longer_a_gap"); one already closed or rolled back stays. ``ran``: the kinds whose finder ran this time; an earlier gap of any other kind is
    kept as it was (review B2: a pass without paper text must not close the unsourced_element gaps). None: all kinds. Idempotent."""
    ran_kinds = set(KINDS if ran is None else ran)
    keep_ids = set(keep or ())  # gaps of steps nothing judged (review N2): never closed for not being found
    prev = {g["id"]: g for g in previous if isinstance(g, dict) and g.get("id")}
    out: Dict[str, Dict[str, Any]] = {}
    for g in now:
        old = prev.get(g["id"])
        out[g["id"]] = dict(g, tries=_merge_tries(_l(old.get("tries")) if old else [], g["tries"]))
    for gid, old in prev.items():
        if gid not in out:
            kept = old.get("state") != "open" or old.get("kind") not in ran_kinds or gid in keep_ids
            out[gid] = old if kept else dict(old, state="closed", closed_by="no_longer_a_gap")
    return [out[k] for k in sorted(out)]


def _tier_of_source(source: Any) -> int:
    return SOURCE_TIER.get(str(source or "").casefold(), 0)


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
        try:
            n += bool(write(payload, {"op": "label", "row": item}, mode="added", tier=tier, source=str(source), accession=str(accession), retrieved=when))
        except SourceError as exc:
            unsourced.append({"element": what, "why": f"the recorded source was refused: {exc}"})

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
            for e in _l(r.get("router_added")) + _live_ids(r) + _l(r.get("corroborated_by")):
                bump(_d(e).get("tier"))
            for p in _l(_d(r.get("completion")).get("participants")):
                if isinstance(p, dict) and isinstance(p.get("source_route"), dict):
                    bump(p["source_route"].get("tier"))
    return dict(sorted(c.items()))


def _anchoring_on() -> bool:
    try:
        from t2pw.service import final_payload_reactions as FR
        return bool(FR.anchoring_enabled())
    except Exception:  # noqa: BLE001
        return False


def _compartment_on() -> bool:
    try:
        from t2pw.service import final_payload_compartment_gaps as CG  # OQ-42: absent on a tree without it
        return bool(CG.enabled())
    except Exception:  # noqa: BLE001
        return False


def detect_plugins() -> Dict[str, Any]:
    """Which stages of the other OQ branches are registered (a bool each), found at run time (the router imports none of them), and, for the two whose
    switch matters here, whether they are ON (``plugins_on``)."""
    from t2pw.service import final_payload_stages as ST
    names = {n for n, _ in ST.STAGES}
    plug: Dict[str, Any] = {n: n in names for n in ("resolve_states", "chebi_crosscheck", "reaction_anchoring", "reaction_consolidation", "compartment_gaps", "quote_gate")}
    for m in PLUGIN_MODULES:
        try:
            plug[m.rsplit(".", 1)[1].removeprefix("final_payload_router_")] = importlib.util.find_spec(m) is not None
        except Exception:  # noqa: BLE001
            plug[m.rsplit(".", 1)[1].removeprefix("final_payload_router_")] = False
    plug["plugins_on"] = {"reaction_anchoring": plug["reaction_anchoring"] and _anchoring_on(), "compartment_gaps": plug["compartment_gaps"] and _compartment_on()}
    return plug


def _call_plugin(modname: str, fn_name: str, payload: Dict[str, Any], ctx: Optional[Dict[str, Any]], gate: Gate) -> Dict[str, Any]:
    """Run ``modname.fn_name(payload, ctx, gate)`` when the module exists (review 3, D1: core-B and outer plug in without editing this file). A module that
    is not there is ``source_not_built``; an import error INSIDE a module that is there is an error. The payload and the gate's ledger are restored when
    the plug-in raises. In report mode nothing is called."""
    short = modname.rsplit(".", 1)[1].removeprefix("final_payload_router_")
    key = f"{fn_name}:{short}"
    if gate.mode == "report":
        gate.plugin_log[key] = "report_mode"
        return {"status": "report_mode"}
    try:
        mod = importlib.import_module(modname)
    except ModuleNotFoundError as exc:
        if exc.name == modname:
            gate.plugin_log[key] = "source_not_built"
            return {"status": "source_not_built"}
        gate.plugin_log[key] = f"error: import {exc.name}"
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"[:200]}
    except Exception as exc:  # noqa: BLE001 - a broken plug-in is an error, not a stop
        gate.plugin_log[key] = f"error: {type(exc).__name__}"
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"[:200]}
    fn = getattr(mod, fn_name, None)
    if not callable(fn):
        gate.plugin_log[key] = "no_function"
        return {"status": "no_function"}
    snap, ledger0 = copy.deepcopy(payload), copy.deepcopy(gate.ledger)
    try:
        rep = fn(payload, ctx if isinstance(ctx, dict) else {}, gate)
    except Exception as exc:  # noqa: BLE001
        payload.clear()
        payload.update(snap)
        gate.ledger = ledger0
        gate.plugin_log[key] = f"error: {type(exc).__name__}"
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"[:200], "rolled_back": True}
    gate.plugin_log[key] = "ran"
    return {"status": "ran", "report": rep if isinstance(rep, dict) else {}}


def _run_plugins(fn_name: str, payload: Dict[str, Any], ctx: Optional[Dict[str, Any]], gate: Gate) -> Dict[str, Any]:
    """core-B then outer (tier order)."""
    return {m.rsplit(".", 1)[1].removeprefix("final_payload_router_"): _call_plugin(m, fn_name, payload, ctx, gate) for m in PLUGIN_MODULES}


def _written(plug: Dict[str, Any]) -> int:
    n = 0
    for v in plug.values():
        w = _d(_d(v).get("report")).get("written")
        n += w if isinstance(w, int) and not isinstance(w, bool) else 0  # a bad value from a plug-in is not a count and not an error
    return n


def _counts(gaps: List[Dict[str, Any]]) -> Tuple[Dict[str, int], Dict[str, int], Dict[str, int]]:
    """(open_by_kind, by_status, listed_by_kind). A ``listed_only`` gap is counted apart: nothing is searched for it, so it is not an open lookup."""
    by_kind: Dict[str, int] = {}
    by_state: Dict[str, int] = {}
    listed: Dict[str, int] = {}
    for g in gaps:
        if g.get("listed_only"):
            listed[g["kind"]] = listed.get(g["kind"], 0) + 1
            continue
        st = gap_status(g)
        by_state[st] = by_state.get(st, 0) + 1
        if g["state"] == "open":
            by_kind[g["kind"]] = by_kind.get(g["kind"], 0) + 1
    return dict(sorted(by_kind.items())), dict(sorted(by_state.items())), dict(sorted(listed.items()))


def _unjudged_steps(payload: Dict[str, Any]) -> List[str]:
    return [_s(rx.get("name")) for rx in _reactions(payload)
            if _s(rx.get("name")) and not rx.get("completion") and not rx.get("router_added") and not rx.get("source_route")]


def _not_checked(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Kinds whose finder had nothing to read (review B1): steps with no ``completion`` and nothing the router added. Anchoring off: ``source_off``;
    on but no answer for the step: ``no_answer``. Without this a zero ``missing_participant`` count would read as "checked, none"."""
    steps = _unjudged_steps(payload)
    if not steps:
        return {}
    return {"missing_participant": {"count": len(steps), "reason": "no_answer" if _anchoring_on() else "source_off", "steps": steps[:50]}}


def build_section(payload: Dict[str, Any], gate: Gate, today: str, paper_text: Optional[str] = None) -> Dict[str, Any]:
    """The whole ``payload["source_router"]`` for the payload as it is now, merged with the one already there and with the gate's ledger."""
    labelled = label_external_additions(payload, today)
    ids = find_missing_ids(payload)
    place, place_why = find_place_gaps(payload)
    steps, open_ends = find_missing_steps(payload)
    unsourced, unsourced_why = find_unsourced(payload, paper_text)
    found = ids + find_missing_participants(payload) + steps + find_missing_directions(payload) + place + unsourced
    ran = set(KINDS) - ({"missing_place_or_transport"} if place_why else set()) - ({"unsourced_element"} if unsourced_why else set())
    by_id = {g["id"]: g for g in found}
    keep = {gap_id("missing_participant", n, n) for n in _unjudged_steps(payload)}
    for gid, e in gate.ledger.items():  # what the plug-ins did comes first; planned not_checked rows only fill sources with no outcome
        e = copy.deepcopy(e)
        g = by_id.get(gid)
        if g is None:
            if e.get("state") != "closed" and e.get("kind") in ran and gid not in keep:
                e["state"], e["closed_by"] = "closed", "no_longer_a_gap"
            found.append(e)
            by_id[gid] = e
            continue
        # the finder wins (review N1): a ledger "closed" counts only when the final payload no longer has the gap; the tries are kept either way
        g["tries"] = _merge_tries(g["tries"], _l(e.get("tries")))
    if place and _compartment_on():
        for g in place:
            g["handled_by"] = "compartment_gaps"  # that stage does its own search and says what it asked; the router claims no search for it (review P5)
    for g in found:
        if g.get("state") == "open":
            g["tries"] = plan_tries(g, gate)
    prev = _d(payload.get(SECTION_KEY))
    gaps = merge_gaps(_l(prev.get("gaps")), found, ran, keep)
    not_built = ([f"missing_place_or_transport: {place_why}"] if place_why else []) + ([f"unsourced_element: {unsourced_why}"] if unsourced_why else [])
    by_kind, by_state, listed = _counts(gaps)
    plug_status = {**_d(prev.get("plugin_status")), **gate.plugin_log}
    return {"schema": SCHEMA, "mode": mode(), "lookups": gate.closed_reason or "open", "plugins": detect_plugins(), "plugin_status": dict(sorted(plug_status.items())),
            "kinds_not_built": not_built, "not_checked": _not_checked(payload),
            "gaps": gaps, "open_by_kind": by_kind, "by_status": by_state, "listed_by_kind": listed,
            "tiers": _labelled_counts(payload), "unsourced_added": labelled["unsourced_added"], "open_ends": open_ends}


def rolled_back_section(report: Any, payload: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """What ``payload["source_router"]`` becomes after the pre-freeze resolver refused and the stages were rolled back: the report the report stage kept in
    ``report["output_stages"]``, every closed gap set to ``rolled_back``. The counts that described the rolled-back writes are recomputed or dropped
    (review S5). None when there is no router report."""
    sec = _d(_d(_d(report).get("output_stages")).get(STAGE_REPORT))
    if not sec.get("gaps") and sec.get("schema") != SCHEMA:
        return None
    out = copy.deepcopy(sec)
    out["rolled_back"] = True
    out["gaps"] = [dict(g, state="rolled_back") if g.get("state") == "closed" else g for g in _l(out.get("gaps"))]
    out["open_gaps"] = [g for g in out["gaps"] if g.get("state") == "open"]
    out["open_by_kind"], out["by_status"], out["listed_by_kind"] = _counts(out["gaps"])
    out["tiers"], out["unsourced_added"] = {}, []
    if isinstance(payload, dict):  # the restored payload has no Rhea completion and no router write: say which steps nothing judged now (review N5)
        out["not_checked"] = _not_checked(payload)
        out["rolled_back_note"] = "the stages were rolled back: Rhea completions and router writes are gone from this payload"
    return out


# ---- the three stages -----------------------------------------------------------------------------------------------------------

def source_router_ids(payload: Dict[str, Any], ctx: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Stage 2: opens the gate, finds the id gaps and calls the id plug-ins (core-B's ``fill_ids(payload, ctx, gate)``, then outer's) when they exist."""
    if not enabled():
        return _off_report()
    gate = get_gate(ctx, fresh=True)
    ids = len(find_missing_ids(payload))
    plug = _run_plugins(PLUGIN_FILL_IDS, payload, ctx, gate)
    return {"mode": mode(), "lookups": gate.closed_reason or "open", "id_gaps": ids, "written": _written(plug), "plugins": plug}


def source_router_fill(payload: Dict[str, Any], ctx: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Stage 6: participants, bridge steps and transports. Counts the gaps for those kinds and calls the fill plug-ins (``fill(payload, ctx, gate)``)."""
    if not enabled():
        return _off_report()
    gate = get_gate(ctx)
    place, place_why = find_place_gaps(payload)
    n_part = sum(1 for g in find_missing_participants(payload) if g["state"] == "open")
    plug = _run_plugins(PLUGIN_FILL, payload, ctx, gate)
    return {"mode": mode(), "lookups": gate.closed_reason or "open", "participant_gaps": n_part,
            "direction_listed": len(find_missing_directions(payload)), "step_gaps": len(find_missing_steps(payload)[0]), "place_gaps": len(place),
            "place_gaps_unavailable": place_why, "written": _written(plug), "plugins": plug}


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
