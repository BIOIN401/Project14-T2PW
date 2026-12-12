"""OQ-18: a ChEBI id ships only if ChEBI agrees with the compound.

One stage of ``final_payload_stages.STAGES`` (registered BEFORE ``reaction_anchoring``, so anchoring never matches a participant on a
wrong id): ``crosscheck_chebi(payload, ctx) -> report``. It asks ChEBI (the record of each distinct id, once, through the ctx cache and
the ctx budgeted fetcher; no network of its own, no LLM, no database) whether the id belongs to the compound that carries it. This
touches the docstring promise of ``final_payload`` ("an existing id is never touched"): a contradicted id is now removed.

Cause (OQ-18 brief, verified): the wrong ids (irinotecan 105985, SN-38 161315, coenzyme A 1146900) are the PathBank ``compounds.chebi_id``
column itself; the mapping copies them unchanged to ``mapped_ids.chebi``, the candidate, ``chebi_id`` (``compound_resolution``), the
SBML and the drawing. Nothing asked ChEBI.

The rule, per compound row and per distinct ChEBI id it holds (top-level ``chebi_id``, ``mapped_ids.chebi``, the top candidate's
``mapped_ids.chebi``, ``db_row.chebi_id``):

* ChEBI answers 404 -> **drop**, reason ``chebi_id_not_in_chebi`` (the id does not exist), but ONLY after a known-good id (water,
  ``CANARY_ID``) answered 200 in the same run, asked once, at the first 404, never from the cache. If it did not, every 404 of the
  run is "no answer": the ids are kept, listed under ``unchecked_ids`` with their reason, and the report says ``canary: failed`` and
  ``skipped: <reason>``. The ChEBI host's own circuit (``open_hosts``) is read, not the fetcher's any-host ``circuit_open``.
* The stage runs twice live: before the pre-freeze resolver (the fill's ids) and again after it (``final_payload.prefreeze_with_final_fill``),
  because the resolver can still stamp a PathBank ChEBI id (all four ``resolve()`` call sites there are followed by it). The second pass judges
  EVERY id again, cheaply through the cache the first pass filled, so its report repeats the first pass's flags and unchecked ids: never add
  the two reports together. Idempotent: a second pass over an unchanged payload changes nothing.
* a ChEBI name / ascii name / synonym equals a name the PAPER gave the row (``name`` unless the resolver renamed the row, ``raw_name``,
  ``mapping_meta.query.name`` / ``full_name``, synonyms the database did not supply) -> **keep**.
* no paper name agrees, but the id is consistent with the row's own database record (a ChEBI name equals a name the row carries, OR the
  formula agrees ignoring hydrogen and charge, OR KEGG's own ChEBI cross-reference is this id) -> **keep, flagged**
  ``chebi_not_confirmed_by_paper_name``. Those three come from the same database row as the id, so they cannot prove the row is the right
  compound; they only separate "consistent with the row" from "nothing agrees".
* the record exists and NOTHING agrees -> **drop**, reason ``chebi_id_contradicted``.
* ChEBI cannot be reached (no fetcher and no cached answer, a refused request, a failure) -> **keep** and report it as unchecked
  (open question 1, default (a)); a later run with the cache gives the verdict. A drop never replaces the id with another (open question
  2, default (a)): the compound ends with no ChEBI id.

A drop writes ``mapping_meta.rejected_mapped_ids`` and runs ``compound_resolution._withhold_refused_identity`` (OQ-15), so the later fill
(``_plan``, ``refused_id_value``) and the pre-freeze resolver (C-078 veto) do not put it back; the PathBank id, name, KEGG, HMDB, PubChem,
CAS and DrugBank stay. Idempotent (a second pass changes nothing; an id that came back on a row this stage dropped is dropped again) and
fail open (the stage seam rolls a raising stage back). Name comparison reuses ``mapping.compound_confirm``; a ChEBI name is first
unescaped, stripped of tags and a trailing charge, and a leading ``(2S,4R)-`` group is also tried without it.
"""
from __future__ import annotations

import datetime
import html
import re
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urlsplit

from t2pw.clean_model.fill import sources as S
from t2pw.clean_model.fill.cache import Cache, request_key
from t2pw.mapping.compound_confirm import _forms_match, compound_name_parts, name_forms, name_variants

STAGE_NAME = "chebi_crosscheck"
FLAG_REASON = "chebi_not_confirmed_by_paper_name"
_TAGS = re.compile(r"<[^>]+>")
_CHARGE = re.compile(r"\(\d*[+\-−]\)$")
_STEREO = re.compile(r"^(?:\(\s*\d+[RSEZ](?:\s*,\s*\d+[RSEZ])*\s*\)-?)+")
CANARY_ID = "15377"  # water: a 404 for an id is believed only after this one answered 200 in the same run
_ERRORS_IN_A_ROW = 3  # failed requests in a row after which no further request is made (a dead network costs three, not a hundred)


class _NoAnswer(Exception):
    """ChEBI could not be asked (no fetcher, spent budget, circuit open, failure, an answer that is not a ChEBI record)."""


class _Net:
    """What ``sources.chebi_compound`` calls: the cache first (a cached record is free), then the fetcher. A 404 returns None (an answer:
    the id does not exist) and, like a failure, is never cached, so a later run asks again; a refusal or failure raises ``_NoAnswer``."""

    def __init__(self, fetcher: Any, cache: Any, today: str) -> None:
        self.fetcher, self.cache, self.today = fetcher, cache, today
        self.hits = self.requests = self.unanswered = self.in_a_row = 0
        self.stopped = ""
        self.canary = ""  # "" = not needed yet (no 404 seen), "ok" = the known-good id answered 200 in this run, "failed" = it did not

    def _check_canary(self) -> None:
        """A 404 is a verdict only if ChEBI answers a known-good id in this same run (never from the cache). One request, once."""
        before = int(getattr(self.fetcher, "refused", 0) or 0)
        self.requests += 1
        try:
            value = self.fetcher.get_json(f"{S.CHEBI}{CANARY_ID}/")
            ok = self._record(value) and _num(value.get("chebi_accession")) == CANARY_ID
        except Exception:  # noqa: BLE001 - any failure: no proof the service answers
            ok = False
        self.canary = "ok" if ok else "failed"
        if not ok:
            self.stopped = "fetcher_refused" if int(getattr(self.fetcher, "refused", 0) or 0) > before else "chebi_canary_failed"

    @staticmethod
    def _record(value: Any) -> bool:
        return isinstance(value, dict) and "chebi_accession" in value

    def get_json(self, url: str, params: Optional[Dict[str, Any]] = None) -> Any:
        key = request_key("json", url, params)
        hit = self.cache.get(key)
        if isinstance(hit, dict) and self._record(hit.get("value")):
            self.hits += 1
            return hit["value"]
        # the ChEBI host's OWN circuit (``_Budget.open_hosts``); the fetcher's any-host ``circuit_open`` says nothing about ChEBI
        if self.fetcher is not None and not self.stopped and urlsplit(str(url)).netloc.casefold() in getattr(self.fetcher, "open_hosts", ()):
            self.stopped = "chebi_circuit_open"
        if self.fetcher is None or self.stopped:
            self.unanswered += 1
            raise _NoAnswer(self.stopped or "no_fetcher")
        before = int(getattr(self.fetcher, "refused", 0) or 0)
        self.requests += 1
        try:
            value = self.fetcher.get_json(url, params)
        except Exception:  # noqa: BLE001 - FetchError, a refused request, a fake's error: all "no answer"
            self.in_a_row += 1
            if int(getattr(self.fetcher, "refused", 0) or 0) > before:
                self.stopped = "fetcher_refused"
            elif self.in_a_row >= _ERRORS_IN_A_ROW:
                self.stopped = "fetch_errors"
            self.unanswered += 1
            raise _NoAnswer("fetch_error")
        self.in_a_row = 0
        if value is None:
            if not self.canary:
                self._check_canary()
            if self.canary != "ok":  # the service may be answering 404 for everything: this 404 proves nothing
                self.unanswered += 1
                raise _NoAnswer(self.stopped or "chebi_canary_failed")
            return None
        if not self._record(value):
            self.unanswered += 1
            raise _NoAnswer("not_a_chebi_record")
        try:
            self.cache.put(key, url, params, value, self.today)
        except OSError:
            pass
        return value


def _num(value: Any) -> Optional[str]:
    m = re.search(r"\d+", "" if value is None else str(value))
    return m.group(0).lstrip("0") or None if m else None


def _d(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _l(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def _clean(name: Any) -> str:
    return _CHARGE.sub("", _TAGS.sub("", html.unescape(str(name or ""))).strip()).strip()


def _forms(names: List[Any], *, chebi_side: bool = False) -> Set[str]:
    out: Set[str] = set()
    for n in names:
        for v in name_variants(_clean(n)):
            out |= set(name_forms(v))
            if chebi_side:
                out |= set(name_forms(_STEREO.sub("", v)))
    return out


def _key(name: Any) -> str:
    return compound_name_parts(name)[1]


def _atoms(formula: Any) -> Dict[str, int]:
    text = re.sub(r"[+\-−]\d*$", "", str(formula or "").replace(" ", ""))
    out: Dict[str, int] = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", text):
        if el != "H":
            out[el] = out.get(el, 0) + int(n or 1)
    return out


def _row_formula(row: Dict[str, Any]) -> str:
    enr = _d(_d(row.get("enrichment")).get("compound"))
    return str(enr.get("formula") or _d(enr.get("kegg")).get("formula") or "")


def _kegg_chebi(row: Dict[str, Any]) -> Optional[str]:
    return _num(_d(_d(_d(_d(row.get("enrichment")).get("compound")).get("kegg")).get("cross_references")).get("chebi_id"))


def _database_names(row: Dict[str, Any]) -> List[Any]:
    """Names the database (not the paper) put on the row."""
    meta, enr = _d(row.get("mapping_meta")), _d(_d(row.get("enrichment")).get("compound"))
    out: List[Any] = [meta.get("resolved_name"), row.get("short_name"), enr.get("primary_name"), *_l(enr.get("synonyms")),
                      _d(enr.get("kegg")).get("primary_name"), *_l(_d(enr.get("kegg")).get("synonyms"))]
    for c in _l(meta.get("candidates")):
        out += [_d(c).get("name"), _d(c).get("short_name")]
    return out


def _paper_names(row: Dict[str, Any]) -> List[str]:
    """Names the PAPER gave the row. After the resolver a renamed row's ``name`` is the database's, and ``raw_name`` / ``query`` the paper's."""
    q = _d(_d(row.get("mapping_meta")).get("query"))
    raw, name = row.get("raw_name"), row.get("name")
    renamed = isinstance(raw, str) and raw.strip() != "" and raw != name
    names = [q.get("name"), q.get("full_name"), raw if renamed else None, None if renamed else name]
    known = {_key(n) for n in _database_names(row) + ([name] if renamed else [])}
    names += [s for s in _l(row.get("synonyms")) if isinstance(s, str) and _key(s) not in known]
    return [n for n in names if isinstance(n, str) and n.strip()]


def _row_names(row: Dict[str, Any]) -> List[Any]:
    """Every name the row carries (the paper's and the database's)."""
    meta, enr = _d(row.get("mapping_meta")), _d(_d(row.get("enrichment")).get("compound"))
    top = _d(_l(meta.get("candidates"))[0]) if _l(meta.get("candidates")) else {}
    return [row.get("name"), row.get("short_name"), row.get("raw_name"), *_l(row.get("synonyms")), meta.get("resolved_name"),
            top.get("name"), enr.get("primary_name"), *_l(enr.get("synonyms"))]


def _ids_of(row: Dict[str, Any]) -> Dict[str, List[str]]:
    """``{digits: [tier, ...]}`` of every ChEBI id the row holds, in the order found."""
    meta = _d(row.get("mapping_meta"))
    top = _d(_l(meta.get("candidates"))[0]) if _l(meta.get("candidates")) else {}
    out: Dict[str, List[str]] = {}
    for tier, value in (("chebi_id", row.get("chebi_id")), ("mapped_ids.chebi", _d(row.get("mapped_ids")).get("chebi")),
                        ("candidate", _d(top.get("mapped_ids")).get("chebi") or top.get("chebi")),
                        ("db_row", _d(row.get("db_row")).get("chebi_id"))):
        n = _num(value)
        if n:
            out.setdefault(n, []).append(tier)
    return out


def _judge(row: Dict[str, Any], cid: str, info: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if info is None:
        return {"verdict": "drop", "reason": "chebi_id_not_in_chebi"}
    theirs = _forms([info.get("name"), info.get("ascii_name"), *(info.get("synonyms") or [])], chebi_side=True)
    if _forms_match(sorted(_forms(_paper_names(row))), theirs):
        return {"verdict": "keep"}
    via = []
    if _forms_match(sorted(_forms(_row_names(row))), theirs):
        via.append("database_name")
    mine, other = _atoms(_row_formula(row)), _atoms(info.get("formula"))
    if mine and other and mine == other:
        via.append("formula")
    if _kegg_chebi(row) == cid:
        via.append("kegg_cross_reference")
    if via:
        return {"verdict": "flag", "reason": FLAG_REASON, "via": via}
    return {"verdict": "drop", "reason": "chebi_id_contradicted"}


def _strip_id(row: Dict[str, Any], cid: str) -> None:
    """Remove ChEBI id ``cid`` wherever the row still carries it (after ``_withhold_refused_identity``: the db_row copy, the lineage
    source entry, and anything an exemption of the OQ-15 reader left)."""
    meta = _d(row.get("mapping_meta"))
    holders = [(row, "chebi_id"), (row, "chebi"), (meta, "chebi_id"), (meta, "chebi"), (_d(row.get("mapped_ids")), "chebi"),
               (_d(row.get("db_row")), "chebi_id")]
    for cand in _l(meta.get("candidates"))[:1]:
        holders += [(_d(cand), "chebi"), (_d(_d(cand).get("mapped_ids")), "chebi")]
    for holder, key in holders:
        if _num(holder.get(key)) == cid:
            holder.pop(key)
    for entry in _l(row.get("provenance_lineage")):
        srcs = _l(_d(entry).get("sources"))
        kept = [s for s in srcs if not (_d(s).get("source_type") == "chebi" and _num(_d(s).get("source_id")) == cid)]
        if len(kept) != len(srcs):
            entry["sources"] = kept


def _strip_fill_entry(payload: Dict[str, Any], row: Dict[str, Any], cid: str) -> None:
    """A D-W12 fill record that says it wrote this id on this row would be false once the id is gone. The record names the row as it
    was when the fill ran (the paper's name); after the resolver the row's ``name`` is the database's, so the paper names count too."""
    names = {row.get("name"), row.get("raw_name"), *_paper_names(row)}
    fill = _d(payload.get("final_payload_fill"))
    entries = _l(fill.get("entries"))
    kept = [e for e in entries if not (_d(e).get("kind") == "compound" and _d(e).get("field") == "chebi_id"
                                       and _d(e).get("entity") in names and _num(_d(e).get("accession")) == cid)]
    if len(kept) != len(entries):
        fill["entries"], fill["written"] = kept, len(kept)
        by = _d(fill.get("by_field"))
        if by.get("compound.chebi_id"):
            by["compound.chebi_id"] -= len(entries) - len(kept)
            if by["compound.chebi_id"] <= 0:
                by.pop("compound.chebi_id")


def _drop(payload: Dict[str, Any], row: Dict[str, Any], cid: str) -> bool:
    """Remove the id; True when the refusal is recorded where the OQ-15 reader honours it."""
    from t2pw.pwml.compound_resolution import _refused_value, _withhold_refused_identity, honoured_refused_ids
    meta = row["mapping_meta"] = dict(_d(row.get("mapping_meta")))
    rejected = dict(_d(meta.get("rejected_mapped_ids")))
    if _refused_value(rejected.get("chebi", "")) not in ("", _refused_value(cid)):
        rejected.setdefault("chebi_id", "CHEBI:" + cid)  # "chebi" holds another refusal; the reader maps both keys to one namespace
    else:
        rejected["chebi"] = "CHEBI:" + cid
    meta["rejected_mapped_ids"] = rejected
    if _refused_value(cid) in honoured_refused_ids(row).get("chebi", ()):
        new, _ = _withhold_refused_identity(row)
        if new is not row:  # nothing came off: it hands the row itself back
            row.clear()
            row.update(new)
    _strip_id(row, cid)
    _strip_fill_entry(payload, row, cid)
    return _refused_value(cid) in honoured_refused_ids(row).get("chebi", ())  # False: both chebi keys hold other refusals (very rare)


def crosscheck_chebi(payload: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    from t2pw.pwml.compound_resolution import _refused_value, honoured_refused_ids
    rows = [r for r in _l(_d(payload.get("entities")).get("compounds")) if isinstance(r, dict)]
    report: Dict[str, Any] = {"rows_with_chebi_id": 0, "ids_judged": 0, "keep": 0, "keep_flagged": 0, "dropped": 0, "unchecked": 0,
                              "already_refused_skipped": 0, "requests": 0, "cache_hits": 0, "stopped": "", "canary": "", "skipped": "",
                              "entries": [], "unchecked_ids": []}
    today = str(ctx.get("today") or datetime.date.today().isoformat())
    net = _Net(ctx.get("fetcher"), ctx["cache"] if ctx.get("cache") is not None else Cache(), today)
    records: Dict[str, Any] = {}

    def record(cid: str) -> Any:
        if cid not in records:
            try:
                records[cid] = ("ok", S.chebi_compound(net, cid))
            except _NoAnswer as exc:  # no verdict, not a drop; the reason goes into the report
                records[cid] = ("unreachable", str(exc))
            except Exception:  # noqa: BLE001 - a record that lacks a field chebi_compound reads
                records[cid] = ("unreachable", "not_a_chebi_record")
        return records[cid]

    for row in rows:
        ids = _ids_of(row)
        if not ids:
            continue
        report["rows_with_chebi_id"] += 1
        meta = _d(row.get("mapping_meta"))
        prev = _d(meta.get("chebi_crosscheck"))
        honoured = honoured_refused_ids(row).get("chebi", set())
        pending: List[Dict[str, Any]] = []
        for cid, tiers in ids.items():
            if prev.get("verdict") == "dropped" and _num(prev.get("id")) == cid:  # an id that came back on a row this stage dropped
                pending.append({"cid": cid, "tiers": tiers, "verdict": "drop", "reason": prev.get("reason") or "chebi_id_contradicted",
                                "info": None, "again": True})
                continue
            if _refused_value(cid) in honoured:  # refused by someone else's rule (OQ-14 / OQ-15): not this stage's to judge or touch
                report["already_refused_skipped"] += 1
                continue
            status, info = record(cid)
            report["ids_judged"] += 1
            if status == "unreachable":
                report["unchecked"] += 1
                report["unchecked_ids"].append({"entity": row.get("name"), "chebi_id": "CHEBI:" + cid, "reason": info})
                continue
            pending.append({"cid": cid, "tiers": tiers, "info": info, **_judge(row, cid, info)})
        for p in pending:
            cid, info, v = p["cid"], p["info"] or {}, p["verdict"]
            name = row.get("name")
            if v == "keep":
                report["keep"] += 1
                if _num(prev.get("id")) == cid and prev.get("verdict") == "flagged":  # the flag followed older, weaker evidence
                    _d(row.get("mapping_meta")).pop("chebi_crosscheck", None)
                continue
            line = {"entity": name, "pathbank_compound_id": row.get("pathbank_compound_id") or _d(row.get("mapped_ids")).get("pathbank_compound_id")
                    or row.get("db_id"), "chebi_id": "CHEBI:" + cid, "tiers": p["tiers"], "verdict": "dropped" if v == "drop" else "flagged",
                    "reason": p["reason"], "chebi_name": info.get("name"), "chebi_formula": info.get("formula"),
                    "row_formula": _row_formula(row) or None, "kegg_chebi_id": _kegg_chebi(row),
                    "action": "removed" if v == "drop" else "kept"}
            if v == "flag":
                line["consistent_via"] = p["via"]
                report["keep_flagged"] += 1
            else:
                report["dropped"] += 1
            mark = {"id": "CHEBI:" + cid, "verdict": line["verdict"], "reason": p["reason"], "chebi_name": info.get("name")}
            if v == "drop" and not _drop(payload, row, cid):
                line["refusal_recorded"] = False
            row["mapping_meta"] = dict(_d(row.get("mapping_meta")))
            if not (v == "flag" and _d(row["mapping_meta"].get("chebi_crosscheck")).get("verdict") == "dropped"):  # a drop outranks a flag
                row["mapping_meta"]["chebi_crosscheck"] = mark
            if not p.get("again"):
                report["entries"].append(line)
    # "skipped": the canary failed, so no 404 of this run was believed (the ids that 404'd are in unchecked_ids, kept)
    report.update(requests=net.requests, cache_hits=net.hits, stopped=net.stopped, canary=net.canary,
                  skipped=net.stopped if net.canary == "failed" else "")
    return report
