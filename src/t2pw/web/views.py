"""Pure helpers for the public pages (W6): no FastAPI, no I/O except path checks.

* ``scrub``           - strip server paths out of any text shown to a user;
* ``search_organisms``- server-side organism search (HTMX datalist);
* ``parse_pmids``     - PubMed ID field -> ids;
* ``item_view``       - one store item -> the dict the templates render;
* ``resolve_download``- a download request -> a file inside the item's own worker dir.

Everything that reaches a template as text is either a fixed sentence written here or
passes through ``scrub``; user data is left raw for Jinja's autoescape.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from t2pw.service.pathway import (
    KIND_AMBIGUOUS,
    KIND_CONTRACT,
    KIND_CRASH,
    KIND_LLM,
    KIND_NETWORK,
    KIND_NO_REACTIONS,
    IMAGE_SVG_NAME,
    KIND_TIMEOUT,
    PATHBANK_MARKER,
    STATUS_ERROR,
    STATUS_FAIL,
    STATUS_PASS,
    STATUS_SCOPE_CONFLICT,
    STATUS_TIMEOUT,
)
from t2pw.service.driver_bridge import CODE_NO_INPUT, CODE_UNSUPPORTED
from t2pw.vision.refusal import pwml_only_diagnostic, pwml_only_result
from t2pw.web.retry import MAX_RETRIES

MAX_ATTEMPTS = MAX_RETRIES + 1
SID_RE = re.compile(r"[0-9a-f]{32}")  # always .fullmatch: "$" would accept a trailing newline

def job_url(base_url: str, submission_id: str) -> str:
    """THE canonical link to a job page; use it for every job link (pages, emails).

    ``submission_id`` is the store's submission id: ``JobStore.submit`` returns a random
    uuid4 hex string, so it is unguessable and is the job's credential. (Item integer ids
    are never put in a URL.) Pure: no app, no I/O.
    """
    if not SID_RE.fullmatch(str(submission_id)):
        raise ValueError("not a submission id")
    return f"{base_url.rstrip('/')}/job/{submission_id}"


# -- text hygiene --------------------------------------------------------------------

_WIN_PATH = re.compile(r"[A-Za-z]:[\\/][^\s'\"<>|]*")
_UNC_PATH = re.compile(r"\\\\[^\s'\"<>|]+")
_POSIX_PATH = re.compile(r"(?<![\w/.:~-])/(?:[\w.\-~]+/)+[\w.\-~]*")


def scrub(text: Any, limit: int = 600) -> str:
    """Replace anything that looks like a filesystem path; cap the length."""
    s = "" if text is None else str(text)
    for rx in (_WIN_PATH, _UNC_PATH, _POSIX_PATH):
        s = rx.sub("[server path]", s)
    return s if len(s) <= limit else s[: limit - 1] + "…"


def fmt_time(epoch: Optional[float]) -> str:
    if not epoch:
        return ""
    return time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(epoch))


# -- form helpers --------------------------------------------------------------------

_PMID = re.compile(r"^(?:pmid:?)?(\d{1,9})$", re.I)


def parse_pmids(text: str) -> Tuple[List[str], List[str]]:
    """``(ids, bad_tokens)``; accepts commas, semicolons and whitespace; de-duplicates."""
    ids: List[str] = []
    bad: List[str] = []
    for tok in re.split(r"[\s,;]+", text.strip()):
        if not tok:
            continue
        m = _PMID.match(tok)
        if not m:
            bad.append(tok[:30])
        elif m.group(1) not in ids:
            ids.append(m.group(1))
    return ids, bad


def _match_tier(text: str, q: str) -> Optional[int]:
    """0 exact, 1 starts with, 2 a word/bracket starts with, 3 contains; None for no match."""
    if text == q:
        return 0
    if text.startswith(q):
        return 1
    if (" " + q) in text or ("(" + q) in text:
        return 2
    return 3 if q in text else None


def search_organisms(organisms: Sequence[Any], q: str, limit: int = 30) -> List[Any]:
    """Match the scientific label and the common name ("mouse", "yeast"); a genus
    abbreviation also works ("E. coli" finds "Escherichia coli"). Exact, then starts-with,
    then word-start, then substring; within a tier species with pathways, then the shorter label."""
    q = q.strip().casefold()
    if not q:
        return []
    q_abbr = q.replace(".", "")
    hits = []
    for o in organisms:
        label = o.label.casefold()
        tiers = [_match_tier(label, q), _match_tier((o.common_name or "").casefold(), q)]
        head, _, rest = label.partition(" ")
        if rest:  # "escherichia coli" -> "e coli": prefix/exact only, substrings would be noise
            t = _match_tier(head[0] + " " + rest, q_abbr)
            tiers.append(t if t is not None and t <= 1 else None)
        best = min((t for t in tiers if t is not None), default=None)
        if best is not None:
            hits.append((best, not o.has_pathways, len(o.label), o))
    hits.sort(key=lambda h: h[:3])
    return [h[3] for h in hits[:limit]]


# -- item view-model -----------------------------------------------------------------

_KIND_TEXT = {
    KIND_TIMEOUT: "the run took too long",
    KIND_LLM: "the language-model service did not return a usable answer",
    KIND_NETWORK: "a network service could not be reached",
    KIND_CRASH: "the run stopped unexpectedly",
    KIND_CONTRACT: "the extracted pathway failed the quality checks",
    KIND_AMBIGUOUS: "the extracted pathway failed the quality checks",
    KIND_NO_REACTIONS: "no reactions could be extracted from the sources",
}


#: F6: a run that failed gives neither file, and the page says so (the drawing and the SBML are the deliverables)
NO_FILES = " No drawing and no SBML file were made for it."


def _kind_text(kind: str) -> str:
    return _KIND_TEXT.get(kind, "an unexpected problem occurred")


def _badge_for(item: Dict[str, Any]) -> Tuple[str, Optional[str]]:
    """(status for ``status_badge``, optional label)."""
    state, res = item["state"], item.get("result")
    if state == "queued":
        return ("queued", "Retrying") if item["attempt"] > 0 else ("queued", None)
    if state == "running":
        return "running", None
    res = res or {}
    rs = (res.get("release_status") or {}).get("status")
    if rs == "review_required":
        return "review_required", None
    if pwml_only_diagnostic(res):  # F6: only database identifiers or species are missing; the drawing and the SBML are offered
        return "done", "No PWML"
    if rs == "diagnostic_only":
        return "failed", "Diagnostic only"
    if res.get("status") == STATUS_PASS:
        return "done", None
    if pwml_only_result(res):
        return "done", "No PWML"
    if res.get("status") in (STATUS_FAIL, STATUS_TIMEOUT, STATUS_ERROR, STATUS_SCOPE_CONFLICT):
        return res["status"], None
    return "failed", None


def _failure_text(res: Dict[str, Any], attempts: int) -> str:
    status, kind = res.get("status"), res.get("failure_kind") or ""
    if status == STATUS_SCOPE_CONFLICT:
        return ("The papers found appear to describe a different pathway or organism than the one "
                "you asked for. Check the name and the organism, or give the paper yourself "
                "(pasted text, a PubMed ID or a file).")
    if CODE_UNSUPPORTED in (res.get("issue_codes") or []):  # BR: refused before any run
        return ("This pathway was not run because the request cannot be used as given: "
                f"{scrub(res.get('message')).rstrip('.')}.")
    if CODE_NO_INPUT in (res.get("issue_codes") or []) and kind != KIND_NETWORK:  # F4 (an outage keeps the retry text below): an input could not be read; say which
        return ("Nothing was run because an input could not be used: "
                f"{scrub(res.get('message')).rstrip('.')}. Fix or remove that input and submit again.")
    if kind == KIND_NO_REACTIONS:
        return ("No reactions could be extracted from the sources. Try another paper, or give the paper "
                "yourself (pasted text, a PubMed ID or a file).")
    if kind in (KIND_CONTRACT, KIND_AMBIGUOUS):
        return ("The extracted pathway did not pass the quality checks. "
                "A different or richer source may help.")
    if kind in _KIND_TEXT or status in (STATUS_TIMEOUT, STATUS_ERROR):
        return (f"This pathway could not be completed after {attempts} "
                f"attempt{'s' if attempts != 1 else ''} because {_kind_text(kind)}. "
                "This is usually temporary: you can submit it again.")
    return "This pathway could not be built."


def _title(item: Dict[str, Any]) -> str:
    sc = item["request"].scope
    return sc.requested_pathway.strip() or f"Pathway {item['position'] + 1}"


def _inputs_line(item: Dict[str, Any]) -> str:
    r = item["request"]
    bits = []
    if r.pmids:
        bits.append(f"{len(r.pmids)} PubMed ID{'s' if len(r.pmids) != 1 else ''}")
    if r.texts:
        bits.append("pasted text")
    if r.pdf_paths:
        bits.append(f"{len(r.pdf_paths)} file{'s' if len(r.pdf_paths) != 1 else ''}")
    return ", ".join(bits) or "pathway name"


_OMITTED = re.compile(r"omitted_from_pwml:(\d{1,9})_processes\+(\d{1,9})_actors")
_COUNT_LABELS = (("reactions", "Reactions"), ("transports", "Transports"),
                 ("interactions", "Interactions"), ("proteins", "Proteins"))


def _count(counts: Dict[str, Any], key: str) -> Optional[int]:
    """A non-negative int from the result's counts (top level, else its ``pwml`` block)."""
    pw = counts.get("pwml")
    for src in (counts, pw if isinstance(pw, dict) else {}):
        v = src.get(key)
        if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
            return v
    return None


def review_why(res: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Why a review_required run needs review, from the result's own fields, or ``None``.

    Uses only ``counts`` and ``release_status`` (``missing_anchors``, ``reasons``). It does
    not read any file. ``expansion_blocked_reason``, ``retrieval_attempts`` and
    ``completeness`` are deliberately NOT shown: the E2E-2 audit (F4, F5) found them
    misreporting. Anything missing or malformed is simply left out.
    """
    counts = res.get("counts")
    rs = res.get("release_status")
    counts = counts if isinstance(counts, dict) else {}
    rs = rs if isinstance(rs, dict) else {}
    out: Dict[str, Any] = {"counts": [], "no_reactions": False, "anchors": [], "omitted": ""}
    for key, label in _COUNT_LABELS:
        n = _count(counts, key)
        if n is not None:
            out["counts"].append({"label": label, "n": n})
            if key == "reactions" and n == 0:
                out["no_reactions"] = True
    anchors = rs.get("missing_anchors")
    if isinstance(anchors, list):
        out["anchors"] = [scrub(a, 80) for a in anchors[:20] if isinstance(a, str) and a.strip()]
    reasons = rs.get("reasons")
    for r in reasons if isinstance(reasons, list) else []:
        m = _OMITTED.fullmatch(r) if isinstance(r, str) else None
        if m and (int(m.group(1)) or int(m.group(2))):
            procs, actors = int(m.group(1)), int(m.group(2))
            bits = ([f"{procs} process{'' if procs == 1 else 'es'}"] if procs else []) +                    ([f"{actors} actor{'' if actors == 1 else 's'}"] if actors else [])
            out["omitted"] = (" and ".join(bits) + " found in the sources "
                              "left out of the PWML by the strict quality checks.")
            break
    return out if (out["counts"] or out["anchors"] or out["omitted"]) else None


def item_view(item: Dict[str, Any], history: List[Dict[str, Any]], sid: str, drawing: bool = True) -> Dict[str, Any]:
    """Everything a template needs for one item. Links are server-built from ``sid`` and
    the item position; no stored path ever reaches the result."""
    state, res = item["state"], item.get("result") or {}
    pos = item["position"]
    base = f"/job/{sid}/{pos}"
    badge, badge_label = _badge_for(item)
    rs = (res.get("release_status") or {}).get("status")
    attempts_done = len([h for h in history if h["finished_at"]])
    view: Dict[str, Any] = {
        "pos": pos, "number": pos + 1, "title": _title(item),
        "organism": item["request"].scope.requested_organism,
        "inputs": _inputs_line(item), "href": base,
        "state": state, "finished": state == "finished",
        "badge": badge, "badge_label": badge_label,
        "attempt": item["attempt"], "max_attempts": MAX_ATTEMPTS,
        "review_required": rs == "review_required",
        "pwml_refused": pwml_only_result(res) and drawing,  # VIS-37: the PWML exporter alone refused, so the vision panel still applies
        "message": scrub(res.get("message")) if res else "",
        "warnings": [scrub(w) for w in res.get("warnings", [])] if res else [],
        "review_why": review_why(res) if rs == "review_required" and state == "finished" else None,
        "downloads": {"pwml": None, "image": None, "reports": []},
        "failed": False, "headline": "", "detail": "",
    }

    if state == "queued" and item["attempt"] == 0:
        view["headline"] = "Waiting in the queue"
        view["detail"] = ("It starts when earlier pathways finish. Once started, a run takes "
                          "about 20 to 60 minutes, and is stopped after 90 minutes.")
    elif state == "queued":
        last = history[-1] if history else {}
        view["headline"] = "Retrying automatically"
        view["detail"] = (f"Attempt {item['attempt']} of {MAX_ATTEMPTS} ended because "
                          f"{_kind_text(last.get('failure_kind') or '')}. "
                          f"Attempt {item['attempt'] + 1} is queued.")
    elif state == "running":
        view["headline"] = f"Running (attempt {item['attempt']} of {MAX_ATTEMPTS})"
        view["detail"] = ("This takes about 20 to 60 minutes (a run is stopped after 90 minutes). You can close this page and come back "
                          "to the same link.")
    elif rs == "review_required":
        view["headline"] = "Needs review"
        view["detail"] = ("A PWML was produced, but it is incomplete or uncertain in places and must "
                          "be checked by a person before use. "
                          + ("See why this needs review below." if view["review_why"] else "Read the warnings below."))
    elif rs == "diagnostic_only" and not view["pwml_refused"]:
        view["failed"] = True
        view["headline"] = "No usable PWML"
        view["detail"] = ("The run finished but what it found is not complete or consistent enough to draw, so it is not offered as a result. "
                          "The reports below may show why." + NO_FILES)
    elif res.get("status") == STATUS_PASS:
        view["headline"] = "Done"
        view["detail"] = "The pathway was built and passed the strict checks."
    elif view["pwml_refused"]:  # VIS-37: only the PWML exporter refused; the drawing and the other formats are fine
        view["headline"] = "No PathWhiz file; drawing and SBML below, if they can be made"
        view["detail"] = ("The PathWhiz (PWML) file could not be made for this run. The drawing and the SBML file below are built from the same pathway data. "
                          "If a view cannot be made, the panel below says why."
                          + (" Some proteins have no UniProt or DrugBank identifier, or no species, in the sources; they are drawn and marked as such."
                             if pwml_only_diagnostic(res) else ""))
    else:
        view["failed"] = True
        view["headline"] = "Could not build this pathway"
        view["detail"] = _failure_text(res, max(attempts_done, 1)) + NO_FILES

    # lifecycle steps
    if state == "queued":
        steps = [("Queued", "current"), ("Running", "pending"), ("Finished", "pending")]
        if item["attempt"]:
            steps[0] = ("Queued for a retry", "current")
    elif state == "running":
        steps = [("Queued", "done"), ("Running", "current"), ("Finished", "pending")]
    else:
        steps = [("Queued", "done"), ("Running", "done"),
                 ("Finished", "failed" if view["failed"] else "done")]
    view["steps"] = [{"label": a, "state": b} for a, b in steps]

    # attempts table
    rows = []
    for h in history:
        if h["finished_at"] is None:
            outcome = "In progress"
        else:
            outcome = {"pass": "Passed", "fail": "Failed", "timeout": "Timed out",
                       "error": "Error", "scope_conflict": "Scope conflict"}.get(h["status"], "Ended")
            quiet = view["pwml_refused"] and h is history[-1] and h["status"] == STATUS_FAIL
            if quiet:  # the panel's wording: the drawing and the other files are fine, only PWML is missing
                outcome = "PWML: not available for this run (%s)" % " ".join(str(res.get("message") or "the PWML exporter refused").split())[:160]
            if h["will_retry"] or h["retried"]:
                outcome += ", retried"
            if not quiet and h["status"] != STATUS_PASS and h.get("failure_kind"):
                outcome += f" ({_kind_text(h['failure_kind'])})"
        rows.append([str(h["attempt"]), fmt_time(h["started_at"]), fmt_time(h["finished_at"]) or "-",
                     outcome])
    view["attempt_rows"] = rows

    # downloads (links only; the files are resolved at request time)
    if view["finished"] and res:
        d = view["downloads"]
        if res.get("pwml_path") and rs in ("release_ready", "review_required"):
            d["pwml"] = {"href": f"{base}/file/pwml", "name": Path(str(res["pwml_path"])).name}
        elif res.get("pwml_path"):
            view["warnings"].append(
                "A PWML file exists but its release status is missing or diagnostic-only, "
                "so it is not offered for download.")
        if res.get("image_path"):
            png = Path(str(res["image_path"]))
            svg = png.with_name(IMAGE_SVG_NAME)  # W12: vector twin; old jobs have only the PNG
            d["image"] = {"href": f"{base}/file/image",
                          "svg": f"{base}/file/svg" if svg.is_file() and svg.stat().st_size else "",
                          "pathbank": png.with_name(PATHBANK_MARKER).is_file()}
        d["reports"] = [{"name": k, "href": f"{base}/file/report/{k}"}
                        for k in sorted(res.get("report_paths", {})) if _SAFE_KEY.match(k)]
        if res.get("status") == STATUS_PASS and not d["pwml"]:
            view["warnings"].append("The run finished without a PWML file.")
    return view


_SAFE_KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}$")

# -- downloads -----------------------------------------------------------------------

_MEDIA = {
    ".pwml": "application/xml", ".xml": "application/xml", ".json": "application/json",
    ".txt": "text/plain", ".csv": "text/csv", ".png": "image/png", ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg", ".gif": "image/gif", ".webp": "image/webp", ".svg": "image/svg+xml",
}
_IMAGE_TYPES = {"image/png", "image/jpeg", "image/gif", "image/webp", "image/svg+xml"}


def resolve_download(item: Dict[str, Any], kind: str, name: str, work_root: Path | str
                     ) -> Optional[Tuple[Path, str, str, bool]]:
    """``(path, download_name, media_type, inline)`` or ``None`` (-> 404).

    The file is looked up by *key* in the item's own persisted result, never by a path
    from the URL, and must then resolve to a regular file under
    ``<work_root>/item-<id>/attempt-<n>/out/``: that item's own worker output directory.
    Anything else (another item's directory, ``..``, a symlink out, the attempt's
    request.json or child.log) is refused.
    """
    res = item.get("result") or {}
    rs = (res.get("release_status") or {}).get("status")
    if kind == "pwml":
        raw = res.get("pwml_path") if rs in ("release_ready", "review_required") else None
    elif kind == "image":
        raw = res.get("image_path")
    elif kind == "svg":  # W12: pathway.svg beside the PNG, found through the same persisted image_path
        raw = str(Path(str(res["image_path"])).with_name(IMAGE_SVG_NAME)) if res.get("image_path") else None
    elif kind == "report" and _SAFE_KEY.match(name or ""):
        raw = (res.get("report_paths") or {}).get(name)
    else:
        raw = None
    if not raw:
        return None
    try:
        path = Path(str(raw)).resolve(strict=True)
        rel = path.relative_to((Path(work_root) / f"item-{item['id']}").resolve())
    except (OSError, ValueError):
        return None
    if len(rel.parts) < 3 or not rel.parts[0].startswith("attempt-") or rel.parts[1] != "out":
        return None
    if not path.is_file():
        return None
    media = _MEDIA.get(path.suffix.lower(), "application/octet-stream")
    if kind in ("image", "svg") and media not in _IMAGE_TYPES:
        return None
    if kind == "svg" and media != "image/svg+xml":
        return None
    safe = re.sub(r"[^\w.\-]", "_", path.name, flags=re.ASCII)[:120] or "download"
    return path, safe, media, kind in ("image", "svg")
