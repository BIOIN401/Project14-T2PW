import contextlib
import hashlib
import json
import logging
import math
import os
import random
import threading
import time
from contextvars import ContextVar
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx
from dotenv import load_dotenv
from openai import OpenAI
from openai import RateLimitError, APIError, APITimeoutError, AuthenticationError, BadRequestError
from t2pw.paths import PROJECT_ROOT

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# Load .env reliably (project root = folder containing "src")
# -----------------------------------------------------------------------------
ENV_PATH = PROJECT_ROOT / ".env"
# ``override=True`` lets .env beat the process environment, which would make a per-run
# override impossible. The per-run vLLM knobs are therefore read BEFORE dotenv and put back
# AFTER it, so a process-set ``T2PW_LLM_PROVIDER`` / ``VLLM_*`` always wins; every other
# variable behaves exactly as before.
_PER_RUN_NAMES = (
    "T2PW_LLM_PROVIDER", "T2PW_LLM_MODEL",
    "VLLM_BASE_URL", "VLLM_MODEL", "VLLM_API_KEY", "VLLM_MAX_TOKENS",
)
_PER_RUN_ENV = {k: os.environ[k] for k in _PER_RUN_NAMES if k in os.environ}
load_dotenv(dotenv_path=ENV_PATH, override=True)
os.environ.update(_PER_RUN_ENV)

#: ``T2PW_LLM_PROVIDER`` (per run, process environment) wins over ``LLM_PROVIDER`` (.env).
PROVIDER = (os.getenv("T2PW_LLM_PROVIDER") or os.getenv("LLM_PROVIDER", "local") or "local").strip().lower()
#: Used by ``configured_max_tokens`` for ``vllm`` instead of the OpenRouter budget variables.
VLLM_DEFAULT_MAX_TOKENS = 16_000
#: ``VLLM_MAX_TOKENS`` is clamped to this range (same bounds as the UI defaults). It must also be
#: smaller than the server's ``--max-model-len`` minus the prompt, or vLLM answers 400.
VLLM_MIN_MAX_TOKENS, VLLM_MAX_MAX_TOKENS = 500, 128_000
_VLLM_400_HINT = (
    "vLLM rejected the request. If the message says the prompt plus max_tokens exceeds the "
    "model's maximum context length, lower VLLM_MAX_TOKENS or start the server with a larger "
    "--max-model-len; otherwise check that VLLM_MODEL names the model the server is serving."
)

#: One provider request's wall-clock ceiling, in seconds. Read ONCE, here, and
#: applied to BOTH client constructions below and to every request either retry
#: loop issues. Nothing set a timeout before, so the READ ceiling was the SDK's
#: own 600 s default: 300 s is tighter on every phase and looser on none, which
#: is what :func:`_timeout` guarantees and a bare float would not. A bad, non-
#: positive or non-finite value falls back rather than raising: an operator's
#: typo must not make this module unimportable, and ``inf``/``nan`` must not
#: reopen the unbounded request that this whole block exists to close.
DEFAULT_REQUEST_TIMEOUT_SECONDS = 300.0
#: The SDK's own connect default, preserved. A bare float overwrites it with the
#: full request ceiling, so a black-holed endpoint would cost 300 s per connect
#: instead of 5 s -- 60x MORE permissive than the base this patch replaces.
CONNECT_TIMEOUT_SECONDS = 5.0
#: The SDK retries internally, invisibly to the loops below, defaulting to 2: one
#: create() is really 3 HTTP attempts, so a "300 s" request truly costs 900 s+
#: and no computed budget could hold it. Pinned to 0 -- this module's own loop is
#: the retry authority (8 attempts, 1-20 s backoff, wider exception coverage),
#: and the hidden second layer is exactly what made the worst case uncomputable.
#: :func:`worst_case_call_seconds` prices whatever value stands here, so raising
#: it stays honest rather than silently unbudgeted.
SDK_MAX_RETRIES = 0
try:
    REQUEST_TIMEOUT_SECONDS = float(os.getenv("LLM_REQUEST_TIMEOUT_SECONDS") or 0)
except ValueError:
    REQUEST_TIMEOUT_SECONDS = 0.0
if not math.isfinite(REQUEST_TIMEOUT_SECONDS) or REQUEST_TIMEOUT_SECONDS <= 0:
    REQUEST_TIMEOUT_SECONDS = DEFAULT_REQUEST_TIMEOUT_SECONDS


def _timeout(seconds: float) -> httpx.Timeout:
    """``seconds`` for the whole request, but connect stays at 5 s: ``httpx``
    expands a bare float to EVERY phase, connect included, which would relax
    connect from the SDK's 5 s to the full ceiling."""
    return httpx.Timeout(seconds, connect=CONNECT_TIMEOUT_SECONDS)


def _mask(s: str) -> str:
    # shows only whether a key is set, never any part of it
    return "set" if s else "empty"


# -----------------------------------------------------------------------------
# Client setup
# -----------------------------------------------------------------------------
if PROVIDER == "openrouter":
    base_url = (os.getenv("OPENROUTER_BASE_URL") or "https://openrouter.ai/api/v1").strip()
    api_key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
    model = (os.getenv("OPENROUTER_MODEL") or "").strip()

    if not api_key:
        raise RuntimeError(f"OPENROUTER_API_KEY not loaded. Looked for .env at: {ENV_PATH}")
    if not api_key.startswith("sk-or-"):
        raise RuntimeError(
            f"OPENROUTER_API_KEY looks wrong (key is {_mask(api_key)}). "
            "OpenRouter keys usually start with 'sk-or-'."
        )

    _client = OpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=_timeout(REQUEST_TIMEOUT_SECONDS),
        max_retries=SDK_MAX_RETRIES,
        default_headers={
            "HTTP-Referer": os.getenv("OPENROUTER_SITE_URL", "http://localhost:8501"),
            "X-Title": os.getenv("OPENROUTER_APP_NAME", "PWML Multi-Stage Pipeline"),
        },
    )
    _model = model

elif PROVIDER == "local":
    base_url = (os.getenv("LMSTUDIO_BASE_URL") or "http://127.0.0.1:1234/v1").strip()
    model = (os.getenv("LMSTUDIO_MODEL") or "meta-llama-3.1-8b-instruct").strip()

    _client = OpenAI(base_url=base_url, api_key="lm-studio", max_retries=SDK_MAX_RETRIES,
                     timeout=_timeout(REQUEST_TIMEOUT_SECONDS))
    _model = model

elif PROVIDER == "vllm":
    # OpenAI-compatible vLLM server. No OpenRouter headers (HTTP-Referer / X-Title), and no
    # OpenRouter-only request fields are built anywhere in this module.
    base_url = (os.getenv("VLLM_BASE_URL") or "http://127.0.0.1:8000/v1").strip()
    model = (os.getenv("VLLM_MODEL") or "").strip()
    if not model and not (os.getenv("T2PW_LLM_MODEL") or "").strip():
        raise RuntimeError("VLLM_MODEL (or T2PW_LLM_MODEL) is required when the provider is 'vllm'.")

    _client = OpenAI(
        base_url=base_url,
        api_key=(os.getenv("VLLM_API_KEY") or "EMPTY").strip() or "EMPTY",
        timeout=_timeout(REQUEST_TIMEOUT_SECONDS),
        max_retries=SDK_MAX_RETRIES,
    )
    _model = model

else:
    raise RuntimeError("LLM provider must be 'local', 'openrouter' or 'vllm' (T2PW_LLM_PROVIDER / LLM_PROVIDER)")


# -----------------------------------------------------------------------------
# Token usage tracking
# -----------------------------------------------------------------------------
_token_stats: Dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
_token_stats_lock = threading.Lock()  # concurrent Stage-1 draws (L9) update the counters

# Per-million-token prices (configurable via .env)
_COST_INPUT_PER_M = float(os.getenv("LLM_COST_INPUT_PER_M", "0.12"))
_COST_OUTPUT_PER_M = float(os.getenv("LLM_COST_OUTPUT_PER_M", "0.30"))


def _record_usage(resp: Any) -> None:
    usage = getattr(resp, "usage", None)
    if usage is None:
        return
    with _token_stats_lock:
        _token_stats["prompt_tokens"] += getattr(usage, "prompt_tokens", 0) or 0
        _token_stats["completion_tokens"] += getattr(usage, "completion_tokens", 0) or 0
        _token_stats["calls"] += 1


def get_token_stats() -> Dict[str, Any]:
    """Return a snapshot of cumulative token usage and estimated cost."""
    p = _token_stats["prompt_tokens"]
    c = _token_stats["completion_tokens"]
    cost = (p / 1_000_000) * _COST_INPUT_PER_M + (c / 1_000_000) * _COST_OUTPUT_PER_M
    return {
        "prompt_tokens": p,
        "completion_tokens": c,
        "total_tokens": p + c,
        "api_calls": _token_stats["calls"],
        "estimated_cost_usd": round(cost, 6),
    }


def reset_token_stats() -> None:
    """Reset cumulative token counters (e.g. at the start of a new run)."""
    _token_stats["prompt_tokens"] = 0
    _token_stats["completion_tokens"] = 0
    _token_stats["calls"] = 0


# -----------------------------------------------------------------------------
# Empty-but-successful completions
#
# WHY THIS SECTION EXISTS. Until 2026-07-28 every retry loop in this module fired
# only on a RAISED exception (RateLimitError, APITimeoutError, APIError,
# json.JSONDecodeError). An HTTP 200 whose message.content was "" or None was
# handed straight back to the caller as a success by
# `return (resp.choices[0].message.content or "").strip()`, and finish_reason was
# never looked at anywhere in the file. So the ONE layer that can actually see
# "the provider answered 200 and sent nothing" was also the one layer that
# treated it as an answer, and every stage above it was left to rediscover the
# emptiness in whatever local vocabulary it happened to have.
#
# WHAT THE EVIDENCE DOES AND DOES NOT SAY. The batch in runs/2026-07-28_0919 lost
# two legs to the same abrupt message:
#
#   PMC13278307 / research   FAIL after  137s   "Payload must include a processes object"
#   PMC13231680 / strict     FAIL after   55s   "Payload must include a processes object"
#
# An earlier draft of this comment asserted those two deaths were each caused by
# a SINGLE empty Stage 0 reply. Review on 2026-07-28 checked that against the
# artifacts and it does not hold, so it is corrected here rather than left as a
# plausible story attached to a real fix:
#
#   * Neither leg wrote any artifact at all. Both manifest rows carry `files: []`
#     and the only thing on disk under their run directories is RESULT.txt, so
#     NOTHING in that run records an empty completion. The diagnosis was inferred
#     from the shape of the failure, not read out of a log.
#   * The run executed commit 12bc11b (batch.log: 09:19:08 -> 11:49:05 on
#     2026-07-28; the next commit, 92e1192, landed at 14:06:43). At 12bc11b,
#     streamlit_app.py already drew Stage 0 a SECOND time whenever
#     len(text) > _PREPROCESS_RETRY_CHARS (20,000). The two legs' 01_source_text
#     .txt files are 50,377 and 61,997 chars, so both were over that line and both
#     already got a second draw. The single-empty-reply story therefore needs two
#     consecutive empty completions, not one.
#   * Stage 1 and Stage 2 (pipeline._run_json_stage) do NOT survive an empty reply
#     silently either: "" fails json.loads, so an empty completion is already
#     retried there -- but as a whole extra round-trip of the full prompt, which
#     is where the wall clock goes on a leg that dies in 55s or 137s.
#
# WHAT IS STILL TRUE, AND WHY THE FIX STAYS. The hole itself is not in dispute and
# is visible in the code, independent of any particular leg: an empty 200 was
# returned as a success, cost a caller a full retry round or a degraded result,
# and was invisible to every counter and every log line in this module. Fixing it
# HERE is stage-agnostic on purpose -- it does not matter which stage draws the
# short straw, and the layer that can distinguish "empty because the provider
# hiccuped" from "empty because a content filter stopped it" (see _finish_reason)
# is this one. PMC13231680 is still the reason to believe the emptiness is
# transient rather than a property of the paper: the same paper extracted 3
# reactions the previous day, and in this very run its research leg passed with 4
# reactions in 936.7s while its strict leg died in 54.7s on the same source text.
#
# The fix deliberately does NOT introduce a second retry mechanism or a new
# exception type: an empty completion is folded into the existing loop, backoff
# and LLM_MAX_RETRIES budget, and once that budget is exhausted the empty string
# is returned exactly as before. Callers already cope with it - the preprocessor
# records status "empty_reply" and falls back to the empty context - and raising
# here would change the contract of every call site in the pipeline.
# -----------------------------------------------------------------------------
def _finish_reason(resp: Any) -> str:
    """
    Best-effort read of ``choices[0].finish_reason``, for the log line only.

    We surface it because "empty" has at least two causes that want opposite
    responses, and the 2026-07-28 postmortem could not tell them apart because
    nothing in this module ever recorded it:

      * a provider hiccup - finish_reason "stop" (or absent) with no text.
        Retrying is exactly right. Note that we cannot say this was the
        PMC13231680 case: that leg wrote no artifacts (`files: []` in the
        manifest) and this field was not recorded anywhere in the run, which is
        the whole reason it is surfaced from now on.
      * a moderation / refusal stop - finish_reason "content_filter". Retrying
        the identical prompt LLM_MAX_RETRIES times cannot help and just burns
        wall clock, so the operator needs to see this in the log to know that
        editing the prompt, not re-running the leg, is the fix.

    Never raises. A malformed or partial response object must not be able to kill
    a call by blowing up inside a logging helper.
    """
    try:
        choice = resp.choices[0]
    except Exception:  # noqa: BLE001 - diagnostics must never mask the real result
        return "unavailable"
    return str(getattr(choice, "finish_reason", None) or "unknown")


#: ``finish_reason`` spellings that mean "a moderation layer stopped this", not
#: "the provider hiccuped". Matched as substrings after case-folding because
#: OpenAI-compatible gateways are not consistent: OpenAI says ``content_filter``,
#: some proxies pass through ``content-filter``, and a few report ``safety``.
_CONTENT_FILTER_MARKERS = ("content_filter", "content-filter", "safety")


def _is_content_filter(reason: Any) -> bool:
    """Whether ``reason`` names a moderation stop.

    This is the one finish_reason for which retrying is *provably* useless:
    moderation is a deterministic function of the prompt, so re-sending the
    identical prompt gets the identical verdict. Every other empty completion is
    a transient worth another draw. See :func:`chat_detailed` for what is done
    with the answer.
    """

    token = str(reason or "").strip().casefold()
    return any(marker in token for marker in _CONTENT_FILTER_MARKERS)


#: Terminal reasons a completion call can carry back. ``""`` means it succeeded.
TERMINAL_CONTENT_FILTER = "content_filter"
TERMINAL_EMPTY_AFTER_RETRIES = "empty_after_retries"
#: D-005 spelling. Running out of wall clock is its own outcome, never the two above.
TERMINAL_OPERATION_TIMEOUT = "operation_timeout"

#: Raw response statuses, one per observable provider behaviour.
STATUS_OK = "ok"
STATUS_EMPTY = "empty"
STATUS_CONTENT_FILTER = "content_filter"
STATUS_ERROR = "error"
STATUS_TIMEOUT = "timeout"

#: Longest error/preview string kept on a diagnostics row. Diagnostics are
#: written on every attempt, so nothing unbounded may enter them.
_DIAG_CHARS = 240


def _diag_clip(value: Any, limit: int = _DIAG_CHARS) -> str:
    text = value if isinstance(value, str) else ("" if value is None else str(value))
    if len(text) <= limit:
        return text
    return f"{text[:limit]}… (+{len(text) - limit} chars elided)"


def _hash(value: Any) -> str:
    """Content fingerprint used to prove two attempts sent/received the same body.

    Deliberately duplicated from ``pipeline.extraction_diagnostics.payload_hash``
    rather than imported: ``t2pw.llm.client`` is imported *by* the pipeline and
    by standalone tools, and giving it a pipeline dependency for a four-line
    helper would invert that direction.
    """

    if value is None:
        return ""
    if isinstance(value, str):
        raw = value.encode("utf-8", "replace")
    else:
        try:
            raw = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode(
                "utf-8", "replace"
            )
        except (TypeError, ValueError):  # pragma: no cover - default=str makes this rare
            raw = str(value).encode("utf-8", "replace")
    return "sha256:" + hashlib.sha256(raw).hexdigest()[:16]


# -----------------------------------------------------------------------------
# Web-run scope (RT1)
#
# ``t2pw.service.pathway.run_pathway`` -- the website's entry -- turns this on for
# the length of one job. It does two things and is False everywhere else, so the
# Streamlit app and a batch leg behave exactly as before:
#   * per-call timing, token and provider facts, and curator calls, are written to
#     the leg trace (and ONLY the trace: not CompletionDiagnostics.to_dict(), so no
#     boundary report, gate input or verdict can see them);
#   * a wall-clock cap on the calls of an allowlisted stage (see ``_create``).
# A process-wide flag, not a ContextVar: the web worker runs one job per process,
# and a flag is also seen by a call issued from a helper thread.
# -----------------------------------------------------------------------------
_WEB_RUN = False
# Bound at import: tests replace this module's ``time`` with a sleep recorder.
_wall_clock, _mono_clock = time.time, time.monotonic


@contextlib.contextmanager
def web_run_scope():
    """Mark the calls made inside as a website job's (RT1). Restores the old value."""
    global _WEB_RUN
    previous, _WEB_RUN = _WEB_RUN, True
    try:
        yield
    finally:
        _WEB_RUN = previous


#: Wall-clock cap on ONE provider request inside a website job (PO ruling Q-RT-1), in seconds.
#: ``DEFAULT_REQUEST_TIMEOUT_SECONDS`` does not bound wall time: the provider keeps the
#: connection alive, so failed calls ran 8 to 28 minutes with no timeout. The longest GOOD call
#: measured on the capped stages was 11.97 minutes (Stage 1), so this must stay above 718.
LLM_CALL_CAP_SECONDS = 720.0

#: The stages whose good-call lengths were measured (Stage 0, Stage 1, Stage 2, RAG), as the
#: ``stage_name`` each passes to ``chat_detailed``. Nothing else is capped: audit has good calls
#: of 12.7 to 32.6 minutes, and the curator, gap resolver, repairs, alias lookups and any unnamed
#: ``chat`` were not measured.
LLM_CALL_CAP_STAGES = frozenset({
    "preprocessor",          # pipeline/preprocessor.py (Stage 0)
    "Stage 1 extraction",    # pipeline._run_json_stage label for stage_name="extraction"
    "Stage 2 inference",     # pipeline._run_json_stage label for stage_name="inference"
    "rag_prose_extraction",  # rag/extract.py
})

#: Attempt status for a request abandoned at the cap. Distinct from ``timeout`` (the SDK's own).
STATUS_CALL_CAP = "call_cap"


class _CallCapExceeded(Exception):
    """One request ran past :data:`LLM_CALL_CAP_SECONDS` and was abandoned."""


#: Returns a context manager that wraps every provider request made in the context it is set in
#: (it may block on entry). ``stage_one_ensemble`` sets it per Stage-1 draw so that request i of
#: draw k is issued after request i of draw k-1 (the draws' requests are byte-identical, and
#: replayed and recorded answers are served in the order requests arrive). ``None`` everywhere
#: else: no wrapping at all.
REQUEST_GATE: ContextVar[Optional[Callable[[], Any]]] = ContextVar("t2pw_llm_request_gate", default=None)


def _gated() -> Any:
    gate = REQUEST_GATE.get()
    return gate() if gate is not None else contextlib.nullcontext()


def _create(kwargs: Dict[str, Any], stage: str) -> Any:
    with _gated():
        return _create_request(kwargs, stage)


def _create_request(kwargs: Dict[str, Any], stage: str) -> Any:
    """``_client.chat.completions.create(**kwargs)``, capped for a website job's measured stages.

    Outside a website job, or for a stage not in :data:`LLM_CALL_CAP_STAGES`, this IS the plain
    call, on the caller's thread. Otherwise the request runs on a daemon worker thread and is
    waited for up to the cap. Past it the worker is abandoned and :class:`_CallCapExceeded` is
    raised into the caller's existing retry loop. The worker does nothing but the request and
    keeps its answer in a box nobody reads after that, so a late reply cannot reach
    ``_record_usage``, a diagnostics object or any other state, and a daemon thread cannot hold
    the process open. (The abandoned HTTP request ends on the SDK's own timeouts.)
    """
    if not (_WEB_RUN and stage in LLM_CALL_CAP_STAGES):
        return _client.chat.completions.create(**kwargs)
    box: Dict[str, Any] = {}
    done = threading.Event()
    request = dict(kwargs)  # the caller edits kwargs between attempts

    def work() -> None:
        try:
            box["resp"] = _client.chat.completions.create(**request)
        except BaseException as exc:  # noqa: BLE001 - re-raised on the caller's thread
            box["exc"] = exc
        finally:
            done.set()

    cap = float(LLM_CALL_CAP_SECONDS)
    threading.Thread(target=work, name="t2pw-llm-call", daemon=True).start()
    if not done.wait(cap):
        raise _CallCapExceeded(f"{stage} request still running after the {cap:g}s wall-clock cap; abandoned")
    if "exc" in box:
        raise box["exc"]
    return box["resp"]


def _int_or_none(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _response_facts(resp: Any) -> Dict[str, Any]:
    """Token counts, provider and generation id off a response, for the trace only.

    OpenRouter puts ``provider`` beside ``model`` and nests reasoning tokens in
    ``usage.completion_tokens_details``. Only plain ints and strs are kept, so an
    odd response object adds nothing rather than something wrong. Never raises.
    """
    facts: Dict[str, Any] = {}
    try:
        usage = getattr(resp, "usage", None)
        details = getattr(usage, "completion_tokens_details", None)
        for key, value in (
            ("prompt_tokens", getattr(usage, "prompt_tokens", None)),
            ("completion_tokens", getattr(usage, "completion_tokens", None)),
            ("reasoning_tokens", getattr(details, "reasoning_tokens", None)),
        ):
            if _int_or_none(value) is not None:
                facts[key] = value
        extra = getattr(resp, "model_extra", None)
        extra = extra if isinstance(extra, dict) else {}
        for key, value in (
            ("provider", getattr(resp, "provider", None) or extra.get("provider")),
            ("generation_id", getattr(resp, "id", None)),
            ("response_model", getattr(resp, "model", None)),
        ):
            if isinstance(value, str) and value:
                facts[key] = value
    except Exception:  # noqa: BLE001 - a logging helper must not kill a call
        return {}
    return facts


#: OBS-RAW (default off): keep the raw reply of every provider attempt, beside the run's LEG_TRACE.jsonl.
RAW_LLM_FLAG = "T2PW_KEEP_RAW_LLM"
RAW_LLM_FILE = "llm_raw_responses.jsonl"
RAW_LLM_MAX_CHARS = 200_000
_RAW_LLM_LOCK = threading.Lock()


def _raw_on() -> bool:
    return os.getenv(RAW_LLM_FLAG, "").strip().casefold() in ("1", "true", "yes")


def _keep_raw(diagnostics: "CompletionDiagnostics", row: Dict[str, Any], raw: Optional[str],
              tool_calls: Optional[List[Tuple[str, str]]] = None) -> None:
    """Append one attempt (stage, model, request hash, raw reply, tool calls, finish reason, error) to
    ``llm_raw_responses.jsonl`` in the folder of the active leg trace. Read per call; off means no
    file, no work. Never raises. No headers, keys or provider config are ever in the row. The file
    starts empty for each activation of the trace (each job or leg). Only while a trace is active.
    ``tool_calls`` is ``[(function name, raw arguments string)]``; reply and arguments share one cap."""

    if not _raw_on():
        return
    try:
        from t2pw.batch.leg_trace import active, redact

        trace = active()
        if trace is None:
            return
        entry: Dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "stage": str(diagnostics.stage or "unattributed"),
            "model": str(diagnostics.model or ""),
            "attempt": row.get("attempt", 0),
            "status": row.get("status", ""),
            "finish_reason": row.get("finish_reason", ""),
            "error": redact(row.get("error", "")),
            "request_hash": diagnostics.request_hash,
        }
        left = RAW_LLM_MAX_CHARS  # one budget for the reply and every argument string of the line
        cut = "\n[TRUNCATED: {} chars, first {} kept]"

        def fit(text: str) -> str:
            nonlocal left
            kept, left = text[:left], max(0, left - len(text))
            if len(kept) < len(text):
                entry["truncated"] = True
                return kept + cut.format(len(text), len(kept))
            return kept

        if raw is not None:
            entry["response_chars"] = len(raw)
            entry["response"] = fit(raw)
        if tool_calls:
            entry["tool_calls"] = [{"name": name, "arguments": fit(args)} for name, args in tool_calls]
        line = json.dumps(entry, ensure_ascii=False)
        with _RAW_LLM_LOCK:
            first = not getattr(trace, "_raw_llm_started", False)
            with open(trace.path.parent / RAW_LLM_FILE, "w" if first else "a", encoding="utf-8", newline="\n") as handle:
                handle.write(line + "\n")
            trace._raw_llm_started = True  # only after a good write: a failed first one must not leave an old run's file to append to
    except Exception as exc:  # noqa: BLE001 - a diagnostic must never fail the run
        logger.warning("%s: could not write %s: %s", RAW_LLM_FLAG, RAW_LLM_FILE, exc)


def _publish_attempt(diagnostics: "CompletionDiagnostics", row: Dict[str, Any]) -> None:
    """Flush one attempt row to the batch leg trace, if a leg is recording. C-111.

    ``CompletionDiagnostics`` already holds everything F-148 needed and could not
    get -- attempt numbers, statuses, retry reasons, the model that answered and
    the request/response hashes -- and then dies with the process. The three
    timed-out T-107 legs preserved **no attempt record of any kind**, which is why
    retry amplification is recorded as *unexcluded* rather than excluded: the
    artifact needed to rule it out is exactly the artifact the kill destroyed.

    This is a pure OBSERVATION at the boundary. **It changes nothing about retry
    behaviour, retry counts or backoff**, it adds no call and no wait, and it is
    a no-op outside a batch leg. The import is lazy because ``t2pw.batch`` imports
    ``t2pw.llm``, not the other way round, and both guards are total: a leg must
    never fail because its instrument did.

    **Counts, reasons, timings and hashes only.** No prompt body and no response
    body crosses this seam -- ``row`` carries an attempt number, a status, a
    finish reason, a character count and an error string that ``_diag_clip``
    already bounded, and the leg trace redacts every credential shape out of it
    before it reaches disk.
    """

    try:
        from t2pw.batch.leg_trace import record_event, record_model_attempt
    except Exception:  # noqa: BLE001 - batch is optional for a standalone caller
        return
    if _WEB_RUN:
        # Same row as ``model_attempt`` writes, plus RT1's timing and token facts.
        try:
            record_event(
                "model_attempt",
                stage=str(diagnostics.stage or "unattributed"),
                attempt=int(row.get("attempt", 0) or 0),
                status=str(row.get("status", "") or ""),
                model=str(diagnostics.model or ""),
                reason=str(row.get("error", "") or ""),
                finish_reason=str(row.get("finish_reason", "") or ""),
                content_chars=int(row.get("content_chars", 0) or 0),
                request_hash=str(diagnostics.request_hash or ""),
                response_hash=str(diagnostics.response_hash or ""),
                **diagnostics.take_trace_facts(),
            )
        except Exception:  # noqa: BLE001
            pass
        return
    try:
        record_model_attempt(
            stage=diagnostics.stage,
            model=diagnostics.model,
            attempt=row.get("attempt", 0),
            status=row.get("status", ""),
            reason=row.get("error", ""),
            finish_reason=row.get("finish_reason", ""),
            content_chars=row.get("content_chars", 0),
            request_hash=diagnostics.request_hash,
            response_hash=diagnostics.response_hash,
        )
    except Exception:  # noqa: BLE001
        return


@dataclass
class CompletionDiagnostics:
    """What happened at one crossing of the provider boundary.

    Every field here is something the 2026-07-28 postmortem needed and could not
    get: which model actually answered (stage overrides make this non-obvious),
    what ``finish_reason`` it stopped on, how many attempts were spent, and
    whether the reply was empty because of a hiccup or a moderation stop.

    Bounded by construction -- counts, hashes and clipped previews only. The
    request and reply bodies are represented by :func:`_hash` so two attempts can
    be compared without either body being stored.
    """

    model: str = ""
    stage: str = ""
    attempts: int = 0
    finish_reason: str = ""
    response_status: str = ""
    terminal_reason: str = ""
    request_hash: str = ""
    response_hash: str = ""
    raw_chars: int = 0
    attempt_log: List[Dict[str, Any]] = field(default_factory=list)
    # RT1: trace-only scratch for the attempt in flight. Deliberately NOT in
    # to_dict(), attempt_log or any report.
    _attempt_clock: Optional[Tuple[float, float]] = field(default=None, init=False, repr=False, compare=False)
    _attempt_facts: Dict[str, Any] = field(default_factory=dict, init=False, repr=False, compare=False)
    # OBS-RAW: a private diagnostics object that only feeds llm_raw_responses.jsonl, not the leg trace.
    _raw_only: bool = field(default=False, init=False, repr=False, compare=False)

    def begin_attempt(self) -> None:
        """Stamp the start of one provider request (trace-only timing)."""
        if _WEB_RUN:
            self._attempt_clock = (_wall_clock(), _mono_clock())
            self._attempt_facts = {}

    def observe(self, resp: Any) -> None:
        """Keep the response's token / provider facts for the next ``note`` (trace-only)."""
        if _WEB_RUN:
            self._attempt_facts = _response_facts(resp)

    def take_trace_facts(self) -> Dict[str, Any]:
        """``started_at``, ``duration_s`` and the response facts of the attempt just noted."""
        facts = dict(self._attempt_facts)
        if self._attempt_clock is not None:
            wall, mono = self._attempt_clock
            facts["started_at"] = datetime.fromtimestamp(wall, timezone.utc).isoformat(timespec="milliseconds")
            facts["duration_s"] = round(_mono_clock() - mono, 3)
        self._attempt_clock, self._attempt_facts = None, {}
        return facts

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "stage": self.stage,
            "attempts": self.attempts,
            "finish_reason": self.finish_reason,
            "response_status": self.response_status,
            "terminal_reason": self.terminal_reason,
            "request_hash": self.request_hash,
            "response_hash": self.response_hash,
            "raw_chars": self.raw_chars,
            "attempt_log": list(self.attempt_log),
        }

    def note(
        self,
        *,
        attempt: int,
        status: str,
        finish_reason: str = "",
        content_chars: int = 0,
        error: str = "",
        raw: Optional[str] = None,
        tool_calls: Optional[List[Tuple[str, str]]] = None,
    ) -> None:
        row: Dict[str, Any] = {
            "attempt": int(attempt),
            "status": str(status),
            "content_chars": int(content_chars),
        }
        if finish_reason:
            row["finish_reason"] = str(finish_reason)
        if error:
            row["error"] = _diag_clip(error)
        self.attempt_log.append(row)
        self.attempts = int(attempt)
        if finish_reason:
            self.finish_reason = str(finish_reason)
        self.response_status = str(status)
        # C-111: the same row, durably, BEFORE the next attempt begins. An
        # attempt record that only exists in memory is destroyed by the kill it
        # exists to explain.
        if not self._raw_only:
            _publish_attempt(self, row)
        _keep_raw(self, row, raw, tool_calls)


@dataclass
class CompletionResult:
    """A completion plus why it looks the way it does.

    ``text`` is byte-for-byte what :func:`chat` has always returned, so a caller
    that only wants the string keeps today's contract; ``diagnostics`` is the
    addition.
    """

    text: str
    diagnostics: CompletionDiagnostics


class LLMOperationTimeout(RuntimeError):
    """Every attempt of one call exceeded its request timeout.

    D-005's ``operation_timeout`` at the client boundary: a SEPARATE outcome from
    an empty completion (``""`` + ``terminal_reason="empty_after_retries"``), a
    moderation refusal (``"content_filter"``) and a malformed response (a plain
    ``RuntimeError``). Subclasses ``RuntimeError`` so existing handlers are
    unaffected.
    """

    terminal_reason = TERMINAL_OPERATION_TIMEOUT

    def __init__(self, message: str, diagnostics: Optional[CompletionDiagnostics] = None) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics


def resolve_request_timeout(override: Optional[float] = None) -> float:
    """Ceiling for one request: ``override`` if given, else the module default.

    The override applies to that call and nothing else, so shrinking a request
    to a remaining budget cannot leak into the next one.
    """
    if override is None:
        return REQUEST_TIMEOUT_SECONDS
    value = float(override)
    if value <= 0:
        raise ValueError(f"request timeout override must be > 0 seconds, got {override!r}")
    return value


def worst_case_call_seconds(
    *,
    timeout: Optional[float] = None,
    max_retries: Optional[int] = None,
    base_sleep: Optional[float] = None,
    max_sleep: Optional[float] = None,
    spacing: Optional[float] = None,
    tool_rounds: int = 0,
) -> float:
    """Upper bound on what one call here can consume, computable BEFORE it runs.

    The number a budget check needs; without it a deadline is unenforceable.
    Unsupplied arguments are read from the same env vars, with the same defaults,
    as the retry loops below. An UPPER bound on purpose, so fitting a call inside
    a budget is never wrong in the unsafe direction: every attempt burns its full
    ceiling, every backoff sleep is taken (the exception paths sleep after the
    last attempt, which the empty-completion path skips) and every
    ``LLM_CALL_SPACING`` pause is taken. No run pays all three maxima at once; a
    deadline must assume it could. The SDK's OWN retries are priced too -- they
    are invisible to the loops below, so omitting them under-reports a call by
    ``1 + SDK_MAX_RETRIES`` times, which is unsafe in the one direction that
    matters. ``tool_rounds`` prices :func:`chat_with_tools` -- at most
    ``max_tool_rounds`` tool rounds plus one forced final round; ``tool_executor``
    time is not configuration and is excluded.
    """
    attempts = int(os.getenv("LLM_MAX_RETRIES", "8")) if max_retries is None else int(max_retries)
    attempts = max(1, attempts)
    base = float(os.getenv("LLM_RETRY_BASE_SLEEP", "1.0")) if base_sleep is None else float(base_sleep)
    ceiling = float(os.getenv("LLM_RETRY_MAX_SLEEP", "20.0")) if max_sleep is None else float(max_sleep)
    gap = float(os.getenv("LLM_CALL_SPACING", "0.35")) if spacing is None else float(spacing)
    # One create() is 1 + SDK_MAX_RETRIES HTTP attempts, each bounded by the
    # timeout, separated by the SDK's own backoff (capped at 8 s per retry).
    per_attempt = resolve_request_timeout(timeout) * (1 + SDK_MAX_RETRIES) + 8.0 * SDK_MAX_RETRIES
    backoff = sum(min(base * (2 ** i), ceiling) for i in range(attempts))
    per_round = attempts * per_attempt + backoff + attempts * gap
    return per_round * (1 + max(0, int(tool_rounds)))


def _completion_is_empty(resp: Any, *, tools_were_sent: bool) -> bool:
    """
    True when a 200 response carries no payload the caller can actually use.

    What counts as "payload" depends on what we asked the model for, and getting
    this backwards in the tool-calling direction would be a far worse regression
    than the bug being fixed here:

      * tools WERE sent -> an assistant message with ``tool_calls`` and
        ``content=None`` is the normal, correct shape of a function-calling turn;
        it is what the whole agentic loop in chat_with_tools is built to consume.
        Retrying such a reply would re-issue a round the model already answered
        and could double-execute tools. So tool_calls count as payload and the
        reply is NOT empty, however blank its content is.
      * tools were NOT sent -> chat(), and the forced final round of
        chat_with_tools (``_call_once(..., include_tools=False)``), both reduce
        the reply to ``(message.content or "").strip()`` before handing it back.
        Text is the only payload that can exist, so blank text means the caller
        gets "" and the call bought nothing.

    Whitespace-only content is treated as empty, matching both the ``.strip()``
    the callers already apply and the preprocessor's own empty-reply test, which
    feeds it "   \\n\\t " and expects status "empty_reply".

    Never raises: a response shaped unlike anything we recognise is reported as
    empty so it goes down the retry path rather than crashing the call.
    """
    try:
        message = resp.choices[0].message
    except Exception:  # noqa: BLE001 - unrecognisable shape -> treat as a transient
        return True

    if tools_were_sent and getattr(message, "tool_calls", None):
        return False

    return not (getattr(message, "content", None) or "").strip()


def _resolve_model(
    *,
    model_override: Optional[str] = None,
    model_env_var: Optional[str] = None,
) -> str:
    """
    Resolve the model for a call.

    Priority:
      0. T2PW_LLM_MODEL (per run, process environment); beats everything below
      1. explicit model_override (ignored under vllm: the provider serves one model)
      2. stage-specific OpenRouter env var named by the caller
      3. OPENROUTER_MODEL
      4. provider default captured during client setup
    """
    # Per-run model override (process environment): beats every per-stage variable, the
    # provider's global model variable and any caller-resolved ``model_override``.
    run_model = (os.getenv("T2PW_LLM_MODEL") or "").strip()
    if run_model:
        return run_model
    # vllm serves one model: a caller's override is an OpenRouter id (the stage helpers resolve
    # ``OPENROUTER_*_MODEL`` themselves), which the server would reject.
    override = (model_override or "").strip() if PROVIDER != "vllm" else ""
    if override:
        return override

    if PROVIDER == "openrouter":
        if model_env_var:
            stage_model = (os.getenv(model_env_var) or "").strip()
            if stage_model:
                return stage_model
        global_model = (os.getenv("OPENROUTER_MODEL") or "").strip()
        if global_model:
            return global_model

    if _model:
        return _model

    raise RuntimeError("Missing OPENROUTER_MODEL in .env")


# -----------------------------------------------------------------------------
# Completion-token budget (D-105, ORCH-757)
# -----------------------------------------------------------------------------
#: Small per-site budgets (300 to 12,000) were spent by a reasoning model on
#: reasoning, leaving empty ``finish_reason=length`` completions (ORCH-755 § 4).
#: Every call now asks for :func:`configured_max_tokens`, clamped per request.
DEFAULT_MAX_TOKENS = 128_000  # the app's own input ceiling (D-105 § 1)

#: Max completion tokens per model, OpenRouter ``/api/v1/models``, 2026-10-21.
MODEL_MAX_COMPLETION_TOKENS: Dict[str, int] = {
    "google/gemini-3.8-flash": 65_536,
    "deepseek/deepseek-v4-flash": 943_717,
}
#: A model not in the table gets the tightest cap in it (open question, ORCH-757-RESULT).
UNLISTED_MODEL_MAX_COMPLETION_TOKENS = min(MODEL_MAX_COMPLETION_TOKENS.values())

#: The only failover in the code: the Stage-1 ladder's rung 3 swaps the extraction
#: model for ``extraction_ladder.ALTERNATE_MODEL_ENV_VAR`` at the same budget.
FAILOVER_MODEL_ENV_VARS: Dict[str, str] = {
    "OPENROUTER_EXTRACTION_MODEL": "OPENROUTER_EXTRACTION_FALLBACK_MODEL",
}


def configured_max_tokens(stage_env_var: Optional[str] = None) -> int:
    """``stage_env_var``, else ``LLM_MAX_TOKENS``, else 128,000; a bad value -> 128,000.

    ``vllm``: ``VLLM_MAX_TOKENS``, else 16,000. The OpenRouter stage variables are ignored,
    because they are sized for a 128k-context hosted model, not a self-hosted one.
    """
    if PROVIDER == "vllm":
        raw_value = os.getenv("VLLM_MAX_TOKENS") or str(VLLM_DEFAULT_MAX_TOKENS)
        try:
            value = int(raw_value)
        except (TypeError, ValueError):
            value = 0
        if value <= 0:
            logger.warning("Invalid VLLM_MAX_TOKENS %r; using %d.", raw_value, VLLM_DEFAULT_MAX_TOKENS)
            return VLLM_DEFAULT_MAX_TOKENS
        clamped = min(max(value, VLLM_MIN_MAX_TOKENS), VLLM_MAX_MAX_TOKENS)
        if clamped != value:
            logger.warning("VLLM_MAX_TOKENS=%d clamped to %d (range %d..%d).", value, clamped,
                           VLLM_MIN_MAX_TOKENS, VLLM_MAX_MAX_TOKENS)
        return clamped
    raw_value = (
        (os.getenv(stage_env_var) if stage_env_var else None)
        or os.getenv("LLM_MAX_TOKENS")
        or str(DEFAULT_MAX_TOKENS)
    )
    try:
        value = int(raw_value)
    except (TypeError, ValueError):
        logger.warning("Invalid token budget %r; using %d.", raw_value, DEFAULT_MAX_TOKENS)
        return DEFAULT_MAX_TOKENS
    if value <= 0:
        logger.warning("Token budget must be positive (got %d); using %d.", value, DEFAULT_MAX_TOKENS)
        return DEFAULT_MAX_TOKENS
    return value


def request_max_tokens(
    max_tokens: Optional[int],
    *,
    model: str,
    model_env_var: Optional[str] = None,
) -> int:
    """What one request may ask for: ``max_tokens`` (``None`` = configured), clamped
    to the smallest max completion among ``model`` and every model it can fail over to."""
    requested = configured_max_tokens() if max_tokens is None else int(max_tokens)
    if PROVIDER == "vllm":  # the table is OpenRouter's; a vLLM model's limit is the server's
        return requested
    models = [model]
    fallback_env_var = FAILOVER_MODEL_ENV_VARS.get(model_env_var or "")
    if fallback_env_var and (os.getenv(fallback_env_var) or "").strip():
        models.append(_resolve_model(model_env_var=fallback_env_var))
    granted = min(
        [requested]
        + [MODEL_MAX_COMPLETION_TOKENS.get(m, UNLISTED_MODEL_MAX_COMPLETION_TOKENS) for m in models]
    )
    if granted < requested:
        logger.info("max_tokens %d clamped to %d: the max completion of %s.", requested, granted, models)
    return granted


# -----------------------------------------------------------------------------
# Chat function (NOW supports response_json=True)
# -----------------------------------------------------------------------------
def chat(
    messages: List[Dict[str, Any]],
    temperature: float = 0.0,
    max_tokens: Optional[int] = None,
    response_json: bool = False,
    json_schema: Optional[Dict[str, Any]] = None,
    model_override: Optional[str] = None,
    model_env_var: Optional[str] = None,
    stage_name: Optional[str] = None,
) -> str:
    """
    response_json=True:
      - If json_schema is provided, requests structured JSON using the schema.
      - Otherwise requests a JSON object output.

    Returns the completion text. This is the historical signature and every
    existing call site keeps it; :func:`chat_detailed` is the same call with the
    diagnostics attached, for the boundaries that have to record why a reply
    looks the way it does.
    """
    return chat_detailed(
        messages,
        temperature=temperature,
        max_tokens=max_tokens,
        response_json=response_json,
        json_schema=json_schema,
        model_override=model_override,
        model_env_var=model_env_var,
        stage_name=stage_name,
    ).text


def chat_detailed(
    messages: List[Dict[str, Any]],
    temperature: float = 0.0,
    max_tokens: Optional[int] = None,
    response_json: bool = False,
    json_schema: Optional[Dict[str, Any]] = None,
    model_override: Optional[str] = None,
    model_env_var: Optional[str] = None,
    stage_name: Optional[str] = None,
    timeout: Optional[float] = None,
    max_retries: Optional[int] = None,
) -> CompletionResult:
    """:func:`chat` plus a :class:`CompletionDiagnostics` describing the call.

    ``timeout`` bounds each attempt of THIS call only, defaulting to
    :data:`REQUEST_TIMEOUT_SECONDS`; :func:`worst_case_call_seconds` prices the
    whole call in advance. A budget spent on timeouts raises
    :class:`LLMOperationTimeout`, never the empty string. ``max_retries`` (default:
    ``LLM_MAX_RETRIES``, unchanged) lets a caller with a wall-clock budget cap the
    attempts of THIS call, so ``worst_case_call_seconds(timeout=..., max_retries=...)``
    is a real bound for it.

    The text returned is identical to what ``chat`` returns for the same inputs;
    the only behavioural difference anywhere in this function relative to the
    pre-2026-07-29 code is the content-filter exit described below.

    CONTENT FILTER IS A DURABLE EXIT, NOT A TRANSIENT
    -------------------------------------------------
    An empty 200 whose ``finish_reason`` is ``content_filter`` is not a hiccup.
    Moderation is a deterministic function of the prompt, so LLM_MAX_RETRIES
    re-sends of the *identical* prompt buy exactly one thing: LLM_MAX_RETRIES
    times the latency, and then the same empty string. The loop therefore stops
    on the first one and reports ``terminal_reason="content_filter"``, which is
    the fact an operator needs -- editing the prompt is the fix, re-running the
    leg is not. Retrying a *different* prompt is still allowed and is what the
    localized-repair path does; what is forbidden is the blind identical retry.

    A ``content_filter`` reply that carries text is NOT affected: it is a partial
    answer, it is returned like any other non-empty completion, and the reason is
    recorded on the diagnostics.
    """
    resolved_model = _resolve_model(
        model_override=model_override,
        model_env_var=model_env_var,
    )
    logger.info("LLM model for %s: %s", stage_name or "chat", resolved_model)

    diagnostics = CompletionDiagnostics(
        model=resolved_model,
        stage=str(stage_name or "chat"),
        request_hash=_hash(messages),
    )

    request_timeout = resolve_request_timeout(timeout)
    kwargs: Dict[str, Any] = {
        "model": resolved_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": request_max_tokens(max_tokens, model=resolved_model, model_env_var=model_env_var),
        "timeout": _timeout(request_timeout),
    }

    # OpenAI-compatible response_format
    if response_json:
        if json_schema:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": json_schema,
            }
        else:
            kwargs["response_format"] = {"type": "json_object"}

    # Retry tuning (env configurable)
    max_retries = int(os.getenv("LLM_MAX_RETRIES", "8")) if max_retries is None else max(1, int(max_retries))
    base_sleep = float(os.getenv("LLM_RETRY_BASE_SLEEP", "1.0"))
    max_sleep = float(os.getenv("LLM_RETRY_MAX_SLEEP", "20.0"))

    # Spacing helps chunk pipelines avoid bursts
    spacing = float(os.getenv("LLM_CALL_SPACING", "0.35"))

    last_err: Exception | None = None
    empty_attempts = 0

    for attempt in range(max_retries):
        try:
            diagnostics.begin_attempt()
            resp = _create(kwargs, diagnostics.stage)
            diagnostics.observe(resp)
            _record_usage(resp)
            time.sleep(spacing)

            # An HTTP 200 with no text is a transient, not a result. See the
            # "Empty-but-successful completions" note above: this is the exact
            # shape that killed PMC13278307/research (137s) and
            # PMC13231680/strict (55s) in runs/2026-07-28_0919, and it is
            # deliberately handled *inside* this loop so it shares the same
            # backoff and the same LLM_MAX_RETRIES budget as every other
            # transient rather than growing a second retry mechanism.
            if _completion_is_empty(resp, tools_were_sent=False):
                empty_attempts += 1
                reason = _finish_reason(resp)
                last_err = RuntimeError(
                    f"empty completion from {resolved_model} (finish_reason={reason})"
                )
                if _is_content_filter(reason):
                    # Durable, not transient. Stop here rather than spending the
                    # rest of the budget re-asking a question already refused.
                    diagnostics.note(
                        attempt=attempt + 1,
                        status=STATUS_CONTENT_FILTER,
                        finish_reason=reason,
                        error=str(last_err),
                    )
                    diagnostics.terminal_reason = TERMINAL_CONTENT_FILTER
                    logger.error(
                        "LLM stopped %s on finish_reason=%s (model %s) with no content on "
                        "attempt %d/%d. This is a moderation stop, not a transient: the "
                        "identical prompt will be refused again, so no retry is spent. "
                        "Edit the prompt or the source passage rather than re-running.",
                        stage_name or "chat",
                        reason,
                        resolved_model,
                        attempt + 1,
                        max_retries,
                    )
                    return CompletionResult("", diagnostics)
                diagnostics.note(
                    attempt=attempt + 1,
                    status=STATUS_EMPTY,
                    finish_reason=reason,
                    error=str(last_err),
                )
                if attempt < max_retries - 1:
                    logger.warning(
                        "LLM returned an empty completion for %s (model %s, "
                        "finish_reason=%s) on attempt %d/%d; retrying as a transient.",
                        stage_name or "chat",
                        resolved_model,
                        reason,
                        attempt + 1,
                        max_retries,
                    )
                    time.sleep(min(base_sleep * (2 ** attempt), max_sleep))
                    continue
                # Budget exhausted. Return the empty string exactly as this
                # function did before 2026-07-28 instead of raising: the
                # preprocessor turns "" into status "empty_reply" plus the empty
                # context, and a new exception type here would change the
                # contract of every call site at once.
                logger.error(
                    "LLM returned an empty completion for %s (model %s, "
                    "finish_reason=%s) on %d of %d attempts; giving up and returning "
                    "the empty string for the caller's own empty-reply handling.",
                    stage_name or "chat",
                    resolved_model,
                    reason,
                    empty_attempts,
                    max_retries,
                )
                diagnostics.terminal_reason = TERMINAL_EMPTY_AFTER_RETRIES
                return CompletionResult("", diagnostics)

            text = (resp.choices[0].message.content or "").strip()
            reason = _finish_reason(resp)
            diagnostics.note(
                attempt=attempt + 1,
                status=STATUS_OK,
                finish_reason=reason,
                content_chars=len(text),
                raw=resp.choices[0].message.content or "",
            )
            diagnostics.response_hash = _hash(text)
            diagnostics.raw_chars = len(text)
            return CompletionResult(text, diagnostics)

        except AuthenticationError as e:
            raise RuntimeError(
                f"Authentication failed (401). Key is {_mask(os.getenv('OPENROUTER_API_KEY',''))}. "
                f"Checked .env at: {ENV_PATH}. Original error: {e}"
            ) from e

        except BadRequestError as e:
            err_str = str(e).lower()
            json_format_error = (
                "response_format" in err_str
                or "json_object" in err_str
                or "json mode" in err_str
                or "json schema" in err_str
            )
            if json_format_error and "response_format" in kwargs:
                logger.warning(
                    "Model %s does not support response_format JSON; retrying without it.",
                    resolved_model,
                )
                kwargs.pop("response_format")
                last_err = e
                diagnostics.note(attempt=attempt + 1, status=STATUS_ERROR, error=str(e))
                continue
            if PROVIDER == "vllm":
                raise RuntimeError(f"Bad request (400). {_VLLM_400_HINT} Original error: {e}") from e
            raise RuntimeError(
                "Bad request (400). This model/provider may not support response_format JSON. "
                "Try OPENROUTER_MODEL=openrouter/free or a different model. "
                f"Original error: {e}"
            ) from e

        except RateLimitError as e:
            last_err = e
            diagnostics.note(attempt=attempt + 1, status=STATUS_ERROR, error=str(e))
            # jittered (never above the cap) so concurrent draws that hit a 429 together do not retry in lockstep
            time.sleep(min(base_sleep * (2 ** attempt), max_sleep) * random.uniform(0.5, 1.0))

        except APITimeoutError as e:
            # Same budget, same backoff -- retry semantics are untouched. What is
            # new: the attempt is bounded, and it is never an empty completion.
            last_err = e
            diagnostics.note(attempt=attempt + 1, status=STATUS_TIMEOUT, error=str(e))
            time.sleep(min(base_sleep * (2 ** attempt), max_sleep))

        except _CallCapExceeded as e:
            # RT1: a failed attempt like any other -- same budget, same backoff, same loop.
            last_err = e
            diagnostics.note(attempt=attempt + 1, status=STATUS_CALL_CAP, error=str(e))
            logger.warning("%s; retrying (attempt %d/%d).", e, attempt + 1, max_retries)
            time.sleep(min(base_sleep * (2 ** attempt), max_sleep))

        except APIError as e:
            last_err = e
            diagnostics.note(attempt=attempt + 1, status=STATUS_ERROR, error=str(e))
            time.sleep(min(base_sleep * (2 ** attempt), max_sleep))

        except json.JSONDecodeError as e:
            # OpenAI SDK fails to parse a malformed HTTP response (e.g. local server
            # returned truncated or non-JSON body). Treat as transient and retry.
            last_err = e
            diagnostics.note(attempt=attempt + 1, status=STATUS_ERROR, error=str(e))
            time.sleep(min(base_sleep * (2 ** attempt), max_sleep))

    if isinstance(last_err, (APITimeoutError, _CallCapExceeded)):
        diagnostics.terminal_reason = TERMINAL_OPERATION_TIMEOUT
        if isinstance(last_err, _CallCapExceeded):
            request_timeout = LLM_CALL_CAP_SECONDS
        raise LLMOperationTimeout(
            f"LLM request for {stage_name or 'chat'} exceeded its {request_timeout}s timeout "
            f"on all {max_retries} attempts. Last error: {last_err}",
            diagnostics,
        )
    raise RuntimeError(f"LLM failed after {max_retries} retries. Last error: {last_err}")


# -----------------------------------------------------------------------------
# Agentic tool-calling loop
# -----------------------------------------------------------------------------
def chat_with_tools(
    messages: List[Dict[str, Any]],
    tools: List[Dict[str, Any]],
    tool_executor: Callable[[str, Dict[str, Any]], Any],
    temperature: float = 0.0,
    max_tokens: Optional[int] = None,
    max_tool_rounds: int = 8,
    model_override: Optional[str] = None,
    model_env_var: Optional[str] = None,
    stage_name: Optional[str] = None,
    timeout: Optional[float] = None,
) -> str:
    """
    Agentic tool-calling loop using the OpenAI function-calling protocol.

    ``timeout`` bounds each attempt of every round of THIS call, defaulting to
    :data:`REQUEST_TIMEOUT_SECONDS`. Price the whole loop in advance with
    ``worst_case_call_seconds(tool_rounds=max_tool_rounds)``.

    Sends messages + tool definitions to the model.
    When the model returns tool_calls, executes them via tool_executor and
    feeds results back as role="tool" messages.
    Loops until the model returns content (final answer) or max_tool_rounds is hit.

    tool_executor(tool_name, tool_args_dict) -> Any
      Return value is JSON-serialised and sent back as the tool result.
    """
    spacing = float(os.getenv("LLM_CALL_SPACING", "0.35"))
    max_retries = int(os.getenv("LLM_MAX_RETRIES", "8"))
    base_sleep = float(os.getenv("LLM_RETRY_BASE_SLEEP", "1.0"))
    max_sleep = float(os.getenv("LLM_RETRY_MAX_SLEEP", "20.0"))
    request_timeout = resolve_request_timeout(timeout)
    resolved_model = _resolve_model(
        model_override=model_override,
        model_env_var=model_env_var,
    )
    logger.info("LLM model for %s: %s", stage_name or "chat_with_tools", resolved_model)
    max_tokens = request_max_tokens(max_tokens, model=resolved_model, model_env_var=model_env_var)

    working_messages: List[Dict[str, Any]] = list(messages)

    def _call_once(msgs: List[Dict[str, Any]], include_tools: bool) -> Any:
        kwargs: Dict[str, Any] = {
            "model": resolved_model,
            "messages": msgs,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "timeout": _timeout(request_timeout),
        }
        # Captured rather than re-derived: it is the single fact that decides
        # whether a content-less reply is a legitimate function-calling turn or
        # a dead 200. `include_tools and tools` is the real condition (a caller
        # can ask for tools and pass none), so the emptiness check must read the
        # same expression that decided what actually went on the wire.
        tools_were_sent = bool(include_tools and tools)
        if tools_were_sent:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        last_err: Optional[Exception] = None
        empty_attempts = 0
        # RT1: on a website job only, every round is written to the leg trace (it was
        # invisible). A private diagnostics object that nothing reads back: no
        # return value, report or decision depends on it.
        trace_diag = (
            CompletionDiagnostics(
                model=resolved_model, stage=str(stage_name or "chat_with_tools"), request_hash=_hash(msgs)
            )
            if _WEB_RUN or _raw_on()
            else None
        )
        if trace_diag is not None and not _WEB_RUN:
            trace_diag._raw_only = True

        def _trace(attempt_no: int, status: str, **row: Any) -> None:
            if trace_diag is not None:
                trace_diag.note(attempt=attempt_no, status=status, **row)

        for attempt in range(max_retries):
            try:
                if trace_diag is not None:
                    trace_diag.begin_attempt()
                with _gated():
                    resp = _client.chat.completions.create(**kwargs)
                if trace_diag is not None:
                    trace_diag.observe(resp)
                _record_usage(resp)
                time.sleep(spacing)

                # Same 2026-07-28 hole as chat(), reached from both call sites
                # below: the tool round (include_tools=True) and the forced
                # final round (include_tools=False). `tools_were_sent` is what
                # keeps a valid tool_calls-only reply out of this branch -
                # retrying one of those would re-issue a round the model has
                # already answered.
                if _completion_is_empty(resp, tools_were_sent=tools_were_sent):
                    empty_attempts += 1
                    reason = _finish_reason(resp)
                    last_err = RuntimeError(
                        f"empty completion from {resolved_model} (finish_reason={reason})"
                    )
                    if _is_content_filter(reason):
                        # Same durable-exit rule as chat(): a moderation stop is
                        # a property of the prompt, and this loop would otherwise
                        # re-send that prompt LLM_MAX_RETRIES times for nothing.
                        # The response is handed back unchanged so the caller
                        # still reduces it to "" exactly as it always has.
                        _trace(attempt + 1, STATUS_CONTENT_FILTER, finish_reason=reason, error=str(last_err))
                        logger.error(
                            "LLM stopped %s on finish_reason=%s (model %s, tools_sent=%s) "
                            "with no content on attempt %d/%d. Moderation stop: the "
                            "identical prompt will be refused again, so no retry is "
                            "spent. Edit the prompt rather than re-running.",
                            stage_name or "chat_with_tools",
                            reason,
                            resolved_model,
                            tools_were_sent,
                            attempt + 1,
                            max_retries,
                        )
                        return resp
                    _trace(attempt + 1, STATUS_EMPTY, finish_reason=reason, error=str(last_err))
                    if attempt < max_retries - 1:
                        logger.warning(
                            "LLM returned an empty completion for %s (model %s, "
                            "finish_reason=%s, tools_sent=%s) on attempt %d/%d; "
                            "retrying as a transient.",
                            stage_name or "chat_with_tools",
                            resolved_model,
                            reason,
                            tools_were_sent,
                            attempt + 1,
                            max_retries,
                        )
                        time.sleep(min(base_sleep * (2 ** attempt), max_sleep))
                        continue
                    # Budget exhausted: hand the empty response back unchanged so
                    # the loop below still reduces it to "" the way it always
                    # has. Raising here would break every chat_with_tools caller.
                    logger.error(
                        "LLM returned an empty completion for %s (model %s, "
                        "finish_reason=%s, tools_sent=%s) on %d of %d attempts; "
                        "giving up and returning the empty response.",
                        stage_name or "chat_with_tools",
                        resolved_model,
                        reason,
                        tools_were_sent,
                        empty_attempts,
                        max_retries,
                    )
                    return resp

                if trace_diag is not None:
                    msg = resp.choices[0].message
                    calls: List[Tuple[str, str]] = []
                    if _raw_on():
                        try:
                            calls = [(str(tc.function.name), str(tc.function.arguments or "")) for tc in (msg.tool_calls or [])]
                        except Exception:  # noqa: BLE001 - a diagnostic must never fail the run
                            pass
                    _trace(attempt + 1, STATUS_OK, finish_reason=_finish_reason(resp), raw=msg.content or "", tool_calls=calls)
                else:
                    _trace(attempt + 1, STATUS_OK, finish_reason=_finish_reason(resp))
                return resp
            except AuthenticationError as e:
                _trace(attempt + 1, STATUS_ERROR, error=str(e))
                raise RuntimeError(f"Authentication failed (401): {e}") from e
            except BadRequestError as e:
                _trace(attempt + 1, STATUS_ERROR, error=str(e))
                hint = f" {_VLLM_400_HINT}" if PROVIDER == "vllm" else ""
                raise RuntimeError(f"Bad request (400):{hint} {e}") from e
            except RateLimitError as e:
                last_err = e
                _trace(attempt + 1, STATUS_ERROR, error=str(e))
                time.sleep(min(base_sleep * (2 ** attempt), max_sleep) * random.uniform(0.5, 1.0))
            except APITimeoutError as e:
                # Same budget and backoff; the attempt is bounded, the exit named.
                last_err = e
                _trace(attempt + 1, STATUS_TIMEOUT, error=str(e))
                time.sleep(min(base_sleep * (2 ** attempt), max_sleep))
            except APIError as e:
                last_err = e
                _trace(attempt + 1, STATUS_ERROR, error=str(e))
                time.sleep(min(base_sleep * (2 ** attempt), max_sleep))
            except json.JSONDecodeError as e:
                last_err = e
                _trace(attempt + 1, STATUS_ERROR, error=str(e))
                time.sleep(min(base_sleep * (2 ** attempt), max_sleep))
        if isinstance(last_err, APITimeoutError):
            raise LLMOperationTimeout(
                f"chat_with_tools request for {stage_name or 'chat_with_tools'} exceeded its "
                f"{request_timeout}s timeout on all {max_retries} attempts. Last error: {last_err}"
            )
        raise RuntimeError(f"chat_with_tools call failed after retries. Last error: {last_err}")

    for _ in range(max_tool_rounds):
        resp = _call_once(working_messages, include_tools=True)
        message = resp.choices[0].message

        if not message.tool_calls:
            return (message.content or "").strip()

        # Append the assistant turn (with tool_calls) to the conversation
        working_messages.append(message)

        # Execute each tool call and feed results back
        for tool_call in message.tool_calls:
            tool_name = tool_call.function.name
            try:
                tool_args = json.loads(tool_call.function.arguments or "{}")
            except json.JSONDecodeError:
                tool_args = {}
            try:
                result = tool_executor(tool_name, tool_args)
                result_str = (
                    json.dumps(result, ensure_ascii=False)
                    if not isinstance(result, str)
                    else result
                )
            except Exception as exc:  # noqa: BLE001
                result_str = json.dumps({"error": str(exc)}, ensure_ascii=False)
            working_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result_str,
                }
            )

    # Max rounds reached — force a final text response without tools
    final_resp = _call_once(working_messages, include_tools=False)
    return (final_resp.choices[0].message.content or "").strip()
