"""OpenRouter chat client with the plan's retry table and a reply cache.

Kept from src/t2pw/llm/client.py at 7d6d9dce: the OpenRouter base URL, the sk-or- key check and the
HTTP-Referer / X-Title headers (97-120), JSON response format (834-872), and the empty-reply retry with
a provider ignore list (993-1240). Everything else there (vLLM, Bedrock routing, per-stage models) is gone.

Retry table (plan, stage 4):
  HTTP 408, 429, 5xx, timeout (silent, or not complete in TOTAL_READS timeouts), lost connection or cut body -> wait 2, 4, 8, 16 s plus jitter, honour Retry-After; 4 retries
  empty content, {}, [], or no required key -> retry; the 2nd retry adds provider.ignore=[last provider]; 2 extra
  JSON that does not parse -> local repair first, then one re-ask with "Return only the JSON object"
Cache key: sha1(model + temperature + prompt version + text). Only accepted answers are cached.

Job 95. HTTP 401, 402 or 403 (the key or the money) sets ``refused``: that call and every later live one fail at once,
cached replies still answer. Job 96: so do two timeouts in a row on one call. finish_reason "length" is a cut reply: what can be read is kept and it is not asked again
as bad JSON. ``calls`` holds (prompt kind, cached, cut, OpenRouter's usage object) for out/report.py, also one for
each failed try that may be billed (job 106).
"""
from __future__ import annotations

import hashlib
import http.client
import json
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from ..lookup.http import TOTAL_READS, within
from . import json_fix

BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
HTTP_WAITS = (2, 4, 8, 16)
MAX_RETRY_AFTER = 60.0  # the most a Retry-After header can make one wait last
EMPTY_EXTRA_TRIES = 2
REASK = "\n\nReturn only the JSON object, with no other text."
TIMEOUT = 300
CUT = "the reply was cut by the provider at its length limit"
# fixed words: the provider's own text can hold balance or key figures, so none of it is written
REFUSED = {401: "OpenRouter refused the API key (HTTP 401)",
           402: "OpenRouter says the credit does not cover this call (HTTP 402)",
           403: "OpenRouter refused the call (HTTP 403): a spending limit of the key or its workspace is used up"}

# (url, headers, body) -> (status, headers, text). Tests pass a fake.
Transport = Callable[[str, dict, dict, float], "tuple[int, dict, str]"]


class LLMError(RuntimeError):
    pass


@dataclass
class Reply:
    data: Any = None
    raw: str = ""
    provider: str = ""
    model: str = ""
    tries: int = 0
    cached: bool = False
    problems: list[str] = field(default_factory=list)


def urllib_transport(url: str, headers: dict, body: dict, timeout: float) -> tuple[int, dict, str]:
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
    def send() -> tuple[int, dict, str]:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, dict(resp.headers), resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            try:
                text = e.read().decode("utf-8", errors="replace")
            except Exception:
                text = ""
            return e.code, dict(e.headers or {}), text
    return within(TOTAL_READS * timeout, send)


def _is_empty(data: Any, require: Optional[str]) -> bool:
    if data is None or data == {} or data == []:
        return True
    if require and (not isinstance(data, dict) or require not in data):
        return True
    return False


def refusal(status: int, meta: dict) -> str:
    """Why no later call can work, or "". An answer that names a provider is about that provider, and a 403 without
    limit_source can be about this one text (a guardrail, moderation)."""
    if "provider_name" in meta or "provider_code" in meta or (status == 403 and "limit_source" not in meta):
        return ""
    return REFUSED.get(status, "")


@dataclass
class Answer:
    """What one HTTP answer of OpenRouter says."""
    status: int             # 200 only for a reply; else the HTTP status, or the code of an error body sent with a 200
    content: str = ""
    provider: str = ""
    model: str = ""
    cut: bool = False       # finish_reason "length"
    usage: Optional[dict] = None
    error: str = ""
    refused: str = ""       # why no later call can work
    busy: bool = False      # a 402 for requests still in flight: it clears by itself (OpenRouter's limits page)


def read_answer(status: int, text: str) -> Answer:
    try:
        d = json.loads(text)
    except json.JSONDecodeError:
        d = {}
    d = d if isinstance(d, dict) else {}
    choices = d.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    err = d.get("error") or choice.get("error")  # OpenRouter puts a mid-generation error at the top or on the choice
    meta = err.get("metadata") if isinstance(err, dict) else None
    meta = meta if isinstance(meta, dict) else {}
    if status == 200 and not err:
        msg = choice.get("message")
        content = msg.get("content") if isinstance(msg, dict) else None
        content = content.encode("utf-8", "replace").decode("utf-8") if isinstance(content, str) else ""
        usage = d.get("usage")
        return Answer(200, content, str(d.get("provider") or ""), str(d.get("model") or ""),
                      choice.get("finish_reason") == "length", usage if isinstance(usage, dict) else None)
    what, body = "HTTP", text[:300]
    if status == 200:
        code = err.get("code") if isinstance(err, dict) else None
        # documented: the code is the HTTP status. A text code ("server_error") is a failed generation: ask again
        status = 400 if not code else int(code) if str(code).isdecimal() else 502
        what, body = "provider error", str(err)[:200]
    error = f"{what} {status}: {body}"
    if status in (408, 429) or status >= 500:  # never the reply body here: it can state the account's standing
        kind = meta.get("error_type")
        error = f"{what} {status}" + (f" ({str(kind)[:60]})" if kind else "")
    usage = d.get("usage") if isinstance(d.get("usage"), dict) else None
    return Answer(status, usage=usage, error=error, refused=refusal(status, meta),
                  busy=status == 402 and meta.get("limit_source") == "openrouter_in_flight_budget")


def retry_wait(wait: float, after: Any) -> float:
    """The planned wait, or longer when Retry-After asks for it, up to MAX_RETRY_AFTER."""
    try:
        return max(wait, min(float(after or 0), MAX_RETRY_AFTER))
    except ValueError:  # an HTTP date
        return wait


class LLM:
    def __init__(self, settings: Any, transport: Optional[Transport] = None,
                 sleep: Callable[[float], None] = time.sleep, cache_dir: Optional[Path] = None):
        self.settings = settings
        self.transport = transport or urllib_transport
        self.sleep = sleep
        self.cache_dir = Path(cache_dir or Path(settings.cache_dir) / "llm")
        self.last_provider = ""
        self.last_model = ""
        self.refused = ""
        self.last_error = ""  # why the last failed call of this run failed; "" while every call has answered
        self.failed_calls = 0
        self.schema_refused: list[str] = []  # json_schema refused by the provider: the call went on as json_object
        self.kind = ""  # the prompt kind of the call in hand
        self.calls: list[tuple[str, bool, bool, Optional[dict]]] = []

    def _failed(self, why: str) -> None:
        self.last_error, self.failed_calls = why, self.failed_calls + 1

    # ---- cache ----
    def _key(self, prompt_version: str, text: str) -> str:
        raw = f"{self.settings.model}|{self.settings.temperature}|{prompt_version}|{text}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def _cache_get(self, key: str) -> Optional[dict]:
        p = self.cache_dir / f"{key}.json"
        if p.is_file():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return None
        return None

    def _cache_put(self, key: str, value: dict) -> None:
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_dir / f"{key}.tmp"
            tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.cache_dir / f"{key}.json")
        except OSError:
            pass

    # ---- one HTTP call with the HTTP retry rows ----
    def _post(self, messages: list[dict], ignore: Optional[list[str]], schema: Optional[dict] = None) -> Answer:
        if self.refused:
            raise LLMError(self.refused)
        key = self.settings.openrouter_api_key
        if not key:
            raise LLMError("OPENROUTER_API_KEY is not set (put it in slim/.env)")
        if not key.startswith("sk-or-"):
            raise LLMError("OPENROUTER_API_KEY does not look like an OpenRouter key (it should start sk-or-)")
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                   "HTTP-Referer": "http://localhost:8820", "X-Title": "T2PW slim"}
        body: dict = {"model": self.settings.model, "temperature": self.settings.temperature,
                      "messages": messages,
                      "response_format": {"type": "json_schema", "json_schema": schema} if schema else {"type": "json_object"}}
        if ignore:
            body["provider"] = {"ignore": ignore}  # extra_body in the OpenAI SDK; plain JSON here
        last_err, timed_out = "", False
        for attempt in range(len(HTTP_WAITS) + 1):
            try:
                status, hdrs, text = self.transport(BASE_URL, headers, body, TIMEOUT)
                timed_out = False
            except (OSError, http.client.HTTPException) as e:  # timeout, URLError, reset; IncompleteRead is a cut body
                status, hdrs, text = 0, {}, ""
                last_err = f"{e.__class__.__name__}: {e}"
                if not isinstance(e, urllib.error.URLError):  # URLError: the request never got out. Else it may be billed
                    self.calls.append((self.kind, False, False, None))
                if timed_out and isinstance(e, TimeoutError):  # each try may be billed for the whole reply
                    self.refused = f"the model timed out twice in a row ({e})"
                    raise LLMError(self.refused)
                timed_out = isinstance(e, TimeoutError)
            if status:
                a = read_answer(status, text)
                if a.status == 200:
                    return a
                if status == 200:  # an error inside a reply that began: the tokens can be billed
                    self.calls.append((self.kind, False, False, a.usage))
                last_err = a.error
                if schema and a.status == 400:  # the provider refuses json_schema: this call goes on as json_object
                    self.schema_refused.append(a.error[:200])
                    return self._post(messages, ignore)
                if a.refused and not (a.busy and attempt < len(HTTP_WAITS)):
                    self.refused = a.refused
                    raise LLMError(a.refused)
                if not (a.busy or a.status in (408, 429) or a.status >= 500):
                    raise LLMError(f"OpenRouter answered {a.error}")
            if attempt >= len(HTTP_WAITS):
                break
            wait = HTTP_WAITS[attempt] + random.uniform(0, 1)
            ra = (hdrs or {}).get("Retry-After") or (hdrs or {}).get("retry-after")
            self.sleep(retry_wait(wait, ra))
        raise LLMError(f"OpenRouter did not answer after {len(HTTP_WAITS)} retries ({last_err})")

    # ---- the public call ----
    def ask_json(self, system: str, user: str, prompt_version: str, require: Optional[str] = None,
                 fresh: bool = False, schema: Optional[dict] = None) -> Reply:
        key = self._key(prompt_version + ("+schema" if schema else ""), system + "\n\n" + user)
        kind = prompt_version.split(":")[0]  # some callers add the paper or step id
        if not fresh:
            hit = self._cache_get(key)
            if hit is not None:
                self.calls.append((kind, True, bool(hit.get("cut")), None))
                return Reply(data=hit.get("data"), raw=hit.get("raw", ""), provider=hit.get("provider", ""),
                             model=hit.get("model", ""), cached=True, problems=[CUT] if hit.get("cut") else [])
        rep, self.kind = Reply(), kind
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        ignore: Optional[list[str]] = None
        reasked = False
        empty_retries = 0
        while True:
            try:
                a = self._post(messages, ignore, schema)
            except LLMError as e:
                self._failed(str(e))
                raise
            content, provider, model, cut = a.content, a.provider, a.model or self.settings.model, a.cut
            self.calls.append((kind, False, cut, a.usage))
            if cut:
                rep.problems.append(CUT)
            rep.tries += 1
            rep.raw, rep.provider, rep.model = content, provider, model
            self.last_provider, self.last_model = provider, model
            data = json_fix.parse(content) if content.strip() else None
            if data is not None:  # half of a surrogate pair cannot be written to the cache or to pathway.json
                data = json.loads(json.dumps(data, ensure_ascii=False).encode("utf-8", "replace"))
            if cut and content.strip() and _is_empty(data, require):
                self._failed(CUT)
                return rep  # asking again would cut again
            if data is None and content.strip():
                if not reasked:  # JSON does not parse: one re-ask
                    reasked = True
                    rep.problems.append("reply was not JSON; asked again")
                    messages = messages[:2] + [{"role": "assistant", "content": content[:4000]},
                                               {"role": "user", "content": REASK.strip()}]
                    continue
                self._failed("reply was still not JSON after one re-ask")
                rep.problems.append(self.last_error)
                return rep
            if _is_empty(data, require):
                if empty_retries >= EMPTY_EXTRA_TRIES:
                    self._failed(f"empty reply after {empty_retries} extra tries (provider {provider or '?'})")
                    rep.problems.append(self.last_error)
                    rep.data = None
                    return rep
                empty_retries += 1
                rep.problems.append(f"empty reply from provider {provider or '?'}; retrying")
                if empty_retries == 2 and provider:
                    ignore = sorted(set((ignore or []) + [provider]))
                continue
            rep.data = data
            self._cache_put(key, {"data": data, "raw": content, "provider": provider, "model": model, "cut": cut})
            return rep
