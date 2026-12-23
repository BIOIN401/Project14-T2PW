# from src/t2pw/clean_model/fill/http.py:1-100 at 7d6d9dce. Changed: the User-Agent name, and get_text also accepts XML
# (Europe PMC fullTextXML and NCBI efetch answer XML).
"""HTTP fetching: stdlib urllib, generic User-Agent (no email), per-host spacing, retries with backoff."""

from __future__ import annotations

import collections
import http.client
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, Optional, Protocol, Tuple

from ..config import SHARED_DIR
from .limit import KEGG, Gate

USER_AGENT = "t2pw-slim/0.1 (research tool)"
MIN_INTERVAL = 0.34  # seconds: at most 3 requests per second per host (UniProt, EBI, NCBI eutils without a key, Rhea)
RETRY_STATUS = (429, 500, 502, 503, 504, 520, 521, 522, 523, 524)  # 520-524: Cloudflare could not reach the server
MAX_WAIT = 60.0  # seconds: the longest pause between two tries
# job 51: a host that keeps answering 429 (OpenAlex, 95 of 100 plant rows) is skipped for the rest of the run; KEGG, NCBI and Europe PMC are needed, so never
GIVE_UP_HOSTS = frozenset({"api.openalex.org"})
# job 96: Rhea is asked once or more per step. Other lookups already stop at their first failure.
DOWN_HOSTS = frozenset({"www.rhea-db.org"})
DOWN_SECONDS = 900.0  # all of a run's waiting for such a host, answered or not; then it is skipped
DOWN_TIMEOUT = 60.0  # Rhea can take 40 s for every answer: slow is not down
TOTAL_READS = 3  # job 106: a whole request may take this many read timeouts
# job 134: a 403 from one of these databases, asked without a key, refuses this machine, so the run stops asking. Not here:
# publishers, and the paper services, where a 403 may be about one paper or about a key. A PDF request (get_bytes) never counts.
# KEGG is not here (job 138): lookup/limit.py waits its refusal out for the whole machine.
REFUSE_HOSTS = frozenset({
    "rest.uniprot.org", "www.rhea-db.org", "reactome.org", "plantreactome.gramene.org",
    "hmdb.ca", "pubchem.ncbi.nlm.nih.gov", "eutils.ncbi.nlm.nih.gov", "api.ncbi.nlm.nih.gov", "api.cellosaurus.org"})
RETRY_AFTER = 600.0  # job 136: seconds after such a refusal until the one later try; a second 403 ends it for the run
# job 136: the databases that find or confirm steps, by the start of the url; one that does not answer is named at the run's end
STEP_SOURCES = (
    ("rest.kegg.jp/", "KEGG"), ("www.rhea-db.org/", "Rhea"), ("rest.uniprot.org/", "UniProt"), ("reactome.org/", "Reactome"),
    ("plantreactome.gramene.org/", "Plant Reactome"), ("eutils.ncbi.nlm.nih.gov/", "NCBI"), ("api.ncbi.nlm.nih.gov/", "NCBI"),
    ("www.ebi.ac.uk/chebi/", "ChEBI"), ("www.ebi.ac.uk/ols4/api/search", "ChEBI"),
    ("www.ebi.ac.uk/europepmc/webservices/rest/search", "Europe PMC search"))


HIDDEN_PARAMS = {"email", "api_key", "apikey", "key", "token", "password"}


def safe_params(params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """params with the values of HIDDEN_PARAMS replaced, for error text and cache files."""
    return {k: ("(hidden)" if str(k).lower() in HIDDEN_PARAMS else v) for k, v in (params or {}).items()}


def safe_url(url: str) -> str:
    """The url with the values of HIDDEN_PARAMS in its query replaced."""
    parts = urllib.parse.urlsplit(url)
    if not parts.query:
        return url
    q = [(k, "(hidden)" if k.lower() in HIDDEN_PARAMS else v)
         for k, v in urllib.parse.parse_qsl(parts.query, keep_blank_values=True)]
    return urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(q)))


class FetchError(Exception):
    """A request failed. ``status`` is the HTTP status (-1 network error, 0 unknown). 401/403 are raised at once,
    network errors, 429 and 5xx only after the retries."""

    def __init__(self, msg: str = "", status: int = 0) -> None:
        super().__init__(msg)
        self.status = status


class Meanwhile(Exception):
    """The answer came to the cache while this request waited for its turn; ``hit`` is the entry."""

    def __init__(self, hit: Dict[str, Any]) -> None:
        super().__init__("cached meanwhile")
        self.hit = hit


class Fetcher(Protocol):
    def get_json(self, url: str, params: Optional[Dict[str, Any]] = None,
                 headers: Optional[Dict[str, str]] = None) -> Any: ...
    def get_text(self, url: str, params: Optional[Dict[str, Any]] = None) -> Optional[str]: ...
    def get_bytes(self, url: str, params: Optional[Dict[str, Any]] = None) -> Optional[bytes]: ...


class Throttle:
    """Keeps ``interval`` seconds between requests to the same host. Clock and sleep are injectable. With a ``folder``,
    all processes that share it also keep min(interval, MIN_INTERVAL) between them, and ``gate`` holds the machine's
    limit for KEGG (lookup/limit.py)."""

    def __init__(self, interval: float = MIN_INTERVAL, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep, folder: Optional[str] = None) -> None:
        self.interval, self.clock, self.sleep = interval, clock, sleep
        self.gate = Gate(folder, clock=clock, sleep=sleep) if folder else None
        self._last: Dict[str, float] = {}

    def wait(self, host: str) -> float:
        now = self.clock()
        last = self._last.get(host)
        delay = 0.0 if last is None else max(0.0, last + self.interval - now)
        if delay:
            self.sleep(delay)
        shared = self.gate and self.interval and host not in self.gate.hosts  # a gated host is paced by Gate.send
        more = self.gate.turn(host, min(self.interval, MIN_INTERVAL)) if shared else 0.0
        if more:
            self.sleep(more)
        self._last[host] = now + delay + more
        return delay + more


def within(seconds: float, fn: Callable[[], Any]) -> Any:
    """What fn() returns or raises, or TimeoutError after ``seconds`` in all. urllib's timeout is per read, so a reply
    that trickles in never ends by itself."""
    done: list = []

    def go() -> None:
        try:
            done.append((fn(), None))
        except BaseException as e:  # noqa: BLE001 - raised again by the caller
            done.append((None, e))
    t = threading.Thread(target=go, daemon=True)  # ponytail: a late request is left to run until the process ends
    t.start()
    t.join(seconds)
    if not done:
        raise TimeoutError(f"no complete reply within {seconds:g} s")
    value, error = done[0]
    if error:
        raise error
    return value


def _urlopen(url: str, headers: Dict[str, str], timeout: float) -> Tuple[int, Dict[str, str], bytes]:
    # Authorization is added unredirected, so a redirect to another host never carries a key
    req = urllib.request.Request(url, headers={k: v for k, v in headers.items() if k.lower() != "authorization"})
    for k, v in headers.items():
        if k.lower() == "authorization":
            req.add_unredirected_header(k, v)
    def send() -> Tuple[int, Dict[str, str], bytes]:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (https URLs only, built by sources.py)
                return r.status, dict(r.headers), r.read()
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers or {}), e.read() or b""
    return within(TOTAL_READS * timeout, send)


class UrllibFetcher:
    """404 returns None (a definite "not found"); 429/5xx are retried, then raise FetchError."""

    def __init__(self, throttle: Optional[Throttle] = None, retries: int = 3, backoff: float = 1.0,
                 timeout: float = 30.0, opener: Callable[..., Tuple[int, Dict[str, str], bytes]] = _urlopen,
                 sleep: Callable[[float], None] = time.sleep, down_hosts: frozenset = DOWN_HOSTS,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.throttle, self.retries, self.backoff = throttle or Throttle(), retries, backoff
        if opener is _urlopen and not self.throttle.gate:  # a live fetcher is behind the machine's limit, whoever builds it
            self.throttle.gate = Gate(str(SHARED_DIR / "limit"), clock=self.throttle.clock, sleep=self.throttle.sleep)
        self.timeout, self._open, self._sleep = timeout, opener, sleep
        self.down_hosts, self.waited = down_hosts, collections.Counter()
        self.given_up: Dict[str, Tuple[str, int]] = {}  # host -> (why, status); per fetcher (run.py builds one per run)
        self.clock, self.retry_at = clock, {}  # host that refused -> when it may be tried once more
        self.missed: set = set()  # STEP_SOURCES names that did not answer at least once
        self.meanwhile: Optional[Callable[[], Any]] = None  # CachedFetcher's second look, after the wait for a turn

    def _get(self, url: str, params: Optional[Dict[str, Any]], accept: str,
             extra: Optional[Dict[str, str]] = None) -> Optional[bytes]:
        try:
            return self._ask(url, params, accept, extra)
        except FetchError as e:  # a 400 or a PDF says nothing about the database
            if not accept.startswith("application/pdf") and (
                    e.status in (-1, 403) or e.status in RETRY_STATUS or urllib.parse.urlsplit(url).netloc in self.given_up):
                self.missed.update(n for start, n in STEP_SOURCES if url.split("://", 1)[-1].startswith(start))
            raise

    def _ask(self, url: str, params: Optional[Dict[str, Any]], accept: str,
             extra: Optional[Dict[str, str]]) -> Optional[bytes]:
        if params:
            url += ("&" if "?" in url else "?") + urllib.parse.urlencode(params)
        host = urllib.parse.urlsplit(url).netloc
        if host in self.given_up:  # raised, so CachedFetcher never stores it
            if self.clock() < self.retry_at.get(host, float("inf")):
                raise FetchError(*self.given_up[host])
            del self.given_up[host]
            self.retry_at[host] = float("inf")  # this is the one later try
        headers = {"User-Agent": USER_AGENT, "Accept": accept, **(extra or {})}  # extra: e.g. Authorization (never in the URL)
        status = 0
        timeout = max(self.timeout, DOWN_TIMEOUT) if host in self.down_hosts else self.timeout
        t = time.monotonic()
        gate = self.throttle.gate

        def call() -> Tuple[int, Dict[str, str], bytes]:
            if self.meanwhile and (hit := self.meanwhile()) is not None:
                raise Meanwhile(hit)
            return self._open(url, headers, timeout)

        for attempt in range(self.retries + 1):
            t += self.throttle.wait(host)  # our own spacing is not the host's time (DOWN_SECONDS)
            try:
                status, hdrs, body = gate.send(host, call) if gate and host in gate.hosts else call()
            except (urllib.error.URLError, OSError, TimeoutError, ValueError, http.client.HTTPException) as e:  # bad URL, IncompleteRead
                status, hdrs, body = -1, {}, str(e).encode()
            self.waited[host] += time.monotonic() - t
            t = time.monotonic()
            if host in self.down_hosts and self.waited[host] > DOWN_SECONDS:
                self.given_up[host] = (f"{host} is skipped for the rest of this run (it took over {int(DOWN_SECONDS)} s in all)", -1)
            if status == 200:
                return body
            if status == 404:
                return None
            if status == 403 and host in REFUSE_HOSTS and not accept.startswith("application/pdf"):
                until = "for the rest of this run" if host in self.retry_at else f"for {RETRY_AFTER / 60:g} minutes"
                self.retry_at.setdefault(host, self.clock() + RETRY_AFTER)
                self.given_up[host] = (f"{host} refused this machine (HTTP 403) and is skipped {until}", 403)
                raise FetchError(*self.given_up[host])
            if status == 403 and host == KEGG and not accept.startswith("application/pdf"):  # the gate's waiting is used up
                raise FetchError(f"{host} refused this machine (HTTP 403) and was not reached", 403)
            if status != -1 and status not in RETRY_STATUS:
                raise FetchError(f"HTTP {status} for {safe_url(url)}", status)
            if attempt < self.retries:
                try:
                    wait = float(hdrs.get("Retry-After", ""))
                except ValueError:
                    wait = self.backoff * 2 ** attempt
                if status == 429 and host in GIVE_UP_HOSTS and wait > MAX_WAIT:
                    break  # asked to wait longer than we ever do: give up now instead of sleeping and asking again
                self._sleep(min(wait, MAX_WAIT))
        if status == 429 and host in GIVE_UP_HOSTS:
            self.given_up[host] = (f"{host} is skipped for the rest of this run (it kept answering HTTP 429)", 429)
            raise FetchError(f"{host} is rate-limited (HTTP 429) and is skipped for the rest of this run", 429)
        raise FetchError(f"HTTP {status} after {self.retries + 1} tries for {safe_url(url)}", status)

    def get_json(self, url: str, params: Optional[Dict[str, Any]] = None, headers: Optional[Dict[str, str]] = None) -> Any:
        body = self._get(url, params, "application/json", headers)
        try:  # a 200 with an HTML error page or a truncated body must not abort the whole fill
            return None if body is None else json.loads(body.decode("utf-8"))
        except ValueError as e:  # JSONDecodeError and UnicodeDecodeError
            raise FetchError(f"HTTP 200 but the body is not JSON for {safe_url(url)}: {e}") from e

    def get_bytes(self, url: str, params: Optional[Dict[str, Any]] = None) -> Optional[bytes]:
        """Raw body (a PDF). Same retry rules as get_text. Never cached by CachedFetcher."""
        return self._get(url, params, "application/pdf, */*;q=0.5")

    def get_text(self, url: str, params: Optional[Dict[str, Any]] = None) -> Optional[str]:
        body = self._get(url, params, "text/plain, text/tab-separated-values, application/xml, text/xml, */*;q=0.5")
        try:
            return None if body is None else body.decode("utf-8")
        except ValueError as e:
            raise FetchError(f"HTTP 200 but the body is not UTF-8 text for {safe_url(url)}: {e}") from e
