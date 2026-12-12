"""The public T2PW web site (W6): FastAPI + Jinja2 + HTMX over the W3 job store.

``create_app(db_path, work_root, base_url)`` builds the app; importing this module does
nothing. Run with ``python -m t2pw.web`` (see ``__main__.py``) or
``uvicorn --factory t2pw.web.app:create_app_from_env``.

Request path rule: nothing here resolves a PMID, fetches a paper or calls an LLM. A
submission stores its raw inputs (name + scope, PMIDs, saved PDF paths) in the job store
and the worker's ``run_pathway`` resolves them (R5). Two bounded exceptions, both in the
smart search (W10, ``search_routes.py``): one LLM classification call for a sentence-like
query that found nothing deterministically (rate-limited per visitor), and one NCBI ID
converter call to turn a PMCID or DOI into the PMID the pipeline takes.

Security shape: no login, so the job URL is the credential (32 hex chars of uuid4 from
``JobStore``); downloads are looked up by key in the job's own result and must resolve
inside that item's worker directory (``views.resolve_download``); templates autoescape
and never see a server path; every response carries CSP / nosniff / no-referrer.
"""

from __future__ import annotations

import json
import logging
import math
import os
import secrets
import shutil
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from jinja2 import StrictUndefined
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException

from t2pw.rag.eligibility import RequestedScope
from t2pw.service import organisms as organism_data
from t2pw.service.pathway import PathwayRequest
from t2pw.web import limits, pathbank, views
from t2pw.web.jobs import MAX_ITEMS_PER_SUBMISSION, JobStore, QueueFull
from t2pw.web.notify import is_valid_email

log = logging.getLogger("t2pw.web.app")

WEB_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = WEB_DIR / "templates"
STATIC_DIR = WEB_DIR / "static"

#: Largest request body: the PDF total plus room for the text fields and multipart framing.
MAX_BODY_BYTES = limits.MAX_TOTAL_PDF_BYTES + 1024 * 1024

CSP = ("default-src 'self'; img-src 'self'; style-src 'self'; script-src 'self'; "
       "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'")
FILE_CSP = "sandbox; default-src 'none'"  # a served download can never run script or load anything
SVG_FILE_CSP = "sandbox; default-src 'none'; img-src data:; style-src 'unsafe-inline'"  # W12: our SVG embeds data: art and styles its shapes inline; still no script, no network


# -- ASGI: request body cap ------------------------------------------------------------


class BodyLimit:
    """413 when the body passes ``limit`` bytes: by Content-Length up front, and by
    counting for a chunked body (a client can lie about, or omit, Content-Length)."""

    def __init__(self, app, limit: int) -> None:
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        declared = dict(scope["headers"]).get(b"content-length", b"")
        over = declared.isdigit() and int(declared) > self.limit

        async def too_big() -> None:
            body = b"Request too large."
            await send({"type": "http.response.start", "status": 413, "headers": [
                (b"content-type", b"text/plain; charset=utf-8"),
                (b"content-length", str(len(body)).encode()), (b"connection", b"close")]})
            await send({"type": "http.response.body", "body": body})

        if over:
            return await too_big()
        seen = 0
        tripped = False

        async def counting_receive():
            nonlocal seen, tripped
            msg = await receive()
            if msg["type"] == "http.request" and not tripped:
                seen += len(msg.get("body", b""))
                if seen > self.limit:
                    tripped = True
                    await too_big()
                    return {"type": "http.disconnect"}
            return msg

        async def guarded_send(msg) -> None:
            if not tripped:
                await send(msg)

        try:
            await self.app(scope, counting_receive, guarded_send)
        except Exception:
            if not tripped:
                raise  # the app failed for its own reasons; after a trip the disconnect is expected


# -- app factory -----------------------------------------------------------------------


def create_app(db_path: Path | str, work_root: Path | str, base_url: str = "", *,
               rate_limit: int = limits.RATE_LIMIT_SUBMISSIONS,
               rate_window_s: float = limits.RATE_LIMIT_WINDOW_S,
               rate_secret: Optional[bytes] = None,
               trusted_proxies: Optional[str] = None,
               organisms_path: Optional[Path] = None,
               max_body_bytes: int = MAX_BODY_BYTES,
               pathbank_index: Optional[Path] = None,
               pathbank_files: Optional[Path] = None,
               search_llm: Any = True,
               search_idconv: Any = None) -> FastAPI:
    """Build the site. Opens no DB, makes no directory, starts nothing.

    Smart search (W10): ``pathbank_index`` (default ``T2PW_PATHBANK_INDEX``, else
    ``data/webserver/pathbank_index.sqlite``), ``pathbank_files`` (default
    ``T2PW_PATHBANK_FILES``), ``search_llm`` (True = the project LLM client, False = never,
    or a ``chat(messages) -> str`` callable) and ``search_idconv`` (an injectable
    ``get(url, params)`` for the PMCID/DOI lookup)."""
    if rate_secret is None and os.environ.get("T2PW_RATE_KEY_SECRET"):
        rate_secret = os.environ["T2PW_RATE_KEY_SECRET"].encode()
    if rate_secret is None:
        log.warning("T2PW_RATE_KEY_SECRET is not set: using a random per-process rate-limit secret")
        rate_secret = secrets.token_bytes(32)

    app = FastAPI(title="T2PW", docs_url=None, redoc_url=None, openapi_url=None)
    s = app.state
    s.db_path, s.work_root = Path(db_path), Path(work_root)
    s.base_url = base_url.rstrip("/")
    s.rate = dict(limit=rate_limit, window_s=rate_window_s, secret=rate_secret)
    s.trusted_proxies = trusted_proxies
    s.organisms_path = organisms_path or organism_data.DEFAULT_PATH
    s.pathbank_index = Path(pathbank_index or os.environ.get("T2PW_PATHBANK_INDEX") or pathbank.DEFAULT_INDEX)
    s.pathbank_files = Path(pathbank_files) if pathbank_files else pathbank.files_root()
    s.search_llm, s.search_idconv = search_llm, search_idconv

    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
    templates.env.undefined = StrictUndefined
    templates.env.filters["scrub"] = views.scrub
    s.templates = templates

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    app.add_middleware(BodyLimit, limit=max_body_bytes)

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        resp = await call_next(request)
        h = resp.headers
        h.setdefault("Content-Security-Policy", CSP)
        h["X-Content-Type-Options"] = "nosniff"
        h["Referrer-Policy"] = "no-referrer"  # the job URL is the credential: never leak it
        h.setdefault("X-Frame-Options", "DENY")
        if request.url.path.startswith("/job/"):
            h["Cache-Control"] = "private, no-store"
            h["X-Robots-Tag"] = "noindex, nofollow"
        return resp

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        titles = {403: "Request blocked", 404: "Page not found", 413: "Request too large"}
        messages = {403: "This form was sent from another site, so it was not accepted. Use the form on this site.",
                    404: "There is nothing at this address. Check the link you were given."}
        if exc.status_code == 400 and request.method == "POST":  # the form parser refused a field (too large)
            messages[400] = ("The form could not be read. If you pasted a very long text, shorten it (the limit is "
                             f"{limits.MAX_TEXT_CHARS:,} characters) or upload the paper as a file.")
        return _page(request, "error.html", status=exc.status_code,
                     title=titles.get(exc.status_code, "Something went wrong"),
                     message=messages.get(exc.status_code, "The request could not be completed."))

    _routes(app)
    return app


def create_app_from_env() -> FastAPI:
    """``uvicorn --factory`` entry: T2PW_DB, T2PW_WORK_ROOT, T2PW_BASE_URL."""
    return create_app(os.environ.get("T2PW_DB", "t2pw_jobs.sqlite"),
                      os.environ.get("T2PW_WORK_ROOT", "t2pw_work"),
                      os.environ.get("T2PW_BASE_URL", ""),
                      trusted_proxies=os.environ.get("T2PW_TRUSTED_PROXIES"))


# -- helpers ---------------------------------------------------------------------------


def _page(request: Request, name: str, status: int = 200, headers: Optional[Dict[str, str]] = None,
          **ctx: Any) -> HTMLResponse:
    ctx.setdefault("active_nav", "")
    ctx.setdefault("static_url", "/static")
    return request.app.state.templates.TemplateResponse(
        request, name, ctx, status_code=status, headers=headers)


@contextmanager
def _open_store(app: FastAPI) -> Iterator[JobStore]:
    """One store per request: a sqlite connection belongs to the thread that made it, and
    sync handlers run in a thread pool."""
    store = JobStore(app.state.db_path)
    try:
        yield store
    finally:
        store.close()


def _organisms(app: FastAPI):
    return organism_data.load_organisms(app.state.organisms_path)  # lru_cached


def _limit_ctx() -> Dict[str, Any]:
    return dict(
        max_items=MAX_ITEMS_PER_SUBMISSION, max_pdf_files=limits.MAX_PDF_FILES,
        max_pdf_mb=limits.MAX_PDF_BYTES // 2**20, max_total_mb=limits.MAX_TOTAL_PDF_BYTES // 2**20,
        max_pdf_pages=limits.MAX_PDF_PAGES, max_pmids=limits.MAX_PMIDS, max_text_chars=limits.MAX_TEXT_CHARS, max_text_file_chars=limits.MAX_TEXT_FILE_CHARS,
        rate_per_day=limits.RATE_LIMIT_SUBMISSIONS)


def _blank_rows(n: int = MAX_ITEMS_PER_SUBMISSION) -> List[Dict[str, Any]]:
    return [dict(n=i, name="", organism="", pmids="", text="", errors={}, open=i == 1) for i in range(1, n + 1)]


def _submit_ctx(**kw: Any) -> Dict[str, Any]:
    ctx = dict(rows=_blank_rows(), consent=True, email="", email_error="", lost_files="", no_files_ok=False,
               problems=[], active_nav="submit", **_limit_ctx())
    ctx.update(kw)
    return ctx


def _sid_ok(sid: str) -> bool:
    return bool(views.SID_RE.fullmatch(sid))


# -- submission ------------------------------------------------------------------------


def _field(form, key: str, cap: int) -> Tuple[str, bool]:
    v = form.get(key, "")
    v = v.replace("\r\n", "\n").strip() if isinstance(v, str) else ""  # browsers send CRLF; a CR would double every line break
    return v, len(v) > cap  # the whole value: a refused form shows what was typed, never a cut copy


def _process_submission(app: FastAPI, form, remote: str, forwarded_for: Optional[str]):
    """Validate, rate-limit, save uploads, queue. Returns ``("ok", sid)`` or
    ``("form", status, ctx, headers)``. Order: cheap checks, then the rate limit, then the
    costly upload save (W8 wiring note), so a typo never burns a daily slot."""
    consent = bool(form.get("consent"))
    email, long_email = _field(form, "email", 254)
    prev = form.get("lost_files")  # names of files a refused form lost (our own text; shown escaped, cut to 500)
    lost_prev = prev.replace("\r", " ").replace("\n", " ")[:500] if isinstance(prev, str) else ""
    email = email[:255]
    rows = _blank_rows()
    problems: List[str] = []
    email_error = ""
    pdf_rows: Dict[int, List[UploadFile]] = {}
    text_chars: List[int] = []  # characters of every text file in the submission
    parsed: Dict[int, Dict[str, Any]] = {}

    # F4: every row takes any mix of name, organism, pasted text, PubMed IDs and files, and all of it goes
    # into ONE PathwayRequest. Nothing a visitor typed or attached is ignored: it is used or it gets an error.
    for row in rows:
        i = row["n"]
        name, name_long = _field(form, f"name_{i}", 200)
        organism, org_long = _field(form, f"organism_{i}", 200)
        pmids_text, pm_long = _field(form, f"pmids_{i}", 2000)
        text, text_long = _field(form, f"text_{i}", limits.MAX_TEXT_CHARS)
        files = [f for f in form.getlist(f"pdfs_{i}") if isinstance(f, UploadFile) and f.filename]
        row.update(name=name, organism=organism, pmids=pmids_text, text=text)
        if not (name or organism or files or pmids_text or text):
            continue  # an empty row is simply not part of the submission
        row["open"] = True
        err = row["errors"]
        if name_long:
            err["name"] = "Use at most 200 characters."
        if org_long:
            err["organism"] = "Use at most 200 characters."
        org = organism_data.get_by_label(organism, app.state.organisms_path) if organism else None
        if organism and org is None and "organism" not in err:  # the organism is optional; a typed one must be a listed one
            near = views.search_organisms(_organisms(app), organism, 6)
            err["organism"] = ("This is not in the organism list." + (
                " Did you mean: " + "; ".join(o.label for o in near) + "?" if near else
                " Start typing a species name and pick one of the suggestions, or leave it empty."))
        ids: List[str] = []
        if not name:  # the pathway name is the one thing every row needs (PO, Q-BR-1)
            err["name"] = ("Enter the pathway name these papers describe; "
                           + ("it is needed to use the organism." if organism else "it tells the run which pathway to extract.")
                           if (pmids_text or text or files) else "Enter the pathway name.")
        if pm_long:
            err["pmids"] = "Too long: enter up to %d PubMed IDs. Nothing was cut; shorten the list and submit again." % limits.MAX_PMIDS
        elif pmids_text:
            ids, bad = views.parse_pmids(pmids_text)
            if not ids and not bad:
                err["pmids"] = "Enter at least one PubMed ID (digits), or clear this box."
            elif bad:
                err["pmids"] = ("These are not PubMed IDs (digits only): " + ", ".join(bad[:5])
                                + ". The search box on the home page accepts a PMCID or DOI and looks up its PubMed ID.")
        if text_long:
            err["text"] = limits.check_text([text])
        for f in files:
            shown = views.scrub(f.filename, 80)
            if f.size is not None and (m := limits.check_pdf_bytes(f.size, shown)):
                err["pdfs"] = m
                break
            if m := _cheap_file_problem(f, text_chars):  # before the rate slot: a typo costs nothing
                err["pdfs"] = m
                break
        parsed[i] = dict(name=name, org=org, ids=ids, text=text)
        pdf_rows[i] = files

    if long_email or (email and not is_valid_email(email)):
        email_error = "Enter a valid email address, or leave this blank."
    active = list(parsed)
    if msg := limits.check_pathway_count(len(active)):
        problems.append(msg)
    if not any("text" in r["errors"] for r in rows) and (
            msg := limits.check_text([parsed[i]["text"] for i in active])):  # all rows together
        problems.append(msg)
    all_ids = [x for i in active for x in parsed[i]["ids"]]
    if msg := limits.check_pmids(all_ids):
        problems.append(msg)
    all_files = [f for i in active for f in pdf_rows[i]]
    if msg := limits.check_pdf_count(len(all_files)):
        problems.append(msg)
    if not any("pdfs" in r["errors"] for r in rows) and (msg := limits.check_text_files_total(sum(text_chars))):
        problems.append(msg)
    sizes = [f.size for f in all_files if f.size is not None]
    if msg := limits.check_total_bytes(sizes):
        problems.append(msg)

    # A browser empties every file box when the form comes back. The names ride along in a hidden field until
    # files are chosen again or the visitor ticks "run without the files", so a second refusal cannot lose them.
    lost = ", ".join(limits.sanitize_display_name(f.filename) for f in all_files) or lost_prev
    no_files_ok = bool(form.get("no_files_ok")) and not all_files

    def again(status: int, headers: Optional[Dict[str, str]] = None):
        if lost:
            problems.append("Your files were not kept. Choose them again before you submit: " + lost + ".")
        return ("form", status, _submit_ctx(rows=rows, consent=consent, email=email, email_error=email_error,
                                            problems=problems, lost_files=lost, no_files_ok=no_files_ok), headers or {})

    if lost_prev and not all_files and not no_files_ok:
        problems.append("Choose the files again, or tick \"Run without the files\".")

    if problems or email_error or any(r["errors"] for r in rows):
        return again(400)

    ok, wait = _rate_hit(app, remote, forwarded_for)
    if not ok:
        problems.append(limits.rate_limit_message(wait))
        return again(429, {"Retry-After": str(max(1, math.ceil(wait)))})

    upload_dir = app.state.work_root / "uploads" / uuid.uuid4().hex
    try:
        saved = limits.save_uploads([(f.filename, f.file) for f in all_files], upload_dir) if all_files else []
    except limits.UploadRejected as e:
        problems.append(str(e))
        return again(400)

    _write_upload_names(upload_dir, saved)
    it = iter(saved)
    requests = []
    for i in active:
        mine = tuple(next(it).path for _ in pdf_rows[i])
        p = parsed[i]
        requests.append(PathwayRequest(
            texts=(p["text"],) if p["text"] else (), pmids=tuple(p["ids"]), pdf_paths=mine,
            scope=RequestedScope(requested_pathway=p["name"],
                                 requested_organism=p["org"].scope if p["org"] else "")))
    try:
        with _open_store(app) as store:
            sid = store.submit(requests, consent=consent, email=email or None)
    except QueueFull:
        _discard(upload_dir, saved)
        problems.append("The queue is full right now. Please try again in a few hours.")
        return again(503, {"Retry-After": "3600"})
    except BaseException:
        _discard(upload_dir, saved)
        raise
    return ("ok", sid)


def _rate_hit(app: FastAPI, remote: str, forwarded_for: Optional[str]) -> Tuple[bool, float]:
    """The submission rate limit: counts this attempt; a refused one is not recorded."""
    key = limits.client_key(remote, forwarded_for, app.state.trusted_proxies)
    rl = limits.RateLimiter(app.state.db_path, **app.state.rate)
    try:
        return rl.hit(key)
    finally:
        rl.close()


def _cheap_file_problem(f: UploadFile, chars: Optional[List[int]] = None) -> Optional[str]:
    """The refusals ``save_uploads`` would make from the first bytes, found early so the visitor
    keeps their daily slot: empty, a ``.pdf`` that is not a PDF, a ``.txt``/``.md`` that is a PDF
    or binary. The page count (the costly check) still runs after the rate limit."""
    name = limits.sanitize_display_name(f.filename)
    text = limits.is_text_name(name)
    try:
        head = f.file.read(limits.MAX_PDF_BYTES + 1 if text else 5)  # a text file is read whole: its length is checked too
        f.file.seek(0)
    except (OSError, ValueError):
        return None  # let save_uploads decide
    if not head:
        return f"{name} is empty."
    if not text:
        return limits.check_pdf_magic(head, name)
    if head.startswith(b"%PDF-"):
        return f"{name} is a PDF file. Give it a name ending in .pdf and upload it again."
    if b"\x00" in head:
        return f"{name} is not a plain text file. Save it as UTF-8 text, or upload a PDF."
    if len(head) > limits.MAX_PDF_BYTES:
        return None  # too big: save_uploads / the byte check refuse it
    if chars is not None:
        chars.append(limits.text_file_chars(head))
    return limits.check_text_file(head, name)


def _write_upload_names(upload_dir: Path, saved) -> None:
    """Record the visitor's own file names beside the uploads so a refusal names their file, not
    the random server name. Best effort: without it a message shows the server name."""
    if not saved:
        return
    try:
        (upload_dir / limits.NAMES_FILE).write_text(
            json.dumps({s.path.name: s.display_name for s in saved}), encoding="utf-8")
    except OSError:
        log.warning("could not write the upload name file")


def _discard(upload_dir: Path, saved) -> None:
    for s in saved:
        s.path.unlink(missing_ok=True)
    (upload_dir / limits.NAMES_FILE).unlink(missing_ok=True)
    try:
        upload_dir.rmdir()
    except OSError:
        pass


# -- routes ----------------------------------------------------------------------------


def _cross_site(request: Request) -> bool:
    """CSRF guard for the one state-changing route. There is no cookie or login, so this is
    abuse control (a third-party page making visitors' browsers spend their rate slots or
    fill the queue). Rejects ``Sec-Fetch-Site: cross-site`` and any ``Origin`` whose host is
    neither the request's ``Host`` nor the configured ``base_url`` host. One exception:
    under ``Referrer-Policy: no-referrer`` (which the site sets, because the job URL is the
    credential) Chromium sends ``Origin: null`` on its own same-origin form POST, so
    ``Origin`` exactly ``null`` is accepted when ``Sec-Fetch-Site`` is exactly
    ``same-origin``. A bare ``Origin: null`` (sandboxed frame, data: URL) stays refused. A
    request with neither header (curl, old browsers) is allowed."""
    fetch_site = request.headers.get("sec-fetch-site", "").lower()
    if fetch_site == "cross-site":
        return True
    origin = request.headers.get("origin")
    if origin is None:
        return False
    if origin == "null" and fetch_site == "same-origin":
        return False
    allowed = {request.headers.get("host", "").lower(), urlsplit(request.app.state.base_url).netloc.lower()}
    allowed.discard("")
    return urlsplit(origin).netloc.lower() not in allowed


def _routes(app: FastAPI) -> None:
    @app.get("/", response_class=HTMLResponse)
    def home(request: Request):
        return _page(request, "submit.html", **_submit_ctx())

    @app.post("/submit")
    async def submit(request: Request):
        if _cross_site(request):  # before the body is read, and before any rate slot
            raise StarletteHTTPException(403)
        form = await request.form(max_part_size=limits.MAX_FORM_FIELD_BYTES)
        try:
            remote = request.client.host if request.client else ""
            # every X-Forwarded-For line, joined: client_key walks the joined chain right to left
            xff = ", ".join(request.headers.getlist("x-forwarded-for")) or None
            out = await run_in_threadpool(_process_submission, request.app, form, remote, xff)
        finally:
            await form.close()
        if out[0] == "ok":
            return RedirectResponse(views.job_url("", out[1]), status_code=303)
        _, status, ctx, headers = out
        return _page(request, "submit.html", status=status, headers=headers, **ctx)

    @app.get("/organisms", response_class=HTMLResponse)
    def organism_options(request: Request):
        """Datalist <option>s for the typed text (HTMX sends the input's own name=value)."""
        q = next((v for k, v in request.query_params.items() if k.startswith("organism_")), "")[:100]
        found = views.search_organisms(_organisms(request.app), q)
        return _page(request, "organism_options.html", organisms=found)

    def _load(request: Request, sid: str):
        if not _sid_ok(sid):
            raise StarletteHTTPException(404)
        with _open_store(request.app) as store:
            sub = store.submission(sid)
            if sub is None:
                raise StarletteHTTPException(404)
            views_ = [views.item_view(it, store.attempt_history(it["id"]), sid) for it in sub["items"]]
        return sub, views_

    def _job_ctx(request: Request, sid: str):
        sub, items = _load(request, sid)
        done = all(v["finished"] for v in items)
        return dict(sid=sid, items=items, all_done=done, submitted=views.fmt_time(sub["created_at"]),
                    consent=sub["consent"], has_email=bool(sub["email"]),
                    job_url=views.job_url(request.app.state.base_url, sid), active_nav="")

    @app.get("/job/{sid}", response_class=HTMLResponse)
    def job(request: Request, sid: str):
        return _page(request, "job.html", **_job_ctx(request, sid))

    @app.get("/jobs/{sid}")
    def job_legacy_link(sid: str):
        """W7's email link shape (/jobs/<id>) until postrun.py switches to views.job_url."""
        if not _sid_ok(sid):
            raise StarletteHTTPException(404)
        return RedirectResponse(views.job_url("", sid), status_code=303)

    @app.get("/job/{sid}/status", response_class=HTMLResponse)
    def job_status(request: Request, sid: str):
        return _page(request, "_job_items.html", **_job_ctx(request, sid))

    def _item(request: Request, sid: str, pos: str):
        if not _sid_ok(sid) or not pos.isdigit() or len(pos) > 2:
            raise StarletteHTTPException(404)
        with _open_store(request.app) as store:
            sub = store.submission(sid)
            if sub is None or int(pos) >= len(sub["items"]):
                raise StarletteHTTPException(404)
            item = sub["items"][int(pos)]
            return item, views.item_view(item, store.attempt_history(item["id"]), sid)

    @app.get("/job/{sid}/{pos}", response_class=HTMLResponse)
    def result(request: Request, sid: str, pos: str):
        item, view = _item(request, sid, pos)
        from t2pw.vision.web_routes import run_dir_of  # F6: has this job a drawing + SBML to offer (one payload)?
        vision = run_dir_of(request.app.state.work_root, item) is not None
        if view["pwml_refused"] and not vision:  # only the PWML refused, but the pathway data is gone: say so, do not promise a drawing
            view.update(failed=True, headline="Could not build this pathway", detail=(
                "The PathWhiz (PWML) file could not be made for this run, and the pathway data a drawing needs was not kept." + views.NO_FILES))
        return _page(request, "result.html", sid=sid, it=view, active_nav="", vision=vision)

    @app.get("/job/{sid}/{pos}/file/{kind}")
    @app.get("/job/{sid}/{pos}/file/{kind}/{name}")
    def download(request: Request, sid: str, pos: str, kind: str, name: str = ""):
        item, _ = _item(request, sid, pos)
        found = views.resolve_download(item, kind, name, request.app.state.work_root)
        if found is None:
            raise StarletteHTTPException(404)
        path, filename, media, inline = found
        return FileResponse(path, media_type=media, filename=filename,
                            content_disposition_type="inline" if inline else "attachment",
                            headers={"Content-Security-Policy": SVG_FILE_CSP if kind == "svg" else FILE_CSP})

    from t2pw.vision.web_routes import register as register_vision  # scoped views and formats (V10)
    register_vision(app, _item, _page, _cross_site)

    from t2pw.web.search_routes import register as register_search  # one-box smart search (W10)
    register_search(app, _page, _cross_site, _rate_hit, _open_store)

    @app.get("/examples", response_class=HTMLResponse)
    def examples(request: Request):
        return _page(request, "examples.html", active_nav="examples")

    @app.get("/help", response_class=HTMLResponse)
    def help_page(request: Request):
        return _page(request, "help.html", active_nav="help", **_limit_ctx())

    @app.get("/about", response_class=HTMLResponse)
    def about(request: Request):
        return _page(request, "about.html", active_nav="about")
