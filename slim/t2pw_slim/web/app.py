"""Local web page on 127.0.0.1:8820 (stdlib http.server; the plan's FastAPI is not needed for one user).

GET /                    form: PubMed ids, pathway name, organism, pasted text, PDF upload
POST /submit             queue a job (one job runs at a time, the rest wait in order)
GET /job/{id}            status, notes, links to every output
GET /job/{id}/file/{n}   one output file from that job's run folder (fixed list of names)
"""
from __future__ import annotations

import html
import json
import queue
import re
import threading
import uuid
from email.parser import BytesParser
from email.policy import default as email_policy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs

FILES = {"pathway.json": "application/json", "pathway.sbml": "application/xml", "pathway.svg": "image/svg+xml", "overview.svg": "image/svg+xml",
         "pathway.html": "text/html", "description.md": "text/plain", "checks.md": "text/plain", "notes.md": "text/plain",
         "summary.json": "application/json", "search.json": "application/json", "received.json": "application/json",
         "pwml_ready.json": "application/json", "changes.md": "text/plain", "pathway.pwml": "application/xml"}
MAX_UPLOAD = 40 * 1024 * 1024
PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>T2PW slim</title>
<style>body{{font-family:system-ui,sans-serif;max-width:820px;margin:2em auto;padding:0 1em}}
label{{display:block;margin-top:1em;font-weight:600}}input,textarea{{width:100%;padding:.4em}}
.ok{{color:#176c2a}}.failed{{color:#a12020}}.abstract_only{{color:#a56a00}}code{{background:#f2f2f2;padding:0 .3em}}</style></head>
<body>{body}</body></html>"""
FORM = """<h1>T2PW slim</h1>
<form method="post" action="/submit" enctype="multipart/form-data">
<label>PubMed ids (space or comma separated)</label><input name="pmids">
<label>Pathway name (searches by name when no paper is given)</label><input name="name">
<label>Organism</label><input name="organism" placeholder="Homo sapiens" required>
<label>Pasted text</label><textarea name="text" rows="6"></textarea>
<label>PDF</label><input type="file" name="pdf" accept="application/pdf">
<p><button type="submit">Run</button></p></form>{jobs}"""


class Jobs:
    def __init__(self, settings: Any, runner=None):
        self.settings = settings
        self.runner = runner
        self.q: "queue.Queue[str]" = queue.Queue()
        self.jobs: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.upload_dir = Path(settings.out_dir) / "_uploads"
        threading.Thread(target=self._work, daemon=True).start()

    def add(self, req: Any) -> str:
        jid = uuid.uuid4().hex[:10]
        with self.lock:
            self.jobs[jid] = {"id": jid, "state": "waiting", "req": req, "run_dir": None, "message": ""}
        self.q.put(jid)
        return jid

    def _work(self) -> None:
        from ..run import run
        while True:
            jid = self.q.get()
            job = self.jobs[jid]
            job["state"] = "running"
            try:
                res = (self.runner or run)(job["req"], self.settings)
                job.update(state=res.status, run_dir=str(res.run_dir), message=res.message)
            except Exception as e:  # noqa: BLE001 - the page must keep serving
                job.update(state="failed", message=f"{type(e).__name__}: {e}")
            self.q.task_done()


def parse_form(ctype: str, body: bytes) -> dict[str, Any]:
    if ctype.startswith("application/x-www-form-urlencoded"):
        return {k: v[0] for k, v in parse_qs(body.decode("utf-8", "replace")).items()}
    msg = BytesParser(policy=email_policy).parsebytes(f"Content-Type: {ctype}\r\n\r\n".encode() + body)
    out: dict[str, Any] = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        data = part.get_payload(decode=True) or b""
        out[name] = (part.get_filename(), data) if part.get_filename() else data.decode("utf-8", "replace")
    return out


def make_request(form: dict[str, Any], upload_dir: Path) -> Any:
    from ..inputs import pubmed
    from ..run import Request
    pmids = [x for x in re.split(r"[\s,;]+", str(form.get("pmids") or "")) if x]
    pdfs = []
    pdf = form.get("pdf")
    if isinstance(pdf, tuple) and pdf[1]:
        upload_dir.mkdir(parents=True, exist_ok=True)
        path = upload_dir / f"{uuid.uuid4().hex[:10]}.pdf"
        path.write_bytes(pdf[1])
        pdfs.append(f"{pubmed.clean_pmid(pmids[0])}={path}" if len(pmids) == 1 and pubmed.clean_pmid(pmids[0]) else str(path))  # one PMID: the PDF is its paper
    text = str(form.get("text") or "").strip()
    return Request(pmids=pmids, pdf_paths=pdfs, texts=[text] if text else [],
                   pathway_name=str(form.get("name") or "").strip(), organism=str(form.get("organism") or "").strip())


def job_page(job: dict) -> str:
    from ..inputs import pubmed
    e = html.escape
    body = [f'<p><a href="/">New run</a></p><h1>Job {e(job["id"])}</h1>',
            f'<p class="{e(job["state"])}">State: <b>{e(job["state"])}</b> {e(job["message"] or "")}</p>']
    if job["state"] in ("waiting", "running"):
        body.append('<p>This page reloads every 5 seconds.</p><meta http-equiv="refresh" content="5">')
    if job["run_dir"]:
        rd = Path(job["run_dir"])
        links = [f'<li><a href="/job/{e(job["id"])}/file/{n}">{n}</a></li>' for n in FILES if (rd / n).exists()]
        body.append("<ul>" + "".join(links) + "</ul>")
        if (rd / "pathway.svg").exists():
            body.append(f'<p><img src="/job/{e(job["id"])}/file/pathway.svg" style="max-width:100%"></p>')
        if (rd / "summary.json").exists():
            text = (rd / "summary.json").read_text(encoding="utf-8")
            try:
                need = json.loads(text).get("needs_pdf") or []
            except ValueError:
                need = []
            if need:
                body.append('<p class="abstract_only"><b>Abstract only, needs PDF:</b> ' + e("; ".join(
                    f"PMID {n['pmid']} ({pubmed.REASON_TEXT.get(n['reason'], n['reason'])})" for n in need)) +
                    ". Run again with the PDF (command line: <code>--pdf PMID=path</code>).</p>")
            body.append("<pre>" + e(text[:4000]) + "</pre>")
    return PAGE.format(body="".join(body))


def handler_for(jobs: Jobs):
    class H(BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str = "text/html; charset=utf-8") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/":
                rows = "".join(f'<li><a href="/job/{j["id"]}">{j["id"]}</a> {html.escape(j["state"])}</li>'
                               for j in list(jobs.jobs.values())[-20:])
                self._send(200, PAGE.format(body=FORM.format(jobs=f"<h2>Jobs</h2><ul>{rows}</ul>" if rows else ""))
                           .encode())
                return
            m = re.fullmatch(r"/job/([0-9a-f]{10})(?:/file/([\w.]+))?", path)
            job = jobs.jobs.get(m.group(1)) if m else None
            if not job:
                self._send(404, b"not found", "text/plain")
                return
            if not m.group(2):
                self._send(200, job_page(job).encode())
                return
            name = m.group(2)
            f = Path(job["run_dir"] or "") / name
            if name not in FILES or not job["run_dir"] or not f.is_file():
                self._send(404, b"not found", "text/plain")
                return
            self._send(200, f.read_bytes(), FILES[name])

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/submit":
                self._send(404, b"not found", "text/plain")
                return
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_UPLOAD:
                self._send(413, b"upload too large", "text/plain")
                return
            form = parse_form(self.headers.get("Content-Type") or "", self.rfile.read(n))
            req = make_request(form, jobs.upload_dir)
            from ..run import species_error
            if err := species_error(req.organism):
                self._send(400, PAGE.format(body=f'<p>{html.escape(err)} <a href="/">Back</a></p>').encode())
                return
            if not (req.pmids or req.pdf_paths or req.texts or req.pathway_name):
                self._send(400, PAGE.format(body='<p>Give PubMed ids, a PDF, text or a name. <a href="/">Back</a></p>')
                           .encode())
                return
            jid = jobs.add(req)
            self.send_response(303)
            self.send_header("Location", f"/job/{jid}")
            self.end_headers()

        def log_message(self, fmt: str, *args: Any) -> None:  # quiet
            return
    return H


def serve(settings: Any, port: int = 8820, runner=None, block: bool = True) -> Optional[ThreadingHTTPServer]:
    jobs = Jobs(settings, runner)
    srv = ThreadingHTTPServer(("127.0.0.1", port), handler_for(jobs))
    srv.jobs = jobs  # type: ignore[attr-defined]
    if not block:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv
    print(f"T2PW slim on http://127.0.0.1:{port}  (Ctrl+C stops it)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return None
