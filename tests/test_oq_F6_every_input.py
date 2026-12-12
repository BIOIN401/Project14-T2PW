"""OQ-F6 (criteria A1, A6): whatever a visitor puts into the form, the job ends with a result page that shows the
drawing and offers an SBML download that matches it, or with a plain message that says why not.

End to end, no network and no model: the web app's test client submits, the real worker runs the real
``run_pathway`` in a child process over the recorded answers of ``tests/fixtures/equivalence`` (the equivalence
tests' replay, ``oq_f6_replay_run``), the test opens the result page, downloads the drawing and the SBML of each
scope the page offers and compares them. The network-bound step of each input type (the paper search, the PubMed-ID
lookup, the PDF parser) is answered with the recorded paper; everything after it is the real code.
"""

from __future__ import annotations

import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

TESTS = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS))

import oq_f6_agree as agree  # noqa: E402
import oq_f6_replay_run as replay  # noqa: E402
from equivalence import harness  # noqa: E402
from t2pw.web.app import create_app  # noqa: E402
from t2pw.web.jobs import JobStore  # noqa: E402
from t2pw.web.worker import Worker  # noqa: E402

SID_RX = re.compile(r"/job/([0-9a-f]{32})$")
CASE = harness.load_fixture()["case"]
SBML_NS = "{http://www.sbml.org/sbml/level3/version2/core}"


def _pdf() -> bytes:
    """A small valid PDF with one empty page (the parser is replaced where the test needs its text)."""
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>"]
    out, offs = b"%PDF-1.4\n", []
    for i, body in enumerate(objs, 1):
        offs.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offs)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return out


class Rig:
    """The site, the job store and a worker whose run function is the replaying ``run_pathway``."""

    def __init__(self, tmp: Path, monkeypatch, mode: str):
        monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(TESTS.parent / "src"), str(TESTS)]))
        monkeypatch.setenv("F6_REPLAY_BASE", str(tmp))
        monkeypatch.setenv("F6_REPLAY_MODE", mode)
        for k in ("HOST", "PORT", "USER", "PASSWORD", "SCHEMA"):  # a view is made with no database (the child reads this)
            monkeypatch.setenv("PATHBANK_DB_" + k, "")
        monkeypatch.setenv("T2PW_OFFLINE_CURATOR", "1")
        self.db, self.work = tmp / "jobs.sqlite", tmp / "work"
        self.client = TestClient(create_app(self.db, self.work, "https://t2pw.test", rate_secret=b"k", rate_limit=100),
                                 follow_redirects=False)

    def form(self, **over):
        data = {"name_1": CASE["requested_pathway"], "organism_1": CASE["requested_organism"], "consent": "1"}
        data.update(over)
        return data

    def submit(self, data=None, files=None) -> str:
        r = self.client.post("/submit", data=self.form() if data is None else data, files=files)
        assert r.status_code == 303, r.text[:800]
        return SID_RX.search(r.headers["location"]).group(1)

    def run_job(self, sid: str, timeout_s: float = 1500) -> dict:
        store = JobStore(self.db)
        worker = Worker(store, self.work, run_fn="oq_f6_replay_run:run", timeout_s=timeout_s, max_retries=0)
        try:
            assert worker.start() == []
            assert worker.run_one() is not None
            assert worker.run_one() is None, "one item only"
        finally:
            worker.close()
        try:
            return store.submission(sid)["items"][0]
        finally:
            store.close()

    def get(self, sid: str, tail: str = "", **params):
        return self.client.get("/job/%s/0%s" % (sid, tail), params=params or None)

    def out_dir(self, item) -> Path:
        return self.work / ("item-%d" % item["id"]) / ("attempt-%d" % item["attempt"]) / "out"


def _plain(text: str) -> None:
    """Nothing a visitor must not see: a server path, a raw stored file name, a stack trace."""
    assert not re.search(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]", text) and "/home/" not in text and "secret_server_dir" not in text, "a server path"
    assert not re.search(r"\b[0-9a-f]{32}\.(pdf|txt)\b", text), "a stored file name"
    assert "Traceback" not in text and 'File "' not in text, "a stack trace"


def _check_job(rig: Rig, sid: str, item: dict, scopes=("default",)) -> None:
    """The finished job's page shows the drawing it offers the SBML of, and the two agree in every scope."""
    res = item["result"]
    assert item["state"] == "finished" and res["status"] in ("pass", "fail"), (res["status"], res["stage"], res["message"])
    page = rig.get(sid)
    assert page.status_code == 200
    html = page.text
    _plain(html)
    assert "No drawing or SBML file was made" not in html, html[html.find("<h1"):][:2000]
    assert 'hx-get="/job/%s/0/vision"' % sid in html, "the page does not load the view panel"
    assert "/file/image" not in html and "/file/svg" not in html, "a second drawing, not the one the SBML is made from"
    panel = rig.get(sid, "/vision").text
    _plain(panel)
    assert "No file for this view" not in panel, panel
    out = rig.out_dir(item)
    for scope in scopes:
        slug = scope
        view = rig.get(sid, "/view", scope=scope).text
        assert "/download/svg?scope=%s&amp;inline=1" % slug in view, "the page shows no drawing of this scope"
        assert "/download/sbml?scope=%s" % slug in view, "the page offers no SBML of this scope"
        svg_r = rig.get(sid, "/download/svg", scope=scope, inline="1")
        sbml_r = rig.get(sid, "/download/sbml", scope=scope)
        assert svg_r.status_code == 200 and svg_r.headers["content-type"].startswith("image/svg+xml")
        assert sbml_r.status_code == 200 and sbml_r.headers["content-type"].startswith("application/xml")
        assert 'filename="pathway-1-%s.sbml.xml"' % scope.replace(":", "") in sbml_r.headers["content-disposition"]
        svg, sbml = svg_r.content.decode("utf-8"), sbml_r.content.decode("utf-8")
        keep = os.environ.get("F6_KEEP")  # scratch copies for looking at by hand; nothing is read back
        if keep:
            d = Path(keep) / sid
            d.mkdir(parents=True, exist_ok=True)
            (d / ("%s.svg" % scope.replace(":", ""))).write_text(svg, encoding="utf-8")
            (d / ("%s.sbml" % scope.replace(":", ""))).write_text(sbml, encoding="utf-8")
            (d / "page.html").write_text(html, encoding="utf-8")
            (d / "final_mapped.json").write_bytes((out / "final_mapped.json").read_bytes())
        root = ET.fromstring(sbml)
        assert root.find(SBML_NS + "model") is not None
        assert len(list(root.iter(SBML_NS + "reaction"))) > 0 and len(list(root.iter(SBML_NS + "species"))) > 0, "an empty SBML"
        assert '"ok": true' in agree.svg_facts(svg)["metadata"], "the drawing's own self-check did not pass"
        assert agree.agree(svg, sbml) == [], (scope, agree.agree(svg, sbml))
        assert agree.checker_findings(out, scope, svg, sbml) == [], scope
        _plain(sbml)


# -- the five input types, one job each -------------------------------------------------------------------


def test_pasted_text_every_scope(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch, "text")
    sid = rig.submit(rig.form(text_1=CASE["full_text"]))
    item = rig.run_job(sid)
    _check_job(rig, sid, item, scopes=("default", "paper", "full", "hops:2"))


def test_pathway_name_alone(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch, "name")
    sid = rig.submit()
    item = rig.run_job(sid)
    assert "pathway name" in rig.get(sid).text
    _check_job(rig, sid, item)


def test_pubmed_ids_alone(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch, "pmids")
    sid = rig.submit(rig.form(pmids_1="32185015"))
    item = rig.run_job(sid)
    _check_job(rig, sid, item)


def test_an_uploaded_pdf(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch, "pdf")
    sid = rig.submit(files={"pdfs_1": ("my paper.pdf", _pdf(), "application/pdf")})
    item = rig.run_job(sid)
    _check_job(rig, sid, item)
    for r in rig.get(sid).text.split('href="')[1:]:  # no downloadable report carries the stored file name
        href = r.split('"', 1)[0].replace("&amp;", "&")
        if "/file/report/" in href:
            _plain(rig.client.get(href).text)


def test_an_uploaded_text_file(tmp_path, monkeypatch):
    rig = Rig(tmp_path, monkeypatch, "text")
    sid = rig.submit(files={"pdfs_1": ("paper.txt", CASE["full_text"].encode("utf-8"), "text/plain")})
    item = rig.run_job(sid)
    _check_job(rig, sid, item)


def test_a_mix_of_pasted_text_a_pubmed_id_and_a_file(tmp_path, monkeypatch):
    first, _, last = replay.split3(CASE["full_text"])
    rig = Rig(tmp_path, monkeypatch, "mix")
    sid = rig.submit(rig.form(text_1=first, pmids_1="32185015"), files={"pdfs_1": ("rest.txt", last.encode("utf-8"), "text/plain")})
    item = rig.run_job(sid)
    assert "PubMed ID" in rig.get(sid).text and "pasted text" in rig.get(sid).text and "1 file" in rig.get(sid).text
    _check_job(rig, sid, item)


# -- a job that cannot give a drawing says why, in plain words ----------------------------------------------

FAILS = [
    ("fail_name_none", {}, None, ["no open-access full text found", "upload a PDF"]),
    ("fail_name_outage", {}, None, ["could not search for papers right now"]),
    ("fail_pmid_no_fulltext", {"pmids_1": "32185015"}, None, ["no open-access full text", "32185015"]),
    ("fail_pmid_outage", {"pmids_1": "32185015"}, None, ["32185015"]),
    ("fail_pdf", {}, ("my paper.pdf", _pdf(), "application/pdf"), ["my paper.pdf"]),
    ("fail_crash", {"text_1": "Some text about glycolysis."}, None, ["stopped unexpectedly", "submit it again"]),
    ("fail_exit", {"text_1": "Some text about glycolysis."}, None, ["stopped unexpectedly", "submit it again"]),
]


@pytest.mark.parametrize("mode,extra,upload,words", FAILS, ids=[f[0] for f in FAILS])
def test_a_failed_job_says_what_happened_and_what_to_do(tmp_path, monkeypatch, mode, extra, upload, words):
    rig = Rig(tmp_path, monkeypatch, mode)
    sid = rig.submit(rig.form(**extra), files={"pdfs_1": upload} if upload else None)
    item = rig.run_job(sid, timeout_s=300)
    assert item["state"] == "finished" and item["result"]["status"] in ("fail", "error")
    for url in ("/job/%s" % sid, "/job/%s/status" % sid, "/job/%s/0" % sid):
        _plain(rig.client.get(url).text)
    page = rig.get(sid).text
    for w in words:
        assert w in page, (w, page[page.find("<h1"):][:2500])
    assert "No drawing and no SBML file were made" in page and "/vision" not in page
    assert rig.get(sid, "/vision").text == "" and rig.get(sid, "/download/sbml").status_code == 404
    assert "/file/image" not in page
