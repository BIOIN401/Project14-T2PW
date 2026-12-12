"""OQ-F4: every input type works through the web form, alone or mixed (criterion A1).

Web test client only: no network, no LLM, no server. Covers the five input types (name alone, pasted
text, PubMed IDs, uploaded papers, a mix), the plain-text upload, the optional organism, the refusals
that now name the input, and the cases that used to drop an input silently.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from t2pw.service import driver_bridge as br
from t2pw.service import inputs
from t2pw.service import organisms as organism_data
from t2pw.service.pathway import PathwayRequest
from t2pw.rag.eligibility import RequestedScope
from t2pw.web import limits, views
from t2pw.web.app import create_app
from t2pw.web.jobs import JobStore

SID_RX = re.compile(r"/job/([0-9a-f]{32})$")
PARA = "Hexokinase phosphorylates glucose. Phosphoglucose isomerase makes fructose 6-phosphate. "


def _pdf() -> bytes:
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


class Site:
    def __init__(self, tmp: Path, **kw):
        self.db, self.work = tmp / "jobs.sqlite", tmp / "work"
        kw.setdefault("rate_limit", 100)
        self.app = create_app(self.db, self.work, "https://t2pw.test", rate_secret=b"test-secret", **kw)
        self.client = TestClient(self.app, follow_redirects=False)
        self.org = organism_data.get_by_label("Homo sapiens")
        assert self.org is not None

    def form(self, **over):
        data = {"name_1": "glycolysis", "organism_1": self.org.label, "consent": "1"}
        data.update(over)
        return data

    def post(self, data=None, files=None):
        return self.client.post("/submit", data=self.form() if data is None else data, files=files)

    def requests(self, r) -> list:
        assert r.status_code == 303, r.text
        sid = SID_RX.search(r.headers["location"]).group(1)
        store = JobStore(self.db)
        try:
            return [i["request"] for i in store.submission(sid)["items"]]
        finally:
            store.close()

    def jobs(self) -> int:
        store = JobStore(self.db)
        try:
            return store._db.execute("SELECT COUNT(*) FROM submissions").fetchone()[0]
        finally:
            store.close()


@pytest.fixture
def site(tmp_path):
    return Site(tmp_path)


# -- the five input types ---------------------------------------------------------------


def test_name_alone_needs_no_organism(site):
    (req,) = site.requests(site.post(site.form(organism_1="")))
    assert req.scope.requested_pathway == "glycolysis" and req.scope.requested_organism == ""
    assert req.texts == () and req.pmids == () and req.pdf_paths == ()


def test_name_with_organism_is_unchanged(site):
    (req,) = site.requests(site.post())
    assert req.scope.requested_organism == site.org.scope


def test_a_typed_organism_must_still_be_a_listed_one(site):
    r = site.post(site.form(organism_1="Homo sapient"))
    assert r.status_code == 400 and "not in the organism list" in r.text and site.jobs() == 0


def test_pasted_text_alone_with_a_name(site):
    (req,) = site.requests(site.post(site.form(text_1=PARA * 6)))
    assert req.texts == ((PARA * 6).strip(),) and req.pmids == () and req.pdf_paths == ()


def test_pmids_without_any_mode_field(site):
    (req,) = site.requests(site.post(site.form(pmids_1="PMID:123, 456\n123;789")))
    assert req.pmids == ("123", "456", "789") and req.texts == ()


def test_uploaded_pdf(site):
    r = site.post(files=[("pdfs_1", ("../../evil name.pdf", _pdf(), "application/pdf"))])
    (req,) = site.requests(r)
    (path,) = req.pdf_paths
    assert path.suffix == ".pdf" and path.is_file() and "evil" not in path.name
    assert json.loads((path.parent / limits.NAMES_FILE).read_text("utf-8")) == {path.name: "evil name.pdf"}


@pytest.mark.parametrize("fname", ["notes.txt", "Paper.MD"])
def test_uploaded_plain_text_file(site, fname):
    body = ("Hexokinase phosphorylates glucose.\r\n" * 3).encode()
    (req,) = site.requests(site.post(files=[("pdfs_1", (fname, body, "text/plain"))]))
    (path,) = req.pdf_paths
    assert path.suffix == ".txt" and path.read_bytes() == body
    assert inputs.read_pdfs([path])[0].text.startswith("Hexokinase phosphorylates glucose.")


def test_mix_of_everything_in_one_request(site):
    files = [("pdfs_1", ("a.pdf", _pdf(), "application/pdf")), ("pdfs_1", ("b.txt", b"Enolase.", "text/plain"))]
    (req,) = site.requests(site.post(site.form(text_1=PARA, pmids_1="111 222"), files=files))
    assert req.scope.requested_pathway == "glycolysis" and req.scope.requested_organism == site.org.scope
    assert req.texts == (PARA.strip(),) and req.pmids == ("111", "222")
    assert [p.suffix for p in req.pdf_paths] == [".pdf", ".txt"]
    assert site.jobs() == 1


def test_rows_mix_independently(site):
    data = site.form(text_1=PARA, name_2="TCA cycle", organism_2="", pmids_2="5")
    r1, r2 = site.requests(site.post(data))
    assert r1.texts and not r1.pmids and r2.pmids == ("5",) and not r2.texts and r2.scope.requested_organism == ""


# -- nothing is dropped silently ----------------------------------------------------------


def test_inputs_of_other_kinds_are_used_not_ignored(site):
    """Before F4 PMIDs typed next to a PDF (or text next to PMIDs) were thrown away without a word."""
    (req,) = site.requests(site.post(site.form(pmids_1="123", text_1=PARA)))
    assert req.pmids == ("123",) and req.texts == (PARA.strip(),)


def test_text_over_the_limit_is_refused_with_a_message_and_costs_no_slot(tmp_path):
    s = Site(tmp_path, rate_limit=1)
    r = s.post(s.form(text_1="x" * (limits.MAX_TEXT_CHARS + 1)))
    assert r.status_code == 400 and "longer than the limit of 200,000 characters" in r.text and s.jobs() == 0
    assert s.post(s.form(text_1="x" * limits.MAX_TEXT_CHARS)).status_code == 303  # the slot was not burned


def test_texts_of_several_rows_count_together(site):
    half = "y" * (limits.MAX_TEXT_CHARS // 2 + 1)
    r = site.post(site.form(text_1=half, name_2="b", text_2=half))
    assert r.status_code == 400 and "longer than the limit" in r.text and site.jobs() == 0


def test_name_is_still_required_and_the_message_says_why(site):
    r = site.post(site.form(name_1="", text_1=PARA))
    assert r.status_code == 400 and "Enter the pathway name these papers describe" in r.text
    r = site.post(site.form(name_1="", organism_1="", pmids_1=""))
    assert r.status_code == 400 and "at least one pathway" in r.text and site.jobs() == 0


@pytest.mark.parametrize("fname,body,needle", [
    ("x.txt", b"%PDF-1.4 stub", "x.txt is a PDF file"),
    ("x.md", b"ab\x00cd", "x.md is not a plain text file"),
    ("x.txt", b"", "x.txt is empty"),
    ("x.pdf", b"just words", "x.pdf is not a PDF file"),
])
def test_bad_uploads_name_the_file(site, fname, body, needle):
    r = site.post(files=[("pdfs_1", (fname, body, "application/octet-stream"))])
    assert r.status_code == 400 and needle in r.text and site.jobs() == 0


def test_oversize_text_file_is_refused_by_name(site, monkeypatch):
    monkeypatch.setattr(limits, "MAX_PDF_BYTES", 10)
    r = site.post(files=[("pdfs_1", ("big.txt", b"x" * 11, "text/plain"))])
    assert r.status_code == 400 and "big.txt is larger than" in r.text and "per file" in r.text


def test_upload_dir_is_clean_after_a_queue_full_refusal(tmp_path):
    s = Site(tmp_path)
    for _ in range(4):
        s.requests(s.post(s.form(**{f"name_{k}": f"p{k}" for k in (2, 3, 4, 5)})))
    r = s.post(files=[("pdfs_1", ("a.pdf", _pdf(), "application/pdf"))])
    assert r.status_code == 503
    assert [p for p in (s.work / "uploads").rglob("*") if p.is_file()] == []


# -- the search box ------------------------------------------------------------------------


def test_search_run_form_takes_no_organism(tmp_path):
    s = Site(tmp_path)
    r = s.client.post("/search/run", data={"kind": "name", "name": "glycolysis", "consent": "1"})
    (req,) = s.requests(r)
    assert req.scope.requested_organism == ""


def test_search_paste_over_the_limit_is_not_cut_silently(tmp_path):
    s = Site(tmp_path)
    big = PARA * ((limits.MAX_TEXT_CHARS // len(PARA)) + 5)
    assert len(big) > limits.MAX_TEXT_CHARS
    r = s.client.post("/search", data={"q": big})
    assert r.status_code == 200 and "longer than the limit of 200,000 characters" in r.text
    r = s.client.post("/search/run", data={"kind": "text", "text": big, "name": "glycolysis"})
    assert r.status_code == 400 and "longer than the limit" in r.text and s.jobs() == 0


def test_search_pmid_list_is_refused_not_cut(tmp_path):
    s = Site(tmp_path)
    ids = " ".join(str(10_000_000 + i) for i in range(600))  # > 4000 characters
    r = s.client.post("/search/run", data={"kind": "paper", "pmids": ids, "name": "glycolysis"})
    assert r.status_code == 400 and "Too long" in r.text and s.jobs() == 0


# -- what the worker does with them ----------------------------------------------------------


def _req(**kw):
    return PathwayRequest(scope=RequestedScope(requested_pathway="glycolysis", requested_organism=""), **kw)


def test_bridge_combines_all_kinds_and_does_not_search_when_papers_are_given(tmp_path, monkeypatch):
    """Decision: with the user's own text / PMIDs / files the name is only the scope. No search is added."""
    f = tmp_path / "u" / "f1.txt"
    f.parent.mkdir()
    f.write_text("file words", encoding="utf-8")
    monkeypatch.setattr(inputs, "resolve_name", lambda *a, **k: pytest.fail("a name must not search when papers are given"))
    monkeypatch.setattr(inputs, "resolve_pmids", lambda pmids, **k: [inputs.PmidResult(p, inputs.OK, text=f"pmid {p}") for p in pmids])
    paper, problem = br._paper(_req(texts=("pasted",), pmids=("7",), pdf_paths=(f,)))
    assert problem is None
    assert paper["full_text"] == "pasted\n\npmid 7\n\nfile words"
    assert paper["requested_pathway"] == "glycolysis" and paper["requested_organism"] == ""
    assert paper["paper_id"] == "web:text1+PMID7+f1.txt"


def test_name_alone_still_searches_and_one_bad_input_still_refuses_everything(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(inputs, "resolve_name", lambda *a, **k: calls.append(a) or inputs.NameInputs(None, None, [], [], {}, "none found"))
    paper, problem = br._paper(_req())
    assert paper is None and calls and problem[3] == br.CODE_NO_INPUT
    monkeypatch.setattr(inputs, "resolve_pmids", lambda pmids, **k: [inputs.PmidResult("9", inputs.NO_PMCID, message="no open-access full text found for PMID 9; please upload the PDF")])
    paper, problem = br._paper(_req(texts=("fine text",), pmids=("9",)))
    assert paper is None and "PMID 9" in problem[2]  # the refusal names the input; the rule is unchanged


def test_refusals_name_the_visitors_file_not_the_server_name(tmp_path):
    up = tmp_path / "up"
    up.mkdir()
    (up / "a1.pdf").write_bytes(b"%PDF-1.4")
    (up / "b2.txt").write_bytes(b"   \n")
    (up / limits.NAMES_FILE).write_text(json.dumps({"a1.pdf": "My Scan (v2).pdf", "b2.txt": "empty notes.txt"}), encoding="utf-8")
    res = inputs.read_pdfs([up / "a1.pdf", up / "b2.txt"], parse_fn=lambda p: {"text": ""})
    assert [r.status for r in res] == [inputs.EMPTY, inputs.EMPTY]
    assert "My Scan (v2).pdf" in res[0].message and "a1.pdf" not in res[0].message
    assert "empty notes.txt" in res[1].message and "b2.txt" not in res[1].message


def test_text_files_decode_utf8_bom_then_windows_1252(tmp_path):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_bytes(b"\xef\xbb\xbfcaf\xc3\xa9")
    b.write_bytes("caf\xe9".encode("cp1252"))
    ra, rb = inputs.read_pdfs([a, b])
    assert ra.text == "café" and rb.text == "café" and ra.ok and rb.ok


def test_names_file_literal_is_shared():
    assert limits.NAMES_FILE == inputs.NAMES_FILE


def test_job_page_text_names_an_unusable_input_and_inputs_line_lists_every_kind():
    res = dict(status="fail", failure_kind="no_reactions", issue_codes=[br.CODE_NO_INPUT],
               message="no open-access full text found for PMID 9; please upload the PDF")
    text = views._failure_text(res, 1)
    assert "PMID 9" in text and "No reactions could be extracted" not in text
    item = dict(request=_req(texts=("t",), pmids=("1", "2"), pdf_paths=(Path("a.txt"),)))
    assert views._inputs_line(item) == "2 PubMed IDs, pasted text, 1 file"


# -- review 1 fixes: nothing is cut silently, the file type comes from the whole name ---------------------------


def test_over_long_paste_is_shown_back_whole_so_a_resubmit_cannot_lose_its_end(site):
    big = "x" * (limits.MAX_TEXT_CHARS + 50) + " TAILMARK"
    r = site.post(site.form(text_1=big))
    assert r.status_code == 400 and "longer than the limit" in r.text and "TAILMARK" in r.text and site.jobs() == 0
    ids = " ".join(str(10_000_000 + i) for i in range(260)) + " 300"  # > 2000 characters
    r = site.post(site.form(pmids_1=ids))
    assert r.status_code == 400 and "Too long" in r.text and "10000259 300" in r.text and site.jobs() == 0


def test_search_box_is_not_length_capped_in_the_browser_and_shows_a_long_paste_back_whole(site):
    assert 'maxlength="200000"' not in site.client.get("/").text
    big = PARA * ((limits.MAX_TEXT_CHARS // len(PARA)) + 5) + "TAILMARK"
    r = site.client.post("/search", data={"q": big})
    assert "longer than the limit" in r.text and "TAILMARK" in r.text
    r = site.client.post("/search/run", data={"kind": "text", "text": big, "name": "glycolysis", "pmids": "1" * 4100})
    assert r.status_code == 400 and "TAILMARK" in r.text


def test_text_file_with_a_long_name_is_still_a_text_file(site):
    fname = "A_very_long_paper_title_" * 4 + "full_text.txt"
    assert len(fname) > 80 and limits.sanitize_display_name(fname).endswith(".txt")
    (req,) = site.requests(site.post(files=[("pdfs_1", (fname, b"Enolase makes PEP.", "text/plain"))]))
    assert req.pdf_paths[0].suffix == ".txt"


def test_paste_over_one_mebibyte_gets_the_length_message_not_a_generic_error(site):
    r = site.post(site.form(text_1="y" * (3 * 2**19)))
    assert r.status_code == 400 and "longer than the limit of 200,000 characters" in r.text
    r = site.client.post("/search", data={"q": "y" * (3 * 2**19)})
    assert "longer than the limit of 200,000 characters" in r.text


def test_search_outage_does_not_blame_the_visitors_input():
    res = dict(status="error", failure_kind="network", issue_codes=[br.CODE_NO_INPUT],
               message="could not search for papers right now; please try again later")
    text = views._failure_text(res, 3)
    assert "Fix or remove" not in text and "temporary" in text and "3 attempts" in text


def test_windows_line_breaks_become_one_line_break(site, tmp_path):
    (req,) = site.requests(site.post(site.form(text_1="Results\r\nHexokinase acts.")))
    assert req.texts == ("Results\nHexokinase acts.",)
    f = tmp_path / "w.txt"
    f.write_bytes(b"Results\r\nHexokinase acts.")
    assert inputs.read_pdfs([f])[0].text == "Results\nHexokinase acts."


def test_pmcid_refusal_points_to_the_search_box(site):
    r = site.post(site.form(pmids_1="PMC123, 10.1000/xyz"))
    assert r.status_code == 400 and "search box on the home page" in r.text
    r = site.post(site.form(pmids_1=", ;"))  # separators only: refused, not run as a name-only search
    assert r.status_code == 400 and "at least one PubMed ID" in r.text and site.jobs() == 0


def test_text_file_is_capped_in_characters(site, monkeypatch):
    monkeypatch.setattr(limits, "MAX_TEXT_FILE_CHARS", 100)
    r = site.post(files=[("pdfs_1", ("big.txt", b"x" * 101, "text/plain"))])
    assert r.status_code == 400 and "big.txt has 101 characters" in r.text and site.jobs() == 0
    assert site.post(files=[("pdfs_1", ("ok.txt", b"x" * 100, "text/plain"))]).status_code == 303
    assert limits.MAX_TEXT_FILE_CHARS == 100  # (monkeypatched above; the shipped value is asserted below)


def test_shipped_text_file_cap_is_one_million_characters():
    assert limits.MAX_TEXT_FILE_CHARS == 1_000_000 and limits.MAX_FORM_FIELD_BYTES > 4 * limits.MAX_TEXT_CHARS


def test_result_page_without_an_organism_has_no_dangling_separator(site):
    (req,) = site.requests(site.post(site.form(organism_1="")))
    sid = site.client.post("/submit", data=site.form(organism_1="")).headers["location"]
    page = site.client.get(sid + "/0").text
    assert "&middot;" not in page and "· pathway name" not in page


# -- review 2 fixes -----------------------------------------------------------------------------------------


def test_a_refused_form_says_the_files_were_not_kept_and_names_them(site):
    r = site.post(site.form(organism_1="Homo sapienz"),
                  files=[("pdfs_1", ("my_unpublished_paper.pdf", _pdf(), "application/pdf"))])
    assert r.status_code == 400 and "not in the organism list" in r.text
    assert "Your files were not kept" in r.text and "my_unpublished_paper.pdf" in r.text
    r = site.post(site.form(organism_1="Homo sapienz"))
    assert r.status_code == 400 and "Your files were not kept" not in r.text


def test_text_files_are_capped_in_total_per_submission_before_the_rate_slot(tmp_path, monkeypatch):
    s = Site(tmp_path, rate_limit=1)
    monkeypatch.setattr(limits, "MAX_TEXT_FILE_CHARS", 100)
    files = [("pdfs_1", ("a.txt", b"x" * 60, "text/plain")), ("pdfs_1", ("b.md", b"y" * 60, "text/plain"))]
    r = s.post(files=files)
    assert r.status_code == 400 and "text files together have 120 characters" in r.text and s.jobs() == 0
    assert s.post(files=files[:1]).status_code == 303  # the refusal cost no slot
    with pytest.raises(limits.UploadRejected, match="together"):  # the saver enforces it too
        limits.save_uploads([("a.txt", __import__("io").BytesIO(b"x" * 60)), ("b.txt", __import__("io").BytesIO(b"y" * 60))],
                            tmp_path / "up")


def test_a_nul_byte_late_in_a_text_file_costs_no_rate_slot(tmp_path):
    s = Site(tmp_path, rate_limit=1)
    r = s.post(files=[("pdfs_1", ("n.txt", b"x" * 9000 + b"\x00y", "text/plain"))])
    assert r.status_code == 400 and "not a plain text file" in r.text
    assert s.post().status_code == 303


def test_the_form_too_large_text_is_only_for_posts(site):
    from starlette.exceptions import HTTPException

    @site.app.get("/_t400")
    def _t400():
        raise HTTPException(400)
    r = site.client.get("/_t400")
    assert r.status_code == 400 and "pasted a very long text" not in r.text
    r = site.client.post("/submit", data={"name_1": "x" * (limits.MAX_FORM_FIELD_BYTES + 10)})
    assert r.status_code == 400 and "pasted a very long text" in r.text


def test_lost_files_stay_reported_until_files_come_back_or_the_visitor_says_to_run_without(site):
    pdf = ("pdfs_1", ("my_unpublished_paper.pdf", _pdf(), "application/pdf"))
    r1 = site.post(site.form(organism_1="Homo sapienz"), files=[pdf])
    assert 'name="lost_files" value="my_unpublished_paper.pdf"' in r1.text
    # second submit: still wrong, and the file box is empty (as a browser sends it)
    r2 = site.post(site.form(organism_1="Homo sapienx", lost_files="my_unpublished_paper.pdf"))
    assert r2.status_code == 400 and "Your files were not kept" in r2.text and "my_unpublished_paper.pdf" in r2.text
    # third submit, typo fixed, still no files: not queued as a name-only job
    r3 = site.post(site.form(lost_files="my_unpublished_paper.pdf"))
    assert r3.status_code == 400 and "Run without the files" in r3.text and site.jobs() == 0
    # choosing the file again, or ticking the box, queues it
    (req,) = site.requests(site.post(site.form(lost_files="my_unpublished_paper.pdf"), files=[pdf]))
    assert len(req.pdf_paths) == 1
    (req,) = site.requests(site.post(site.form(lost_files="a.pdf", no_files_ok="1")))
    assert req.pdf_paths == ()


def test_a_tick_on_run_without_the_files_does_not_survive_attaching_files(site):
    pdf = ("pdfs_1", ("new.pdf", _pdf(), "application/pdf"))
    r = site.post(site.form(organism_1="Homo sapienx", lost_files="old.pdf", no_files_ok="1"), files=[pdf])
    assert r.status_code == 400 and "new.pdf" in r.text
    box = re.search(r'<input[^>]*name="no_files_ok"[^>]*>', r.text).group(0)
    assert "checked" not in box
