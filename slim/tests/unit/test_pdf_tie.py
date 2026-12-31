"""A PDF tied to a PMID replaces its abstract; a run that read only an abstract says so (ERRORS.md A1, A3)."""
import json

import pytest
from sample import FakeFetcher, FakeLLM, settings

from t2pw_slim.inputs import pdf as pdfmod
from t2pw_slim.inputs import pubmed
from t2pw_slim.inputs.pdf import tie_pdfs
from t2pw_slim.run import Request, run
from test_run import EXTRACT, TEXT

PMID = "22303266"  # histidine paper: the publisher blocks the full text


def _fetch(f, s, pmid):
    return pubmed.Fetched(pmid=pmid, title="Histidine biosynthesis", abstract="short abstract", year=2012,
                          journal="J Test", doi="10.1/x", text="## Histidine biosynthesis\n\nshort abstract",
                          text_source="abstract_only", fetch_reason="publisher_blocks")


@pytest.fixture(autouse=True)
def fake_fetch(monkeypatch):
    monkeypatch.setattr(pubmed, "fetch", _fetch)


def _read(text):
    return lambda path: pdfmod.PdfText(name="his.pdf", text=text, source="pdf", problems=[] if text else ["no text"])


def _run(tmp_path, req):
    res = run(req, settings(tmp_path), out_dir=tmp_path / "out", fetcher=FakeFetcher(),
              llm=FakeLLM({"extract": EXTRACT}))
    return res, json.loads((res.run_dir / "summary.json").read_text())


def test_tie_parsing():
    tied, loose, dups = tie_pdfs([f"{PMID}=C:/p/his.pdf", "C:/p/other.pdf", f"C:/p/{PMID}.pdf", "C:/p/99.pdf"], [PMID])
    # the second PDF for the same PMID is kept as its own paper, with a note; nothing is overwritten
    assert tied == {PMID: "C:/p/his.pdf"} and loose == ["C:/p/other.pdf", f"C:/p/{PMID}.pdf", "C:/p/99.pdf"]
    assert len(dups) == 1 and PMID in dups[0]
    assert tie_pdfs([f"pmid:{PMID}=a.pdf"], [])[0] == {PMID: "a.pdf"}


def test_pmid_equals_path_is_one_paper(tmp_path, monkeypatch):
    monkeypatch.setattr(pdfmod, "read_pdf", _read(TEXT))
    res, summ = _run(tmp_path, Request(pmids=[PMID], pdf_paths=[f"{PMID}=C:/p/his.pdf"],
                                        pathway_name="histidine", organism="Arabidopsis thaliana"))
    assert res.status == "ok", res.message
    [paper] = res.pathway.papers
    assert paper.id == f"PMID:{PMID}" and paper.text_source == "pdf_user" and paper.title == "Histidine biosynthesis"
    assert paper.year == 2012 and paper.chars == len(TEXT)
    assert "needs_pdf" not in summ and summ["status"] == "ok"
    assert TEXT in (res.run_dir / "papers" / f"pmid-{PMID}.txt").read_text(encoding="utf-8")


def test_without_pdf_status_is_abstract_only(tmp_path):
    res, summ = _run(tmp_path, Request(pmids=[PMID], pathway_name="histidine", organism="Arabidopsis thaliana"))
    # the abstract text is too short to be a paper for the fake model, but the fake still answers
    assert res.status == "abstract_only", res.message
    assert "abstract only, needs PDF: PMID 22303266 (The publisher does not allow" in res.message
    assert summ["status"] == "abstract_only" and summ["needs_pdf"] == [{"pmid": PMID, "reason": "publisher_blocks"}]
    assert f"PMID {PMID}" in (res.run_dir / "pathway.html").read_text(encoding="utf-8").split("</title>")[0]


def test_stem_tie(tmp_path, monkeypatch):
    monkeypatch.setattr(pdfmod, "read_pdf", _read(TEXT))
    res, _ = _run(tmp_path, Request(pmids=[PMID], pdf_paths=[f"C:/p/{PMID}.pdf"], pathway_name="h",
                                     organism="Arabidopsis thaliana"))
    assert [p.id for p in res.pathway.papers] == [f"PMID:{PMID}"] and res.status == "ok"
    assert res.pathway.papers[0].text_source == "pdf_user"


def test_empty_tied_pdf_keeps_abstract_and_notes(tmp_path, monkeypatch):
    monkeypatch.setattr(pdfmod, "read_pdf", _read(""))
    res, summ = _run(tmp_path, Request(pmids=[PMID], pdf_paths=[f"{PMID}=C:/p/his.pdf"], pathway_name="h",
                                        organism="Arabidopsis thaliana"))
    assert res.status == "abstract_only" and res.pathway.papers[0].text_source == "abstract_only"
    assert any("gave no text" in n.text and n.level == "warn" for n in res.pathway.notes)
    assert summ["needs_pdf"][0]["pmid"] == PMID


def test_untied_pdf_is_its_own_paper(tmp_path, monkeypatch):
    monkeypatch.setattr(pdfmod, "read_pdf", _read(TEXT))
    res, _ = _run(tmp_path, Request(pmids=[PMID], pdf_paths=["C:/p/other.pdf"], pathway_name="h",
                                     organism="Arabidopsis thaliana"))
    assert [p.id for p in res.pathway.papers] == [f"PMID:{PMID}", "PDF:other.pdf"]
    assert res.status == "abstract_only"  # the PMID is still abstract only


def test_failed_stays_failed(tmp_path):
    res = run(Request(pmids=[PMID], pathway_name="h", organism="Homo sapiens"), settings(tmp_path), out_dir=tmp_path / "o2",
              fetcher=FakeFetcher(), llm=FakeLLM({"extract": {"steps": []}}))
    assert res.status == "failed"


def test_web_page_shows_status_and_ties_single_pmid(tmp_path):
    from t2pw_slim.web.app import job_page, make_request
    rd = tmp_path / "r"
    rd.mkdir()
    (rd / "summary.json").write_text(json.dumps({"needs_pdf": [{"pmid": PMID, "reason": "publisher_blocks"}]}))
    page = job_page({"id": "j", "state": "abstract_only", "message": "m", "run_dir": str(rd)})
    assert "Abstract only, needs PDF" in page and PMID in page
    req = make_request({"pmids": PMID, "pdf": ("a.pdf", b"%PDF-")}, tmp_path / "up")
    assert req.pdf_paths[0].startswith(f"{PMID}=") and "does not allow" in page
    assert make_request({"pmids": f"PMID:{PMID}", "pdf": ("a.pdf", b"x")}, tmp_path / "up").pdf_paths[0].startswith(f"{PMID}=")
    assert not make_request({"pmids": "0123", "pdf": ("a.pdf", b"x")}, tmp_path / "up").pdf_paths[0].startswith("0123=")


def test_second_pdf_for_a_tied_pmid_is_its_own_paper(tmp_path, monkeypatch):
    monkeypatch.setattr(pdfmod, "read_pdf", _read(TEXT))
    res, _ = _run(tmp_path, Request(pmids=[PMID], pdf_paths=[f"{PMID}=a.pdf", f"{PMID}=b.pdf"], pathway_name="h",
                                     organism="Arabidopsis thaliana"))
    assert [p.id for p in res.pathway.papers] == [f"PMID:{PMID}", "PDF:b.pdf"]
    assert any("second PDF" in n.text for n in res.pathway.notes)
