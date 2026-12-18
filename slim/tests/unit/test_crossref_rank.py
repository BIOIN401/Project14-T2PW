"""Open-access ranking (inputs/search.rank_key) and Crossref free links (inputs/crossref.py). Offline: a fake fetcher.
Real case: PMID 12805625, DOI 10.1104/pp.102.016907 (Plant Physiology, OUP), whose Crossref record lists a syndication PDF."""
from pathlib import Path

from sample import settings
from test_oa_pdf import PDF, RECORD, DOI as OLD_DOI, fake

from t2pw_slim.inputs import crossref, pubmed
from t2pw_slim.inputs.pdf import PdfText
from t2pw_slim.inputs.search import Candidate, rank_key

DOI = "10.1104/pp.102.016907"
TITLE = "The Pyruvate decarboxylase1 Gene of Arabidopsis Is Required during Anoxia But Not Other Environmental Stresses"
URL = "http://academic.oup.com/plphys/article-pdf/132/2/968/37492029/plphys_v132_2_968.pdf"
REC = RECORD.replace(OLD_DOI, DOI).replace("<ArticleTitle>Histidine</ArticleTitle>", f"<ArticleTitle>{TITLE}</ArticleTitle>")
CROSSREF = {"message": {"title": [TITLE], "link": [
    {"URL": URL, "content-type": "application/pdf", "content-version": "vor", "intended-application": "syndication"},
    {"URL": URL, "content-type": "unspecified", "content-version": "vor", "intended-application": "similarity-checking"}],
    "license": [{"start": {"timestamp": 1054425600000}, "content-version": "vor", "delay-in-days": 0,
                 "URL": "https://academic.oup.com/journals/pages/open_access/funder_policies/chorus/standard_publication_model"}]}}


def cand(pmid, steps, ft):
    return Candidate(pmid=pmid, steps_seen=steps, full_text=ft, sources=["europepmc"])


def ranked(*cs):
    return [c.pmid for c in sorted(cs, key=rank_key)]


def test_open_access_wins_a_tie_but_not_a_clearly_better_paper():
    assert ranked(cand("1", 4, 2), cand("2", 4, 3)) == ["2", "1"]            # in PMC only < open access, same steps
    assert ranked(cand("1", 4, 1), cand("2", 4, 2), cand("3", 4, 3)) == ["3", "2", "1"]
    assert ranked(cand("1", 5, 2), cand("2", 2, 3)) == ["1", "2"]            # 3 fewer steps: bonus is not enough
    assert ranked(cand("1", 5, 0), cand("2", 4, 3)) == ["2", "1"]            # 1 fewer: the bonus decides
    assert ranked(cand("1", 3, 2), cand("2", 3, 1)) == ["1", "2"]            # inPMC / hasPDF get no bonus
    better_org = cand("9", 0, 0)
    better_org.organism_score = 1.0
    other = cand("8", 9, 3)
    assert ranked(other, better_org) == ["9", "8"]                           # organism still first


def run(tmp_path, monkeypatch, extra, text):
    monkeypatch.setattr(crossref, "read_pdf", lambda p: PdfText(name="x", text=text))
    f = fake({"api.crossref.org": CROSSREF, **extra}, REC)
    return f, pubmed.fetch(f, settings(tmp_path), "12805625")


def test_syndication_pdf_gives_pdf_crossref(tmp_path, monkeypatch):
    f, got = run(tmp_path, monkeypatch, {"academic.oup.com": PDF}, TITLE + ". Abstract. Pyruvate is made from sugar. " * 30)
    assert (got.text_source, got.fetch_reason, got.fetch_url) == ("pdf_crossref", "", URL)
    assert any("Crossref lists" in p and "academic.oup.com" in p for p in got.problems)
    assert sum("plphys_v132_2_968.pdf" in c for c in f.calls) == 1    # the two links share a URL: one download


def test_other_paper_is_refused(tmp_path, monkeypatch):
    other = "Tryptophan biosynthesis in maize. Abstract. Indole is made from anthranilate. " * 30
    f, got = run(tmp_path, monkeypatch, {"academic.oup.com": PDF}, other)
    assert got.text_source == "abstract_only" and got.fetch_url == ""
    assert any("different paper" in p for p in got.problems)


def test_html_answer_stays_publisher_blocks(tmp_path, monkeypatch):
    f, got = run(tmp_path, monkeypatch, {"academic.oup.com": b"<!DOCTYPE html><html>Just a moment...</html>"}, "x")
    assert got.text_source == "abstract_only" and got.fetch_reason == "publisher_blocks"
    assert any("web page, not a PDF" in p for p in got.problems)


def test_no_email_goes_to_crossref(tmp_path, monkeypatch):
    f, _ = run(tmp_path, monkeypatch, {"academic.oup.com": PDF}, TITLE * 100)
    calls = [c for c, h in zip(f.calls, f.headers) if "crossref.org" in c]
    assert calls and all("@" not in c and "mailto" not in c.lower() and "email" not in c.lower() for c in calls)
    assert all(not h for c, h in zip(f.calls, f.headers) if "crossref.org" in c)


def test_links_follow_the_rules():
    pdf = lambda u, app="x", ct="application/pdf": {"URL": u, "content-type": ct, "intended-application": app}
    cc = {"license": [{"URL": "https://creativecommons.org/licenses/by/4.0/"}]}
    assert crossref.free_links({"link": [pdf("http://a/1"), pdf("http://a/2", "text-mining", "text/xml")], **cc}) == [
        ("http://a/2", "text/xml", True), ("http://a/1", "application/pdf", True)]       # text-mining first
    assert crossref.free_links({"link": [pdf("http://a/1")]}) == []          # no licence, not syndication
    future = {"license": [{"content-version": "vor", "delay-in-days": 36500, "start": {"timestamp": 1054425600000}}]}
    assert crossref.free_links({"link": [pdf("http://a/1")], **future}) == []
    assert crossref.free_links({"link": [pdf("http://a/1", "syndication")]}) == [("http://a/1", "application/pdf", True)]
    assert crossref.free_links({"link": [pdf("http://a/2", "text-mining", "text/xml")]}) == [("http://a/2", "text/xml", False)]
    assert crossref.free_links({"link": [pdf("http://a/1", "similarity-checking", "unspecified")], **cc}) == []


def test_xml_body_and_title_check(tmp_path, monkeypatch):
    xml = ("<article><front><title>" + TITLE + "</title></front><body><p>" + "Pyruvate is made from sugar. " * 40 +
           "</p></body></article>").encode()
    rec = {"message": {"link": [{"URL": "https://tdm.org/a.xml", "content-type": "text/xml",
                                 "intended-application": "text-mining"}]}}
    f = fake({"api.crossref.org": rec, "tdm.org": xml}, REC)
    got = pubmed.fetch(f, settings(tmp_path), "12805625")
    assert got.text_source == "pdf_crossref" and got.fetch_url == "https://tdm.org/a.xml"
    assert not crossref.title_in_text(TITLE, "Tryptophan in maize " * 50)


def test_bad_url_and_incomplete_read_are_network_failures():
    import http.client
    import pytest
    from t2pw_slim.lookup.http import FetchError, UrllibFetcher
    for exc in (http.client.InvalidURL("bad"), http.client.IncompleteRead(b"x"), UnicodeEncodeError("ascii", "é", 0, 1, "x"),
                ValueError("bad")):
        def op(url, headers, timeout, exc=exc):
            raise exc
        f = UrllibFetcher(opener=op, sleep=lambda s: None)
        f.throttle.interval = 0
        with pytest.raises(FetchError) as e:
            f.get_bytes("https://h.org/a.pdf")
        assert e.value.status == -1


def test_refused_text_mining_link_without_open_licence_is_no_free_copy(tmp_path):
    from sample import FakeFetcher
    from t2pw_slim.lookup.http import FetchError
    rec = {"message": {"link": [{"URL": "https://api.pub.org/tdm", "content-type": "text/xml",
                                 "intended-application": "text-mining"}]}}
    replies = {"'pubmed'": REC, "europepmc": None, "'pmc'": "<article/>", "api.crossref.org": rec,
               "api.pub.org": FetchError("HTTP 403", 403)}
    got = pubmed.fetch(FakeFetcher(replies), settings(tmp_path), "12805625")
    assert got.fetch_reason == "no_free_copy"
    rec["message"]["license"] = [{"URL": "https://creativecommons.org/licenses/by/4.0/"}]
    got = pubmed.fetch(FakeFetcher(replies), settings(tmp_path / "b"), "12805625")
    assert got.fetch_reason == "publisher_blocks"


def test_short_title_needs_the_doi_and_xml_body_must_be_long_enough():
    assert not crossref.title_in_text("Histidine biosynthesis", "Histidine biosynthesis " * 50, DOI)
    assert crossref.title_in_text("Histidine biosynthesis", "Histidine biosynthesis " + DOI, DOI)
    stub = b"<article><front><title>" + TITLE.encode() + b"</title></front><body><p>short</p></body></article>"
    from t2pw_slim.inputs.oa_pdf import PdfFound
    from sample import FakeFetcher
    assert crossref._xml_text(FakeFetcher({"x.org": stub}), "https://x.org/a", PdfFound()) == ""
