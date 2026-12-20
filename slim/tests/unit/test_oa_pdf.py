"""Free PDF by DOI (inputs/oa_pdf.py) and the fetch reasons in inputs/pubmed.fetch(). Offline: a fake fetcher."""
from pathlib import Path

import pytest
from sample import FakeFetcher, settings

from t2pw_slim.inputs import oa_pdf, pubmed
from t2pw_slim.inputs.pdf import PdfText
from t2pw_slim.lookup.cache import Cache, CachedFetcher
from t2pw_slim.lookup.http import FetchError, UrllibFetcher

EMAIL = "test@example.org"
DOI = "10.1199/tab.0141"
PDF = b"%PDF-1.5 pretend"
BLOCK_XML = ("<?xml version='1.0'?><pmc-articleset><!-- The publisher of this article does not allow downloading "
             "of the full text in XML form. --><article><front/></article></pmc-articleset>")
RECORD = f"""<PubmedArticleSet><PubmedArticle><MedlineCitation><Article><Journal><Title>J</Title></Journal>
<ArticleTitle>Histidine</ArticleTitle><Abstract><AbstractText>Short abstract.</AbstractText></Abstract></Article>
</MedlineCitation><PubmedData><ArticleIdList><ArticleId IdType="pmc">PMC3266711</ArticleId>
<ArticleId IdType="doi">{DOI}</ArticleId></ArticleIdList></PubmedData></PubmedArticle></PubmedArticleSet>"""
RECORD_NO_DOI = RECORD.replace(f'<ArticleId IdType="doi">{DOI}</ArticleId>', "")


def fake(extra=None, record=RECORD):
    """PubMed record, Europe PMC failing, NCBI PMC blocked; ``extra`` replies are checked first."""
    replies = dict(extra or {})
    replies.update({"'pubmed'": record, "europepmc": FetchError("HTTP 500 after 4 tries", 500),
                    "'pmc'": BLOCK_XML})
    return FakeFetcher(replies)


def pdf_text(monkeypatch, text=f"Histidine {DOI} " + "x " * 400):
    monkeypatch.setattr(oa_pdf, "read_pdf", lambda p: PdfText(name=Path(p).name, text=text))


def test_histidine_publisher_blocks(tmp_path):
    """ERRORS.md A2: PMID 22303266 / PMC3266711. NCBI says the publisher blocks the XML, the OA host sends HTML."""
    f = fake({"openalex": {"best_oa_location": {"pdf_url": "https://bioone.org/x/10.1199/tab.0141.pdf"}},
              "unpaywall": None, "bioone.org": b"<html>checking your browser</html>"})
    got = pubmed.fetch(f, settings(tmp_path), "22303266")
    assert got.fetch_reason == "publisher_blocks"
    assert got.text_source == "abstract_only" and got.text.endswith("Short abstract.")
    assert got.pmcid == "PMC3266711" and got.fetch_url == ""
    assert any("publisher does not allow" in p for p in got.problems)
    assert any("web page, not a PDF" in p for p in got.problems)


def test_pdf_found_is_read_and_kept(tmp_path, monkeypatch):
    pdf_text(monkeypatch, "Histidine is made from PRPP. " * 40 + DOI)
    f = fake({"unpaywall": {"best_oa_location": {"url_for_pdf": "https://host.org/a.pdf"},
                            "oa_locations": [{"url_for_pdf": "https://host.org/a.pdf"}, {"url_for_pdf": None}]},
              "host.org/a.pdf": PDF})
    s = settings(tmp_path)
    got = pubmed.fetch(f, s, "22303266")
    assert (got.text_source, got.fetch_url, got.fetch_reason) == ("pdf_unpaywall", "https://host.org/a.pdf", "")
    assert got.text.startswith("Histidine is made") and got.pmcid == "PMC3266711"
    saved = list((Path(s.cache_dir) / "pdf").glob("*.pdf"))
    assert len(saved) == 1 and saved[0].read_bytes() == PDF
    again = pubmed.fetch(f, s, "22303266")  # the rerun reads the saved file, no second download
    assert again.text_source == "pdf_unpaywall"
    assert sum("host.org/a.pdf" in c for c in f.calls) == 1


def test_semanticscholar_429_does_not_stop_the_others(tmp_path, monkeypatch):
    pdf_text(monkeypatch)
    f = fake({"semanticscholar": FetchError("HTTP 429 after 4 tries", 429), "unpaywall": None,
              "openalex": {"locations": [{"pdf_url": "https://oa.org/p.pdf"}]},
              "oa.org": PDF})
    got = pubmed.fetch(f, settings(tmp_path), "1")
    assert got.text_source == "pdf_openalex" and got.fetch_reason == ""
    assert any("Semantic Scholar did not answer" in p for p in got.problems)


def test_block_comment_wins_then_empty_lookups_with_a_429_give_no_free_copy(tmp_path):
    f = fake({"semanticscholar": FetchError("HTTP 429", 429), "unpaywall": {"is_oa": False}, "openalex": {"id": "W1"}})
    got = pubmed.fetch(f, settings(tmp_path), "1")
    assert got.fetch_reason == "publisher_blocks"  # NCBI's block comment is still the stronger fact
    f = FakeFetcher({"'pubmed'": RECORD, "europepmc": None, "'pmc'": "<article/>", "unpaywall": {"is_oa": False},
                     "openalex": {"id": "W1"}, "semanticscholar": FetchError("HTTP 429", 429)})
    got = pubmed.fetch(f, settings(tmp_path), "1")
    assert got.fetch_reason == "no_free_copy"


def test_no_doi_and_no_pmc_is_no_free_copy(tmp_path):
    f = FakeFetcher({"'pubmed'": RECORD_NO_DOI.replace("PMC3266711", ""), "idconv": {"records": []}})
    got = pubmed.fetch(f, settings(tmp_path), "5")
    assert got.fetch_reason == "no_free_copy" and got.text_source == "abstract_only"
    assert any("No PMC copy" in p for p in got.problems)
    assert not any("unpaywall" in c or "openalex" in c for c in f.calls)


def test_everything_down_is_server_down(tmp_path):
    f = FakeFetcher({"http": FetchError("HTTP 503 after 4 tries", 503)})
    got = pubmed.fetch(f, settings(tmp_path), "5")
    assert got.fetch_reason == "server_down" and got.text == ""


def test_pdf_host_403_is_publisher_blocks_and_404_is_just_dead(tmp_path):
    f = fake({"unpaywall": {"oa_locations": [{"url_for_pdf": "https://a.org/1.pdf"}, {"url_for_pdf": "https://b.org/2.pdf"}]},
              "a.org": FetchError("HTTP 403 for https://a.org/1.pdf", 403), "b.org": None})
    got = pubmed.fetch(f, settings(tmp_path), "1")
    assert got.fetch_reason == "publisher_blocks"
    assert any("refused the download (HTTP 403)" in p for p in got.problems)
    assert any("dead (HTTP 404)" in p for p in got.problems)


def test_pdf_host_500_is_server_down(tmp_path):
    f = FakeFetcher({"'pubmed'": RECORD, "europepmc": None, "'pmc'": "<article/>",
                     "unpaywall": {"oa_locations": [{"url_for_pdf": "https://a.org/1.pdf"}]},
                     "a.org": FetchError("HTTP 502 after 4 tries", 502)})
    assert pubmed.fetch(f, settings(tmp_path), "1").fetch_reason == "server_down"


def test_no_email_skips_unpaywall(tmp_path):
    f = fake({"openalex": {"best_oa_location": {"pdf_url": "https://h.org/x.pdf"}}, "h.org": b"<html/>"})
    got = pubmed.fetch(f, settings(tmp_path, UNPAYWALL_EMAIL=""), "1")
    assert any("Unpaywall was skipped" in p for p in got.problems)
    assert not any("unpaywall" in c for c in f.calls)


def test_email_is_hidden_in_errors_and_cache_files(tmp_path):
    """The real fetcher: the email travels as a parameter, so no error text or cache entry carries it."""
    op, calls = opener([500] * 4)
    inner = UrllibFetcher(opener=op, sleep=lambda s: None)
    inner.throttle.interval = 0
    cf = CachedFetcher(inner, Cache(str(tmp_path / "http")), "2026-12-17")
    with pytest.raises(FetchError) as e:
        cf.get_json("https://api.unpaywall.org/v2/10.1/x", {"email": EMAIL})
    assert EMAIL not in str(e.value) and "hidden" in str(e.value)
    assert any(EMAIL.replace("@", "%40") in c for c in calls)  # it was sent
    inner2 = UrllibFetcher(opener=opener([200])[0], sleep=lambda s: None)
    inner2.get_json = lambda url, params=None: {"is_oa": False}
    cf2 = CachedFetcher(inner2, Cache(str(tmp_path / "http2")), "2026-12-17")
    oa_pdf._unpaywall(cf2, settings(tmp_path), "10.1/x")
    for p in (tmp_path / "http2").rglob("*.json"):
        assert EMAIL not in p.read_text(encoding="utf-8")


def test_cache_write_failure_goes_to_the_next_url(tmp_path, monkeypatch):
    pdf_text(monkeypatch)
    real = Path.write_bytes

    def boom(self, data):
        if not getattr(boom, "done", False):
            boom.done = True
            raise OSError("disk full")
        return real(self, data)
    monkeypatch.setattr(Path, "write_bytes", boom)
    f = fake({"unpaywall": {"oa_locations": [{"url_for_pdf": "https://a.org/1.pdf"}, {"url_for_pdf": "https://b.org/2.pdf"}]},
              "a.org": PDF, "b.org": PDF})
    got = pubmed.fetch(f, settings(tmp_path), "1")
    assert got.fetch_url == "https://b.org/2.pdf" and any("could not be saved" in p for p in got.problems)
    assert any("Full text read from the open-access copy at https://b.org/2.pdf" in p for p in got.problems)


def test_html_pdf_and_short_text_are_rejected(tmp_path, monkeypatch):
    pdf_text(monkeypatch, "cover page")
    f = fake({"unpaywall": {"best_oa_location": {"url_for_pdf": "https://a.org/1.pdf"}}, "a.org": PDF})
    got = pubmed.fetch(f, settings(tmp_path), "1")
    assert got.text_source == "abstract_only" and any("no readable text" in p for p in got.problems)


def test_urls_deduped_in_order(tmp_path):
    f = FakeFetcher({"unpaywall": {"best_oa_location": {"url_for_pdf": "https://a.org/1.pdf"},
                                   "oa_locations": [{"url_for_pdf": "https://a.org/1.pdf"}]},
                     "openalex": {"locations": [{"pdf_url": "https://a.org/1.pdf"}, {"pdf_url": "https://b.org/2.pdf"}]},
                     "semanticscholar": {"openAccessPdf": {"url": "https://c.org/3.pdf"}}})
    got = oa_pdf.candidates(f, settings(tmp_path), DOI, oa_pdf.PdfFound())
    assert got == [("pdf_unpaywall", "pdf", "https://a.org/1.pdf"), ("pdf_openalex", "pdf", "https://b.org/2.pdf"),
                   ("pdf_semanticscholar", "pdf", "https://c.org/3.pdf")]


# --- retry rules, with a fake opener (no network) ---

def opener(statuses):
    seq = list(statuses)
    calls = []

    def op(url, headers, timeout):
        calls.append(url)
        return seq.pop(0), {}, PDF
    return op, calls


@pytest.mark.parametrize("status", [401, 403])
def test_401_403_are_not_retried(status):
    op, calls = opener([status, 200])
    f = UrllibFetcher(opener=op, sleep=lambda s: None)
    f.throttle.interval = 0
    with pytest.raises(FetchError) as e:
        f.get_bytes("https://h.org/a.pdf")
    assert e.value.status == status and len(calls) == 1


def test_500_is_retried_then_succeeds_and_gives_bytes():
    op, calls = opener([500, 502, 200])
    f = UrllibFetcher(opener=op, sleep=lambda s: None)
    f.throttle.interval = 0
    assert f.get_bytes("https://h.org/a.pdf") == PDF and len(calls) == 3


def test_fetch_error_is_not_cached_and_bytes_are_not_cached(tmp_path):
    op, calls = opener([500, 500, 500, 500, 200])
    inner = UrllibFetcher(opener=op, sleep=lambda s: None)
    inner.throttle.interval = 0
    cf = CachedFetcher(inner, Cache(str(tmp_path / "http")), "2026-12-17")
    with pytest.raises(FetchError) as e:
        cf.get_json("https://h.org/j")
    assert e.value.status == 500
    assert cf.get_bytes("https://h.org/j") == PDF           # not served from a cached error
    assert not list((tmp_path / "http").rglob("*.json"))     # no verdict and no bytes on disk


# --- job 48: PMC ids before PDFs, no email = Unpaywall skipped (pure functions, literal inputs) ---

def test_order_locations_pmc_then_pdf_then_pages():
    locs = [{"url": "https://pub.org/landing", "url_for_pdf": None},
            {"url": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC123456", "url_for_pdf": "https://host.org/a.pdf"},
            {"url": "https://europepmc.org/articles/pmc777777", "url_for_pdf": None}, None]
    assert oa_pdf.order_locations(locs, "url_for_pdf", "url") == [
        ("pmc", "PMC123456"), ("pmc", "PMC777777"), ("pdf", "https://host.org/a.pdf"), ("html", "https://pub.org/landing")]


def test_openalex_work_pmcid_comes_first():
    got = oa_pdf.order_locations([{"pdf_url": "https://h.org/b.pdf", "landing_page_url": "https://h.org/b"}],
                                 "pdf_url", "landing_page_url", "https://www.ncbi.nlm.nih.gov/pmc/articles/pmc5555555")
    assert got == [("pmc", "PMC5555555"), ("pdf", "https://h.org/b.pdf")]


def test_unpaywall_skipped_without_its_own_email(tmp_path):
    """NCBI_EMAIL is not used for Unpaywall: only UNPAYWALL_EMAIL counts."""
    with pytest.raises(LookupError, match="UNPAYWALL_EMAIL"):
        oa_pdf._unpaywall(None, settings(tmp_path, UNPAYWALL_EMAIL=""), DOI)


# --- job 48 repair: OpenAlex earns no open-access flag; PMC id first across services, tried id not counted ---

def test_openalex_candidates_never_raise_the_flag():
    from t2pw_slim.inputs import search
    got = search.openalex_candidates([{"ids": {"pmid": "https://pubmed.ncbi.nlm.nih.gov/15044686"}, "title": "T",
                                       "abstract_inverted_index": {"b": [1], "a": [0]}}])
    assert [(c.pmid, c.abstract, c.full_text) for c in got] == [("15044686", "a b", 0)]
    blocked = search.Candidate(pmid="15044686", sources=["europepmc"], full_text=2)
    assert search.dedupe([[blocked], got])[0].full_text == 2


def test_pmc_first_across_services_and_tried_id_not_counted(tmp_path):
    f = FakeFetcher({"unpaywall": {"oa_locations": [{"url_for_pdf": f"https://h.org/{i}.pdf"} for i in range(7)]},
                     "openalex": {"ids": {"pmcid": "https://www.ncbi.nlm.nih.gov/pmc/articles/pmc5555555"},
                                  "locations": [{"pdf_url": "https://h.org/8.pdf"}]},
                     "semanticscholar": None})
    got = oa_pdf.candidates(f, settings(tmp_path), DOI, oa_pdf.PdfFound())
    assert got[0] == ("pdf_openalex", "pmc", "PMC5555555") and len(got) == oa_pdf.MAX_URLS
    again = oa_pdf.candidates(f, settings(tmp_path), DOI, oa_pdf.PdfFound(), "pmc5555555")
    assert all(k == "pdf" for _s, k, _v in again) and len(again) == oa_pdf.MAX_URLS
