"""CORE as one more full-text source (inputs/core.py) inside pubmed.fetch(). Offline: a fake fetcher.
Real case: PMID 22303266 (histidine, DOI 10.1199/tab.0141), where the publisher blocks the XML."""
import json
from pathlib import Path

from sample import FakeFetcher, settings
from test_oa_pdf import DOI, PDF, RECORD, RECORD_NO_DOI, fake, pdf_text

from t2pw_slim.inputs import core, oa_pdf, pubmed
from t2pw_slim.lookup.cache import Cache, CachedFetcher
from t2pw_slim.lookup.http import FetchError, UrllibFetcher

KEY = "core-key-AbC123xyz"
RECORD_Y = RECORD.replace("<Journal><Title>J</Title></Journal>",
                        "<Journal><JournalIssue><PubDate><Year>2012</Year></PubDate></JournalIssue><Title>J</Title></Journal>")
BODY = "Histidine is made from PRPP and ATP. " * 40


def rec(**kw):
    return {"results": [{"id": 4711, "doi": DOI, "title": "Histidine", "fullText": BODY, **kw}]}


def run(tmp_path, extra, **env):
    f = fake(extra)
    return f, pubmed.fetch(f, settings(tmp_path, CORE_API_KEY=KEY, **env), "22303266")


def test_doi_and_fulltext_gives_pdf_core(tmp_path):
    f, got = run(tmp_path, {"core.ac.uk/v3": rec(doi=DOI.upper())})
    assert (got.text_source, got.fetch_reason) == ("pdf_core", "") and got.text.startswith("Histidine is made")
    assert any("CORE's own text of work 4711" in p for p in got.problems)
    core_calls = [i for i, c in enumerate(f.calls) if "core.ac.uk/v3" in c]
    assert f.headers[core_calls[0]] == {"Authorization": "Bearer " + KEY}
    assert f"doi:\"{DOI}\"" in f.calls[core_calls[0]]


def test_other_doi_and_other_title_is_refused(tmp_path):
    f, got = run(tmp_path, {"core.ac.uk/v3": rec(doi="10.1/other", title="Tryptophan metabolism")})
    assert got.text_source == "abstract_only" and got.fetch_reason == "publisher_blocks"
    assert any("no matching work" in p for p in got.problems)


def test_title_match_without_doi_is_accepted(tmp_path):
    f = fake({"core.ac.uk/v3": rec(doi=None, title="  HISTIDINE. ", yearPublished=2013)}, RECORD_Y)
    got = pubmed.fetch(f, settings(tmp_path, CORE_API_KEY=KEY), "22303266")
    assert got.text_source == "pdf_core"
    for bad in (rec(doi=None, yearPublished=2015), rec(doi=None)):  # too far apart, or no year at all
        f = fake({"core.ac.uk/v3": bad}, RECORD_Y)
        assert pubmed.fetch(f, settings(tmp_path / "x", CORE_API_KEY=KEY), "22303266").text_source == "abstract_only"
    assert core.title_match("The histidine pathway in plants", "The histidine pathway in plants.")
    assert core.title_match("Histidine biosynthesis in Arabidopsis thaliana and other plants [PDF]", "Histidine biosynthesis in Arabidopsis thaliana and other plants")
    assert not core.title_match("Histidine", "Histidine biosynthesis in Arabidopsis thaliana") and not core.title_match("", "")


def test_same_title_but_other_doi_is_refused_and_prefixes_are_stripped(tmp_path):
    f = fake({"core.ac.uk/v3": rec(doi="10.9999/other", yearPublished=2012)}, RECORD_Y)
    assert pubmed.fetch(f, settings(tmp_path, CORE_API_KEY=KEY), "22303266").text_source == "abstract_only"
    assert core.matches({"doi": "https://doi.org/" + DOI.upper(), "title": "x"}, "doi: " + DOI, "y")
    assert not core.matches({"doi": "10.9999/other", "title": "Histidine", "yearPublished": 2012}, DOI, "Histidine", 2012)


def test_fulltext_must_be_longer_than_three_abstracts(tmp_path):
    long_abs = RECORD.replace("Short abstract.", "Abstract. " * 100)  # 1000 chars: needs 3000
    f = fake({"core.ac.uk/v3": rec(fullText="Abstract. " * 120)}, long_abs)
    got = pubmed.fetch(f, settings(tmp_path, CORE_API_KEY=KEY), "22303266")
    assert got.text_source == "abstract_only"
    f = fake({"core.ac.uk/v3": rec(fullText="Abstract. " * 400)}, long_abs)
    assert pubmed.fetch(f, settings(tmp_path / "y", CORE_API_KEY=KEY), "22303266").text_source == "pdf_core"


def test_title_query_runs_when_the_doi_query_finds_nothing(tmp_path):
    f = fake({"title:": rec(doi=None, yearPublished=2012), "doi:": {"results": []}}, RECORD_Y)
    got = pubmed.fetch(f, settings(tmp_path, CORE_API_KEY=KEY), "22303266")
    assert got.text_source == "pdf_core" and len([c for c in f.calls if "core.ac.uk/v3" in c]) == 2


def test_download_url_pdf_is_read_and_html_is_refused(tmp_path, monkeypatch):
    pdf_text(monkeypatch, BODY)
    monkeypatch.setattr(core, "read_pdf", oa_pdf.read_pdf)
    short = rec(fullText="")
    short["results"][0]["downloadUrl"] = "https://core.ac.uk/download/pdf/4711.pdf"
    f, got = run(tmp_path, {"core.ac.uk/v3": short, "download/pdf": PDF})
    assert got.text_source == "pdf_core" and got.fetch_url.endswith("4711.pdf")
    assert f.headers[[i for i, c in enumerate(f.calls) if "download/pdf" in c][0]] is None  # the key goes to the API only
    f, got = run(tmp_path / "b", {"core.ac.uk/v3": short, "download/pdf": b"<html>login</html>"})
    assert got.text_source == "abstract_only" and got.fetch_reason == "publisher_blocks"
    assert any("web page, not a PDF" in p for p in got.problems)


def test_no_key_skips_core_without_a_call(tmp_path):
    f = fake({"core.ac.uk/v3": rec()})
    got = pubmed.fetch(f, settings(tmp_path), "22303266")
    assert got.text_source == "abstract_only" and not any("core.ac.uk" in c for c in f.calls)
    assert not any("CORE" in p for p in got.problems)  # the one note per run comes from run.stage_papers


def test_bad_key_is_a_key_problem_not_publisher_blocks(tmp_path):
    f, got = run(tmp_path, {"core.ac.uk/v3": FetchError("HTTP 401 for https://api.core.ac.uk/v3/search/works", 401)},
                 NCBI_EMAIL="")
    assert any("CORE refused the key (HTTP 401)" in p for p in got.problems)
    assert len([c for c in f.calls if "core.ac.uk/v3" in c]) == 1  # the title query is not tried with a bad key
    assert got.fetch_reason == "publisher_blocks"  # NCBI's block comment, not CORE's 401, decides this one
    f = FakeFetcher({"'pubmed'": RECORD.replace("PMC3266711", ""), "idconv": {"records": []},
                     "core.ac.uk/v3": FetchError("HTTP 403", 403)})
    got = pubmed.fetch(f, settings(tmp_path / "c", CORE_API_KEY=KEY), "1")
    assert got.fetch_reason == "no_free_copy"


def test_core_429_and_5xx_are_server_down(tmp_path):
    f = FakeFetcher({"'pubmed'": RECORD_NO_DOI.replace("PMC3266711", ""), "idconv": {"records": []},
                     "core.ac.uk/v3": FetchError("HTTP 429 after 4 tries", 429)})
    got = pubmed.fetch(f, settings(tmp_path, CORE_API_KEY=KEY), "1")
    assert got.fetch_reason == "server_down" and any("CORE did not answer" in p for p in got.problems)


def test_key_never_reaches_notes_errors_cache_or_url(tmp_path):
    seen = []

    def opener(url, headers, timeout):
        seen.append((url, dict(headers)))
        return 401, {}, b""
    s = settings(tmp_path, CORE_API_KEY=KEY)
    f = CachedFetcher(UrllibFetcher(opener=opener, retries=0), Cache(str(tmp_path / "http")), "2026-12-17")
    try:
        f.get_json(core.SEARCH, {"q": "x"}, headers={"Authorization": "Bearer " + KEY})
        raise AssertionError("no error")
    except FetchError as e:
        assert KEY not in str(e)
    assert seen[0][1]["Authorization"] == "Bearer " + KEY and KEY not in seen[0][0]
    # a good answer is cached, and the cache file holds no key
    ok = CachedFetcher(UrllibFetcher(opener=lambda u, h, t: (200, {}, json.dumps(rec()).encode()), retries=0),
                       Cache(str(tmp_path / "http")), "2026-12-17")
    got = pubmed.fetch(_Both(ok), s, "22303266")
    assert got.text_source == "pdf_core"
    blob = "\n".join(got.problems) + "\n".join(p.read_text(errors="replace") for p in Path(tmp_path).rglob("*.json"))
    assert KEY not in blob and "Authorization" not in blob and KEY not in json.dumps(s.public())
    assert s.public()["core_api_key_set"] == "True" and KEY not in s.scrub(f"x {KEY} y")


class _Both:
    """PubMed/EPMC/NCBI answers from the fake, CORE answers through the real CachedFetcher stack."""
    def __init__(self, core_f):
        self.core_f, self.base = core_f, fake()

    def get_json(self, url, params=None, headers=None):
        if "core.ac.uk" in url:
            return self.core_f.get_json(url, params, headers)
        return self.base.get_json(url, params)

    def get_text(self, url, params=None):
        return self.base.get_text(url, params)

    def get_bytes(self, url, params=None):
        return self.base.get_bytes(url, params)


def test_authorization_is_an_unredirected_header(monkeypatch):
    import urllib.request

    from t2pw_slim.lookup import http
    seen = []

    class R:
        status, headers = 200, {}
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b"{}"
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout: seen.append(req) or R())
    http._urlopen("https://api.core.ac.uk/v3/x", {"Authorization": "Bearer k", "Accept": "a"}, 5)
    assert "Bearer k" in seen[0].unredirected_hdrs.values() and "Authorization" not in seen[0].headers
