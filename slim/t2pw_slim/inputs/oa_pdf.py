"""A free PDF by DOI: Unpaywall, OpenAlex, Semantic Scholar. Used by pubmed.fetch() when no full text was found.

The lookups answer JSON (cached like any lookup). The PDF itself is saved as <cache_dir>/pdf/<sha1 of url>.pdf, so
a rerun does not download it again; PDF bytes never go into the JSON cache. The text comes from inputs/pdf.read_pdf.
Only a body that starts with %PDF- counts, and its first page must carry the paper's title when PubMed gives one (a wrong paper is skipped
with a note and the next link is tried). A host that answers an HTML page or 401/403 is "blocked" (the publisher
does not hand the file to a program), a 5xx / 429 / network error is "down".
The Unpaywall email is sent as a request parameter, so http.safe_url hides it in every error text and cache file.
"""
from __future__ import annotations

import hashlib
import re
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

from ..lookup.http import FetchError, safe_url
from .pdf import read_pdf

UNPAYWALL = "https://api.unpaywall.org/v2/"
OPENALEX = "https://api.openalex.org/works/doi:"
SEMSCHOLAR = "https://api.semanticscholar.org/graph/v1/paper/DOI:"
MAX_URLS = 8      # ponytail: a work lists a handful of locations; more only slows a failing run
MIN_CHARS = 500   # a "PDF" with less text than this is a cover page or a scan without OCR, not the paper
BLOCK_STATUS = (401, 403)


@dataclass
class PdfFound:
    text: str = ""
    source: str = ""     # pdf_unpaywall | pdf_openalex | pdf_semanticscholar
    url: str = ""
    problems: List[str] = field(default_factory=list)
    blocked: bool = False  # a host refused the file or sent an HTML page
    down: bool = False     # a server or the network failed (not a definite "no")


def _d(x: Any) -> dict:
    return x if isinstance(x, dict) else {}


PMC_ID = re.compile(r"PMC\d{4,}", re.I)


def _pmc(*urls: Any) -> str:
    """The first PMC id found in any of the urls ("" when none): a PMC or Europe PMC link names a copy we can fetch as XML."""
    for u in urls:
        m = PMC_ID.search(u) if isinstance(u, str) else None
        if m:
            return m.group(0).upper()
    return ""


def order_locations(locs: List[Any], pdf_key: str, page_key: str, extra_pmc: Any = None) -> List[Tuple[str, str]]:
    """(kind, value) in the order they are tried: every PMC id, then every PDF url, then the pages that are neither
    (kind "html", counted and noted, never read). Pure: ``locs`` are Unpaywall or OpenAlex location dicts."""
    pmcs, pdfs, pages = [], [], []
    if extra_pmc:
        pmcs.append(_pmc(extra_pmc))
    for x in map(_d, locs):
        pdf, page = x.get(pdf_key), x.get(page_key)
        pmcs.append(_pmc(page, pdf))
        pdfs.append(pdf)
        if not _pmc(page, pdf) and not (isinstance(pdf, str) and pdf):
            pages.append(page)
    return ([("pmc", p) for p in pmcs if p] + [("pdf", u) for u in pdfs if isinstance(u, str)]
            + [("html", u) for u in pages if isinstance(u, str)])


def _unpaywall(f: Any, settings: Any, doi: str) -> Any:
    email = getattr(settings, "unpaywall_email", "")
    if not email:
        raise LookupError("Unpaywall was skipped because UNPAYWALL_EMAIL is not set")
    d = _d(f.get_json(UNPAYWALL + urllib.parse.quote(doi, safe="/"), {"email": email}))
    return order_locations([d.get("best_oa_location")] + list(d.get("oa_locations") or []), "url_for_pdf", "url")


def _openalex(f: Any, settings: Any, doi: str) -> Any:
    d = _d(f.get_json(OPENALEX + urllib.parse.quote(doi, safe="/")))
    return order_locations([d.get("best_oa_location")] + list(d.get("locations") or []), "pdf_url", "landing_page_url",
                           _d(d.get("ids")).get("pmcid"))


def _semscholar(f: Any, settings: Any, doi: str) -> Any:
    d = _d(f.get_json(SEMSCHOLAR + urllib.parse.quote(doi, safe="/"), {"fields": "openAccessPdf"}))
    return order_locations([{"url_for_pdf": _d(d.get("openAccessPdf")).get("url")}], "url_for_pdf", "url")


LOOKUPS: List[Tuple[str, str, Callable[..., Any]]] = [
    ("pdf_unpaywall", "Unpaywall", _unpaywall), ("pdf_openalex", "OpenAlex", _openalex),
    ("pdf_semanticscholar", "Semantic Scholar", _semscholar)]


def candidates(f: Any, settings: Any, doi: str, res: PdfFound, tried_pmc: str = "") -> List[Tuple[str, str, str]]:
    """(source, kind, value) for every open-access location the three services give, first service first, duplicates
    dropped, then every PMC id ahead of every PDF url (``tried_pmc`` is dropped and not counted against the cap).
    kind is "pmc" (value a PMC id) or "pdf" (a url); pages with neither are skipped with one note.
    A service that fails is noted and the next one still runs. ``res.down`` is set only when none of them answered."""
    seen, out, answered, failed, pages = set(), [], 0, 0, 0
    for source, name, look in LOOKUPS:
        try:
            locs = look(f, settings, doi)
            answered += 1
        except LookupError as e:
            res.problems.append(str(e))
            continue
        except FetchError as e:
            failed += 1
            res.problems.append(f"{name} did not answer: {e}")
            continue
        got = 0
        for kind, v in locs or []:
            v = v.strip()
            if kind == "html":
                pages += bool(v)
            elif (kind == "pmc" or v.lower().startswith("http")) and (kind, v) not in seen and v.upper() != tried_pmc.upper():
                seen.add((kind, v))
                out.append((source, kind, v))
                got += 1
        if not got:
            res.problems.append(f"{name} knows no free PDF or PMC copy for this DOI")
    if pages:
        res.problems.append(f"{pages} open-access landing pages (HTML) were not read: no reliable article-body extract")
    res.down = bool(failed) and not answered
    out.sort(key=lambda x: x[1] != "pmc")  # stable: services keep their order inside each kind
    return out[:MAX_URLS]


def _download(f: Any, url: str, path: Path, res: PdfFound) -> bool:
    """Put the PDF at ``path`` (or find it already there). False with a note and a flag when it cannot be had."""
    if path.is_file() and path.read_bytes()[:5] == b"%PDF-":
        return True
    try:
        body = f.get_bytes(url)
    except FetchError as e:
        if e.status in BLOCK_STATUS:
            res.blocked = True
            res.problems.append(f"The PDF host refused the download (HTTP {e.status}): {safe_url(url)}")
        elif 400 <= e.status < 500 and e.status != 429:
            res.problems.append(f"The PDF link is dead (HTTP {e.status}): {safe_url(url)}")
        else:
            res.down = True
            res.problems.append(f"The PDF host did not answer: {e}")
        return False
    if body is None:
        res.problems.append(f"The PDF link is dead (HTTP 404): {safe_url(url)}")
        return False
    if body[:5] != b"%PDF-":
        res.blocked = True
        res.problems.append(f"The PDF link gave a web page, not a PDF (a bot check or login): {safe_url(url)}")
        return False
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(body)
        tmp.replace(path)
    except OSError as e:
        res.problems.append(f"The PDF from {safe_url(url)} could not be saved: {e.__class__.__name__}")
        return False
    return True


def find(f: Any, settings: Any, doi: str, title: str, tried_pmc: str = "") -> PdfFound:
    """Try every open-access location for ``doi`` in turn. ``text`` is empty when none gave a readable paper of this ``title``
    (crossref.title_in_text). With no title (PubMed gave none) the first readable PDF is kept, with a note. A PMC id
    other than ``tried_pmc`` (the one pubmed.fetch already read) is fetched as full-text XML and its title is checked like a PDF's."""
    res = PdfFound()
    folder = Path(settings.cache_dir) / "pdf"
    for source, kind, url in candidates(f, settings, doi, res, tried_pmc):
        if kind == "pmc":
            from .crossref import title_in_text, words  # crossref imports this module, so import late
            from .pubmed import full_text  # pubmed imports this module, so import late
            text, how, probs, why = full_text(f, settings, url)
            res.problems += probs
            res.blocked, res.down = res.blocked or why == "publisher_blocks", res.down or why == "server_down"
            if text and words(title) and not title_in_text(title, text, doi):
                res.problems.append(f"{url} gave a different paper (its title words are not at the start), so it was not used")
            elif text:
                res.text, res.source, res.url = text, f"{how}_{source[4:]}", f"https://europepmc.org/articles/{url}"
                return res
            continue
        path = folder / (hashlib.sha1(url.encode("utf-8")).hexdigest() + ".pdf")
        if not _download(f, url, path, res):
            continue
        got = read_pdf(path)
        if len(got.text) < MIN_CHARS:
            res.problems.append(f"The PDF from {safe_url(url)} had no readable text")
            continue
        from .crossref import title_in_text, words  # crossref imports this module, so import late
        if not words(title):
            res.problems.append(f"PubMed gives no title, so the PDF from {safe_url(url)} was not checked for the right paper")
        elif not title_in_text(title, got.text, doi):
            res.problems.append(f"The PDF from {safe_url(url)} gave a different paper (its title words are not in the "
                                f"first page), so it was not used")
            continue
        res.text, res.source, res.url = got.text, source, url
        return res
    return res
