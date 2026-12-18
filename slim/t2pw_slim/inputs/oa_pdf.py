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


def _unpaywall(f: Any, settings: Any, doi: str) -> Any:
    email = getattr(settings, "ncbi_email", "")
    if not email:
        raise LookupError("Unpaywall was skipped because NCBI_EMAIL is not set")
    d = _d(f.get_json(UNPAYWALL + urllib.parse.quote(doi, safe="/"), {"email": email}))
    locs = [d.get("best_oa_location")] + list(d.get("oa_locations") or [])
    return [_d(x).get("url_for_pdf") for x in locs]


def _openalex(f: Any, settings: Any, doi: str) -> Any:
    d = _d(f.get_json(OPENALEX + urllib.parse.quote(doi, safe="/")))
    locs = [d.get("best_oa_location")] + list(d.get("locations") or [])
    return [_d(x).get("pdf_url") for x in locs]


def _semscholar(f: Any, settings: Any, doi: str) -> Any:
    d = _d(f.get_json(SEMSCHOLAR + urllib.parse.quote(doi, safe="/"), {"fields": "openAccessPdf"}))
    return [_d(d.get("openAccessPdf")).get("url")]


LOOKUPS: List[Tuple[str, str, Callable[..., Any]]] = [
    ("pdf_unpaywall", "Unpaywall", _unpaywall), ("pdf_openalex", "OpenAlex", _openalex),
    ("pdf_semanticscholar", "Semantic Scholar", _semscholar)]


def candidates(f: Any, settings: Any, doi: str, res: PdfFound) -> List[Tuple[str, str]]:
    """(source, url) for every PDF link the three services give, first service first, duplicates dropped.
    A service that fails is noted and the next one still runs. ``res.down`` is set only when none of them answered."""
    seen, out, answered, failed = set(), [], 0, 0
    for source, name, look in LOOKUPS:
        try:
            urls = look(f, settings, doi)
            answered += 1
        except LookupError as e:
            res.problems.append(str(e))
            continue
        except FetchError as e:
            failed += 1
            res.problems.append(f"{name} did not answer: {e}")
            continue
        got = [u.strip() for u in (urls or []) if isinstance(u, str) and u.strip().lower().startswith("http")]
        for u in got:
            if u not in seen:
                seen.add(u)
                out.append((source, u))
        if not got:
            res.problems.append(f"{name} knows no free PDF for this DOI")
    res.down = bool(failed) and not answered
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


def find(f: Any, settings: Any, doi: str, title: str) -> PdfFound:
    """Try every free PDF link for ``doi`` in turn. ``text`` is empty when none gave a readable paper of this ``title``
    (crossref.title_in_text). With no title (PubMed gave none) the first readable PDF is kept, with a note."""
    res = PdfFound()
    folder = Path(settings.cache_dir) / "pdf"
    for source, url in candidates(f, settings, doi, res):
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
