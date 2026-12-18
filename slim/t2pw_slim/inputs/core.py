"""CORE (core.ac.uk API v3) as one more full-text source, after oa_pdf. Used by pubmed.fetch() when no text was found.

Looks the paper up by DOI, then by title. A record is taken only when its DOI equals the paper's DOI (case-folded) or
its title matches the PubMed title (see title_match). Its ``fullText`` is used when long enough, otherwise its
``downloadUrl`` is downloaded (only a body that starts with %PDF- counts) and read. Both give text_source "pdf_core".
The key goes in the Authorization header only: not in the URL, the cache key, a cache file, an error text or a note.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, List

from ..lookup.http import FetchError
from .oa_pdf import MIN_CHARS, PdfFound, _download, _d
from .pdf import read_pdf

SEARCH = "https://api.core.ac.uk/v3/search/works"
WORK = "https://core.ac.uk/works/"


def _norm(s: Any) -> str:
    return " ".join(re.sub(r"[\W_]+", " ", str(s or "").casefold()).split())


def title_match(a: Any, b: Any) -> bool:
    """Equal after case/punctuation/space folding, or one inside the other and at least 90% of its length."""
    a, b = _norm(a), _norm(b)
    short, long_ = sorted((a, b), key=len)
    return bool(short) and (short == long_ or (short in long_ and len(short) >= 0.9 * len(long_)))


def _doi(s: Any) -> str:
    return re.sub(r"(?i)^(https?://(dx\.)?doi\.org/|doi:\s*)", "", str(s or "").strip()).casefold()


def _year(y: Any) -> int:
    try:
        return int(y)
    except (TypeError, ValueError):
        return 0


def matches(rec: dict, doi: str, title: str, year: Any = None) -> bool:
    """Both DOIs known: the DOI alone decides (two works can share a title). One side without a DOI: the title
    must match and the record's yearPublished must be within 1 year of the paper's (a missing year refuses)."""
    a, b = _doi(rec.get("doi")), _doi(doi)
    if a and b:
        return a == b
    ry, py = _year(rec.get("yearPublished")), _year(year)
    return title_match(rec.get("title"), title) and bool(ry and py) and abs(ry - py) <= 1


def find(f: Any, settings: Any, doi: str, title: str, year: Any = None, abstract: str = "") -> PdfFound:
    """Text of the first matching CORE work. ``text`` is empty when CORE has none. Needs settings.core_api_key."""
    res = PdfFound()
    auth = {"Authorization": "Bearer " + settings.core_api_key}
    folder = Path(settings.cache_dir) / "pdf"
    tried, answered, failed = set(), 0, 0
    need = max(MIN_CHARS, 3 * len(abstract))  # a record holding only the abstract or the references is not the paper
    queries = ([f'doi:"{doi}"'] if doi else []) + ([f'title:"{title.replace(chr(34), " ")}"'] if title.strip() else [])
    for q in queries:
        try:
            d = _d(f.get_json(SEARCH, {"q": q, "limit": 5}, headers=auth))
        except FetchError as e:
            if e.status in (401, 403):  # a bad key is a problem to fix, not a publisher refusing us
                res.problems.append(f"CORE refused the key (HTTP {e.status}): check CORE_API_KEY")
                return res
            failed += e.status in (429, -1) or e.status >= 500
            res.problems.append(f"CORE did not answer: {e}")
            continue
        answered += 1
        for rec in (r for r in d.get("results") or [] if isinstance(r, dict) and matches(r, doi, title, year)):
            wid = str(rec.get("id") or "")
            if wid in tried:
                continue
            tried.add(wid)
            full, url = str(rec.get("fullText") or ""), str(rec.get("downloadUrl") or "").strip()
            if len(full) >= need:
                res.text, res.source, res.url = full, "pdf_core", WORK + wid
                res.problems.append(f"Full text came from CORE's own text of work {wid} ({WORK}{wid})")
                return res
            if not url.lower().startswith("http"):
                continue
            path = folder / (hashlib.sha1(url.encode("utf-8")).hexdigest() + ".pdf")
            if not _download(f, url, path, res):
                continue
            got = read_pdf(path)
            if len(got.text) >= MIN_CHARS:
                res.text, res.source, res.url = got.text, "pdf_core", url
                res.problems.append(f"Full text read from the PDF CORE lists for work {wid} ({WORK}{wid})")
                return res
            res.problems.append(f"The PDF CORE lists for work {wid} had no readable text")
    res.down = bool(failed) and not answered
    if not res.text and not res.problems:
        res.problems.append("CORE has no matching work with a full text")
    return res
