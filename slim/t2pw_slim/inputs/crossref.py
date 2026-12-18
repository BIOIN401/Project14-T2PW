"""Crossref free links as the last full-text source, after Unpaywall, OpenAlex, Semantic Scholar and CORE.

Reads https://api.crossref.org/works/<doi> (generic User-Agent, no email, no mailto) and tries the links it lists:
text-mining links, application/pdf links under a Creative Commons licence or a version-of-record licence whose delay
has passed, and a syndication PDF (the publisher's free copy). A body counts only when it is a PDF (%PDF-) that
read_pdf reads to MIN_CHARS, or XML with a <body>. HTML or a 401/403 stays "blocked" (publisher_blocks).
Text is kept only when the paper's title words appear in its first page, so a link that serves another paper is refused.
"""
from __future__ import annotations

import hashlib
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, List, Tuple

from ..lookup.http import FetchError, safe_url
from .oa_pdf import BLOCK_STATUS, MAX_URLS, MIN_CHARS, PdfFound, _d, _download
from .pdf import read_pdf

WORKS = "https://api.crossref.org/works/"
TITLE_SHARE = 0.8   # share of the title's words that must stand in the first HEAD_CHARS of the text
HEAD_CHARS = 3000
STOP = frozenset("a an and are as at by for from in into is of on or the to with via its their this that during".split())


def words(s: Any) -> set:
    return {w for w in re.findall(r"[a-z0-9]+", re.sub(r"<[^>]+>", " ", str(s or "")).casefold()) if w not in STOP}


def title_in_text(title: str, text: str) -> bool:
    want = words(title)
    return bool(want) and len(want & words(text[:HEAD_CHARS])) >= TITLE_SHARE * len(want)


def free_links(msg: dict) -> List[Tuple[str, str]]:
    """(url, content-type) of the links worth a try, text-mining first, at most MAX_URLS."""
    now = time.time() * 1000
    open_lic = False
    for lic in (x for x in msg.get("license") or [] if isinstance(x, dict)):
        ts, days = _d(lic.get("start")).get("timestamp"), lic.get("delay-in-days") or 0
        open_lic |= "creativecommons.org" in str(lic.get("URL") or "").lower() or (
            lic.get("content-version") == "vor" and isinstance(ts, (int, float)) and isinstance(days, (int, float))
            and ts + days * 86400000 <= now)
    ranked: dict = {}
    for link in (x for x in msg.get("link") or [] if isinstance(x, dict)):
        url, app, ct = str(link.get("URL") or "").strip(), link.get("intended-application"), str(link.get("content-type") or "").lower()
        if url.lower().startswith("http") and url not in ranked and (
                app == "text-mining" or (ct == "application/pdf" and (open_lic or app == "syndication"))):
            ranked[url] = (app != "text-mining", ct)
    return [(u, v[1]) for u, v in sorted(ranked.items(), key=lambda kv: kv[1][0])][:MAX_URLS]


def _xml_text(f: Any, url: str, res: PdfFound) -> str:
    """Text of an XML article that has a <body>, or "" with a note."""
    try:
        body = f.get_bytes(url)
    except FetchError as e:
        res.blocked |= e.status in BLOCK_STATUS
        res.down |= e.status in (429, -1) or e.status >= 500
        res.problems.append(f"The Crossref link did not give the file ({e}): {safe_url(url)}")
        return ""
    if body and b"<html" in body[:1000].lower():
        res.blocked = True
        res.problems.append(f"The Crossref link gave a web page, not XML (a bot check or login): {safe_url(url)}")
        return ""
    try:
        root = ET.fromstring(body or b"")
    except ET.ParseError:
        res.problems.append(f"The Crossref link did not give readable XML: {safe_url(url)}")
        return ""
    has_body = any(e.tag.split("}")[-1] == "body" for e in root.iter())
    return " ".join("".join(root.itertext()).split()) if has_body else ""  # whole article: the title stands in <front>


def find(f: Any, settings: Any, doi: str, title: str = "") -> PdfFound:
    """Text from the first Crossref link that gives a readable copy of the paper. ``text`` is empty when none does."""
    res = PdfFound()
    try:
        msg = _d(_d(f.get_json(WORKS + urllib.parse.quote(doi, safe="/"))).get("message"))
    except FetchError as e:
        res.down = e.status in (429, -1) or e.status >= 500
        res.problems.append(f"Crossref did not answer: {e}")
        return res
    title = title or " ".join(str(t) for t in msg.get("title") or [])
    links = free_links(msg)
    if not links:
        res.problems.append("Crossref lists no free link for this DOI")
    for url, ct in links:
        if "xml" in ct:
            text = _xml_text(f, url, res)
        else:
            path = Path(settings.cache_dir) / "pdf" / (hashlib.sha1(url.encode("utf-8")).hexdigest() + ".pdf")
            if not _download(f, url, path, res):
                continue
            text = read_pdf(path).text
        if len(text) < MIN_CHARS:
            res.problems.append(f"The Crossref link {safe_url(url)} had no readable text")
        elif not title_in_text(title, text):
            res.problems.append(f"The Crossref link {safe_url(url)} gave a different paper (its title words are not in the "
                                f"first page), so it was not used")
        else:
            res.text, res.source, res.url = text, "pdf_crossref", url
            res.problems.append(f"Full text came from the free link Crossref lists: {safe_url(url)}")
            return res
    return res
