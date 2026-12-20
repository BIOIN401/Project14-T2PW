"""PMID to Paper plus text: id converter, Europe PMC full text, NCBI PMC full text (always on), PubMed record.

Copied and changed from (all at 7d6d9dce):
- src/t2pw/service/inputs.py:42-50 (PMID check), 157-195 (_idconv)
- src/t2pw/mapping/map_ids.py:282-330 (_europepmc_full_text). NCBI efetch db=pmc is always on: the
  T2PW_NCBI_FULLTEXT check at 309 and 314 is gone. A reply without <body> is not full text (F13).
- src/t2pw/mapping/map_ids.py:271-279 replaced: the itertext() flattening lost headings. section_text()
  keeps <title> as "## " lines and skips ref-list, ack, fn-group and similar back matter.
- src/t2pw/rag/acquire.py:532-568 (_parse_pubmed_article)
Empty full text is never cached as text (VIS-23): the fetcher caches the raw XML, not our verdict.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..lookup.http import FetchError, safe_url
from . import core, crossref, ncbi, oa_pdf

PUBLISHER_BLOCK = "The publisher of this article does not allow downloading of the full text in XML form"
PMID_RE = re.compile(r"^[1-9][0-9]{0,8}$")
IDCONV_URL = "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/"
IDCONV_NOT_FOUND = {"identifier not found in pmc", "invalid article id"}
EPMC_REST = "https://www.ebi.ac.uk/europepmc/webservices/rest/"
SKIP_TAGS = {"ref-list", "ack", "fn-group", "glossary", "app-group", "notes", "back", "table-wrap-foot",
             "supplementary-material", "inline-formula", "disp-formula", "xref", "object-id", "funding-group"}
BLOCK_TAGS = {"p", "title", "caption", "list-item", "td", "th", "label", "abstract", "sec", "fig", "table-wrap"}


@dataclass
class Fetched:
    pmid: str
    title: str = ""
    abstract: str = ""
    year: Optional[int] = None
    journal: str = ""
    authors: List[str] = field(default_factory=list)
    doi: str = ""
    pmcid: str = ""
    text: str = ""
    text_source: str = ""        # europepmc_fulltext | ncbi_pmc | (those two found through an OA location: *_unpaywall, *_openalex) | pdf_unpaywall | pdf_openalex | pdf_semanticscholar
    #                              | pdf_core | pdf_crossref | abstract_only | ""
    fetch_url: str = ""          # the PDF link the text came from (the paper's id stays the PMID)
    fetch_reason: str = ""       # why there is no full text: publisher_blocks | no_free_copy | server_down | ""
    problems: List[str] = field(default_factory=list)


def clean_pmid(raw: Any) -> Optional[str]:
    s = re.sub(r"(?i)^\s*(pmid:?)\s*", "", str(raw or "")).strip()
    return s if PMID_RE.match(s) else None


def idconv(f: Any, settings: Any, pmids: List[str]) -> Dict[str, str]:
    """PMID -> PMCID ('' when NCBI says there is none). A PMID missing from the answer is a failed lookup."""
    out: Dict[str, str] = {}
    for i in range(0, len(pmids), 100):
        chunk = pmids[i:i + 100]
        d = f.get_json(IDCONV_URL, ncbi.params(settings, {"ids": ",".join(chunk), "idtype": "pmid", "format": "json"}))
        if not isinstance(d, dict) or d.get("status") == "error" or not isinstance(d.get("records"), list):
            continue
        for rec in d["records"]:
            if not isinstance(rec, dict):
                continue
            pmid = str(rec.get("pmid") or rec.get("requested-id") or "")
            if pmid not in chunk:
                continue
            if rec.get("status") != "error":
                out[pmid] = str(rec.get("pmcid") or "")
            elif str(rec.get("errmsg") or "").strip().lower() in IDCONV_NOT_FOUND:
                out[pmid] = ""
    return out


def _norm_ws(s: str) -> str:
    return re.sub(r"[ \t\r\f\v]+", " ", s).strip()


def section_text(xml: str) -> str:
    """JATS XML to plain text. Section titles become "## Title" lines; back matter and references are skipped."""
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        xml = re.sub(r"<!DOCTYPE[^>]*>", "", xml)
        try:
            root = ET.fromstring(xml)
        except ET.ParseError:
            return ""
    body = root.find(".//body")
    if body is None:
        return ""
    lines: List[str] = []
    buf: List[str] = []

    def flush() -> None:
        t = _norm_ws("".join(buf))
        if t:
            lines.append(t)
        buf.clear()

    def tag(el: ET.Element) -> str:
        return el.tag.rsplit("}", 1)[-1] if isinstance(el.tag, str) else ""

    def walk(el: ET.Element, in_caption: bool = False) -> None:
        t = tag(el)
        if t in SKIP_TAGS:
            if el.tail:
                buf.append(el.tail)
            return
        if t == "title" and in_caption:  # a figure or table title is part of its caption, not a section
            buf.append(_norm_ws("".join(el.itertext())) + ". ")
        elif t == "title":
            flush()
            head = _norm_ws("".join(el.itertext()))
            if head:
                lines.append("## " + head)
        else:
            if t in BLOCK_TAGS:
                flush()
            if el.text:
                buf.append(el.text)
            for child in el:
                walk(child, in_caption or t == "caption")
            if t in BLOCK_TAGS:
                flush()
        if el.tail:
            buf.append(el.tail)

    walk(body)
    flush()
    out: List[str] = []
    for ln in lines:
        if ln.startswith("## ") and out:
            out.append("")
        out.append(ln)
    return "\n".join(out).strip()


def pubmed_record(f: Any, settings: Any, pmid: str) -> Dict[str, Any]:
    """Title, abstract, year and PMCID from efetch db=pubmed."""
    t = f.get_text(ncbi.EUTILS + "efetch.fcgi", ncbi.params(settings, {"db": "pubmed", "id": pmid, "retmode": "xml"}))
    if not t:
        return {}
    try:
        node = ET.fromstring(t).find(".//PubmedArticle")
    except ET.ParseError:
        return {}
    if node is None:
        return {}
    title = " ".join("".join(el.itertext()).strip() for el in node.findall(".//Article/ArticleTitle")).strip()
    parts = []
    for el in node.findall(".//Article/Abstract/AbstractText"):
        txt = "".join(el.itertext()).strip()
        label = (el.get("Label") or "").strip()
        parts.append(f"{label}: {txt}" if label and txt else txt)
    year_s = (node.findtext(".//Article/Journal/JournalIssue/PubDate/Year") or
              node.findtext(".//Article/Journal/JournalIssue/PubDate/MedlineDate") or "")
    m = re.search(r"(\d{4})", year_s)
    pmcid, doi = "", ""
    for aid in node.findall(".//PubmedData/ArticleIdList/ArticleId"):
        kind = (aid.get("IdType") or "").lower()
        if kind == "pmc" and aid.text:
            v = aid.text.strip()
            pmcid = v if v.upper().startswith("PMC") else f"PMC{v}"
        elif kind == "doi" and aid.text:
            doi = aid.text.strip()
    journal = (node.findtext(".//Article/Journal/ISOAbbreviation") or
               node.findtext(".//Article/Journal/Title") or "").strip()
    authors = []
    for a in node.findall(".//Article/AuthorList/Author"):
        last, ini = (a.findtext("LastName") or "").strip(), (a.findtext("Initials") or "").strip()
        coll = (a.findtext("CollectiveName") or "").strip()
        if last:
            authors.append(f"{last} {ini}".strip())
        elif coll:
            authors.append(coll)
    return {"title": title, "abstract": " ".join(p for p in parts if p), "year": int(m.group(1)) if m else None,
            "pmcid": pmcid, "doi": doi, "journal": journal, "authors": authors}


def full_text(f: Any, settings: Any, pmcid: str) -> tuple[str, str, List[str], str]:
    """(text, source, problems, why). Europe PMC fullTextXML first, then NCBI efetch db=pmc. Both always run when
    needed. ``why`` explains an empty text: publisher_blocks (NCBI says so), server_down (a request failed) or ""."""
    problems: List[str] = []
    down = False
    ident = pmcid if pmcid.upper().startswith("PMC") else f"PMC{pmcid}"
    try:
        xml = f.get_text(f"{EPMC_REST}{ident}/fullTextXML")
        text = section_text(xml) if xml else ""
        if text:
            return text, "europepmc_fulltext", problems, ""
        problems.append(f"Europe PMC had no full text body for {ident}")
    except FetchError as e:
        down = True
        problems.append(f"Europe PMC full text failed for {ident}: {e}")
    try:
        xml = f.get_text(ncbi.EUTILS + "efetch.fcgi", ncbi.params(settings, {"db": "pmc", "id": ident[3:]}))
        if xml and "<body" in xml:  # an abstract-only reply is not full text
            text = section_text(xml)
            if text:
                return text, "ncbi_pmc", problems, ""
        if xml and PUBLISHER_BLOCK in xml:
            problems.append(f"NCBI PMC says the publisher does not allow the full text of {ident} to be downloaded as XML")
            return "", "", problems, "publisher_blocks"
        problems.append(f"NCBI PMC had no full text body for {ident}")
    except FetchError as e:
        down = True
        problems.append(f"NCBI PMC full text failed for {ident}: {e}")
    return "", "", problems, "server_down" if down else ""


REASON_TEXT = {
    "publisher_blocks": "The publisher does not allow a program to download this paper, so give the PDF.",
    "no_free_copy": "No free full text was found (no PMC copy and no open-access PDF), so give the PDF.",
    "server_down": "A server did not answer, so the full text could not be checked. Run it again later.",
}


def fetch(f: Any, settings: Any, pmid: str) -> Fetched:
    """One PMID to text. Never screens by organism or keywords. Full text from Europe PMC, NCBI PMC, then a free PDF
    found by DOI (inputs/oa_pdf.py). ``fetch_reason`` says why there is no full text: publisher_blocks (the publisher
    or a PDF host refuses programs), no_free_copy (nothing free exists) or server_down (a request failed; only this
    one is worth a retry)."""
    out = Fetched(pmid=pmid)
    blocked = down = False
    try:
        rec = pubmed_record(f, settings, pmid)
    except FetchError as e:
        rec = {}
        down = True
        out.problems.append(f"PubMed record failed: {e}")
    out.title, out.abstract, out.year = rec.get("title", ""), rec.get("abstract", ""), rec.get("year")
    out.pmcid = rec.get("pmcid", "")
    out.journal, out.authors, out.doi = rec.get("journal", ""), rec.get("authors", []), rec.get("doi", "")
    if not out.pmcid:
        try:
            out.pmcid = idconv(f, settings, [pmid]).get(pmid, "")
        except FetchError as e:
            down = True
            out.problems.append(f"PMC id converter failed: {e}")
    if out.pmcid:
        out.text, out.text_source, probs, why = full_text(f, settings, out.pmcid)
        out.problems += probs
        blocked, down = why == "publisher_blocks", down or why == "server_down"
    else:
        out.problems.append("No PMC copy, so no full text")
    if not out.text and out.doi:
        pdf = oa_pdf.find(f, settings, out.doi, out.title, out.pmcid)
        out.problems += pdf.problems
        blocked, down = blocked or pdf.blocked, down or pdf.down
        if pdf.text:
            out.text, out.text_source, out.fetch_url = pdf.text, pdf.source, pdf.url
            out.problems.append(f"Full text read from the open-access copy at {safe_url(pdf.url)}")
    if not out.text and settings.core_api_key and (out.doi or out.title):  # CORE: one more source; no key = skipped
        hit = core.find(f, settings, out.doi, out.title, out.year, out.abstract)
        out.problems += hit.problems
        blocked, down = blocked or hit.blocked, down or hit.down
        if hit.text:
            out.text, out.text_source, out.fetch_url = hit.text, hit.source, hit.url
    if not out.text and out.doi:  # Crossref's free links: the last source
        hit = crossref.find(f, settings, out.doi, out.title)
        out.problems += hit.problems
        blocked, down = blocked or hit.blocked, down or hit.down
        if hit.text:
            out.text, out.text_source, out.fetch_url = hit.text, hit.source, hit.url
    if not out.text:
        out.fetch_reason = "publisher_blocks" if blocked else "server_down" if down else "no_free_copy"
        out.problems.append(REASON_TEXT[out.fetch_reason])
    if not out.text and (out.title or out.abstract):
        out.text = (f"## {out.title}\n\n" if out.title else "") + out.abstract
        out.text_source = "abstract_only"
    return out

