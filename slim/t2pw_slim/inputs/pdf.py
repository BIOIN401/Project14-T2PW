"""PDF and text-file input.

Trimmed from src/t2pw/extraction/pdf_parser.py:46-298, 349-468 at 7d6d9dce and
src/t2pw/service/inputs.py:309-356 (.txt passthrough, %PDF- check).
Order: pdfplumber, then pypdf, then OCR (pdftoppm + pytesseract) for pages with no text.
OCR is optional: when Tesseract is missing the page is skipped with a note, never a crash.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from ..model import clean

# from src/t2pw/extraction/pdf_parser.py:45-61 at 7d6d9dce
SECTION_HEADER = re.compile(
    r"^\s*(?:\d[\d.]*\.?\s+)?("
    r"abstract|introduction|background|"
    r"materials?\s+and\s+methods?|methods?\s+and\s+materials?|"
    r"experimental\s+procedures?|methods?|"
    r"results?(?:\s+and\s+discussion)?|"
    r"discussion(?:\s+and\s+conclusions?)?|"
    r"conclusions?|summary|"
    r"acknowledgements?|acknowledgments?|"
    r"references?|bibliography|"
    r"supplementary(?:\s+\w+)*|supporting\s+information"
    r")\s*$",
    re.IGNORECASE,
)
SKIP_SECTIONS = {"references", "reference", "bibliography", "acknowledgements", "acknowledgments",
                 "acknowledgement", "acknowledgment"}
MAX_CHARS_PER_PAGE = 8000


@dataclass
class PdfText:
    name: str
    text: str = ""
    title: str = ""
    source: str = "pdf"  # "pdf" | "pasted"
    problems: list[str] = field(default_factory=list)


def _pages_pdfplumber(path: Path) -> tuple[list[str], str]:
    import pdfplumber  # optional
    pages, title = [], ""
    with pdfplumber.open(str(path)) as pdf:
        meta = pdf.metadata or {}
        title = str(meta.get("Title") or meta.get("title") or "").strip()
        for page in pdf.pages:
            pages.append((page.extract_text(x_tolerance=3, y_tolerance=3) or "")[:MAX_CHARS_PER_PAGE])
    return pages, title


def _pages_pypdf(path: Path) -> tuple[list[str], str]:
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    title = ""
    try:
        title = str((reader.metadata or {}).get("/Title") or "").strip()
    except Exception:
        title = ""
    return [(p.extract_text() or "")[:MAX_CHARS_PER_PAGE] for p in reader.pages], title


def _is_mostly_empty(text: str) -> bool:
    # from src/t2pw/extraction/pdf_parser.py _is_mostly_empty: fewer than 50 letters on the page
    return sum(ch.isalpha() for ch in text) < 50


def _ocr_page(path: Path, page_no: int) -> str | None:
    """OCR one page. Returns None when pdftoppm or Tesseract is not installed."""
    if not shutil.which("pdftoppm"):
        return None
    try:
        import pytesseract  # optional
        from PIL import Image
    except Exception:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        stem = Path(tmp) / "pg"
        try:
            subprocess.run(["pdftoppm", "-r", "300", "-f", str(page_no), "-l", str(page_no), "-png",
                            str(path), str(stem)], capture_output=True, timeout=120, check=True)
            pngs = sorted(Path(tmp).glob("pg*.png"))
            if not pngs:
                return None
            return pytesseract.image_to_string(Image.open(pngs[0]))[:MAX_CHARS_PER_PAGE]
        except Exception:
            return None


def _sections(text: str) -> str:
    """Mark section headings as '## Title' and drop reference and acknowledgement sections."""
    out: list[str] = []
    skipping = False
    for line in text.splitlines():
        m = SECTION_HEADER.match(line)
        if m:
            head = m.group(1).strip()
            skipping = head.lower() in SKIP_SECTIONS
            if not skipping:
                out.append(f"\n## {head[:1].upper()}{head[1:].lower()}")
            continue
        if not skipping:
            out.append(line)
    return "\n".join(out).strip()


def _join(pages: list[str]) -> str:
    # from src/t2pw/extraction/pdf_parser.py _join_page_texts: fix hyphen breaks across lines
    text = "\n".join(pages)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return re.sub(r"\n{3,}", "\n\n", text)


def read_pdf(path: str | Path) -> PdfText:
    p = Path(path)
    out = PdfText(name=p.name)
    if not p.is_file():
        out.problems.append(f"file not found: {p}")
        return out
    head = p.read_bytes()[:5]
    if head != b"%PDF-":  # a .txt, .md or any non-PDF file is read as pasted text
        out.text = p.read_text(encoding="utf-8", errors="replace")
        out.source = "pasted"
        out.title = p.stem
        return out
    pages: list[str] = []
    try:
        pages, out.title = _pages_pdfplumber(p)
    except ImportError:
        pass
    except Exception as e:  # a broken PDF in pdfplumber may still read in pypdf
        out.problems.append(f"pdfplumber failed: {e.__class__.__name__}")
    if not pages or all(_is_mostly_empty(x) for x in pages):
        try:
            pages, title = _pages_pypdf(p)
            out.title = out.title or title
        except Exception as e:
            out.problems.append(f"pypdf failed: {e.__class__.__name__}")
    ocr_missing = False
    for i, page in enumerate(pages):
        if _is_mostly_empty(page):
            got = _ocr_page(p, i + 1)
            if got is None:
                ocr_missing = True
            else:
                pages[i] = got
    if ocr_missing:
        out.problems.append("some pages had no text and OCR (pdftoppm + Tesseract) is not installed")
    bad = sum(len(clean(x)) != len(x) for x in pages)
    if bad:
        pages = [clean(x, "\ufffd") for x in pages]
        out.problems.append(f"{bad} page(s) had control characters (a PDF font's own code for a letter such as gamma); each is "
                            "replaced by U+FFFD, not guessed")
    out.text = _sections(_join(pages))
    if not out.title:
        out.title = p.stem
    return out


def tie_pdfs(paths: list[str], pmids: list[str]) -> tuple[dict[str, str], list[str], list[str]]:
    """Split --pdf values into {pmid: path} and the rest. A PDF is tied by ``PMID=path`` or by a file stem that is a
    requested PMID (22303266.pdf). Anything else stays its own paper, including a second PDF for a PMID that is
    already tied (the third value says which)."""
    from .pubmed import clean_pmid
    tied: dict[str, str] = {}
    loose: list[str] = []
    dups: list[str] = []
    for raw in paths:
        left, eq, right = raw.partition("=")
        key = clean_pmid(left) if eq and right else None
        path = right
        if not key and clean_pmid(Path(raw).stem) in pmids:
            key, path = clean_pmid(Path(raw).stem), raw
        if key and key in tied:
            dups.append(f"A second PDF was given for PMID {key} ({path}); it is read as its own paper.")
            loose.append(path)
        elif key:
            tied[key] = path
        else:
            loose.append(raw)
    return tied, loose, dups
