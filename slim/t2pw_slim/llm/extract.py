"""Extraction: one LLM call per paper, or per chunk for long papers. No second inference stage."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .client import LLM, LLMError
from .schema import Extraction, fill, load_prompt, parse_extraction

OVERLAP_WORDS = 800


@dataclass
class ExtractResult:
    extraction: Extraction = field(default_factory=Extraction)
    problems: list[str] = field(default_factory=list)   # warn notes (paper id prefixed)
    chunks: int = 0
    empty_chunks: int = 0
    providers: list[str] = field(default_factory=list)


def chunk_text(text: str, chunk_words: int, overlap: int = OVERLAP_WORDS) -> list[str]:
    """Split at '## ' section breaks where possible; a chunk is at most chunk_words words."""
    words = text.split()
    if len(words) <= chunk_words:
        return [text]
    sections = re.split(r"(?m)(?=^## )", text)
    chunks: list[str] = []
    cur: list[str] = []
    for sec in sections:
        sw = sec.split()
        if len(sw) > chunk_words:  # one huge section: cut it in windows
            if cur:
                chunks.append(" ".join(cur))
                cur = []
            step = max(1, chunk_words - overlap)
            for i in range(0, len(sw), step):
                chunks.append(" ".join(sw[i:i + chunk_words]))
                if i + chunk_words >= len(sw):
                    break
            continue
        if len(cur) + len(sw) > chunk_words and cur:
            chunks.append(" ".join(cur))
            cur = cur[-overlap:] if overlap else []
        cur += sw
    if cur:
        chunks.append(" ".join(cur))
    return [c for c in chunks if c.strip()]


def extract_papers(llm: LLM, papers: list[tuple[str, str, str]], pathway: str, organism: str,
                   chunk_words: int, llm_dir: Optional[Path] = None, fresh: bool = False) -> ExtractResult:
    """papers: (paper_id, title, text). Raw replies go to llm_dir/<paper>_<chunk>.json."""
    version, template = load_prompt("extract")
    system = fill(template, pathway=pathway or "(unnamed)", organism=organism)
    res = ExtractResult()
    for pid, title, text in papers:
        pieces = chunk_text(text, chunk_words)
        for ci, piece in enumerate(pieces, start=1):
            res.chunks += 1
            user = (f"Paper {pid}" + (f": {title}" if title else "") +
                    (f" (part {ci} of {len(pieces)})" if len(pieces) > 1 else "") + "\n\n" + piece)
            try:
                rep = llm.ask_json(system, user, version, require="steps", fresh=fresh)
            except LLMError as e:
                res.problems.append(f"{pid} part {ci}: the LLM call failed: {e}")
                res.empty_chunks += 1
                continue
            if rep.provider:
                res.providers.append(rep.provider)
            for p in rep.problems:
                res.problems.append(f"{pid} part {ci}: {p}")
            if llm_dir is not None:
                llm_dir.mkdir(parents=True, exist_ok=True)
                safe = re.sub(r"[^A-Za-z0-9._-]+", "_", pid)
                (llm_dir / f"{safe}_{ci}.json").write_text(json.dumps(
                    {"paper": pid, "chunk": ci, "provider": rep.provider, "model": rep.model, "cached": rep.cached,
                     "tries": rep.tries, "problems": rep.problems, "raw": rep.raw}, indent=2, ensure_ascii=False),
                    encoding="utf-8")
            ex = parse_extraction(rep.data)
            for d in ex.dropped:
                res.problems.append(f"{pid} part {ci}: one step was dropped because it was malformed: {d}")
            if not ex.steps:
                res.empty_chunks += 1
                res.problems.append(f"{pid} part {ci}: no steps found in this part")
            for st in ex.steps:
                st.paper, st.chunk = pid, ci
            for rg in ex.regulations:
                rg.paper = pid
            res.extraction.steps += ex.steps
            res.extraction.regulations += ex.regulations
            res.extraction.synonyms += ex.synonyms
            if ex.organism_in_text and not res.extraction.organism_in_text:
                res.extraction.organism_in_text = ex.organism_in_text
    return res


def as_dict(ex: Extraction) -> dict[str, Any]:
    from dataclasses import asdict
    return asdict(ex)
