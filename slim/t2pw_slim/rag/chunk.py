"""Split paper text into windows of about 800 tokens (words x 1.3), on paragraph edges where it can.
# Replaces src/t2pw/rag/ingest.py chunk_paper 301-420 at 7d6d9dce (section-aware chunks for a vector store);
# slim keeps no store, so windows are made fresh per run.
"""
from __future__ import annotations

WINDOW_TOKENS = 800
OVERLAP_WORDS = 60


def words_for(tokens: int) -> int:
    return max(50, int(tokens / 1.3))


def windows(text: str, tokens: int = WINDOW_TOKENS) -> list[str]:
    size = words_for(tokens)
    pieces: list[list[str]] = []
    for para in text.split("\n"):
        w = para.split()
        pieces += [w[i:i + size] for i in range(0, len(w), size)]  # a very long paragraph is cut on words
    out: list[list[str]] = []
    cur: list[str] = []
    for p in pieces:
        if cur and len(cur) + len(p) > size:
            out.append(cur)
            cur = cur[-OVERLAP_WORDS:] if len(p) + OVERLAP_WORDS <= size else []
        cur = cur + p
    if cur:
        out.append(cur)
    return [" ".join(w) for w in out]
