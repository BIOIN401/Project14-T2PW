"""Keep the windows of long papers that are closest to pathway questions. Short papers pass whole.

On when SLIM_RAG=on. If the embedding server does not answer, the run stops with
"RAG is on but the embedding server at <url> did not answer"; there is no silent fallback to the whole text.
# Replaces src/t2pw/rag/retrieve.py and service/rag_orchestration.py:506-534 at 7d6d9dce (a second extraction
# path that fell back silently when synthesis failed).
"""
from __future__ import annotations

import math
from typing import Any, Optional

from .chunk import windows
from .embed import Post, RagError, embed

__all__ = ["RagError", "narrow", "queries"]
TOP_PER_QUERY = 4


def queries(name: str) -> list[str]:
    return [f"enzymatic steps of {name}", f"{name}: which enzyme converts which compound into which product",
            f"{name} transport between compartments", f"{name} regulation, activation and inhibition"]


def _cos(a: list[float], b: list[float]) -> float:
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


def narrow(papers: list[tuple[str, str, str]], settings: Any, name: str, post: Optional[Post] = None,
           ) -> list[tuple[str, str, str]]:
    limit = int(getattr(settings, "chunk_words", 12000))
    out = []
    qv: Optional[list[list[float]]] = None
    for pid, title, text in papers:
        if len(text.split()) <= limit:
            out.append((pid, title, text))
            continue
        wins = windows(text)
        if qv is None:
            qv = embed(queries(name or title), settings, post)
        wv = embed(wins, settings, post)
        keep: set[int] = set()
        for q in qv:
            ranked = sorted(range(len(wins)), key=lambda i: -_cos(q, wv[i]))
            keep.update(ranked[:TOP_PER_QUERY])
        picked = [wins[i] for i in sorted(keep)]  # paper order, so steps stay in sequence
        out.append((pid, title, "\n\n".join(picked)))
    if not out:
        raise RagError("RAG is on but no paper text was given")
    return out
