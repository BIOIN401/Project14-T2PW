"""Embeddings from an OpenAI-style /embeddings endpoint (LM Studio by default). No fake vectors.
# The old src/t2pw/rag/embed.py:46 and :157-165 fell back to a lexical hash vector on any error, so a down server
# looked like a working one. Here a failure raises RagError and the run stops with the server's address.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Callable, Optional


class RagError(Exception):
    pass


Post = Callable[[str, dict], dict]


def _post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 - local embedding server only
        return json.loads(r.read().decode("utf-8"))


def embed(texts: list[str], settings: Any, post: Optional[Post] = None, batch: int = 32) -> list[list[float]]:
    base = settings.rag_embedding_base_url.rstrip("/")
    url = f"{base}/embeddings"
    post = post or _post
    out: list[list[float]] = []
    for i in range(0, len(texts), batch):
        part = texts[i:i + batch]
        try:
            d = post(url, {"model": settings.rag_embedding_model, "input": part})
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise RagError(f"RAG is on but the embedding server at {base} did not answer ({type(e).__name__})") from e
        rows = sorted((d or {}).get("data") or [], key=lambda r: r.get("index", 0))
        if len(rows) != len(part) or not all(isinstance(r.get("embedding"), list) and r["embedding"] for r in rows):
            raise RagError(f"RAG is on but the embedding server at {base} returned {len(rows)} vectors for {len(part)} texts")
        out += [[float(x) for x in r["embedding"]] for r in rows]
    return out
