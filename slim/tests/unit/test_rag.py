"""RAG: long papers narrowed by embeddings; a down server stops the run."""
import urllib.error

import pytest
from sample import settings

from t2pw_slim.rag.chunk import windows
from t2pw_slim.rag.retrieve import RagError, narrow


def test_windows_cover_text():
    text = "\n".join(f"para {i} " + "word " * 300 for i in range(10))
    w = windows(text)
    assert len(w) >= 4 and all(len(x.split()) <= 640 for x in w)
    assert "para 0" in w[0] and "para 9" in w[-1]


def test_short_papers_pass_and_long_are_narrowed(tmp_path):
    s = settings(tmp_path, SLIM_CHUNK_WORDS=500, SLIM_RAG="on")
    long_text = "\n".join(("enzyme step " if i == 3 else "filler text ") * 400 + f" p{i}" for i in range(8))

    def post(url, body):
        def vec(t):
            return [1.0, 0.0] if ("enzyme" in t or "enzymatic" in t or "which enzyme" in t) else [0.0, 1.0]
        return {"data": [{"index": i, "embedding": vec(t)} for i, t in enumerate(body["input"])]}
    out = narrow([("PMID:1", "t", "short text"), ("PMID:2", "t", long_text)], s, "x", post=post)
    assert out[0][2] == "short text"
    assert "enzyme step" in out[1][2] and len(out[1][2]) < len(long_text)


def test_down_server_stops(tmp_path):
    s = settings(tmp_path, SLIM_CHUNK_WORDS=50, SLIM_RAG="on")

    def post(url, body):
        raise urllib.error.URLError("refused")
    with pytest.raises(RagError, match="did not answer"):
        narrow([("PMID:1", "t", "word " * 400)], s, "x", post=post)
