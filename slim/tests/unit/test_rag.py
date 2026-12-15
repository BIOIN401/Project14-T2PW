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


def test_user_given_paper_is_never_narrowed(tmp_path):
    # Fix 1: ascorbate (13,258 words) lost its L-galactose route to narrow(). A paper the user gave passes whole.
    s = settings(tmp_path, SLIM_RAG="on")  # default limit 12,000 words
    long_text = "\n".join(f"section {i} " + "galactose " * 600 for i in range(22))  # about 13,200 words
    assert len(long_text.split()) > 13000

    def post(url, body):
        raise AssertionError("a user-given paper must not be embedded")
    out = narrow([("PMID:38300237", "t", long_text)], s, "ascorbate", post=post, whole={"PMID:38300237"})
    assert out == [("PMID:38300237", "t", long_text)]


def _pw(found_by):
    from t2pw_slim.model import Paper, Pathway
    pw = Pathway(name="x", organism="y")
    pw.papers.append(Paper(id="PMID:1", title="t", found_by=found_by))
    return pw


def test_stage_rag_keeps_user_papers_whole(tmp_path, monkeypatch):
    import t2pw_slim.rag.retrieve as retrieve
    from t2pw_slim.run import stage_rag

    def no_embed(*a, **k):
        raise AssertionError("a user-given paper must not be embedded")
    monkeypatch.setattr(retrieve, "embed", no_embed)
    s = settings(tmp_path, SLIM_CHUNK_WORDS=50, SLIM_RAG="on")
    text = "word " * 400
    assert stage_rag(_pw("user"), [("PMID:1", "t", text)], s) == [("PMID:1", "t", text)]


def test_stage_rag_still_narrows_search_papers(tmp_path, monkeypatch):
    import t2pw_slim.rag.retrieve as retrieve
    from t2pw_slim.run import stage_rag

    def fake_embed(texts, settings, post=None):
        return [[1.0, 0.0] if ("enzyme" in t or "enzymatic" in t) else [0.0, 1.0] for t in texts]
    monkeypatch.setattr(retrieve, "embed", fake_embed)
    s = settings(tmp_path, SLIM_CHUNK_WORDS=500, SLIM_RAG="on")
    text = "\n".join(("enzyme step " if i == 3 else "filler text ") * 400 + f" p{i}" for i in range(8))
    out = stage_rag(_pw("search"), [("PMID:1", "t", text)], s)
    assert "enzyme step" in out[0][2] and len(out[0][2]) < len(text)
