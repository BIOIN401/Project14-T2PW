"""VIS-23: a failed full-text download is never cached (PO ruling 2026-12-01)."""
from __future__ import annotations

import json

from t2pw.rag import acquire
from t2pw.rag.acquire import CandidatePaper, fetch_full_text


def _cand() -> CandidatePaper:
    return CandidatePaper(id="PMC123456", source="europepmc", title="t")


def _files(tmp_path):
    d = tmp_path / "fulltext"
    return list(d.glob("*.json")) if d.exists() else []


def _patch(monkeypatch, results):
    calls = []

    def fake(http, item):
        calls.append(item)
        r = results.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(acquire, "_europepmc_full_text", fake)
    return calls


def test_vis23_failed_fetch_writes_no_cache(tmp_path, monkeypatch):
    _patch(monkeypatch, ["", RuntimeError("down"), "   "])
    for _ in range(3):
        assert fetch_full_text(_cand(), client=object(), cache_dir=tmp_path).strip() == ""
    assert _files(tmp_path) == []


def test_vis23_empty_cache_entry_is_a_miss(tmp_path, monkeypatch):
    _patch(monkeypatch, ["real text"])
    assert fetch_full_text(_cand(), client=object(), cache_dir=tmp_path) == "real text"
    (f,) = _files(tmp_path)
    f.write_text(json.dumps({"id": "x", "source": "s", "full_text": ""}), encoding="utf-8")
    calls = _patch(monkeypatch, ["fresh"])
    assert fetch_full_text(_cand(), client=object(), cache_dir=tmp_path) == "fresh"
    assert len(calls) == 1


def test_vis23_nonempty_entry_served_without_fetch(tmp_path, monkeypatch):
    _patch(monkeypatch, ["cached body"])
    fetch_full_text(_cand(), client=object(), cache_dir=tmp_path)
    calls = _patch(monkeypatch, [])
    assert fetch_full_text(_cand(), client=object(), cache_dir=tmp_path) == "cached body"
    assert calls == []


def test_vis23_successful_fetch_is_cached(tmp_path, monkeypatch):
    _patch(monkeypatch, ["body"])
    fetch_full_text(_cand(), client=object(), cache_dir=tmp_path)
    (f,) = _files(tmp_path)
    assert json.loads(f.read_text(encoding="utf-8"))["full_text"] == "body"
