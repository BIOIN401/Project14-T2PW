"""FU-1 (VIS-6 review F3): the ``pathway.png.pathbank`` marker through ``run_pathway`` (pipeline mocked)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from t2pw.service import driver_bridge, pathway
from t2pw.service.pathway import PATHBANK_MARKER, PathwayRequest, PathwayResult


@pytest.fixture
def run(monkeypatch, tmp_path):
    def go(pb_png, graph_png=b"DRAFT", touch_raises=False):
        outcome = SimpleNamespace(artifacts={}, message="", detail="", warnings=[], status="pass", stage="done", seconds=0.0)
        monkeypatch.setattr(driver_bridge, "_unsupported", lambda r: None)
        monkeypatch.setattr(driver_bridge, "_paper", lambda r: (object(), None))
        monkeypatch.setattr(driver_bridge, "_to_result", lambda o, d: PathwayResult())
        monkeypatch.setattr(pathway, "run_paper", lambda p, r, d: (outcome, {"refinement_graph_bytes": graph_png}))
        monkeypatch.setattr(pathway, "_pathbank_png", lambda pwml, deadline=None: pb_png)
        if touch_raises:
            monkeypatch.setattr(Path, "touch", lambda self, *a, **k: (_ for _ in ()).throw(OSError("disk")))
        return pathway.run_pathway(PathwayRequest(texts=("x",), out_dir=tmp_path))
    return go, tmp_path


def test_marker_written_on_pathbank_render(run):
    go, d = run
    res = go(b"PBPNG")
    assert (d / PATHBANK_MARKER).is_file() and (d / "pathway.png").read_bytes() == b"PBPNG" and res.image_path


def test_no_marker_when_pathbank_render_absent(run):
    go, d = run
    res = go(None)
    assert not (d / PATHBANK_MARKER).exists() and (d / "pathway.png").read_bytes() == b"DRAFT" and res.image_path


def test_stale_marker_removed_when_draft_image_replaces_it(run):
    go, d = run
    go(b"PBPNG")
    go(None)
    assert not (d / PATHBANK_MARKER).exists()


def test_touch_oserror_keeps_image_without_marker(run):
    """FU-2 (Q-FU1-1): a failed marker write keeps the PNG and image_path, adds no warning, leaves no marker."""
    go, d = run
    res = go(b"PBPNG", touch_raises=True)
    assert (d / "pathway.png").read_bytes() == b"PBPNG" and res.image_path == d / "pathway.png"
    assert not (d / PATHBANK_MARKER).exists()
    assert "the pathway diagram could not be written" not in res.warnings
