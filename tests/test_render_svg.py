"""W12: the PathBank-style render as SVG. Text is glyph outlines (same layout for every visitor), the file is
self-contained (art and structures as data: URIs), sized in px like the PNG, and no compound name is ever written
into it as text, so a crafted name cannot inject markup. Plus the service's size cap and stale-file handling."""
from __future__ import annotations

import io
import logging
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image

from test_render_pathbank import MINI, mini, no_network  # noqa: F401  (fixtures)
from t2pw.render import pathbank
from t2pw.service import pathway

HOSTILE = '</text><script>alert(1)</script><image href="http://evil.example/x.png"/>"&\''


def _hostile_pwml(tmp_path: Path) -> Path:
    p = tmp_path / "hostile.pwml"
    text = MINI.replace("L-Alanine &amp; $x$", escape(HOSTILE)).replace(
        "<name>Adenosine triphosphate</name><short-name>ATP</short-name>",
        f"<name>{escape(HOSTILE)}</name><short-name>{escape(HOSTILE)}</short-name>")
    assert text != MINI
    p.write_text(text, encoding="utf-8")
    return p


def test_svg_is_outlined_px_sized_and_self_contained(mini):
    svg = pathbank.render_pwml(mini, "svg").decode("utf-8")
    root = ET.fromstring(svg)  # well-formed XML
    assert "<text" not in svg  # glyph outlines, not <text> in the visitor's font
    assert re.match(r"^[\d.]+px$", root.get("width")) and re.match(r"^[\d.]+px$", root.get("height"))
    png = Image.open(io.BytesIO(pathbank.render_pwml(mini, "png")))
    assert abs(float(root.get("width")[:-2]) / png.width - 1) < 0.01
    assert abs(float(root.get("height")[:-2]) / png.height - 1) < 0.01
    hrefs = re.findall(r'href="([^"]*)"', svg)
    assert any(x.lstrip().startswith("data:") for x in hrefs)  # the mitochondrion art is embedded
    assert all(x.lstrip().startswith(("data:", "#")) for x in hrefs)  # glyph <use> refs are in-file; nothing is fetched
    assert "<!--" not in svg  # matplotlib's per-label comments (they carry the name text) are removed


def test_hostile_names_cannot_reach_the_svg(tmp_path, no_network):  # noqa: F811
    s = pathbank.render_pwml(_hostile_pwml(tmp_path), "svg").decode("utf-8")
    root = ET.fromstring(s)
    tags = {e.tag.rsplit("}", 1)[-1] for e in root.iter()}
    assert not tags & {"script", "text", "foreignObject", "a", "iframe"}
    assert "alert" not in s and "evil.example" not in s and "<script" not in s
    assert all(x.startswith(("data:", "#")) for x in re.findall(r'href="([^"]*)"', s))


def test_too_big_svg_falls_back_to_the_png(mini, monkeypatch, caplog):
    assert pathway._pathbank_svg(mini).startswith(b"<?xml")
    monkeypatch.setattr(pathbank, "SVG_MAX_BYTES", 100)
    with caplog.at_level(logging.WARNING):
        assert pathway._pathbank_svg(mini) is None
    assert "cap 100" in caplog.text


def test_svg_failures_are_never_fatal(tmp_path):
    assert pathway._pathbank_svg(None) is None and pathway._pathbank_svg(tmp_path / "missing.pwml") is None
    assert pathway._pathbank_svg(tmp_path / "x.pwml", time.time() - 1) is None  # past the deadline
    target = tmp_path / pathway.IMAGE_SVG_NAME
    target.write_bytes(b"stale")
    pathway._write_svg(target, None)
    assert not target.exists()  # a stale SVG from an earlier attempt is removed
    pathway._write_svg(target, b"<svg/>")
    assert target.read_bytes() == b"<svg/>"


def test_structure_picture_is_embedded_in_the_svg(tmp_path, no_network, monkeypatch):  # noqa: F811
    from test_render_structures import ONE, _png
    from t2pw.render import structures

    monkeypatch.setattr(structures, "download", lambda cid: _png(60, 40, ink=(255, 0, 0)))
    p = tmp_path / "one.pwml"
    p.write_text(ONE, encoding="utf-8")
    svg = pathbank.render_pwml(p, "svg", structure_budget_s=5).decode("utf-8")
    assert svg.count("<image") == 1 and 'href="data:image/png;base64,' in svg  # the PubChem picture, inside the file
