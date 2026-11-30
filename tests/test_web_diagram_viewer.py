"""W11: the diagram viewer markup and its static assets. The behaviour (zoom, pan, keys) is checked live; see
docs/webserver/evidence/W11/. Here: the macro renders on every page that shows a diagram, keeps the plain image
and the "open original" link (the no-JS fallback), and ships script and styles from 'self' (the CSP has no inline code)."""
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

WEB = Path(__file__).resolve().parents[1] / "src" / "t2pw" / "web"


def _viewer(src="/x.svg", alt="A pathway"):
    env = Environment(loader=FileSystemLoader(str(WEB / "templates")), autoescape=True)
    return env.from_string('{% import "macros/components.html" as c %}{{ c.viewer(src, alt, caption="Cap.") }}').render(src=src, alt=alt)


def test_viewer_markup_has_fallback_and_labelled_controls():
    h = _viewer()
    assert 'data-viewer' in h and '<img class="figure__img viewer__img" src="/x.svg" alt="A pathway">' in h
    assert '<a href="/x.svg" target="_blank" rel="noopener">Open original</a>' in h
    for act in ("in", "out", "fit", "one", "full"):
        assert f'data-act="{act}"' in h
    assert 'aria-label="Zoom in"' in h and 'aria-label="Zoom out"' in h
    assert 'class="viewer__bar" role="toolbar"' in h and " hidden>" in h      # shown by the script only
    assert 'tabindex="0"' in h                                               # keyboard focus for +/-/0/arrows
    assert " style=" not in h and "<script" not in h                         # CSP: no inline style or script


def test_viewer_escapes_alt():
    assert "&lt;b&gt;" in _viewer(alt="<b>x</b>")


def test_pages_use_the_viewer_and_load_the_script():
    for name in ("pathbank.html", "result.html", "_vision_panel.html"):
        t = (WEB / "templates" / name).read_text(encoding="utf-8")
        assert "c.viewer(" in t and "c.figure(" not in t, name
    assert "/static/js/viewer.js" in (WEB / "templates" / "layout.html").read_text(encoding="utf-8")
    assert (WEB / "static" / "js" / "viewer.js").is_file()
    css = (WEB / "static" / "css" / "pages.css").read_text(encoding="utf-8")
    assert ".viewer--on .viewer__port" in css and ".viewer__port:focus-visible" in css
