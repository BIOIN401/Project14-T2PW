"""W12: the result page and the PathBank fallback page serve the diagram as SVG when there is one, PNG otherwise,
and offer both as downloads. Old jobs (PNG only) are unchanged. The SVG is served with its own type, nosniff and a
sandboxing CSP that allows only the data: art inside it (no script, no network)."""
from __future__ import annotations

from test_web_app import PNG, Site, site  # noqa: F401  (fixture)
from test_web_smart_search import Site as SearchSite, index  # noqa: F401  (fixture)
from t2pw.service.pathway import PathwayResult
from t2pw.web.jobs import result_to_dict

SVG = (b'<?xml version="1.0"?><svg xmlns="http://www.w3.org/2000/svg" width="10px" height="10px">'
       b'<path d="M0 0L5 5" style="fill:#000"/></svg>')


def _finished(site, files, image="pathway.png"):
    sid = site.new_job()
    st = site.store()
    item = st.claim_next(3600)
    for rel, data in files.items():
        p = site.work / f"item-{item['id']}" / "attempt-1" / "out" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    d = result_to_dict(PathwayResult(status="pass"))
    d.update(release_status={"status": "release_ready"}, pwml_path=site.out(item["id"], "pathway.pwml"),
             image_path=site.out(item["id"], image))
    st.finish(item["id"], 1, d, 0)
    st.close()
    return sid


def test_result_page_shows_svg_and_offers_both_downloads(site):
    sid = _finished(site, {"pathway.pwml": b"<pwml/>", "pathway.png": PNG, "pathway.svg": SVG})
    html = site.client.get(f"/job/{sid}/0").text
    assert f'<img class="figure__img viewer__img" src="/job/{sid}/0/file/svg"' in html
    assert f'href="/job/{sid}/0/file/svg" download="pathway.svg"' in html
    assert f'href="/job/{sid}/0/file/image" download="pathway.png"' in html
    r = site.client.get(f"/job/{sid}/0/file/svg")
    assert r.status_code == 200 and r.content == SVG
    assert r.headers["content-type"].startswith("image/svg+xml") and r.headers["x-content-type-options"] == "nosniff"
    csp = r.headers["content-security-policy"]
    assert csp.startswith("sandbox") and "default-src 'none'" in csp and "img-src data:" in csp and "script-src" not in csp
    assert site.client.get(f"/job/{sid}/0/file/image").headers["content-type"] == "image/png"  # the PNG URL is unchanged


def test_old_job_with_png_only_is_unchanged(site):
    sid = _finished(site, {"pathway.pwml": b"<pwml/>", "pathway.png": PNG})
    html = site.client.get(f"/job/{sid}/0").text
    assert f'src="/job/{sid}/0/file/image"' in html and "/file/svg" not in html and "(SVG)" not in html
    assert f'href="/job/{sid}/0/file/image" download="pathway.png"' in html
    assert site.client.get(f"/job/{sid}/0/file/svg").status_code == 404


def test_empty_svg_counts_as_absent(site):
    sid = _finished(site, {"pathway.pwml": b"<pwml/>", "pathway.png": PNG, "pathway.svg": b""})
    assert "/file/svg" not in site.client.get(f"/job/{sid}/0").text


def test_svg_is_found_only_beside_the_items_own_png(site):
    sid = _finished(site, {"pathway.pwml": b"<pwml/>", "pathway.png": PNG})
    (site.tmp / "pathway.svg").write_bytes(SVG)  # outside every item dir
    assert site.client.get(f"/job/{sid}/0/file/svg").status_code == 404
    assert site.client.get(f"/job/{sid}/0/file/svg/..%2f..%2fpathway.svg").status_code == 404


def test_fallback_pathbank_page_uses_svg_route_and_redirects_to_png_when_it_cannot(tmp_path, index, monkeypatch):
    import t2pw.render.pathbank as render

    monkeypatch.setattr(render, "render_pwml", lambda p, fmt="png", **k: SVG if fmt == "svg" else PNG)
    s = SearchSite(tmp_path, index)
    page = s.client.get("/pathbank/PW002048").text
    assert 'src="/pathbank/PW002048/diagram.svg"' in page
    assert 'href="/pathbank/PW002048/diagram" download="PW002048.png"' in page
    r = s.client.get("/pathbank/PW002048/diagram.svg")
    assert r.status_code == 200 and r.content == SVG and r.headers["content-type"].startswith("image/svg+xml")
    assert "img-src data:" in r.headers["content-security-policy"] and r.headers["x-content-type-options"] == "nosniff"
    assert s.client.get("/pathbank/PW002048/diagram").content == PNG  # old URL, old behaviour
    # too big: an empty marker is cached and the visitor is sent to the PNG
    cache = tmp_path / "work" / "pathbank_render" / "PW002048.svg"
    cache.unlink()
    monkeypatch.setattr(render, "SVG_MAX_BYTES", 5)
    r = s.client.get("/pathbank/PW002048/diagram.svg")
    assert r.status_code == 302 and r.headers["location"] == "/pathbank/PW002048/diagram"
    assert cache.stat().st_size == 0
    # a render error is a redirect too (never a 500) and leaves no file
    cache.unlink()

    def boom(*a, **k):
        raise ValueError("no extent")

    monkeypatch.setattr(render, "render_pwml", boom)
    assert s.client.get("/pathbank/PW002048/diagram.svg").status_code == 302
    assert not cache.exists()


def test_mirror_svg_pathways_and_unknown_ids_have_no_fallback_svg(tmp_path, index):
    s = SearchSite(tmp_path, index)
    for pw in ("PW000779", "PW999999", "PW000001"):  # has PathBank's SVG / unknown / no PWML
        assert s.client.get(f"/pathbank/{pw}/diagram.svg").status_code == 404, pw
    assert 'src="/pathbank/PW000779/diagram"' in s.client.get("/pathbank/PW000779").text
