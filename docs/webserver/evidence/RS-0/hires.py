"""High-res PNGs from the 36 SVGs: native SVG size, device scale 2. Run with the Playwright interpreter."""
import pathlib, re
from playwright.sync_api import sync_playwright
W = pathlib.Path("C:/t/draw1203/web"); O = pathlib.Path("C:/t/draw1203/png"); (O / "other-styles").mkdir(parents=True, exist_ok=True)
with sync_playwright() as p:
    b = p.chromium.launch()
    for svgp in sorted(W.glob("*/*.svg")):
        slug, st = svgp.parent.name, svgp.stem
        svg = svgp.read_text(encoding="utf-8")
        m = re.search(r'viewBox="[\d.\-]+ [\d.\-]+ ([\d.]+) ([\d.]+)"', svg)
        w, h = (int(float(m.group(1))) + 2, int(float(m.group(2))) + 2) if m else (1600, 1000)
        pg = b.new_page(viewport={"width": w, "height": h}, device_scale_factor=2)
        pg.set_content("<!doctype html><body style='margin:0;background:#fff'><style>svg{width:%dpx!important;height:auto!important;max-width:none!important;display:block}</style>%s</body>" % (w - 2, svg))
        out = (O / f"{slug}.png") if st == "auto" else (O / "other-styles" / f"{slug}_{st}.png")
        pg.locator("svg").first.screenshot(path=str(out))
        pg.close()
        print(out.name, w - 2, "x", h - 2)
    b.close()
