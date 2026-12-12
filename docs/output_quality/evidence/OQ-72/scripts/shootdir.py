# shootdir.py <dir> [scale] : every *.svg in <dir> -> <name>.png beside it (Playwright, e2e3 venv python)
import re, sys
from pathlib import Path
from playwright.sync_api import sync_playwright
d = Path(sys.argv[1])
sc = float(sys.argv[2]) if len(sys.argv) > 2 else 3
with sync_playwright() as p:
    b = p.chromium.launch()
    for f in sorted(d.glob("*.svg")):
        svg = f.read_text(encoding="utf-8")
        m = re.search(r'viewBox="[\d.\-]+ [\d.\-]+ ([\d.]+) ([\d.]+)"', svg)
        w, h = (int(float(m.group(1))) + 2, int(float(m.group(2))) + 2) if m else (1600, 1000)
        pg = b.new_page(viewport={"width": w, "height": h}, device_scale_factor=sc)
        pg.set_content("<!doctype html><body style='margin:0;background:#fff'><style>svg{width:%dpx!important;height:auto!important;max-width:none!important;display:block}</style>%s</body>" % (w - 2, svg))
        pg.locator("svg").first.screenshot(path=str(f.with_suffix(".png")))
        pg.close()
        print(f.name, w, h)
    b.close()
