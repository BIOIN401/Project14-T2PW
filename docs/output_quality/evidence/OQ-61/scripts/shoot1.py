# shoot1.py <svg> <png> [scale]
import re, sys
from pathlib import Path
from playwright.sync_api import sync_playwright
svg = Path(sys.argv[1]).read_text(encoding="utf-8")
sc = float(sys.argv[3]) if len(sys.argv) > 3 else 1
m = re.search(r'viewBox="[\d.\-]+ [\d.\-]+ ([\d.]+) ([\d.]+)"', svg)
w, h = (int(float(m.group(1))) + 2, int(float(m.group(2))) + 2) if m else (1600, 1000)
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": w, "height": h}, device_scale_factor=sc)
    pg.set_content("<!doctype html><body style='margin:0;background:#fff'><style>svg{width:%dpx!important;height:auto!important;max-width:none!important;display:block}</style>%s</body>" % (w - 2, svg))
    pg.locator("svg").first.screenshot(path=sys.argv[2])
    b.close()
print("ok", w, h)
