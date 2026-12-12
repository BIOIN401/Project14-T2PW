# cropsteps.py <svg> <png> <tag,tag,...> [pad] : screenshot of the region around the named steps (data-p) at scale 2
import re, sys
from pathlib import Path
from playwright.sync_api import sync_playwright
svg_p, png_p, tags = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
pad = int(sys.argv[4]) if len(sys.argv) > 4 else 130
svg = Path(svg_p).read_text(encoding="utf-8")
m = re.search(r'viewBox="[\d.\-]+ [\d.\-]+ ([\d.]+) ([\d.]+)"', svg)
w, h = int(float(m.group(1))) + 2, int(float(m.group(2))) + 2
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": w, "height": h}, device_scale_factor=2)
    pg.set_content("<!doctype html><body style='margin:0;background:#fff'><style>svg{width:%dpx!important;height:auto!important;max-width:none!important;display:block}</style>%s</body>" % (w - 2, svg))
    boxes = []
    for t in tags:
        for el in pg.locator('g.view-core [data-p="%s"], g.view-core g.jn:has(text:text-is("%s"))' % (t, t)).all():
            bb = el.bounding_box()
            if bb:
                boxes.append(bb)
    x0 = max(0, min(b_["x"] for b_ in boxes) - pad); y0 = max(0, min(b_["y"] for b_ in boxes) - pad)
    x1 = min(w, max(b_["x"] + b_["width"] for b_ in boxes) + pad); y1 = min(h, max(b_["y"] + b_["height"] for b_ in boxes) + pad)
    pg.screenshot(path=png_p, clip={"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0})
    print("ok", x0, y0, x1 - x0, y1 - y0, len(boxes))
    b.close()
