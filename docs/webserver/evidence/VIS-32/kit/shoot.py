# Hi-res PNGs (native SVG size, device scale 2; hires.py method). Run with C:/t/e2e3-venv/Scripts/python.exe.
# usage: python shoot.py <out-label-dir>   (reads <dir>/shoot_jobs.json, writes <dir>/png/*.png)
import json, re, sys
from pathlib import Path
from playwright.sync_api import sync_playwright

jobs = json.loads(Path(sys.argv[1], "shoot_jobs.json").read_text(encoding="utf-8"))
with sync_playwright() as p:
    b = p.chromium.launch()
    for j in jobs:
        svg = Path(j["svg"]).read_text(encoding="utf-8")
        m = re.search(r'viewBox="[\d.\-]+ [\d.\-]+ ([\d.]+) ([\d.]+)"', svg)
        w, h = (int(float(m.group(1))) + 2, int(float(m.group(2))) + 2) if m else (1600, 1000)
        pg = b.new_page(viewport={"width": w, "height": h}, device_scale_factor=2)
        pg.set_content("<!doctype html><body style='margin:0;background:#fff'><style>svg{width:%dpx!important;height:auto!important;"
                       "max-width:none!important;display:block}</style>%s</body>" % (w - 2, svg))
        pg.locator("svg").first.screenshot(path=j["png"])
        pg.close()
        print(Path(j["png"]).name, w - 2, "x", h - 2, flush=True)
    b.close()
