import glob, sys
from pathlib import Path
sys.path.insert(0, "C:/t/draw1203/assess/scripts"); sys.path.insert(0, "C:/t/night1202/src")
import re
from extra_parse import parse
for d in sorted(glob.glob("C:/t/draw1203/web/*/")):
    svg = Path(d, "auto.svg").read_text(encoding="utf-8")
    vb = [float(v) for v in re.search(r'viewBox="([^"]+)"', svg).group(1).split()]
    edges, nodes, bands = parse(svg)
    area = sum((b[2] - b[0]) * (b[3] - b[1]) for _, _, b in nodes)
    # empty grid cells: 200x200 cells with no node box and no edge point
    W, H = vb[2], vb[3]
    occ = set()
    for _, _, b in nodes:
        for x in range(int(b[0] // 200), int(b[2] // 200) + 1):
            for y in range(int(b[1] // 200), int(b[3] // 200) + 1):
                occ.add((x, y))
    for pts, _, _ in edges:
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            n = int(max(abs(x1 - x0), abs(y1 - y0)) // 50) + 1
            for k in range(n + 1):
                occ.add((int((x0 + (x1 - x0) * k / n) // 200), int((y0 + (y1 - y0) * k / n) // 200)))
    cells = int(W // 200 + 1) * int(H // 200 + 1)
    print("%-22s W=%5d H=%5d node-ink=%4.1f%% empty 200px cells=%3d/%3d (%2.0f%%)" % (Path(d).name, W, H, 100 * area / (W * H), cells - len(occ), cells, 100 * (cells - len(occ)) / cells))
