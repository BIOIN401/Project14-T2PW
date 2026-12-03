# compare.py <labelA> <labelB>  -> C:/t/vis-runs/out/compare/A__B/{table.md,pairs/*.png}  (needs PIL: repo .venv python; compare.sh does this)
import json, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

A, B = sys.argv[1], sys.argv[2]
R = Path("C:/t/vis-runs/out/draw")
O = Path("C:/t/vis-runs/out/compare") / ("%s__%s" % (A, B))
(O / "pairs").mkdir(parents=True, exist_ok=True)
Image.MAX_IMAGE_PIXELS = None
ma, mb = (json.loads((R / x / "metrics.json").read_text(encoding="utf-8")) for x in (A, B))
KEYS = ["crossings", "backward_products", "products", "empty_cells_pct", "node_overlaps", "selfcheck_ok", "labels_truncated", "W", "H",
        "edge_length", "edges_through_labels", "arrow_pileups", "layout_score", "jargon_hits", "currency_on_main_row", "currency_named_main",
        "duplicate_names", "bends", "near_parallel", "grazes", "longest_edge"]


def cell(a, b):
    if a == b:
        return "%s" % (a,)
    try:
        d = b - a
        return "%s -> %s (%+g)" % (a, b, round(d, 2))
    except TypeError:
        return "%s -> %s" % (a, b)


def table(style):
    rows = ["| pathway | " + " | ".join(KEYS) + " |", "|---|" + "---|" * len(KEYS)]
    for s in ma["pathways"]:
        ra, rb = ma["pathways"][s][style], mb["pathways"].get(s, {}).get(style, {})
        rows.append("| %s | " % s + " | ".join(cell(ra.get(k), rb.get(k)) for k in KEYS) + " |")
    return "\n".join(rows)


tt = ["# compare %s -> %s" % (A, B), "", "trees: A=%s B=%s ; inputs: A=%s B=%s" % (ma["tree"], mb["tree"], ma["inputs"], mb["inputs"]), "",
      "Cells: `value` if equal, else `A -> B (delta)`.", "", "## Totals (auto style)", "| metric | A -> B |", "|---|---|"]
for k in ma["totals_auto"]:
    tt.append("| %s | %s |" % (k, cell(ma["totals_auto"][k], mb["totals_auto"].get(k))))
tt += ["", "## Per pathway, auto style", table("auto")]
for st in ("bands", "cell", "spine"):
    tt += ["", "## Per pathway, %s style" % st, table(st)]

try:
    F = ImageFont.truetype("arial.ttf", 40)
except Exception:  # noqa: BLE001
    F = ImageFont.load_default()
scaled = []
for s in ma["pathways"]:
    for st in ("auto", "bands", "cell", "spine"):
        pa, pb = R / A / "png" / ("%s_%s.png" % (s, st)), R / B / "png" / ("%s_%s.png" % (s, st))
        if not (pa.exists() and pb.exists()):
            continue
        ia, ib = Image.open(pa).convert("RGB"), Image.open(pb).convert("RGB")
        cap, gap = 70, 20
        w, h = ia.width + ib.width + gap, max(ia.height, ib.height) + cap
        if w * h > 40_000_000:
            f = (40_000_000 / (w * h)) ** 0.5
            ia = ia.resize((max(1, int(ia.width * f)), max(1, int(ia.height * f))), Image.LANCZOS)
            ib = ib.resize((max(1, int(ib.width * f)), max(1, int(ib.height * f))), Image.LANCZOS)
            scaled.append("%s_%s (x%.2f)" % (s, st, f))
            w, h = ia.width + ib.width + gap, max(ia.height, ib.height) + cap
        im = Image.new("RGB", (w, h), "white")
        d = ImageDraw.Draw(im)
        d.text((10, 10), "A: %s" % A, fill="black", font=F)
        d.text((ia.width + gap + 10, 10), "B: %s" % B, fill="black", font=F)
        im.paste(ia, (0, cap)); im.paste(ib, (ia.width + gap, cap))
        im.save(O / "pairs" / ("%s_%s.png" % (s, st)))
tt += ["", "## Pair images", "pairs/<slug>_<style>.png, A left, B right. Scaled down to fit ~40 MP: %s" % (", ".join(scaled) or "none")]
(O / "table.md").write_text("\n".join(tt) + "\n", encoding="utf-8")
print("wrote", O, "scaled:", len(scaled))
