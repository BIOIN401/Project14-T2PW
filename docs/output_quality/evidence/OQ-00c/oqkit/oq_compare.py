"""oq_compare.py <labelA> <labelB>: what changed between two kit runs -> C:/t/vis-runs/out/oq-compare/A__B/{compare.md, pairs/<slug>_<style>.png}.

Per pathway: whether checks.json is byte-identical; the findings that are only in A (fixed) and only in B (new); the counts per check that moved;
the score and drawing numbers that moved, and the anchoring block of stages.json (on / off, cache files, anchored, not anchored, participants added). Pair images: A left, B right, captioned. Needs PIL (the repo venv; oq_compare.sh does this).
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

A, B = sys.argv[1], sys.argv[2]
R = Path("C:/t/vis-runs/out/oq")
O = Path("C:/t/vis-runs/out/oq-compare") / ("%s__%s" % (A, B))
(O / "pairs").mkdir(parents=True, exist_ok=True)
Image.MAX_IMAGE_PIXELS = None


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def key(f):
    return (f["check"], f["severity"], f["where"], f["detail"])


def flat(d, pre=""):
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            out.update(flat(v, pre + k + "."))
        elif isinstance(v, (int, float, str)) or v is None:
            out[pre + k] = v
    return out


def part(label, slug, name):
    """score.json and drawing.json whole; of stages.json only the anchoring block (the rest is the stage reports, which are long)."""
    d = load(R / label / slug / name)
    return (d or {}).get("anchoring") if name == "stages.json" else d


def slugs_of(label):
    run = load(R / label / "run.json")
    return [r["slug"] for r in run["runs"]] if run else [p.name for p in (R / label).iterdir() if p.is_dir()]


def failed(label, slug):
    """A pathway that has an error.txt (or no checks.json) failed in that run: it has no numbers, whatever else is in its folder."""
    return not (R / label / "run.json").is_file() or (R / label / slug / "error.txt").is_file() or not (R / label / slug / "checks.json").is_file()


slugs = sorted(set(slugs_of(A)) | set(slugs_of(B)))
md = ["# Kit comparison: A=%s -> B=%s" % (A, B), ""]
for lab in (A, B):
    h = R / lab / "HEAD.txt"
    md.append("%s: %s" % (lab, " | ".join(h.read_text(encoding="utf-8").splitlines()[:2]) if h.is_file() else "no HEAD.txt"))
md += ["", "| pathway | checks.json | errors A -> B | warnings A -> B | only in A (fixed) | only in B (new) |", "|---|---|---|---|---|---|"]
detail = []
for s in slugs:
    fa, fb = failed(A, s) or s not in slugs_of(A), failed(B, s) or s not in slugs_of(B)
    if fa or fb:
        md.append("| %s | **NOT COMPARED: %s** | | | | |" % (s, " and ".join(x for x, f in (("failed or missing in A", fa), ("failed or missing in B", fb)) if f)))
        continue
    ca, cb = load(R / A / s / "checks.json"), load(R / B / s / "checks.json")
    same = (R / A / s / "checks.json").read_bytes() == (R / B / s / "checks.json").read_bytes()
    ka, kb = {key(f): f for f in ca["findings"]}, {key(f): f for f in cb["findings"]}
    sa, sb = Counter(f["severity"] for f in ca["findings"]), Counter(f["severity"] for f in cb["findings"])
    gone, new = sorted(set(ka) - set(kb)), sorted(set(kb) - set(ka))
    md.append("| %s | %s | %d -> %d | %d -> %d | %d | %d |" % (s, "byte-identical" if same else "differs", sa["error"], sb["error"], sa["warning"], sb["warning"], len(gone), len(new)))
    if same and not any(part(A, s, n) != part(B, s, n) for n in ("score.json", "drawing.json", "stages.json")):
        continue
    detail += ["", "## " + s, ""]
    cc_a, cc_b = Counter((f["check"], f["severity"]) for f in ca["findings"]), Counter((f["check"], f["severity"]) for f in cb["findings"])
    moved = [(k, cc_a[k], cc_b[k]) for k in sorted(set(cc_a) | set(cc_b)) if cc_a[k] != cc_b[k]]
    detail += ["Counts per check that moved: " + ("; ".join("%s %s %d -> %d" % (k[0], k[1], x, y) for k, x, y in moved) or "none"), ""]
    for title, items in (("Only in A (gone in B)", gone), ("Only in B (new)", new)):
        if items:
            detail += ["%s (%d):" % (title, len(items))] + ["- [%s] %s: %s: %s" % (k[1], k[0], k[2], k[3][:230]) for k in items[:60]] + (["- ... %d more" % (len(items) - 60)] if len(items) > 60 else []) + [""]
    for name in ("score.json", "drawing.json", "stages.json"):
        fa, fb = flat(part(A, s, name)), flat(part(B, s, name))
        ch = ["%s: %s -> %s" % (k, fa.get(k), fb.get(k)) for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k)]
        if ch:
            detail += ["%s moved (%d): " % (name, len(ch)) + "; ".join(ch[:40]) + (" ..." if len(ch) > 40 else ""), ""]
md += detail

try:
    F = ImageFont.truetype("arial.ttf", 40)
except Exception:  # noqa: BLE001
    F = ImageFont.load_default()
scaled = []
for s in slugs:
    for st in ("auto", "bands", "cell", "spine"):
        pa, pb = R / A / s / "png" / ("%s_%s.png" % (s, st)), R / B / s / "png" / ("%s_%s.png" % (s, st))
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
        d.text((10, 10), "A: %s  %s %s" % (A, s, st), fill="black", font=F)
        d.text((ia.width + gap + 10, 10), "B: %s" % B, fill="black", font=F)
        im.paste(ia, (0, cap))
        im.paste(ib, (ia.width + gap, cap))
        im.save(O / "pairs" / ("%s_%s.png" % (s, st)))
md += ["", "## Pair images", "pairs/<slug>_<style>.png, A left, B right. Scaled down to fit about 40 MP: %s" % (", ".join(scaled) or "none"),
       "", "sha256 of every checks.json, A then B:"]
for s in slugs:
    for lab in (A, B):
        p = R / lab / s / "checks.json"
        md.append("- %s %s %s" % (lab, s, hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "missing"))
(O / "compare.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
print("\n".join(md[:30]))
print("wrote", O)
