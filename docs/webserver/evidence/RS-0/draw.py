"""Redraw pathways with the web app's diagram renderer (t2pw.vision.diagram), all four styles, then screenshot."""
import json, re, subprocess, sys, time, traceback
from pathlib import Path

sys.path.insert(0, "C:/t/night1202/src")
ROOT = Path("C:/t/draw1203/web")
PW = "C:/t/e2e3-venv/Scripts/python.exe"
S = "C:/t/vis-pw12-work/show/d1203/"
PATHS = {k: S + k for k in ["menaquinone", "enterobactin", "lipid-a", "ceramide-sphingolipid", "chlorophyll",
                            "coenzyme-a", "sour-taste", "furochromone"]}
PATHS["ent-item6"] = "C:/t/vis-pw12-work/item6/d1203/ent-item6"
WIDTH = 1600
MAXB = 1_500_000


def shoot(jobs):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1400, "height": 900})
        for j in jobs:
            svg = Path(j["svg"]).read_text(encoding="utf-8")
            pg.set_content("<!doctype html><body style='margin:0;background:#fff'><style>svg.dg{width:%dpx!important;height:auto!important;"
                           "max-width:none!important;display:block}</style>%s</body>" % (j["width"], svg))
            pg.locator("svg.dg").first.screenshot(path=j["png"])
        b.close()


def render_all():
    from t2pw.vision import diagram as D
    from t2pw.vision.diagram import metrics as M, render as R
    from t2pw.vision.checks.layout_metrics import svg_layout_metrics
    jobs = []
    for slug, d in PATHS.items():
        ir = json.loads(Path(d, "pwml_ir.json").read_text(encoding="utf-8"))
        out = ROOT / slug
        out.mkdir(parents=True, exist_ok=True)
        ent, pr = ir.get("entities", {}), ir.get("processes", {})
        met = {"slug": slug, "organism": ", ".join(s.get("name", "") for s in ir.get("species", [])), "title": ir["pathway"].get("name"),
               "counts": {"compounds": len(ent.get("compounds", [])), "proteins": len(ent.get("proteins", [])),
                          "reactions": len(pr.get("reactions", [])), "transports": len(pr.get("transports", [])),
                          "interactions": len(pr.get("interactions", []))},
               "auto_pick_style": R.pick_style(R.metrics(ir))[0], "styles": {}}
        for name, style in (("auto", None), ("bands", "bands"), ("cell", "cell"), ("spine", "spine")):
            t0 = time.time()
            try:
                st, svg, m, lay = D._draw(ir, style)
                svg = re.sub(r"(<svg [^>]*>)", lambda mm: mm.group(1) + "<style>" + D._css() + "</style>", svg, count=1)
                (out / (name + ".svg")).write_text(svg, encoding="utf-8")
                q = svg_layout_metrics(svg)
                r = dict(status="ok", style_drawn=st, W=round(lay["W"]), H=round(lay["H"]), **M.model_metrics(m),
                         node_overlaps=q.get("node_overlaps"), labels_truncated=q.get("labels_truncated"),
                         aspect_ratio=q.get("aspect_ratio"), svg_bytes=len(svg))
                if getattr(m, "full", None) is not None:
                    fm = M.model_metrics(m.full)
                    r["full_view"] = {k: fm[k] for k in ("crossings", "bends", "enzyme_links_gt200")}
                try:
                    r["selfcheck"] = D.selfcheck(ir, svg)
                except Exception as e:  # noqa: BLE001
                    r["selfcheck"] = {"error": repr(e)}
                jobs.append({"svg": str(out / (name + ".svg")), "png": str(out / (name + ".png")), "width": WIDTH})
            except Exception as e:  # noqa: BLE001
                r = dict(status="failed", error="%s: %s" % (type(e).__name__, e), trace=traceback.format_exc()[-800:])
            r["seconds"] = round(time.time() - t0, 1)
            met["styles"][name] = r
            print(slug, name, r["status"], r.get("crossings"), r.get("node_overlaps"), r["seconds"], flush=True)
        (out / "metrics.json").write_text(json.dumps(met, indent=1), encoding="utf-8")
    jf = ROOT.parent / "shoot_jobs.json"
    jf.write_text(json.dumps(jobs), encoding="utf-8")
    r = subprocess.run([PW, "-I", str(Path(__file__).resolve()), "--shoot", str(jf)], capture_output=True, text=True, timeout=1200)
    print("shoot rc", r.returncode, (r.stdout + r.stderr)[-500:], flush=True)
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    for j in jobs:
        p = Path(j["png"])
        if not p.exists() or p.stat().st_size <= MAXB:
            continue
        im = Image.open(p).convert("RGB")
        w = im.width
        while p.stat().st_size > MAXB and w > 400:
            w = int(w * 0.85)
            im.resize((w, max(1, round(im.height * w / im.width))), Image.LANCZOS).save(p, optimize=True)
        print("shrunk", p, w, p.stat().st_size, flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--shoot":
        shoot(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")))
    else:
        render_all()
