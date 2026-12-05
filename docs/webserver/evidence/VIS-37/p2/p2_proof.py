"""p2_proof.py <tree src> <outdir>: SBML with Layout + Render for the 9 pathways and biotin, irinotecan, urea_cycle.
Per pathway: the served SBML (generate), libsbml read + checkConsistency (package checks included), every species / reaction / compartment has a glyph,
strip-equality (layout + render removed == the SBML without layout == the phase-1b bytes), glyph boxes vs the SVG's node boxes.
Writes <outdir>/<slug>.sbml, <slug>.svg and p2_results.json. All printing is ASCII."""
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

src, out = sys.argv[1], Path(sys.argv[2])
sys.path.insert(0, src)
out.mkdir(parents=True, exist_ok=True)
import libsbml  # noqa: E402
from t2pw.clean_model.builder import build_from_payload, read_run_meta  # noqa: E402
from t2pw.clean_model.export import sbml as X  # noqa: E402
from t2pw.vision import generate as G  # noqa: E402
from t2pw.vision.payload import big_from_run, build_big_payload  # noqa: E402
from t2pw.vision.view import DEFAULT, view  # noqa: E402

P1B9 = Path("C:/t/vis-runs/scratch/sm-r2/vis37/p1b/after9")
P1BR = Path("C:/t/vis-runs/scratch/sm-r2/vis37/p1b/accept_out")
NINE = ["menaquinone", "enterobactin", "lipid-a", "ceramide-sphingolipid", "chlorophyll", "coenzyme-a", "sour-taste", "furochromone", "ent-item6"]
RUNS = {
    "irinotecan": "C:/t/vis-runs/new1203-out/legs/irinotecan/2026-12-04_1856/papers/PMC13246723/strict",
    "urea_cycle": "C:/t/vis-runs/new1203-out/legs/urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/strict",
    "biotin": "C:/t/vis-runs/new1203-out/legs/biotin/2026-12-04_1652/papers/PMC12642757/strict",
}
NS = {"s": X.SBML_NS, "l": "http://www.sbml.org/sbml/level3/version1/layout/version1"}
STRIP_ATTRS = [' xmlns:layout="http://www.sbml.org/sbml/level3/version1/layout/version1"', ' xmlns:render="http://www.sbml.org/sbml/level3/version1/render/version1"',
               ' layout:required="false"', ' render:required="false"']


def strip_layout(text):
    text = re.sub(r"^    <layout:listOfLayouts.*?^    </layout:listOfLayouts>\n", "", text, flags=re.S | re.M)
    for a in STRIP_ATTRS:
        text = text.replace(a, "", 1)
    return text


def svg_boxes(svg):
    core = svg.split('<g class="view-full">')[0]
    core = core[core.index('<g class="nodes">'):].split('<g class="legend"')[0]
    boxes = []
    for m in re.finditer(r'<g class="((?:n|jn) [^"]*)"[^>]*>(.*?)</g>', core, flags=re.S):
        body = m.group(2)
        r = re.search(r'<rect x="([-\d.]+)" y="([-\d.]+)" width="([-\d.]+)" height="([-\d.]+)"', body)
        if r:
            boxes.append(tuple(round(float(v), 1) for v in r.groups()))
            continue
        p = re.search(r'<polygon points="([^"]+)"', body)
        if p:
            pts = [tuple(float(v) for v in q.split(",")) for q in p.group(1).split()]
            xs, ys = [q[0] for q in pts], [q[1] for q in pts]
            boxes.append((round(min(xs), 1), round(min(ys), 1), round(max(xs) - min(xs), 1), round(max(ys) - min(ys), 1)))
    return boxes


def glyph_boxes(root, tag):
    res = []
    first = next(root.iter("{%s}layout" % NS["l"]))  # the default view; the SVG's own nodes are its nodes
    for g in first.iter("{%s}%s" % (NS["l"], tag)):
        bb = g.find("l:boundingBox", NS)
        pos, dim = bb.find("l:position", NS), bb.find("l:dimensions", NS)
        a = lambda e, k: round(float(e.get("{%s}%s" % (NS["l"], k))), 1)  # noqa: E731
        res.append((a(pos, "x"), a(pos, "y"), a(dim, "width"), a(dim, "height")))
    return res


def one(slug, big, export, meta, rd, p1b_file):
    r = {"slug": slug}
    served = G.generate(big, DEFAULT, "sbml", export=export, meta=meta, offline=True, run_dir=rd)
    svg = G.generate(big, DEFAULT, "svg", export=export, meta=meta, offline=True, run_dir=rd).decode("utf-8")
    text = served.decode("utf-8")
    (out / (slug + ".sbml")).write_bytes(served)
    (out / (slug + ".svg")).write_text(svg, encoding="utf-8")
    kept = G._kept(view(big, DEFAULT), export)
    geom = G._geometry(kept, export)
    ex = X._Exporter(build_from_payload(kept, meta, rd))
    again = '<?xml version="1.0" encoding="UTF-8"?>\n' + ex.build(geom).render()
    r["served_equals_direct_build"] = again == text
    base_text = X.sbml_text(build_from_payload(kept, meta, rd))
    stripped = strip_layout(text)
    r["strip_equals_no_layout_build"] = stripped == base_text
    if p1b_file is not None and p1b_file.is_file():
        r["strip_equals_phase1b_bytes"] = stripped.encode("utf-8") == p1b_file.read_bytes()
    else:
        r["strip_equals_phase1b_bytes"] = None
    r["bytes"] = {"with_layout": len(served), "without": len(base_text.encode("utf-8"))}
    r["style"], r["W"], r["H"] = geom["style"], round(geom["W"]), round(geom["H"])
    d = libsbml.readSBMLFromString(text)
    r["libsbml_read_errors"] = sum(1 for i in range(d.getNumErrors()) if d.getError(i).getSeverity() >= 2)
    d.checkConsistency()
    errs = [d.getError(i) for i in range(d.getNumErrors())]
    r["libsbml_consistency_errors"] = sum(1 for e in errs if e.getSeverity() >= 2)
    r["libsbml_warnings"] = sum(1 for e in errs if e.getSeverity() == 1)
    r["libsbml_error_msgs"] = [e.getMessage()[-200:].replace("\n", " ") for e in errs if e.getSeverity() >= 2][:5]
    root = ET.fromstring(text)
    sp = {x.get("id") for x in root.iter("{%s}species" % NS["s"])}
    rx = {x.get("id") for x in root.iter("{%s}reaction" % NS["s"])}
    cp = {x.get("id") for x in root.iter("{%s}compartment" % NS["s"])}
    L = "{%s}" % NS["l"]
    g_sp = {x.get(L + "species") for x in root.iter(L + "speciesGlyph")}
    g_rx = {x.get(L + "reaction") for x in root.iter(L + "reactionGlyph")}
    g_cp = {x.get(L + "compartment") for x in root.iter(L + "compartmentGlyph")}
    r["counts"] = {"species": len(sp), "reactions": len(rx), "compartments": len(cp),
                   "speciesGlyphs": sum(1 for _ in root.iter(L + "speciesGlyph")), "reactionGlyphs": sum(1 for _ in root.iter(L + "reactionGlyph")),
                   "compartmentGlyphs": sum(1 for _ in root.iter(L + "compartmentGlyph")), "speciesReferenceGlyphs": sum(1 for _ in root.iter(L + "speciesReferenceGlyph")),
                   "textGlyphs": sum(1 for _ in root.iter(L + "textGlyph"))}
    r["without_glyph"] = {"species": sorted(sp - g_sp), "reactions": sorted(rx - g_rx), "compartments": sorted(cp - g_cp)}
    r["dangling"] = {"species": sorted(g_sp - sp), "reactions": sorted(g_rx - rx), "compartments": sorted(g_cp - cp)}
    sb = svg_boxes(svg)
    gb_all = set(glyph_boxes(root, "speciesGlyph")) | set(glyph_boxes(root, "reactionGlyph"))
    gb = {b for b in gb_all if b[1] < geom["H"]}  # the strip of species the drawing does not show lies below the canvas
    r["strip_glyphs"] = len(gb_all) - len(gb)
    near = lambda a, b: all(abs(x - y) <= 0.11 for x, y in zip(a, b))  # noqa: E731  the SVG prints x0 and x1 of a polygon, each rounded to 0.1
    g_miss = [b for b in gb if not any(near(b, s) for s in set(sb))]
    s_miss = [s for s in set(sb) if not any(near(s, b) for b in gb)]
    r["boxes"] = {"svg_nodes": len(sb), "svg_unique": len(set(sb)), "glyph_unique": len(gb), "glyph_not_in_svg": len(g_miss),
                  "svg_node_without_glyph": len(s_miss), "equal": not g_miss and not s_miss, "exact_equal": len(gb & set(sb))}
    r["stats"] = ex.layout_stats
    return r


res = []
ONLY = sys.argv[3].split(",") if len(sys.argv) > 3 else None
for s in [x for x in NINE if ONLY is None or x in ONLY]:
    d =Path("C:/t/vis-pw12-work/item6/d1203/ent-item6" if s == "ent-item6" else "C:/t/vis-pw12-work/show/d1203/" + s)
    big = build_big_payload(json.load(open(d / "final_payload.json", encoding="utf-8")))
    rd = json.load(open(d / "replay.json", encoding="utf-8")).get("run_dir")
    ok = bool(rd) and Path(rd).is_dir()
    export = G.export_options_from_run(rd) if ok else None
    meta = read_run_meta(rd) if ok else {}
    res.append(one(s, big, export, meta, rd if ok else None, P1B9 / (s + ".sbml")))
    print(s, "done", flush=True)
for s, rd in [(k, v) for k, v in RUNS.items() if ONLY is None or k in ONLY]:
    res.append(one(s, big_from_run(rd), G.export_options_from_run(rd), read_run_meta(rd), rd, P1BR / (s + ".sbml")))
    print(s, "done", flush=True)
(out / "p2_results.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
hdr = "slug | style | libsbml err (read/cons) warn | spp/rxn/cmp | glyphs sp/rx/cp | missing sp/rx/cp | strip==nolayout | strip==p1b | boxes equal (glyph/svg)"
print(hdr)
for r in res:
    c, w = r["counts"], r["without_glyph"]
    print("%s | %s | %d/%d %d | %d/%d/%d | %d/%d/%d | %d/%d/%d | %s | %s | %s (%d/%d)" % (
        r["slug"], r["style"], r["libsbml_read_errors"], r["libsbml_consistency_errors"], r["libsbml_warnings"], c["species"], c["reactions"], c["compartments"],
        c["speciesGlyphs"], c["reactionGlyphs"], c["compartmentGlyphs"], len(w["species"]), len(w["reactions"]), len(w["compartments"]),
        r["strip_equals_no_layout_build"], r["strip_equals_phase1b_bytes"], r["boxes"]["equal"], r["boxes"]["glyph_unique"], r["boxes"]["svg_unique"]))
