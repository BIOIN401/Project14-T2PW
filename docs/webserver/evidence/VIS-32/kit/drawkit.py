# Draw 9 pathways x 4 styles from existing pwml_ir.json inputs with a given tree's code; write svg + metrics.
# usage: python drawkit.py <tree> <label> <inputs-label>    (called by redraw.sh; no pipeline replay)
import json, math, re, sys, time, traceback
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import xml.etree.ElementTree as ET

TREE, LABEL, INL = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, TREE + "/src")
sys.stdout.reconfigure(encoding="utf-8")
OUT = Path("C:/t/vis-runs/out/draw") / LABEL
S = "C:/t/vis-pw12-work/show/%s/" % INL
PATHS = {k: S + k for k in ["menaquinone", "enterobactin", "lipid-a", "ceramide-sphingolipid", "chlorophyll",
                            "coenzyme-a", "sour-taste", "furochromone"]}
PATHS["ent-item6"] = "C:/t/vis-pw12-work/item6/%s/ent-item6" % INL
STYLES = (("auto", None), ("bands", "bands"), ("cell", "cell"), ("spine", "spine"))

from t2pw.vision import diagram as D
from t2pw.vision.diagram import metrics as M, render as R
from t2pw.vision.checks import layout_metrics as LM
from t2pw.vision.checks.layout_metrics import svg_layout_metrics, layout_score
from t2pw.vision.currency import is_currency

JARGON = re.compile(r"unplaced|auto state|recorded|not stated|organelle boundary", re.I)
NAMED = {"atp", "adp", "amp", "nad", "nadh", "nad+", "nadp", "nadph", "nadp+", "nad(p)h", "nad(p)+", "nadp(h)", "coa", "h2o", "h+",
         "co2", "ppi", "pyrophosphate", "pi", "sam", "s-adenosyl-l-methionine", "sah", "mg2+", "mg2", "o2",
         "adenosine triphosphate", "adenosine monophosphate"}


# --- parse + extra metrics: copied from draw1203/assess/scripts/extra_parse.py + extra.py (same logic) ---
def parse(svg):
    root = ET.fromstring(svg)
    view = next((g for g in root.iter() if LM._local(g) == "g" and "view-core" in LM._classes(g)), root)
    edges, nodes, bands = [], [], []
    for g in view.iter():
        if LM._local(g) != "g":
            continue
        cl = LM._classes(g)
        if "edges" in cl:
            for p in g:
                if LM._local(p) == "path" and "e" in LM._classes(p):
                    pts = LM._svg_path_points(p.get("d") or "")
                    if len(pts) > 1:
                        edges.append((pts, [c for c in LM._classes(p) if c != "e"], p.attrib))
        elif "nodes" in cl:
            for n in g:
                b = LM._svg_box(n) if LM._local(n) == "g" else None
                if b:
                    nodes.append((LM._classes(n), n.attrib, b, n))
        if ("band" in cl or "lane" in cl) and "nolane" not in cl:
            r = next((s for s in g if LM._local(s) == "rect" and "bg" in LM._classes(s)), None)
            if r is not None:
                x, y, w, h = (float(r.get(k) or 0) for k in ("x", "y", "width", "height"))
                bands.append((x, y, x + w, y + h))
    return edges, nodes, bands


def segs(pts):
    for p, q in zip(pts, pts[1:]):
        if abs(p[1] - q[1]) < 0.5 and abs(p[0] - q[0]) > 0.5:
            yield ("h", p[1], min(p[0], q[0]), max(p[0], q[0]))
        elif abs(p[0] - q[0]) < 0.5 and abs(p[1] - q[1]) > 0.5:
            yield ("v", p[0], min(p[1], q[1]), max(p[1], q[1]))


def near(p, b, d=6):
    return LM._dist_to_rect(p, b) <= d


def node_name(g):
    t = next((c for c in g if LM._local(c) == "title"), None)
    s = (t.text or "") if t is not None else ""
    return re.sub(r"\s*\[[^\]]*\]\s*$", "", s).strip()


def extra(edges, nodes, bands):
    ends = [{i for i, n in enumerate(nodes) if near(pts[0], n[2]) or near(pts[-1], n[2])} for pts, cl, at in edges]
    S_ = [list(segs(e[0])) for e in edges]
    close, shared = set(), set()
    for i, j in combinations(range(len(edges)), 2):
        for a in S_[i]:
            for b in S_[j]:
                if a[0] == b[0] and 1.5 <= abs(a[1] - b[1]) <= 12 and min(a[3], b[3]) - max(a[2], b[2]) >= 30:
                    (shared if ends[i] & ends[j] else close).add((i, j)); break
            else:
                continue
            break
    tips = defaultdict(list)
    for k, (pts, cl, at) in enumerate(edges):
        if any(c in cl for c in ("prod", "xout")):
            for t in [i for i, n in enumerate(nodes) if near(pts[-1], n[2])]:
                tips[t].append(pts[-1])
    pile = sum(1 for t, ps in tips.items() for a, b in combinations(ps, 2) if math.dist(a, b) < 12)
    back = sum(1 for pts, cl, at in edges if "prod" in cl and pts[-1][0] < pts[0][0] - 30)
    prods = sum(1 for pts, cl, at in edges if "prod" in cl)
    graze = 0
    for k, (pts, cl, at) in enumerate(edges):
        for i, n in enumerate(nodes):
            if i in ends[k]:
                continue
            b = n[2]; g = (b[0] - 4, b[1] - 4, b[2] + 4, b[3] + 4)
            if any(LM._seg_hits_rect(p, q, g) for p, q in zip(pts, pts[1:])) and not any(LM._seg_hits_rect(p, q, b) for p, q in zip(pts, pts[1:])):
                graze += 1

    def band_of(p):
        return next((k for k, b in enumerate(bands) if b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]), None)
    crossband = sum(1 for pts, cl, at in edges if not any(c in cl for c in ("xin", "xout")) and bands and band_of(pts[0]) != band_of(pts[-1]))
    longest = max((LM._plen(e[0]) for e in edges), default=0)
    return dict(near_parallel=len(close), near_parallel_shared_end=len(shared), arrow_pileups=pile, backward_products=back,
                products=prods, grazes=graze, crossband_nontransport=crossband, longest_edge=round(longest))


def ink(svg, edges, nodes):  # ink.py: empty 200 px cells share
    vb = [float(v) for v in re.search(r'viewBox="([^"]+)"', svg).group(1).split()]
    W, H = vb[2], vb[3]
    occ = set()
    for _, _, b, _ in nodes:
        for x in range(int(b[0] // 200), int(b[2] // 200) + 1):
            for y in range(int(b[1] // 200), int(b[3] // 200) + 1):
                occ.add((x, y))
    for pts, _, _ in edges:
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            n = int(max(abs(x1 - x0), abs(y1 - y0)) // 50) + 1
            for k in range(n + 1):
                occ.add((int((x0 + (x1 - x0) * k / n) // 200), int((y0 + (y1 - y0) * k / n) // 200)))
    cells = int(W // 200 + 1) * int(H // 200 + 1)
    return round(100 * (cells - len(occ)) / cells, 1), cells - len(occ), cells


def svg_text(svg):
    root = ET.fromstring(svg)
    return [" ".join("".join(t.itertext()).split()) for t in root.iter() if LM._local(t) == "text" and "".join(t.itertext()).strip()]


def currency(nodes):
    """Drawn compound nodes that are currency molecules (t2pw.vision.currency.is_currency on the node's title name)
    but carry neither the 'small' nor the 'cur' class render.py gives side/local-copy molecules = full main nodes."""
    main, named = [], []
    for cl, at, b, g in nodes:
        if "compound" not in cl:
            continue
        nm = node_name(g)
        full = "small" not in cl and "cur" not in cl
        if full and is_currency(nm):
            main.append(nm)
        if full and nm.strip().lower() in NAMED:
            named.append(nm)
    return main, named


def one(ir, style):
    st, svg, m, lay = D._draw(ir, style)
    svg = re.sub(r"(<svg [^>]*>)", lambda mm: mm.group(1) + "<style>" + D._css() + "</style>", svg, count=1)
    q = svg_layout_metrics(svg)
    mm = M.model_metrics(m)
    try:
        sc = D.selfcheck(ir, svg)
    except Exception as e:  # noqa: BLE001
        sc = {"ok": False, "failures": ["selfcheck error: %r" % e]}
    edges, nodes, bands = parse(svg)
    ex = extra(edges, nodes, bands)
    pct, ecells, cells = ink(svg, edges, nodes)
    hits = [h for t in svg_text(svg) for h in JARGON.findall(t)]
    cm, cn = currency(nodes)
    r = dict(status="ok", style_drawn=st, W=round(lay["W"]), H=round(lay["H"]), crossings=mm["crossings"], bends=mm.get("bends"),
             backward_products=ex["backward_products"], products=ex["products"], empty_cells_pct=pct, empty_cells=ecells, cells=cells,
             node_overlaps=q.get("node_overlaps"), selfcheck_ok=bool(sc.get("ok")), selfcheck_failures=sc.get("failures", []),
             labels_truncated=q.get("labels_truncated"), edge_length=q.get("edge_length"), edges_through_labels=q.get("edges_through_labels"),
             arrow_pileups=ex["arrow_pileups"], layout_score=layout_score(q), jargon_hits=len(hits), jargon_matched=sorted(set(hits)),
             currency_on_main_row=len(cm), currency_main_names=cm, currency_named_main=len(cn), currency_named_names=cn,
             duplicate_names=q.get("duplicate_names"), near_parallel=ex["near_parallel"], grazes=ex["grazes"],
             crossband_nontransport=ex["crossband_nontransport"], longest_edge=ex["longest_edge"], svg_bytes=len(svg.encode("utf-8")),
             model_metrics=mm, svg_layout_metrics=q)
    return svg, r


allm, jobs = {}, []
for slug, d in PATHS.items():
    ir = json.loads(Path(d, "pwml_ir.json").read_text(encoding="utf-8"))
    out = OUT / slug
    out.mkdir(parents=True, exist_ok=True)
    pm = {"slug": slug, "auto_pick_style": R.pick_style(R.metrics(ir))[0], "styles": {}}
    for name, style in STYLES:
        t0 = time.time()
        try:
            svg, r = one(ir, style)
            (out / (name + ".svg")).write_text(svg, encoding="utf-8")
            jobs.append({"svg": str(out / (name + ".svg")), "png": str(OUT / "png" / ("%s_%s.png" % (slug, name)))})
        except Exception as e:  # noqa: BLE001
            r = dict(status="failed", error="%s: %s" % (type(e).__name__, e), trace=traceback.format_exc()[-800:])
        r["seconds"] = round(time.time() - t0, 1)
        pm["styles"][name] = r
        print(slug, name, r["status"], r.get("crossings"), r.get("backward_products"), r.get("node_overlaps"), r["seconds"], flush=True)
    (out / "metrics.json").write_text(json.dumps(pm, indent=1, default=str), encoding="utf-8")
    allm[slug] = pm

(OUT / "png").mkdir(parents=True, exist_ok=True)
(OUT / "shoot_jobs.json").write_text(json.dumps(jobs), encoding="utf-8")

# totals (auto style) + root metrics.json + summary.txt
ok = [(s, p["styles"]["auto"]) for s, p in allm.items() if p["styles"]["auto"]["status"] == "ok"]
allst = [r for p in allm.values() for r in p["styles"].values()]
okst = [r for r in allst if r["status"] == "ok"]
tot = dict(crossings=sum(r["crossings"] for _, r in ok), backward_products=sum(r["backward_products"] for _, r in ok),
           products=sum(r["products"] for _, r in ok), pathways_auto=len(ok),
           overlaps_n_of_36=sum(1 for r in okst if r["node_overlaps"]), drawings=len(okst),
           selfcheck_ok_n_of_36=sum(1 for r in okst if r["selfcheck_ok"]),
           empty_cells_pct_mean=round(sum(r["empty_cells_pct"] for _, r in ok) / max(1, len(ok)), 1),
           jargon_hits=sum(r["jargon_hits"] for _, r in ok), labels_truncated=sum(r["labels_truncated"] or 0 for _, r in ok),
           currency_on_main_row=sum(r["currency_on_main_row"] for _, r in ok), currency_named_main=sum(r["currency_named_main"] for _, r in ok),
           duplicate_names=sum((r["duplicate_names"] or 0) if isinstance(r["duplicate_names"], (int, float)) else len(r["duplicate_names"] or []) for _, r in ok))
slim = {s: {n: {k: v for k, v in r.items() if k not in ("model_metrics", "svg_layout_metrics", "trace")} for n, r in p["styles"].items()}
        for s, p in allm.items()}
(OUT / "metrics.json").write_text(json.dumps({"label": LABEL, "inputs": INL, "tree": TREE, "totals_auto": tot, "pathways": slim},
                                             indent=1, default=str), encoding="utf-8")
lines = ["%-22s %-6s %5s %4s %4s %3s %3s %6s %5s %4s %4s" % ("pathway(auto)", "drawn", "cross", "back", "prod", "ovl", "sc", "empty%", "trunc", "jarg", "cur")]
for s, r in ok:
    lines.append("%-22s %-6s %5s %4s %4s %3s %3s %6s %5s %4s %4s" % (s, r["style_drawn"], r["crossings"], r["backward_products"], r["products"],
                 r["node_overlaps"], "ok" if r["selfcheck_ok"] else "BAD", r["empty_cells_pct"], r["labels_truncated"], r["jargon_hits"], r["currency_on_main_row"]))
lines.append("TOTALS crossings=%(crossings)s backward=%(backward_products)s/%(products)s overlaps=%(overlaps_n_of_36)s/36 "
             "selfcheck=%(selfcheck_ok_n_of_36)s/36 empty_mean=%(empty_cells_pct_mean)s%% jargon=%(jargon_hits)s truncated=%(labels_truncated)s "
             "currency_main=%(currency_on_main_row)s currency_named_main=%(currency_named_main)s" % tot)
(OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
