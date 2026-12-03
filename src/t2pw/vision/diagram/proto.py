"""VIS-24 prototype layouts, next to the existing auto/bands/cell/spine styles (those are untouched). Ask for one by name:
``render_svg(ir, style="arcs" | "regions" | "cyclefan")``. They plug into render.py through ``render.PROTO``
(prep before the layering, layout after it, background drawing) and reuse its nodes, router, legend and selfcheck contract.
Nothing is added to or removed from the data: side molecules become dashed local copies (the same device as render.build's
"cur" copies), every reaction, transport and participant keeps its node and its edge."""
import math
import re
from collections import Counter, defaultdict
from xml.sax.saxutils import escape

from t2pw.vision.currency import is_currency, norm

from . import render as R

STYLES = ("arcs", "regions", "cyclefan")

# side molecules: matched on KEGG id first, then on name (ChEBI ids of the same compounds are not needed: every entity of
# the corpus carries a KEGG id or one of these names)
KEGG_TOK = {"C00002": "atp", "C00008": "adp", "C00020": "amp", "C00003": "nad", "C00004": "nadh", "C00006": "nadp",
            "C00005": "nadph", "C00001": "h2o", "C00011": "co2", "C00009": "pi", "C00013": "ppi", "C00019": "sam",
            "C00021": "sah", "C00010": "coa", "C00080": "h+", "C00007": "o2", "C00014": "nh3", "C00044": "gtp",
            "C00035": "gdp", "C00016": "fad", "C01352": "fadh2", "C00015": "udp", "C00075": "utp", "C00063": "ctp",
            "C00112": "cdp", "C00027": "h2o2", "C00305": "mg", "C00076": "ca", "C00238": "k", "C01330": "na",
            "C00038": "zn", "C14818": "fe", "C14819": "fe", "C00070": "cu", "C19610": "mn"}
NAME_TOK = {"atp": "atp", "adenosine triphosphate": "atp", "adp": "adp", "adenosine diphosphate": "adp", "amp": "amp",
            "adenosine monophosphate": "amp", "nad+": "nad", "nad": "nad", "nadh": "nadh", "nadp+": "nadp", "nadp": "nadp",
            "nadph": "nadph", "h2o": "h2o", "water": "h2o", "h+": "h+", "proton": "h+", "hydrogen ion": "h+", "co2": "co2",
            "carbon dioxide": "co2", "phosphate": "pi", "pi": "pi", "ppi": "ppi", "pyrophosphate": "ppi", "diphosphate": "ppi",
            "sam": "sam", "s-adenosyl-l-methionine": "sam", "s-adenosylmethionine": "sam", "sah": "sah",
            "s-adenosylhomocysteine": "sah", "coa": "coa", "coa-sh": "coa", "coenzyme a": "coa", "o2": "o2", "oxygen": "o2",
            "fad": "fad", "fadh2": "fadh2", "gtp": "gtp", "gdp": "gdp", "nh3": "nh3", "ammonia": "nh3"}
PAIRS = {("atp", "adp"), ("atp", "amp"), ("atp", "ppi"), ("gtp", "gdp"), ("utp", "udp"), ("ctp", "cdp"), ("nad", "nadh"),
         ("nadh", "nad"), ("nadp", "nadph"), ("nadph", "nadp"), ("sam", "sah"), ("fad", "fadh2"), ("fadh2", "fad")}
METAL = re.compile(r"^(mg|mn|zn|fe|ca|cu|k|na|co|ni)(\d?\+|\(\d\)\+?|\d\+)$")
FLOW = ("sub", "prod", "xin", "xout")


def _tok(m, n):
    """Side-molecule token of a compound node ('' when it is an ordinary molecule)."""
    if n.kind != "compound":
        return ""
    e = getattr(m, "_ent", {}).get((n.et, n.ent)) or {}
    t = KEGG_TOK.get(str(e.get("kegg_id") or "").strip()) or NAME_TOK.get(norm(n.label))
    if t is None and (is_currency(n.label) or METAL.match(norm(n.label)) or n.cls == "ion"):
        t = norm(n.label)
    if t == "coa" and norm(n.label) in getattr(m, "_pw", ""):  # CoA in a CoA pathway is the story, not a side molecule
        return ""
    return t or ""


# ------------------------------------------------------------------------------------------------ shared helpers
def _cols(nodes, x0):
    """Shared columns (one per layer) from x0; sets n.x; returns the width."""
    cw = {}
    for n in nodes:
        cw[n.layer] = max(cw.get(n.layer, 0), getattr(n, "cw", n.w))
    x, cx = x0, {}
    for L in sorted(cw):
        cx[L] = x + cw[L] / 2
        x += cw[L] + R.COLGAP
    for n in nodes:
        n.x = cx[n.layer]
    return x - R.COLGAP - x0 if cw else 0


def _chips(m, nodes):
    """No compartments are drawn: the one most molecules sit in is named once, the others carry a caption."""
    cnt = Counter(n.comp for n in nodes if n.kind != "junction" and n.comp in m.comps and not getattr(n, "side", None))
    m.main_comp = max(cnt, key=lambda c: (cnt[c], str(c))) if cnt else None
    for n in nodes:
        n.chip = (m.comps[n.comp]["name"] if n.kind != "junction" and n.comp in m.comps and n.comp != m.main_comp
                  and not getattr(n, "side", None) else None)
        if n.chip:
            n.h += 14
            n.w = max(n.w, R.tw(n.chip, True) + 10)


def _enzymes(m):
    """Enzyme drawings that hang under their reaction: {enzyme node id: reaction junction}. Transporter pills are placed as nodes."""
    enz = {}
    for n in m.nodes.values():
        if n.kind == "junction" and n.jkind == "reaction":
            for z in n.enz:
                if z.id not in enz and not hasattr(z, "attached"):
                    enz[z.id] = n
    return enz


def _pin_chain(m, nodes):
    """Main chain on row 0 (as the spine style does). Returns the pinned ids."""
    chain = R.main_chain(m)
    m.chain = chain
    for n in nodes:
        n.row = None
    pin, taken = set(), set()
    for j in chain:
        j.row = 0
        pin.add(j.id)
        taken.add(j.layer)
    outs, ins = defaultdict(list), defaultdict(list)
    for e in m.edges:
        if e.kind in ("prod", "xout"):
            outs[e.a.id].append(e.b)
        if e.kind in ("sub", "xin"):
            ins[e.b.id].append(e.a)
    ok = lambda x: not getattr(x, "side", None) and x in nodes  # noqa: E731
    for k, j in enumerate(chain[:-1]):
        link = [p for p in outs[j.id] if ok(p) and any(e.a is p and e.b is chain[k + 1] for e in m.edges if e.kind in ("sub", "xin"))]
        for p in link[:1]:
            if p.layer not in taken:  # a transport's cargo shares its column: only one node per column can sit on the spine
                p.row = 0
                pin.add(p.id)
                taken.add(p.layer)
    if chain:
        for n in [x for x in ins[chain[0].id] if ok(x) and getattr(x, "stub_of", None) is None][:1] + [x for x in outs[chain[-1].id] if ok(x)][:1]:
            if n.layer not in taken:
                n.row = 0
                pin.add(n.id)
                taken.add(n.layer)
    return pin


def _badges(J):
    return bool(getattr(J, "merge_note", "")) + bool(getattr(J, "note", ""))


def _vertical(m, nodes, enz, top=28, arcs=True):
    """Rows to y. A row grows upwards by the side arcs of its steps and downwards by their enzyme stacks. Returns the content height."""
    byrow = defaultdict(list)
    for n in nodes:
        byrow[n.row].append(n)
    rows = sorted(byrow)
    cur = top
    for r in rows:
        ns = byrow[r]
        hh = max(n.h for n in ns) / 2
        lv = []  # levels of arcs: lists of items
        if arcs:
            items = [dict(J=J, s=s, p=p, xl=J.x - 22 - (s.w if s else 0), xr=J.x + 22 + (p.w if p else 0),
                          ht=max(c.h for c in (s, p) if c))
                     for J in ns if J.kind == "junction" and J.jkind == "reaction" for s, p in getattr(J, "arc_pairs", [])]
            for it in sorted(items, key=lambda i: (i["xl"], str(i["J"].id))):
                for k, lst in enumerate(lv):
                    if all(it["xl"] >= o["xr"] + 8 or it["xr"] + 8 <= o["xl"] for o in lst):
                        lst.append(it)
                        it["lev"] = k
                        break
                else:
                    lv.append([it])
                    it["lev"] = len(lv) - 1
        lh = [max(i["ht"] for i in lst) + 12 for lst in lv]
        up = hh + (12 + sum(lh) if lh else 0)
        dn = hh
        stacks = {}
        for J in ns:
            if J.kind != "junction":
                continue
            zs = [z for z in getattr(J, "enz", []) if enz.get(z.id) is J] if J.jkind == "reaction" else []
            off = J.h / 2 + 14 + 15 * _badges(J)
            stacks[J.id] = (zs, off)
            dn = max(dn, off + sum(z.h + 8 for z in zs) + 4 if zs else J.h / 2 + 30 if getattr(J, "cross", "") else 0)
        cur += up
        for n in ns:
            n.y = cur
        for J in ns:
            if J.id in stacks:
                zs, off = stacks[J.id]
                y = J.y + off
                for z in zs:
                    z.x, z.y = J.x, y + z.h / 2
                    y += z.h + 8
        for k, lst in enumerate(lv):
            yc = cur - hh - 10 - sum(lh[:k]) - lh[k] / 2
            for it in lst:
                if it["s"]:
                    it["s"].x, it["s"].y = it["J"].x - 18 - it["s"].w / 2, yc
                if it["p"]:
                    it["p"].x, it["p"].y = it["J"].x + 18 + it["p"].w / 2, yc
        cur += dn + 8
    return cur + 14


def _normalize(nodes, margin=34):
    lo = min(n.x - getattr(n, "cw", n.w) / 2 if n.kind == "junction" else n.x - n.w / 2 for n in nodes)
    hi = max(n.x + n.w / 2 for n in nodes)
    for n in nodes:
        n.x += margin - lo
    return hi - lo + 2 * margin


def _arc_edge(e):
    """Side-molecule link: a quarter curve into (substrate) or out of (product) the top of its step."""
    if e.kind == "sub":
        c, J = e.a, e.b
        sx, sy, ex, ey = c.x + c.w / 2, c.y, J.x - 6, J.y - J.h / 2
        cx, cy = ex, sy
    else:
        c, J = e.b, e.a
        sx, sy, ex, ey = J.x + 6, J.y - J.h / 2, c.x - c.w / 2 - 3, c.y
        cx, cy = sx, ey
    return [(sx, sy), (cx, cy), (ex, ey)], f"M{sx:.1f},{sy:.1f} Q{cx:.1f},{cy:.1f} {ex:.1f},{ey:.1f} L{ex:.1f},{ey:.1f}"


def _text_note(m):
    mc = getattr(m, "main_comp", None)
    name = m.comps[mc]["name"] if mc in m.comps else ""
    return name if name and not name.startswith("unplaced") else "the compartment not stated"


# ------------------------------------------------------------------------------------------------ arcs
class Arcs:
    name = "arcs"

    def prep(self, m):
        cargo = {x.id for e in m.edges if e.kind in ("xin", "xout") for x in (e.a, e.b)}
        for J in [n for n in list(m.nodes.values()) if n.kind == "junction" and n.jkind == "reaction"]:
            J.sidec = {"sub": [], "prod": []}
            for kind, end in (("sub", "a"), ("prod", "b")):
                es = [e for e in m.edges if e.kind == kind and (e.b if kind == "sub" else e.a) is J]
                side = [e for e in es if _tok(m, getattr(e, end)) and getattr(e, end).id not in cargo]
                if len(side) == len(es):  # nothing but side molecules: draw them as the step's own molecules
                    continue
                for e in side:
                    n = getattr(e, end)
                    cid = n.id + (("side", J.label),)
                    c = m.nodes.get(cid)
                    if c is None:
                        c = R.Node(cid, n.kind, n.label, n.comp, n.ent, n.cls)
                        c.et, c.cur, c.side, c.tok, c.full = n.et, True, J, _tok(m, n), n.full
                        m.nodes[cid] = c
                        m.comps[n.comp]["nodes"].append(c)
                    setattr(e, end, c)
                    e.fixed = lambda e=e: _arc_edge(e)
                    lst = J.subs if kind == "sub" else J.prods
                    lst[:] = [c if x is n else x for x in lst]
                    J.sidec[kind].append(c)
        used = {id(x) for e in m.edges for x in (e.a, e.b)}
        for n in [n for n in m.nodes.values() if n.kind != "junction" and id(n) not in used and not getattr(n, "side", None)]:
            del m.nodes[n.id]
            m.comps[n.comp]["nodes"].remove(n)

    def layout(self, m):
        pred = R.prep_edges(m)
        allnodes = list(m.nodes.values())
        clones = [n for n in allnodes if getattr(n, "side", None)]
        enz = _enzymes(m)
        skel = [n for n in allnodes if n not in clones and n.id not in enz]
        for n in clones:
            n.layer = n.side.layer
        for J in [n for n in skel if n.kind == "junction" and n.jkind == "reaction"]:
            ps = list(J.sidec["prod"])
            pairs = []
            for s in J.sidec["sub"]:
                t = next((p for p in ps if (s.tok, p.tok) in PAIRS), None)
                if t is not None:
                    ps.remove(t)
                pairs.append((s, t))
            J.arc_pairs = pairs + [(None, p) for p in ps]
        for n in m.nodes.values():
            if n.kind == "junction" and n.jkind == "transport":
                n.cross = R.cross_caption(m, n)
        _chips(m, allnodes)
        pin = _pin_chain(m, skel)
        R.region_rows(m, skel, pred, pinned=pin)
        _cols(skel, 0)
        for z, J in ((n, enz[n.id]) for n in allnodes if n.id in enz):
            z.layer = J.layer
        H = _vertical(m, skel, enz, arcs=True)
        W = _normalize(skel + clones + [n for n in allnodes if n.id in enz])
        m.regions, m.cell_boxes = [], []
        return dict(W=W, H=H, kind="arcs", spine_rows=[], rowh=0, tiers=1, xcap=True)

    def background(self, m, lay):
        return f'<text class="spinecomp" x="10" y="18">all in {escape(_text_note(m))} unless labelled</text>'


# ------------------------------------------------------------------------------------------------ regions
def _regions(m):
    """Regions in drawing order, and the node -> region map. Spellings of one place share a region (display_family)."""
    fam = lambda ck: (R.display_family(m.comps[ck]["name"], m.comps[ck]["role"]), m.comps[ck]["group"])  # noqa: E731
    gap = {}
    for J in [n for n in m.nodes.values() if n.kind == "junction" and n.jkind == "transport"]:
        if J.comp in m.comps:
            continue
        if not J.pairs:  # a transport with no cargo has no two sides: an ordinary step of the unplaced region
            J.comp = ("none",)
            for z in J.pillnodes:
                z.comp = J.comp
            continue
        _, a, b = J.pairs[0]
        if fam(a) == fam(b):  # a transport inside one place: an ordinary step of that region
            J.comp = a
            for z in J.pillnodes:
                z.comp = a
        else:
            gap[J.id] = (fam(a), fam(b))
            for z in J.pillnodes:
                gap[z.id] = gap[J.id]
    regs = {}
    for n in m.nodes.values():
        if n.id in gap:
            continue
        f = fam(n.comp)
        if f not in regs:
            c = m.comps[n.comp]
            regs[f] = R.Region(f, c["name"], c["role"], c["group"] or "")
            regs[f].names, regs[f].ranks, regs[f].nodes = [], [], []
        L = regs[f]
        L.nodes.append(n)
        nm = m.comps[n.comp]["name"]
        if nm not in L.names:
            L.names.append(nm)
            L.ranks.append(R.order_key(m.comps[n.comp]))
    order = sorted(regs.values(), key=lambda L: (min(L.ranks), str(L.key)))
    return order, regs, gap, fam


class Regions:
    name = "regions"

    def prep(self, m):
        pass

    def layout(self, m):
        pred = R.prep_edges(m)
        order, regs, gap, fam = _regions(m)
        allnodes = list(m.nodes.values())
        for L in order:
            R.region_rows(m, L.nodes, pred)
        gj = [n for n in allnodes if n.id in gap and n.kind == "junction"]
        for J in gj:
            J.cross = R.cross_caption(m, J)
            J.cw = J.w + 12 + 2 * sum(z.w + 8 for z in J.pillnodes)
        _cols(allnodes, 0)
        pos = {id(L): i for i, L in enumerate(order)}
        rowh = max(n.h for n in allnodes) + R.ROWGAP
        gaps = defaultdict(list)
        for J in gj:
            gaps[min(pos[id(regs[gap[J.id][0]])], pos[id(regs[gap[J.id][1]])])].append(J)
        y = 26
        for i, L in enumerate(order):
            rows = [n.row for n in L.nodes]
            L.minrow, L.nrows = min(rows), max(rows) - min(rows) + 1
            L.alias = [("also written: " + ", ".join(L.names[1:]))] if len(L.names) > 1 else []
            L.alias = R.wrap(L.alias[0], 340, 2)[0] if L.alias else []
            L.head = 24 + 13 * len(L.alias)
            L.y, L.h = y, L.head + L.nrows * rowh + 10
            for n in L.nodes:
                n.y = L.y + L.head + (n.row - L.minrow + 0.5) * rowh
            y += L.h
            gs = gaps.get(i, [])
            if i + 1 < len(order):
                ph = max((z.h for J in gs for z in J.pillnodes), default=0)
                jy = max(24, ph / 2 + 6)
                for J in gs:
                    J.y = y + jy
                    x = J.x + J.w / 2 + 8
                    for z in J.pillnodes:
                        z.x, z.y = x + z.w / 2, J.y
                        x += z.w + 8
                y += (jy + max(ph / 2, J.h / 2 + 30) + 6) if gs else 20
        for L in order:
            lo = min(n.x - (n.w / 2) for n in L.nodes) - 20
            hi = max(n.x + n.w / 2 for n in L.nodes) + 20
            hi = max(hi, lo + R.tw(L.label) * 1.1 + 34)
            L.x, L.w = lo, hi - lo
        right = max(L.x + L.w for L in order)
        for J in gj:
            right = max(right, max([z.x + z.w / 2 for z in J.pillnodes] + [J.x + J.w / 2]) + 20)
        shift = 30 - min(L.x for L in order)
        for n in allnodes:
            n.x += shift
        for L in order:
            L.x += shift
        m.regions, m.cell_boxes = order, []
        m.gapjs = [(J, order[min(pos[id(regs[gap[J.id][0]])], pos[id(regs[gap[J.id][1]])])],
                    order[max(pos[id(regs[gap[J.id][0]])], pos[id(regs[gap[J.id][1]])])]) for J in gj]
        m.chain = []
        return dict(W=right + shift + 30, H=y + 10, kind="regions", spine_rows=[], rowh=rowh, tiers=1, xcap=bool(gj))

    def background(self, m, lay):
        out = []
        for L in m.regions:
            mt = R.membrane_type(" ".join(L.names)) if L.role in ("organelle", "membrane") else ""
            lab = "compartment not stated" if L.role == "auto" else L.label
            out.append(f'<g class="band {L.role}{" " + mt if mt else ""}" data-comp="{escape(L.label)}"><rect class="bg" x="{L.x:.1f}" y="{L.y:.1f}" '
                       f'width="{L.w:.1f}" height="{L.h:.1f}" rx="16" style="stroke:var(--ml,var(--sepline));stroke-width:1.4"/>')
            if mt in R.DOUBLE:
                out.append(f'<rect class="orgline2 {mt}" x="{L.x + 4:.1f}" y="{L.y + 4:.1f}" width="{L.w - 8:.1f}" height="{L.h - 8:.1f}" rx="13"/>')
            out.append(f'<text class="blabel" x="{L.x + 14:.1f}" y="{L.y + 18:.1f}">{escape(lab)}</text>')
            for i, t in enumerate(L.alias):
                out.append(f'<text class="bsub" x="{L.x + 14:.1f}" y="{L.y + 31 + 13 * i:.1f}">{escape(t)}</text>')
            if L.sub:
                out.append(f'<text class="bsub" x="{L.x + L.w - 12:.1f}" y="{L.y + 16:.1f}" text-anchor="end">{escape(L.sub)}</text>')
            out.append("</g>")
        for J, A, B in getattr(m, "gapjs", []):  # the shared edge: a dashed line through the step that crosses it
            x0, x1 = min(A.x, B.x), max(A.x + A.w, B.x + B.w)
            out.append(f'<line class="ifaceline" x1="{x0 + 8:.1f}" x2="{x1 - 8:.1f}" y1="{J.y:.1f}" y2="{J.y:.1f}"/>')
        return "".join(out)


# ------------------------------------------------------------------------------------------------ cycle + fan
def _sccs(ids, succ):
    """Tarjan (iterative); ids in a fixed order, so the result is deterministic."""
    idx, low, on, stack, out, n = {}, {}, set(), [], [], [0]
    for root in ids:
        if root in idx:
            continue
        work = [(root, iter(succ[root]))]
        idx[root] = low[root] = n[0]
        n[0] += 1
        stack.append(root)
        on.add(root)
        while work:
            v, it = work[-1]
            for w in it:
                if w not in idx:
                    idx[w] = low[w] = n[0]
                    n[0] += 1
                    stack.append(w)
                    on.add(w)
                    work.append((w, iter(succ[w])))
                    break
                if w in on:
                    low[v] = min(low[v], idx[w])
            else:
                work.pop()
                if work:
                    low[work[-1][0]] = min(low[work[-1][0]], low[v])
                if low[v] == idx[v]:
                    comp = []
                    while True:
                        w = stack.pop()
                        on.discard(w)
                        comp.append(w)
                        if w == v:
                            break
                    out.append(comp)
    return out


def find_cycles(m, nodes):
    """Cycles of the flow (a path that returns to its start), as ordered node lists with at least two steps. Side molecules do not
    count as links (ATP -> ADP -> ATP is not a pathway cycle). Pills, enzymes and regulation links are not part of the flow."""
    byid = {n.id: n for n in nodes if n.kind == "junction" or (n.kind == "compound" and not _tok(m, n))}
    succ = defaultdict(list)
    for e in m.edges:
        if e.kind in FLOW and e.a.id in byid and e.b.id in byid and e.b.id not in succ[e.a.id]:
            succ[e.a.id].append(e.b.id)
    rings = []
    for comp in _sccs(sorted(byid, key=lambda i: (byid[i].layer, str(i))), succ):
        cs = set(comp)
        if len(cs) < 4 or sum(byid[i].kind == "junction" for i in cs) < 2:
            continue
        start = min(cs, key=lambda i: (byid[i].layer, byid[i].kind == "junction", str(i)))

        def back(v, seen):  # can v get back to start through unvisited nodes of the cycle?
            todo, done = [v], {v}
            while todo:
                u = todo.pop()
                for w in succ[u]:
                    if w == start:
                        return True
                    if w in cs and w not in seen and w not in done:
                        done.add(w)
                        todo.append(w)
            return False

        path, seen = [start], {start}
        while True:
            nxt = [w for w in succ[path[-1]] if w in cs and w not in seen and back(w, seen | {w})]
            if not nxt:
                break
            path.append(nxt[0])
            seen.add(nxt[0])
        if len(path) >= 4 and sum(byid[i].kind == "junction" for i in path) >= 2 and start in succ[path[-1]]:
            rings.append([byid[i] for i in path])
    return rings


def _fan_rows(m, nodes, pin):
    """Rows by flow: a branch point's steps fan out symmetrically around its row; a step joined from several places sits
    at their mean; sources sit at the row of the step they feed."""
    ids = {n.id for n in nodes}
    succs, preds = defaultdict(list), defaultdict(list)
    for e in m.edges:
        if e.kind in FLOW and e.a.id in ids and e.b.id in ids:
            if e.b not in succs[e.a.id]:
                succs[e.a.id].append(e.b)
            if e.a not in preds[e.b.id]:
                preds[e.b.id].append(e.a)
    occ = {(n.layer, n.row) for n in nodes if n.id in pin}
    alt = lambda k: (k // 2 + 1) * (-1 if k % 2 == 0 else 1)  # noqa: E731
    def free(n, pref):
        r, step = pref, 0
        while (n.layer, r) in occ:
            step += 1
            r = pref + ((step + 1) // 2) * (1 if step % 2 else -1)
        occ.add((n.layer, r))
        n.row = r
    def offset(p, n):
        kids = sorted(succs[p.id], key=lambda c: (c.layer, str(c.id)))
        k = len(kids)
        i = kids.index(n)
        if any(c.id in pin for c in kids):
            rest = [c for c in kids if c.id not in pin]
            return [1, -1, 2, -2, 3, -3, 4, -4][min(7, rest.index(n))] if n in rest else 0
        offs = list(range(-(k // 2), k // 2 + 1)) if k % 2 else [o for o in range(-(k // 2), k // 2 + 1) if o]
        return offs[i]
    defer = []
    sat_count = defaultdict(int)
    for n in sorted(nodes, key=lambda n: (n.layer, 0 if n.kind == "junction" else 1 if n.kind == "compound" else 2, str(n.id))):
        if n.id in pin:
            continue
        att, sat, stub = getattr(n, "attached", None), getattr(n, "sat", None), getattr(n, "stub_of", None)
        if att is not None and att.row is not None and att.id in ids:
            free(n, att.row + alt(att.pillnodes.index(n)))
        elif stub is not None and stub.row is not None and stub.id in ids:
            taken = {alt(k) for k in range(len(stub.enz))}
            free(n, stub.row + [d for d in (1, -1, 2, -2, 3, -3) if d not in taken][stub.stubs.index(n)])
        elif sat is not None and sat.row is not None and sat.id in ids:
            free(n, sat.row + alt(sat_count[sat.id]))
            sat_count[sat.id] += 1
        elif preds[n.id]:
            ps = [p for p in preds[n.id] if p.row is not None]
            free(n, round(sum(p.row + offset(p, n) for p in ps) / len(ps)) if ps else 0)
        elif succs[n.id]:
            defer.append(n)
        else:
            free(n, 0)
    for n in defer:
        rs = [c.row for c in succs[n.id] if c.row is not None]
        free(n, round(sum(rs) / len(rs)) if rs else 0)


def _ring_edge(ring, cx, cy, R0, u, v, e):
    """Circle arc between two consecutive nodes of a cycle, from the edge of one to the edge of the next (quadratic pieces)."""
    def ang(n):
        return math.atan2(n.y - cy, n.x - cx)
    def margin(n, a):
        return (abs(math.sin(a)) * n.w / 2 + abs(math.cos(a)) * n.h / 2 + 4) / R0
    a0, a1 = ang(u), ang(v)
    while a1 <= a0:
        a1 += 2 * math.pi
    a0 += margin(u, a0)
    a1 -= margin(v, ang(v)) + (3 / R0 if e.kind in ("prod", "xout") else 0)
    k = max(2, int((a1 - a0) / 0.5) + 1)
    pts = [(cx + R0 * math.cos(a0 + (a1 - a0) * i / k), cy + R0 * math.sin(a0 + (a1 - a0) * i / k)) for i in range(k + 1)]
    ctl = [(cx + R0 / math.cos((a1 - a0) / (2 * k)) * math.cos(a0 + (a1 - a0) * (i + .5) / k),
            cy + R0 / math.cos((a1 - a0) / (2 * k)) * math.sin(a0 + (a1 - a0) * (i + .5) / k)) for i in range(k)]
    d = f"M{pts[0][0]:.1f},{pts[0][1]:.1f}" + "".join(f" Q{c[0]:.1f},{c[1]:.1f} {p[0]:.1f},{p[1]:.1f}" for c, p in zip(ctl, pts[1:]))
    d += f" L{pts[-1][0]:.1f},{pts[-1][1]:.1f}"
    return [pts[0]] + ctl + [pts[-1]], d


class CycleFan:
    name = "cyclefan"

    def prep(self, m):
        pass

    def layout(self, m):
        pred = R.prep_edges(m)
        allnodes = list(m.nodes.values())
        enz = _enzymes(m)
        skel = [n for n in allnodes if n.id not in enz]
        rings = find_cycles(m, skel)
        rid = {n.id for r in rings for n in r}
        rid |= {z.id for r in rings for n in r if n.kind == "junction" and n.jkind == "transport" for z in n.pillnodes}
        flat = [n for n in skel if n.id not in rid]
        for n in allnodes:
            if n.kind == "junction" and n.jkind == "transport":
                n.cross = R.cross_caption(m, n)
        _chips(m, allnodes)
        pin = _pin_chain(m, flat)
        _fan_rows(m, flat, pin)
        for n in flat:
            if n.row is None:
                n.row = 0
        for z, J in ((n, enz[n.id]) for n in allnodes if n.id in enz):
            z.layer = J.layer
        _cols(flat, 0) if flat else None
        H = _vertical(m, flat, {k: v for k, v in enz.items() if v.id not in rid}, arcs=False) if flat else 24
        placed = flat + [n for n in allnodes if n.id in enz and enz[n.id].id not in rid]
        W = _normalize(placed) if placed else 400
        # cycles: below the flow, one circle each, side by side; a step's enzymes sit outside the circle on its radius
        cx0, ringinfo, ybot = 30, [], H + 20
        for r in rings:
            tot = sum((n.w + n.h) / 2 + 46 for n in r)
            R0 = max(110.0, tot / (2 * math.pi))
            ext = 40
            for n in r:
                if n.kind == "junction" and n.jkind == "reaction":
                    zs = [z for z in n.enz if enz.get(z.id) is n]
                    ext = max(ext, sum(max(z.w, z.h) + 8 for z in zs) + 30)
            cx, cy = cx0 + R0 + ext + 60, ybot + R0 + ext + 24
            for i, n in enumerate(r):
                a = -math.pi / 2 + 2 * math.pi * i / len(r)
                n.x, n.y = cx + R0 * math.cos(a), cy + R0 * math.sin(a)
                if n.kind == "junction" and n.jkind == "reaction":
                    d = 12 + n.h / 2
                    for z in [z for z in n.enz if enz.get(z.id) is n]:
                        d += (abs(math.cos(a)) * z.w / 2 + abs(math.sin(a)) * z.h / 2) + 2
                        z.x, z.y = cx + (R0 + d) * math.cos(a), cy + (R0 + d) * math.sin(a)
                        d += (abs(math.cos(a)) * z.w / 2 + abs(math.sin(a)) * z.h / 2) + 6
                if n.kind == "junction" and n.jkind == "transport":
                    d = 14 + n.h / 2
                    for z in n.pillnodes:
                        d += abs(math.cos(a)) * z.w / 2 + abs(math.sin(a)) * z.h / 2 + 2
                        z.x, z.y = cx + (R0 + d) * math.cos(a), cy + (R0 + d) * math.sin(a)
                        d += abs(math.cos(a)) * z.w / 2 + abs(math.sin(a)) * z.h / 2 + 6
                e = next((e for e in m.edges if e.kind in FLOW and e.a is n and e.b is r[(i + 1) % len(r)]), None)
                if e is not None:
                    e.fixed = lambda e=e, u=n, v=r[(i + 1) % len(r)], cx=cx, cy=cy, R0=R0: _ring_edge(None, cx, cy, R0, u, v, e)
            for n in r:
                for z in (n.enz if n.kind == "junction" and n.jkind == "reaction" else []):
                    if enz.get(z.id) is n:
                        z.layer = n.layer
            ringinfo.append((cx, cy, R0))
            cx0 = cx + R0 + ext + 40
            W = max(W, cx0)
        if ringinfo:
            ybot = max(cy + R0 + ext + 30 for cx, cy, R0 in ringinfo)
        m.regions, m.cell_boxes, m.rings = [], [], ringinfo
        H = max(H, ybot)
        return dict(W=W, H=H, kind="cyclefan", spine_rows=[], rowh=0, tiers=1, xcap=True, rings=ringinfo)

    def background(self, m, lay):
        out = [f'<text class="spinecomp" x="10" y="18">all in {escape(_text_note(m))} unless labelled</text>']
        for cx, cy, R0 in lay.get("rings", []):
            out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{R0:.1f}" style="fill:none;stroke:var(--r-extra);stroke-width:16"/>')
        return "".join(out)


def register():
    R.PROTO.update(arcs=Arcs(), regions=Regions(), cyclefan=CycleFan())


register()
