"""SBML Layout v1 + Render v1 from the drawing the server serves (VIS-37 phase 2). Stdlib only, deterministic.

``layout_el(exporter, geometry)`` returns the ``layout:listOfLayouts`` element ``sbml.sbml_text(model, layout=geometry)`` appends to
the model. ``geometry`` is ``vision.diagram.drawing_geometry``: the coordinates the renderer chose for the SVG, so the SBML carries the
same picture. Nothing here invents a position.

Ids. A species glyph points at the exporter's species id for one (entity, compartment); the pair is found from the reaction it hangs on
(the exporter's ``rxrec``: the species each reaction or transport wrote), by position when the drawing and the SBML list the same number of
participants, else by name. Several glyphs may point at one species (side-molecule and enzyme copies are separate drawn nodes), and a node
may carry two glyphs when the SBML kept two species for what the drawing draws once (a spelling the SBML builder does not resolve). A
reaction glyph points at ``r_<payload index + 1>`` / ``t_<...>``; identical steps the drawing merged into one junction each get a reaction
glyph on that junction. A regulator the drawing draws onto a step (activator, inhibitor or other modifier line) gets a species reference glyph
from that step's reaction glyph, in the layout whose view draws it; each merged member glyphs only its own regulators. Compartment glyphs are the drawn place boxes; a compartment the drawing draws no box for (spine style, or a tissue
or cell type that holds no molecule) gets the box around its molecules and nested compartment boxes, and none at all when it has
neither (never a page-size box; ``exporter.layout_stats`` counts each). Interactions have no SBML core object and so no glyph (the SBML lists them in its annotation).
Glyph ids start with ``g_``; the Render information is one local ``renderInformation`` whose styles follow the drawing's palette by role.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from .sbml import UNSPEC_ID, El, _lkey

LAYOUT_NS = "http://www.sbml.org/sbml/level3/version1/layout/version1"
RENDER_NS = "http://www.sbml.org/sbml/level3/version1/render/version1"
XSI_NS = "http://www.w3.org/2001/XMLSchema-instance"
PAD = 12.0  # around the molecules / nested compartments of a compartment the drawing gives no box
MOD_ROLES = ("modifier", "activator", "inhibitor")  # layout roles of a modifier's line; all are styled as the catalyst line
KIND_ROLE = {"compound": "compound", "protein": "protein", "complex": "complex", "nucleic": "nucleic"}


def _n(v: float) -> str:
    return "%.1f" % v


def _lst(tag: str, kids: List[Optional[El]]) -> Optional[El]:
    kids = [k for k in kids if k is not None]
    return El(tag, kids=kids) if kids else None


def _box(b: Tuple[float, float, float, float]) -> El:
    return El("layout:boundingBox", kids=[El("layout:position", {"layout:x": _n(b[0]), "layout:y": _n(b[1])}),
                                           El("layout:dimensions", {"layout:width": _n(b[2]), "layout:height": _n(b[3])})])


def _pt(tag: str, p: Tuple[float, float]) -> El:
    return El(tag, {"layout:x": _n(p[0]), "layout:y": _n(p[1])})


def _segment(a: Tuple[float, float], b: Tuple[float, float], c1: Optional[Tuple[float, float]] = None,
             c2: Optional[Tuple[float, float]] = None) -> El:
    kids = [_pt("layout:start", a), _pt("layout:end", b)]
    if c1 is not None and c2 is not None:
        return El("layout:curveSegment", {"xsi:type": "CubicBezier"}, kids + [_pt("layout:basePoint1", c1), _pt("layout:basePoint2", c2)])
    return El("layout:curveSegment", {"xsi:type": "LineSegment"}, kids)


def curve(pts: List[Tuple[float, float]], rad: float = 9.0) -> Optional[El]:
    """The routed polyline as a layout curve, corners rounded as ``render.path_d`` draws them: straight parts are LineSegments, each
    rounded corner (a quadratic Bezier there) is the equal CubicBezier."""
    pts = [(float(x), float(y)) for x, y in pts]
    if len(pts) < 2:
        return None
    segs, cur = [], pts[0]
    for i in range(1, len(pts) - 1):
        p0, p1, p2 = pts[i - 1], pts[i], pts[i + 1]
        l1, l2 = math.dist(p0, p1), math.dist(p1, p2)
        if not l1 or not l2:
            continue
        r = min(rad, l1 / 2, l2 / 2)
        a = (p1[0] + (p0[0] - p1[0]) * r / l1, p1[1] + (p0[1] - p1[1]) * r / l1)
        b = (p1[0] + (p2[0] - p1[0]) * r / l2, p1[1] + (p2[1] - p1[1]) * r / l2)
        if a != cur:
            segs.append(_segment(cur, a))
        segs.append(_segment(a, b, (a[0] + 2 / 3 * (p1[0] - a[0]), a[1] + 2 / 3 * (p1[1] - a[1])),
                             (b[0] + 2 / 3 * (p1[0] - b[0]), b[1] + 2 / 3 * (p1[1] - b[1]))))
        cur = b
    if pts[-1] != cur or not segs:
        segs.append(_segment(cur, pts[-1]))
    return El("layout:curve", kids=[El("layout:listOfCurveSegments", kids=segs)])


def _union(boxes: List[Tuple[float, float, float, float]], pad: float = 0.0) -> Tuple[float, float, float, float]:
    x0, y0 = min(b[0] for b in boxes) - pad, min(b[1] for b in boxes) - pad
    x1, y1 = max(b[0] + b[2] for b in boxes) + pad, max(b[1] + b[3] for b in boxes) + pad
    return x0, y0, x1 - x0, y1 - y0


def _auto_boxes(todo: List[str], held: Dict[str, List[Tuple[float, float, float, float]]], parent: Dict[str, str],
                cg: List[Tuple[str, Tuple[float, float, float, float], str, str]]) -> List[Tuple[str, Tuple[float, float, float, float], str]]:
    """Boxes for compartments the drawing draws none for: the union (plus PAD) of the glyphs of its molecules and of its child compartment
    boxes (drawn or built here, children first). One with neither gets no box (VIS-46: no page-size glyph). Returns (id, box, stat key)."""
    out: List[Tuple[str, Tuple[float, float, float, float], str]] = []
    boxes = {x[0]: x[1] for x in cg}
    todo = list(todo)
    while todo:
        ready = [c for c in todo if not any(parent.get(k) == c for k in todo)] or todo  # ponytail: a parent cycle falls back to the rest
        for cid in ready:
            kids = [boxes[k] for k in boxes if parent.get(k) == cid]
            if held.get(cid) or kids:
                boxes[cid] = _union(list(held.get(cid, [])) + kids, PAD)
                out.append((cid, boxes[cid], "molecules" if held.get(cid) else "nested"))
        todo = [c for c in todo if c not in ready]
    return out


def layout_el(ex: Any, g: Dict[str, Any]) -> El:
    """One layout of the default view; when the drawing also holds the other view of its regulation toggle (``g["full"]``: with the links when
    the default hides them, without them when it draws them), a second layout of it. ``exporter.layout_stats`` / ``layout_stats_full`` count what each did."""
    views = [g] + ([g["full"]] if g.get("full") else [])
    lays = [_one(ex, v, k + 1) for k, v in enumerate(views)]
    gone = set(ex.layout_stats["species_without_glyph"])
    if g.get("full"):
        gone &= set(ex.layout_stats_full["species_without_glyph"])
    if gone:  # declared species the drawing shows nowhere: listed in a labelled strip under the first layout, so none is left without a glyph
        lays[0] = _one(ex, g, 1, sorted(gone))
    return El("layout:listOfLayouts", {"xmlns:xsi": XSI_NS}, lays)


STRIP_W, STRIP_H, STRIP_GAP = 170.0, 28.0, 10.0


def _one(ex: Any, g: Dict[str, Any], n_view: int, strip: Optional[List[str]] = None) -> El:
    P = "g_" if n_view == 1 else "g%d_" % n_view  # glyph, layout and render ids start with this
    nodes: List[Dict[str, Any]] = g["nodes"]
    comps: List[Dict[str, Any]] = g["comps"]
    box = lambda n: (n["x"], n["y"], n["w"], n["h"])  # noqa: E731
    stats: Dict[str, Any] = {"nodes": sum(1 for n in nodes if n["kind"] != "junction"), "nodes_without_species": [], "species_without_glyph": [],
                             "reactions_without_glyph": [], "compartments": {"region": 0, "cell_box": 0, "molecules": 0, "nested": 0},
                             "members_without_sbml_reaction": [], "unmatched_refs": 0, "name_fallback_reactions": 0, "second_species_on_node": 0}
    setattr(ex, "layout_stats" if n_view == 1 else "layout_stats_full", stats)

    # ---- compartments: drawing compartment index -> SBML compartment id ----------------------------------------------------
    cids = {c["id"] for c in ex.comps.values()}
    if any(s["lk"] is None for s in ex.species.values()) or not ex.comps:
        cids.add(UNSPEC_ID)

    def comp_id(ci: Optional[int]) -> Optional[str]:
        if ci is None:
            return None
        place = comps[ci].get("place") or ""
        if not place:
            return UNSPEC_ID if UNSPEC_ID in cids else None
        c = ex.comps.get(ex.ck(place))
        return c["id"] if c else None

    # ---- species and reaction glyph plan ------------------------------------------------------------------------------------
    ent_name = {(n["et"], n["ent"]): n["name"] for n in nodes if n["kind"] != "junction"}
    by_j: Dict[Tuple[int, str], List[Dict[str, Any]]] = defaultdict(list)  # (junction, edge kind) -> edges
    for e in g["edges"]:
        if e["kind"] in ("sub", "cat", "xin"):
            by_j[(e["b"], e["kind"])].append(dict(e, node=e["a"], j=e["b"]))
        elif e["kind"] in ("prod", "xout"):
            by_j[(e["a"], e["kind"])].append(dict(e, node=e["b"], j=e["a"]))
        elif e["kind"] in ("act", "inh", "assoc") and nodes[e["b"]]["kind"] == "junction":  # OQ-13: a regulator drawn onto a step
            by_j[(e["b"], "reg")].append(dict(e, node=e["a"], j=e["b"]))

    def pair(refs: List[List[str]], written: List[Dict[str, Any]]) -> List[Tuple[List[str], Optional[Dict[str, Any]]]]:
        if len(refs) == len(written):  # the drawing and the SBML list the same participants, in the data's order
            return list(zip(refs, written))
        stats["name_fallback_reactions"] += 1
        out, used = [], set()
        for r in refs:
            nm = _lkey(ent_name.get((r[0], r[1]), ""))
            k = next((i for i, s in enumerate(written) if i not in used and _lkey(s["ent"].name) == nm), None)
            if k is not None:
                used.add(k)
            out.append((r, written[k] if k is not None else None))
        return out

    def same(node: Dict[str, Any], ref: List[str]) -> bool:
        return node.get("et") == ref[0] and node.get("ent") == ref[1]

    def by_name(node: Dict[str, Any], written: List[Tuple[Dict[str, Any], str]]) -> Optional[Dict[str, Any]]:
        return next((s for s, _ in written if _lkey(s["ent"].name) == _lkey(node["name"])), None)

    sg: Dict[Tuple[int, str], str] = {}  # (node index, species id) -> glyph id
    rglyphs: List[Dict[str, Any]] = []  # one per SBML reaction: {"id", "reaction", "j", "refs": [(role, edge, species id)]}

    def want(ni: int, s: Dict[str, Any]) -> None:
        if (ni, s["id"]) not in sg:
            sg[(ni, s["id"])] = P + "s_%d" % (len(sg) + 1)

    for j, jn in enumerate(nodes):
        if jn["kind"] != "junction":
            continue
        members = jn.get("members") or [{"payload_index": jn.get("payload_index"), "transport": True}]  # identical transports drawn once list each
        for mem in members:
            rid = ("r_%d" if not mem.get("transport") else "t_%d") % ((mem["payload_index"] or 0) + 1)
            rec = ex.rxrec.get(rid)
            if rec is None:
                stats["members_without_sbml_reaction"].append(rid)
                continue
            refs: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []  # (glyph role, edge, species)
            if mem.get("transport"):
                for kind, written, role in (("xin", rec["reactants"], "substrate"), ("xout", rec["products"], "product")):
                    s, es = written[0], by_j.get((j, kind), [])
                    hit = [e for e in es if _lkey(nodes[e["node"]]["name"]) == _lkey(s["ent"].name)] or (es if len(es) == 1 else [])
                    hit = [e for e in hit if comp_id(nodes[e["node"]]["comp"]) == s["cid"]] or hit
                    refs += [(role, e, s) for e in hit[:1]]
                refs += [("modifier", e, s) for e in by_j.get((j, "cat"), []) for s in [by_name(nodes[e["node"]], rec["mods"])] if s is not None]
            else:
                for kind, key, written in (("sub", "left", rec["reactants"]), ("prod", "right", rec["products"])):
                    seen: Dict[Tuple[str, str], int] = defaultdict(int)
                    for ref, s in pair(mem[key], written):
                        cand = [e for e in by_j.get((j, kind), []) if same(nodes[e["node"]], ref)]
                        if s is None or not cand:
                            stats["unmatched_refs"] += 1
                            continue
                        e = cand[min(seen[tuple(ref)], len(cand) - 1)]
                        seen[tuple(ref)] += 1
                        side = nodes[e["node"]]["side"]
                        refs.append(((("sidesubstrate" if side else "substrate") if kind == "sub" else ("sideproduct" if side else "product")), e, s))
                for ref in mem["enz"]:
                    for e in [e for e in by_j.get((j, "cat"), []) if same(nodes[e["node"]], ref)][:1]:
                        s = by_name(nodes[e["node"]], rec["mods"])
                        if s is not None:
                            refs.append(("modifier", e, s))
                        else:
                            stats["unmatched_refs"] += 1
                # a regulator the data states for this member, when this view draws it (the view without the links draws none: no glyph)
                for ref in mem.get("reg", []):
                    for e in [e for e in by_j.get((j, "reg"), []) if same(nodes[e["node"]], ref) and e["kind"] == ref[3]][:1]:
                        s = by_name(nodes[e["node"]], rec["mods"])
                        if s is not None:
                            refs.append(({"act": "activator", "inh": "inhibitor"}.get(ref[3], "modifier"), e, s))
                        else:
                            stats["unmatched_refs"] += 1
            for _role, e, s in refs:
                want(e["node"], s)
            rglyphs.append({"id": P + "r_%d" % (len(rglyphs) + 1), "reaction": rid, "j": j, "refs": refs, "dir": rec.get("dir", ">")})
    carried = {ni for ni, _ in sg}
    for ni, n in enumerate(nodes):  # a node no reaction reached: by its name and place, when the SBML has that species
        if n["kind"] == "junction" or ni in carried:
            continue
        e = ex.entity(n["name"], create=False, hint=n.get("et") or "")
        place = comps[n["comp"]].get("place") if n["comp"] is not None else ""
        s = ex.species.get((e.n, ex.ck(place) if place else None)) if e is not None else None
        if s is not None:
            want(ni, s)
    for ni, n in enumerate(nodes):
        if n["kind"] != "junction" and ni not in {k for k, _ in sg}:
            stats["nodes_without_species"].append(n["label"])
    stats["second_species_on_node"] = len(sg) - len({k for k, _ in sg})

    # ---- compartment glyphs --------------------------------------------------------------------------------------------------
    cg: List[Tuple[str, Tuple[float, float, float, float], str, str]] = []  # (compartment id, box, role, label)
    for r in g["regions"]:
        if r["kind"] == "iface":
            continue
        for cid in dict.fromkeys(comp_id(nodes[i]["comp"]) for i in r["nodes"] if comp_id(nodes[i]["comp"])):
            cg.append((cid, (r["x"], r["y"], r["w"], r["h"]), "compartment-" + r["role"], r["label"]))
            stats["compartments"]["region"] += 1
    for cb in g["cell_boxes"]:
        c = ex.comps.get(ex.ck(cb["name"])) if cb["name"] != "cell" else None
        if c is not None:
            cg.append((c["id"], (cb["x"], cb["y"], cb["w"], cb["h"]), "compartment-cellbox", cb["name"]))
            stats["compartments"]["cell_box"] += 1
    parent: Dict[str, str] = {}
    for k, c in ex.comps.items():
        for m in c["members"]:
            up = ex.parent_of.get(m)
            if up and ex.ck(up) in ex.comps and ex.ck(up) != k:
                parent[c["id"]] = ex.comps[ex.ck(up)]["id"]
    held: Dict[str, List[Tuple[float, float, float, float]]] = defaultdict(list)
    sp_cid = {s["id"]: s["cid"] for s in ex.species.values()}
    for ni, sid in sg:  # members are the drawn species glyphs, by the species' own SBML compartment (an unplaced node still holds its species)
        held[sp_cid[sid]].append(box(nodes[ni]))
    for cid, b, kind in _auto_boxes([c for c in sorted(cids) if c not in {x[0] for x in cg}], held, parent, cg):
        cg.append((cid, b, "compartment-auto", ""))
        stats["compartments"][kind] += 1

    # ---- elements ----------------------------------------------------------------------------------------------------------------
    texts: List[El] = []

    def text_glyph(of: str, label: str, b: Tuple[float, float, float, float]) -> None:
        texts.append(El("layout:textGlyph", {"layout:id": P + "t_%d" % (len(texts) + 1), "layout:graphicalObject": of, "layout:text": label,
                                             "render:objectRole": "label"}, [_box(b)]))

    by_role: Dict[str, List[str]] = defaultdict(list)  # object role -> glyph ids: the Render styles name their glyphs (viewers match on the ids)
    cgs = []
    for i, (cid, b, role, label) in enumerate(cg, 1):
        gid = P + "c_%d" % i
        by_role[role].append(gid)
        cgs.append(El("layout:compartmentGlyph", {"layout:id": gid, "layout:compartment": cid, "render:objectRole": role}, [_box(b)]))
        if label:
            text_glyph(gid, label, (b[0] + 8, b[1] + 4, max(20.0, min(b[2] - 16, 240.0)), 18.0))
    sgs = []
    for (ni, sid), gid in sg.items():
        n = nodes[ni]
        role = "compound-side" if n["kind"] == "compound" and n["side"] else KIND_ROLE.get(n["kind"], "compound")
        by_role[role].append(gid)
        sgs.append(El("layout:speciesGlyph", {"layout:id": gid, "layout:species": sid, "render:objectRole": role}, [_box(box(n))]))
        text_glyph(gid, n["label"], box(n))
    height = float(g["H"])
    if strip:  # not a drawn position: a row of labelled boxes below the canvas for species no node of the drawing stands for
        cols = max(1, int(float(g["W"]) // (STRIP_W + STRIP_GAP)))
        y0 = height + 30.0
        texts.append(El("layout:textGlyph", {"layout:id": P + "t_%d" % (len(texts) + 1), "layout:text": "Species the drawing does not show (listed here, not placed in the drawing)",
                                             "render:objectRole": "label"}, [_box((8.0, y0 - 22.0, min(float(g["W"]) - 16, 520.0), 18.0))]))
        by_id = {s["id"]: s for s in ex.species.values()}
        for k, sid in enumerate(strip):
            gid = P + "s_%d" % (len(sg) + k + 1)
            kind = by_id[sid]["ent"].kind
            role = {"protein": "protein", "complex": "complex", "nucleic_acid": "nucleic"}.get(kind, "compound")
            b = (8.0 + (k % cols) * (STRIP_W + STRIP_GAP), y0 + (k // cols) * (STRIP_H + STRIP_GAP), STRIP_W, STRIP_H)
            by_role[role].append(gid)
            sgs.append(El("layout:speciesGlyph", {"layout:id": gid, "layout:species": sid, "render:objectRole": role}, [_box(b)]))
            text_glyph(gid, by_id[sid]["ent"].name, b)
        height = y0 + ((len(strip) - 1) // cols + 1) * (STRIP_H + STRIP_GAP) + 10.0
    rgs = []
    nref = 0
    for rg in rglyphs:
        jn = nodes[rg["j"]]
        b = box(jn)
        by_role[jn["jkind"]].append(rg["id"])
        srgs = []
        for role, e, s in rg["refs"]:
            nref += 1
            orole = "catalyst" if role in MOD_ROLES else _head_role(role, rg["dir"])
            by_role[orole].append(P + "x_%d" % nref)
            pts = e["pts"] or [[nodes[e["a"]]["x"] + nodes[e["a"]]["w"] / 2, nodes[e["a"]]["y"] + nodes[e["a"]]["h"] / 2],
                               [nodes[e["b"]]["x"] + nodes[e["b"]]["w"] / 2, nodes[e["b"]]["y"] + nodes[e["b"]]["h"] / 2]]
            srgs.append(El("layout:speciesReferenceGlyph", {
                "layout:id": P + "x_%d" % nref, "layout:speciesGlyph": sg[(e["node"], s["id"])],
                "layout:role": role, "render:objectRole": orole}, [curve(pts)]))
        rgs.append(El("layout:reactionGlyph", {"layout:id": rg["id"], "layout:reaction": rg["reaction"], "render:objectRole": jn["jkind"]},
                      [_box(b), _lst("layout:listOfSpeciesReferenceGlyphs", srgs)]))
        text_glyph(rg["id"], jn["label"], b)
    glyphed = {rg["reaction"] for rg in rglyphs}
    stats["reactions_without_glyph"] = sorted(r for r in ex.rxrec if r not in glyphed)
    stats["species_without_glyph"] = sorted(s["id"] for s in ex.species.values() if not any(sid == s["id"] for _, sid in sg))
    stats["species_in_strip"] = list(strip or [])
    lay = El("layout:layout", {"layout:id": P + "layout", "layout:name": "T2PW drawing (%s style)" % g["style"]},
             [El("layout:dimensions", {"layout:width": _n(g["W"]), "layout:height": _n(height)}),
              _lst("layout:listOfCompartmentGlyphs", cgs), _lst("layout:listOfSpeciesGlyphs", sgs), _lst("layout:listOfReactionGlyphs", rgs),
              _lst("layout:listOfTextGlyphs", texts), _render(g.get("palette") or {}, by_role, P)])
    return lay


def _head_role(role: str, d: str) -> str:
    """The Render object role of a reference glyph: ">" heads the product, "<>" both ends, "<" the substrate end only (the drawing's arrowheads)."""
    if role in ("substrate", "sidesubstrate") and "<" in d:
        return role + "-head"
    if role in ("product", "sideproduct") and d == "<":
        return role + "-none"
    return role


# ---- Render: one local renderInformation, styles by glyph role, colours from the renderer's palette -------------------------------
def _render(pal: Dict[str, str], by_role: Dict[str, List[str]], P: str = "g_") -> El:
    col = lambda k, d="#888888": pal.get(k, d)  # noqa: E731
    used: Dict[str, str] = {}

    def c(key: str, default: str = "#888888") -> str:
        cid = P + "col_" + key.replace("-", "_")  # an SId
        used[cid] = col(key, default)
        return cid

    def rect(rx: str) -> El:
        return El("render:rectangle", {"render:x": "0%", "render:y": "0%", "render:width": "100%", "render:height": "100%",
                                       "render:rx": rx, "render:ry": rx})

    def style(sid: str, roles: List[str], g: Dict[str, Any], shapes: Optional[List[El]] = None, kind: str = "") -> Optional[El]:
        ids = [i for r in roles for i in by_role.get(r, [])]
        if roles and not ids:
            return None  # no glyph has this role: no style
        a: Dict[str, Any] = {"render:id": P + sid.replace("-", "_")}
        if roles:  # role, type and the glyphs' own ids: whichever of the three a viewer matches on finds the style
            a.update({"render:roleList": " ".join(roles), "render:typeList": kind, "render:idList": " ".join(ids)})
        else:
            a["render:typeList"] = kind
        for s in shapes or []:  # a viewer may read a shape's own attributes only, not the group's: repeat them on each shape
            s.attrs.update({"render:" + k: v for k, v in g.items() if k in ("stroke", "stroke-width", "fill")})
        return El("render:style", a, [El("render:g", {"render:" + k: v for k, v in g.items()}, shapes or [])])

    styles = []
    for role, key in (("extra", "r-extra"), ("membrane", "r-membrane"), ("cytosol", "r-cytosol"), ("organelle", "r-organelle"), ("auto", "r-auto"),
                      ("cell", "r-cell"), ("periplasm", "r-periplasm"), ("iface", "r-iface")):
        styles.append(style("st_comp_" + role, ["compartment-" + role], {"stroke": c("sepline"), "stroke-width": "1", "fill": c(key, "#ECEDEF")}, [rect("2%")], "COMPARTMENTGLYPH"))
    styles.append(style("st_comp_cellbox", ["compartment-cellbox"], {"stroke": c("cellline"), "stroke-width": "1.5", "fill": c("r-cell")}, [rect("4%")], "COMPARTMENTGLYPH"))
    for role, fill, line, w, rx in (("compound", "c-fill", "c-line", "1.4", "50%"), ("compound-side", "node-bg", "c-line", "1.6", "50%"),
                                    ("protein", "p-fill", "p-line", "1.6", "6%"), ("complex", "x-fill", "x-line", "1.8", "20%"),
                                    ("nucleic", "n-fill", "n-line", "1.6", "10%")):
        styles.append(style("st_sp_" + role, [role], {"stroke": c(line), "stroke-width": w, "fill": c(fill)}, [rect(rx)], "SPECIESGLYPH"))
    for role in ("reaction", "transport"):
        styles.append(style("st_rx_" + role, [role], {"stroke": c("jn-line"), "stroke-width": "1.5", "fill": c("jn-fill", "#FFFFFF")}, [rect("20%")], "REACTIONGLYPH"))
    # OQ-72: the heads follow the step's drawn direction (see _head_role): a substrate line runs node -> step, so its head is a startHead
    for role, key, end in (("substrate", "edge", None), ("sidesubstrate", "edge", None), ("product", "edge", "arrow"), ("sideproduct", "edge", "arrow"),
                           ("substrate-head", "edge", "start"), ("sidesubstrate-head", "edge", "start"), ("product-none", "edge", None),
                           ("sideproduct-none", "edge", None), ("catalyst", "edge", "dot")):
        gg = {"stroke": c(key), "stroke-width": "1.5" if role != "catalyst" else "1.2"}
        if end == "start":
            gg["startHead"] = P + "le_arrow"
        elif end:
            gg["endHead"] = P + "le_" + end
        styles.append(style("st_ref_" + role, [role], gg, None, "SPECIESREFERENCEGLYPH"))
    styles.append(style("st_text", [], {"stroke": c("ink"), "font-size": "11", "text-anchor": "middle", "vtext-anchor": "middle"}, None, "TEXTGLYPH"))
    styles = [s for s in styles if s is not None]
    arrow = El("render:lineEnding", {"render:id": P + "le_arrow", "render:enableRotationalMapping": True}, [
        _box((-8.0, -4.0, 8.0, 8.0)),
        El("render:g", {"render:stroke": c("edge"), "render:fill": c("edge")}, [El("render:polygon", kids=[El("render:listOfElements", kids=[
            El("render:element", {"xsi:type": "RenderPoint", "render:x": "0", "render:y": "0"}),
            El("render:element", {"xsi:type": "RenderPoint", "render:x": "8", "render:y": "4"}),
            El("render:element", {"xsi:type": "RenderPoint", "render:x": "0", "render:y": "8"})])])])])
    dot = El("render:lineEnding", {"render:id": P + "le_dot", "render:enableRotationalMapping": True}, [
        _box((-4.0, -4.0, 8.0, 8.0)),
        El("render:g", {"render:stroke": c("edge"), "render:fill": c("edge")}, [El("render:ellipse", {"render:cx": "50%", "render:cy": "50%", "render:rx": "50%", "render:ry": "50%"})])])
    info = El("render:renderInformation", {"render:id": P + "render", "render:name": "T2PW drawing palette", "render:programName": "T2PW",
                                           "render:backgroundColor": c("canvas", "#FBFCFD")},
              [El("render:listOfColorDefinitions", kids=[El("render:colorDefinition", {"render:id": k, "render:value": v}) for k, v in used.items()]),
               El("render:listOfLineEndings", kids=[arrow, dot]), El("render:listOfStyles", kids=styles)])
    return El("render:listOfRenderInformation", kids=[info])
