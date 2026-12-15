"""PWML process sections and their drawing: reactions, transports, interactions, locations, edges, bounds.

A plain row layout: one row per step, inputs on the left, the enzyme in the middle, outputs on the right,
steps grouped by biological state, each state inside its own bound. PathWhiz can re-lay it out.
Record shapes follow src/t2pw/pwml/writer.py at 7d6d9dce (reactions 1860-1900, transports 1915-1975,
interactions 2030-2060, visualizations 2986-3195) and the PathBank export samples.
"""
from __future__ import annotations

import math

from .interactions import PWML_INTERACTION_EDGE_TEMPLATES
from .writer_xml import Doc

X_IN, X_ENZ, X_OUT = 80, 560, 1000
ROW, CW, CH, PW, PH = 80, 160, 60, 150, 70
ARROW_LENGTH, ARROW_ANGLE = 10, math.pi / 6  # src/t2pw/pwml/writer.py constants at 7d6d9dce


def _num(v: float) -> str:
    return str(int(round(v))) if abs(v - round(v)) < 1e-6 else f"{v:.2f}"


def _arrow_path(tx: int, ty: int, fx: int, fy: int, flat: bool) -> str | None:
    """Arrow head (or the inhibition T-bar) at (tx, ty) for an edge from (fx, fy).
    from src/t2pw/pwml/writer.py:87-103 and 120-134 at 7d6d9dce"""
    dx, dy = fx - tx, fy - ty
    dist = math.hypot(dx, dy)
    if dist == 0:
        return None
    if flat:
        px, py = -dy / dist * (ARROW_LENGTH / 2), dx / dist * (ARROW_LENGTH / 2)
        return f"M {_num(tx - px)} {_num(ty - py)} L {tx} {ty} L {_num(tx + px)} {_num(ty + py)}"
    r = ARROW_LENGTH / dist
    c, s = math.cos(ARROW_ANGLE), math.sin(ARROW_ANGLE)
    x4, y4 = (c * dx - s * dy) * r + tx, (s * dx + c * dy) * r + ty
    x5, y5 = (c * dx + s * dy) * r + tx, (-s * dx + c * dy) * r + ty
    return f"M {_num(x5)} {_num(y5)} L {tx} {ty} L {_num(x4)} {_num(y4)}"


def _edge(doc: Doc, x1: int, y1: int, x2: int, y2: int, end: str = "", start: str = "", template: int = 5,
          hidden: bool = False) -> int:
    """end/start: "" none, "arrow" or "flat". PathBank stores each arrow as option:* children of the edge."""
    eid = doc.ids.next()
    row = {"id": eid, "path": f"M{x1} {y1} L{x2} {y2}", "visualization-template-id": template,
           "hidden": hidden, "zindex": 18}
    for side, kind, tip, frm in (("end", end, (x2, y2), (x1, y1)), ("start", start, (x1, y1), (x2, y2))):
        for flat in (False, True):
            on = kind == ("flat" if flat else "arrow")
            name = f"option:{side}_{'flat_' if flat else ''}arrow"
            row[name] = on
            row[name + "_path"] = _arrow_path(*tip, *frm, flat) if on else None
    doc.sec["edges"].append(row)
    return eid


class Drawer:
    def __init__(self, doc: Doc) -> None:
        self.doc = doc
        self.first_loc: dict[str, tuple[str, int, int, int]] = {}   # slim id -> (kind, location id, x, y)
        self.y = 60

    def element_location(self, eid: str, state: int, x: int, y: int) -> tuple[str, int]:
        """A compound or nucleic acid location; returns (container kind, location id)."""
        doc = self.doc
        kind = doc.kind.get(eid)
        lid = doc.ids.next()
        if kind == "NucleicAcid":
            doc.sec["nucleic-acid-locations"].append({
                "id": lid, "nucleic-acid-id": doc.num[eid], "biological-state-id": state,
                "visualization-template-id": 81, "hidden": False, "x": x, "y": y, "zindex": 10,
                "width": CW, "height": CH})
        else:
            doc.sec["compound-locations"].append({
                "id": lid, "compound-id": doc.num[eid], "biological-state-id": state,
                "visualization-template-id": 81, "hidden": False, "x": x, "y": y, "zindex": 10,
                "font-size": "regular", "width": CW, "height": CH})
        self.first_loc.setdefault(eid, (kind or "Compound", lid, x, y))
        return kind or "Compound", lid

    def complex_viz(self, cx_slim: str, state: int, x: int, y: int) -> int:
        """Protein locations for every part of a complex plus the complex visualization; returns its id."""
        doc = self.doc
        cx = doc.by_id()[cx_slim]
        genes = set(doc.p.get("gene_labels") or [])
        parts = []
        for i, m in enumerate(m for m in cx.get("members") or [] if doc.kind.get(m) == "Protein"):
            lid = doc.ids.next()
            doc.sec["protein-locations"].append({
                "id": lid, "protein-id": doc.num[m], "biological-state-id": state,
                "visualization-template-id": 2, "hidden": False, "x": x + 10 * i, "y": y + 10 * i, "zindex": 8,
                "label-type": "gene" if m in genes else "protein", "font-size": "regular", "width": PW, "height": PH})
            parts.append({"id": doc.ids.next(), "protein-location-id": lid})
        vid = doc.ids.next()
        doc.sec["protein-complex-visualizations"].append({
            "id": vid, "protein-complex-id": doc.num[cx_slim], "pathway-visualization-id": 1,
            "biological-state-id": state, "protein_complex_protein_visualizations": parts,
            "protein_complex_compound_visualizations": []})
        self.first_loc.setdefault(cx_slim, ("ProteinComplex", vid, x, y))
        return vid


def reactions(doc: Doc, dr: Drawer, rows: list[dict]) -> None:
    spont = set(doc.p.get("spontaneous") or [])
    for r in rows:
        state = doc.state[r["place"]]
        rid = doc.ids.next("reaction")
        doc.num[r["id"]] = rid
        sides = {}
        for side, key in (("left", "inputs"), ("right", "outputs")):
            sides[side] = [{"id": doc.ids.next(), "element-id": doc.num[p["ref"]],
                            "stoichiometry": max(1, int(round(p.get("coef") or 1))),
                            "element-type": doc.kind[p["ref"]], "currency": False} for p in r[key]]
        enz = [{"id": doc.ids.next(), "protein-complex-id": doc.num[e], "enzyme-class": None}
               for e in r["enzymes"] if doc.kind.get(e) == "ProteinComplex"]
        doc.sec["reactions"].append({
            "id": rid, "spontaneous": True if r["id"] in spont else None, "pwr-id": f"PW_R{rid:06d}",
            "direction": "Both" if r.get("reversible") else "Right",
            "reaction-left-elements": sides["left"], "reaction-right-elements": sides["right"],
            "reaction-enzymes": enz})
        viz = {"id": doc.ids.next(), "pathway-visualization-id": 1, "reaction-id": rid, "biological-state-id": state,
               "reaction_compound_visualizations": [], "reaction_nucleic_acid_visualizations": [],
               "reaction_enzyme_visualizations": [], "reaction_element_collection_visualizations": []}
        top = dr.y
        mid_y = top + CH // 2
        for side, parts, x in (("Left", r["inputs"], X_IN), ("Right", r["outputs"], X_OUT)):
            for i, p in enumerate(parts):
                y = top + i * ROW
                kind, lid = dr.element_location(p["ref"], state, x, y)
                if side == "Left":
                    e = _edge(doc, x + CW, y + CH // 2, X_ENZ - 20, mid_y)
                else:
                    e = _edge(doc, X_ENZ + PW + 20, mid_y, x, y + CH // 2, end="arrow")
                key, field = (("reaction_nucleic_acid_visualizations", "nucleic-acid-location-id") if kind == "NucleicAcid"
                              else ("reaction_compound_visualizations", "compound-location-id"))
                viz[key].append({"id": doc.ids.next(), field: lid, "edge-id": e, "side": side})
        for item, e in zip(enz, [x for x in r["enzymes"] if doc.kind.get(x) == "ProteinComplex"]):
            vid = dr.complex_viz(e, state, X_ENZ, top)
            viz["reaction_enzyme_visualizations"].append(
                {"id": doc.ids.next(), "reaction-enzyme-id": item["id"], "protein-complex-visualization-id": vid})
        doc.sec["reaction-visualizations"].append(viz)
        dr.y = top + max(len(r["inputs"]), len(r["outputs"]), 1) * ROW + 40


def transports(doc: Doc, dr: Drawer, rows: list[dict]) -> None:
    for t in rows:
        s_from, s_to = doc.state[t["from_place"]], doc.state[t["to_place"]]
        tid = doc.ids.next()
        doc.num[t["id"]] = tid
        elems = [{"id": doc.ids.next(), "element-id": doc.num[c], "stoichiometry": 1, "element-type": doc.kind[c],
                  "left-biological-state-id": s_from, "right-biological-state-id": s_to, "direction": "Right"}
                 for c in t["cargo"]]
        movers = [e for e in t["transporters"] if doc.kind.get(e) == "ProteinComplex"]
        tt = [{"id": doc.ids.next(), "biological-state-id": s_to, "protein-complex-id": doc.num[e]} for e in movers]
        doc.sec["transports"].append({"id": tid, "pwt-id": f"PW_T{tid:06d}", "transport-type": None,
                                      "transport-elements": elems, "transport-transporters": tt})
        viz = {"id": doc.ids.next(), "transport-id": tid, "pathway-visualization-id": 1,
               "transport_compound_visualizations": [], "transport_transporter_visualizations": []}
        top = dr.y
        for i, c in enumerate(t["cargo"]):
            y = top + i * ROW
            _, l1 = dr.element_location(c, s_from, X_IN, y)
            _, l2 = dr.element_location(c, s_to, X_OUT, y)
            e1 = _edge(doc, X_IN + CW, y + CH // 2, X_ENZ, y + CH // 2)
            e2 = _edge(doc, X_ENZ + PW, y + CH // 2, X_OUT, y + CH // 2, end="arrow")
            viz["transport_compound_visualizations"] += [
                {"id": doc.ids.next(), "compound-location-id": l1, "edge-id": e1, "side": "Left"},
                {"id": doc.ids.next(), "compound-location-id": l2, "edge-id": e2, "side": "Right"}]
        for item, e in zip(tt, movers):
            vid = dr.complex_viz(e, s_to, X_ENZ, top)
            viz["transport_transporter_visualizations"].append(
                {"id": doc.ids.next(), "transport-transporter-id": item["id"], "protein-complex-visualization-id": vid})
        doc.sec["transport-visualizations"].append(viz)
        dr.y = top + max(len(t["cargo"]), 1) * ROW + 40


def interactions(doc: Doc, dr: Drawer) -> None:
    types = doc.p.get("interactions") or {}
    default_state = next(iter(doc.state.values()), None)
    for g in doc.r.get("regulations") or []:
        typ = types.get(g["id"])
        ends = [g["regulator"], g["target"]]
        if not typ or default_state is None or any(doc.kind.get(e) not in ("Compound", "NucleicAcid", "ProteinComplex")
                                                    for e in ends):
            continue
        iid = doc.ids.next()
        el = {side: [{"id": doc.ids.next(), "element-id": doc.num[e], "element-type": doc.kind[e], "stoichiometry": 1}]
              for side, e in zip(("left", "right"), ends)}
        doc.sec["interactions"].append({"id": iid, "interaction-type": typ, "pwi-id": f"PW_I{iid:06d}",
                                        "interaction-left-elements": el["left"],
                                        "interaction-right-elements": el["right"]})
        viz = {"id": doc.ids.next(), "interaction-id": iid, "pathway-visualization-id": 1,
               "biological-state-id": default_state, "interaction_compound_visualizations": [],
               "interaction_protein_complex_visualizations": [], "interaction_nucleic_acid_visualizations": [],
               "interaction_element_collection_visualizations": []}
        pos = []
        for e in ends:
            if e not in dr.first_loc:
                if doc.kind[e] == "ProteinComplex":
                    dr.complex_viz(e, default_state, X_ENZ, dr.y)
                else:
                    dr.element_location(e, default_state, X_IN, dr.y)
                dr.y += ROW
            pos.append(dr.first_loc[e])
        (k1, l1, x1, y1), (k2, l2, x2, y2) = pos
        tmpl = PWML_INTERACTION_EDGE_TEMPLATES.get(typ, 195)
        e_left = _edge(doc, x1, y1, x2, y2, template=tmpl, hidden=True)
        # writer.py:136-162: Activation-like types take a start arrow, Inhibition a T-bar, Binding/Unspecified none
        head = "" if typ in ("Binding", "Unspecified") else "flat" if typ == "Inhibition" else "arrow"
        e_right = _edge(doc, x2, y2, x1, y1, start=head, template=tmpl)
        for (kind, lid, _, _), edge, side in (((k1, l1, 0, 0), e_left, "Left"), ((k2, l2, 0, 0), e_right, "Right")):
            key, field = {"ProteinComplex": ("interaction_protein_complex_visualizations", "protein-complex-visualization-id"),
                          "NucleicAcid": ("interaction_nucleic_acid_visualizations", "nucleic-acid-location-id")
                          }.get(kind, ("interaction_compound_visualizations", "compound-location-id"))
            viz[key].append({"id": doc.ids.next(), field: lid, "edge-id": edge, "side": side})
        doc.sec["interaction-visualizations"].append(viz)


def processes(doc: Doc) -> None:
    dr = Drawer(doc)
    order = list(doc.state)
    rows = [r for r in doc.r.get("reactions") or [] if r.get("place") in doc.state]
    for key in order:
        top = dr.y
        reactions(doc, dr, [r for r in rows if r["place"] == key])
        if dr.y > top:
            doc.sec["bound-visualizations"].append({"id": doc.ids.next(), "biological-state-id": doc.state[key],
                                                    "x": 0, "y": top - 30, "width": doc.width,
                                                    "height": dr.y - top + 20, "zindex": 1, "hidden": False})
            dr.y += 40
    transports(doc, dr, [t for t in doc.r.get("transports") or []
                         if t.get("from_place") in doc.state and t.get("to_place") in doc.state])
    interactions(doc, dr)
    doc.height = max(400, dr.y + 100)
