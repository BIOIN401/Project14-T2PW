"""Self-check: does the drawn SVG show everything the IR says?  Reads the IR and the SVG independently
(only the data-* attributes the renderer writes), never the renderer model. check_svg(ir, svg) returns a list of issues.
Moved from the v2 prototype; the batch CLI was dropped."""
import re
import xml.etree.ElementTree as ET

from .render import ENT_KEYS, REG_DEFAULT_MAX, icls

NS = "{http://www.w3.org/2000/svg}"
DRAWABLE = ("compound", "protein", "protein_complex", "nucleic_acid")


def _cls(el):
    return (el.get("class") or "").split()


def _ref(x):
    return f'{x["entity_type"]}:{x["entity_key"]}'


NOT_STATED = "location not stated"  # the renderer's name for a state with no place (render.NOT_STATED)
# spellings of the cell interior: never an organelle (render.SYNONYM_FAMILY, cytoplasm members)
CYTOPLASM = {"cytoplasm", "cytosol", "intracellular", "cytoplasmic", "intracellular space"}


def comp_names(ir):
    loc = {l["key"]: l["name"] for l in ir.get("subcellular_locations", [])}
    out = {}
    for s in ir.get("biological_states", []):
        k = s.get("subcellular_location_key")
        out[s["key"]] = NOT_STATED if s["name"].startswith("__auto") and k not in loc else loc.get(k, s["name"])
    return out


def view_of(root, name):
    for g in root.iter(NS + "g"):
        if name in _cls(g):
            return g
    return None


def scan(view):
    jn, edges, nodes = {}, [], []
    for el in view.iter():
        c = _cls(el)
        if el.tag == NS + "g" and "jn" in c and el.get("data-k"):
            jn.setdefault(el.get("data-p"), []).append(el)
        elif el.tag == NS + "g" and "n" in c and el.get("data-ent"):
            nodes.append(el)
        elif el.tag == NS + "path" and ("e" in c) and (el.get("data-p") or el.get("data-ik") is not None):
            edges.append(el)
    return jn, edges, nodes


def _pts(d):
    """Vertices of an edge path as render.path_d writes it: M p0, per bend `L a Q vertex b`, then `L last`."""
    cmds = [(c, [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", v)]) for c, v in re.findall(r"([MLQ])([^MLQ]*)", d or "")]
    return [(v[0], v[1]) for i, (c, v) in enumerate(cmds)
            if len(v) >= 2 and not (c == "L" and i + 1 < len(cmds) and cmds[i + 1][0] == "Q")]


def _box(g):
    for s in g:
        if s.tag == NS + "rect":
            x, y, w, h = (float(s.get(k) or 0) for k in ("x", "y", "width", "height"))
            return (x, y, x + w, y + h)
        if s.tag == NS + "polygon":
            p = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", s.get("points") or "")]
            return (min(p[0::2]), min(p[1::2]), max(p[0::2]), max(p[1::2])) if p else None
    return None


def _near(p, b, d=8):
    return max(b[0] - p[0], 0, p[0] - b[2]) ** 2 + max(b[1] - p[1], 0, p[1] - b[3]) ** 2 <= d * d


def check_geometry(view, spine, label, issues):
    """VIS-38. (a) an edge runs through a node box it does not end at; (b) spine only: an enzyme stands directly above or
    below a step it does not catalyse (nearest node in its column, a step, not one of the enzyme's own steps)."""
    boxes = []  # (g, box)
    for g in view.iter(NS + "g"):
        c = _cls(g)
        if ("jn" in c or ("n" in c and g.get("data-ent"))) and _box(g):
            boxes.append((g, _box(g)))
    seen = set()
    for e in view.iter(NS + "path"):
        if "e" not in _cls(e) or not (e.get("data-p") or e.get("data-ik") is not None):
            continue
        p = _pts(e.get("d"))
        for g, b in boxes:
            if _near(p[0], b) or _near(p[-1], b):
                continue
            x0, y0, x1, y1 = b[0] + 3, b[1] + 3, b[2] - 3, b[3] - 3  # touching a rim is not a crossing
            for (ax, ay), (bx, by) in zip(p, p[1:]):
                if min(ax, bx) < x1 and x0 < max(ax, bx) and min(ay, by) < y1 and y0 < max(ay, by):
                    nm = _name(g)
                    key = (e.get("data-p"), e.get("data-ek"), e.get("data-e"), nm)
                    if key not in seen:
                        seen.add(key)
                        issues.append(f'{label}: line {e.get("data-p") or e.get("data-ik")} {e.get("data-ek") or ""} {e.get("data-e") or ""}'.replace("  ", " ")
                                      + f" runs through {nm[:40]!r}, which it does not end at")
                    break
    if not spine:
        return
    steps = [(g, b) for g, b in boxes if "jn" in _cls(g)]
    for g, b in boxes:
        c = _cls(g)
        if "jn" in c or not ({"protein", "complex"} & set(c)):
            continue
        own = set((g.get("data-p") or "").split())
        if not own:
            continue
        cx = (b[0] + b[2]) / 2
        adj = []
        for sd in (-1, 1):  # nearest node in the column above / below
            best = None
            for h, hb in boxes:
                if h is g or not (hb[0] < cx < hb[2]):
                    continue
                gap = hb[1] - b[3] if sd > 0 else b[1] - hb[3]
                if 0 <= gap <= 90 and (best is None or gap < best[0]):
                    best = (gap, h)
            if best and "jn" in _cls(best[1]):
                adj.append(best[1].get("data-p"))
        if adj and not own & set(adj):
            nm = _name(g)
            issues.append(f"{label}: enzyme {nm[:40]!r} stands next to step {adj[0]}, which it does not catalyse")


def _cs(c):
    return f"{c:g}"


def _name(g):
    """The first line of the hover text: its name (the lines below it are marks and database names, OQ-60)."""
    return (next((t.text for t in g if t.tag == NS + "title"), "") or g.get("data-p") or "a node").split("\n")[0]


def check_overlaps(view, label, issues):
    """OQ-60: no two node drawings (molecules, steps, transporters) overlap, in either view."""
    boxes = [(g, _box(g)) for g in view.iter(NS + "g")
             if (("jn" in _cls(g) and g.get("data-k")) or ("n" in _cls(g) and g.get("data-ent"))) and _box(g)]
    hits = []
    for i, (g, a) in enumerate(boxes):
        for h, b in boxes[i + 1:]:
            if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                hits.append(f"{_name(g).splitlines()[0][:30]!r} / {_name(h).splitlines()[0][:30]!r}")
    if hits:
        issues.append(f"{label}: {len(hits)} pair(s) of drawings overlap: " + "; ".join(hits[:4]))


def head_of(root, ref, at_start):
    """What an arrowhead really is where a line carries ``marker-start`` / ``marker-end`` = ``url(#id)`` (OQ-72): None (no marker),
    "out" (the drawn triangle's tip points away from the line, its body is on the line), "in" (the tip points along the line, into it) or
    "bad" (not a triangle, or its tip is not at the line end). Read from the marker's own path, ``orient`` and ``refX``, as a viewer draws it."""
    m = re.fullmatch(r"url\(#([^)]+)\)", ref or "")
    if not m:
        return None
    mk = next((e for e in root.iter(NS + "marker") if e.get("id") == m.group(1)), None)
    pth = None if mk is None else next((e for e in mk.iter(NS + "path")), None)
    if pth is None:
        return "bad"
    v = [(a, b) for a, b in zip(*[iter(float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", pth.get("d") or ""))] * 2)]
    if len(v) < 3:
        return "bad"
    cx = sum(p[0] for p in v) / len(v)
    tip, base = max(v, key=lambda p: abs(p[0] - cx)), min(v, key=lambda p: abs(p[0] - cx))  # a triangle on the marker's x axis
    ref_x = float(mk.get("refX") or 0)
    if tip[0] == base[0] or abs(ref_x - tip[0]) >= abs(ref_x - max(v, key=lambda p: abs(p[0] - ref_x))[0]):
        return "bad"  # the ref point (the line end) must lie at the tip's side, or the head sits inside the node / past the line
    sx = 1 if tip[0] > cx else -1  # direction the tip points, in marker space
    orient = mk.get("orient") or "0"
    if orient not in ("auto", "auto-start-reverse"):
        return "bad"
    along = -sx if (at_start and orient == "auto-start-reverse") else sx  # +1: tip points along the path direction
    return "out" if along == (-1 if at_start else 1) else "in"


def check_marks(ir, view, label, issues, merged, tmerged, jn, root):
    """OQ-60: what the drawing says about each part, read back from its data-* attributes against the IR's own fields. Every mark is
    conditional on a field the IR carries, so an IR without them (a hand-made one, an old run) is checked for none of it, and a mark the
    IR does not call for is a failure too."""
    _, edges, nodes = scan(view)
    E, N = {}, {}
    for e in edges:
        if e.get("data-p"):
            E.setdefault((e.get("data-p"), e.get("data-ek"), e.get("data-e")), []).append(e)
    for n in nodes:
        for tok in (n.get("data-p") or "").split():
            N.setdefault((n.get("data-ent"), tok), []).append(n)
    pills = [g for g in view.iter(NS + "g") if "cpill" in _cls(g)]
    ftxt = lambda n: next((t.text or "" for t in n if t.tag == NS + "text"), "")  # noqa: E731
    for tag, rs in merged.items():
        el = jn[tag][0]
        d = rs[0].get("direction") or ">"
        if (el.get("data-dir") or ">") != d:  # an absent attribute is a forward step
            issues.append(f"{label}: {tag} is stated {d!r}, drawn {el.get('data-dir') or '>'!r}")
        want, adds = {}, {}
        for r in rs:
            for side, kind in (("left", "sub"), ("right", "prod")):
                for x in r[side]:
                    k = (kind, _ref(x))
                    want.setdefault(k, set())
                    if x.get("coef"):
                        want[k].add(_cs(x["coef"]))
                    adds.setdefault(k, []).append(bool(x.get("added")))
        for (kind, ref), cs in want.items():
            es = E.get((tag, kind, ref), [])
            for ed in es:
                # OQ-72: the heads the line really carries, read from the marker's drawn geometry (tip side, orient, ref point), not its name
                hs, he = head_of(root, ed.get("marker-start"), True), head_of(root, ed.get("marker-end"), False)
                at_node, at_step = (hs, he) if kind == "sub" else (he, hs)  # a sub line runs node -> step, a prod line step -> node
                want_head = ("<" in d) if kind == "sub" else (d != "<")
                nm = "substrate" if kind == "sub" else "product"
                if want_head and at_node != "out":
                    issues.append(f"{label}: {tag} {nm} line of {ref}: arrowhead at the {nm} end is "
                                  f"{'missing' if at_node is None else 'drawn pointing the wrong way (' + at_node + ')'} for a step stated {d!r}")
                if not want_head and at_node is not None:
                    issues.append(f"{label}: {tag} {nm} line of {ref}: arrowhead at the {nm} end is drawn for a step stated {d!r}")
                if at_step is not None:
                    issues.append(f"{label}: {tag} {nm} line of {ref}: an arrowhead is drawn at the step end")
                c = ed.get("data-coef")
                if c is not None and c not in cs:
                    issues.append(f"{label}: {tag} {kind} {ref}: draws coefficient {c}, the data states {sorted(cs) or 'none'}")
                if c is not None and not (any(p.get("data-pc") == "coef" and p.get("data-p") == tag and p.get("data-e") == ref
                                              and "".join(p.itertext()) == c + "×" for p in pills)
                                          or any(ftxt(n).startswith(c + " ") for n in N.get((ref, tag), []))):
                    issues.append(f"{label}: {tag} {kind} {ref}: coefficient {c} is not shown")
                has = ed.get("data-add") is not None
                if has != all(adds[(kind, ref)]):
                    issues.append(f"{label}: {tag} {kind} {ref}: " + ("marked as added from a database, but a copy of the step states it" if has
                                                                     else "added from a database but not marked"))
                elif has and "dbadd" not in _cls(ed) and not any(n.get("data-add") is not None for n in N.get((ref, tag), [])):
                    issues.append(f"{label}: {tag} {kind} {ref}: added from a database, the molecule wears no mark")
            if cs and es and not any(ed.get("data-coef") in cs for ed in es):
                issues.append(f"{label}: {tag} {kind} {ref}: coefficient {sorted(cs)} stated, none drawn")
        prov, alt, act = {}, {}, set()
        for r in rs:
            for x in r.get("enzymes", []):
                prov.setdefault(_ref(x), []).append(x.get("provenance") or "")
                act.add(_ref(x))
                if x.get("alternative_group") is not None:
                    alt.setdefault(str(x["alternative_group"]), set()).add(_ref(x))
        for ref, pv in prov.items():
            expect = "" if "" in pv else pv[0]
            for ed in E.get((tag, "cat", ref), []):
                if (ed.get("data-prov") or "") != expect:
                    issues.append(f"{label}: {tag} enzyme {ref}: provenance {expect or 'stated'!r} in the data, drawn {ed.get('data-prov') or 'stated'!r}")
            if expect and not any(n.get("data-prov") == expect for n in N.get((ref, tag), [])):
                issues.append(f"{label}: {tag} enzyme {ref}: provenance {expect!r} but the drawing wears no mark")
        alts = set()
        for g, refs in alt.items():
            if len(refs) > 1:
                alts |= refs
        for ref in act:
            for ed in E.get((tag, "cat", ref), []):
                if (ed.get("data-alt") == "1") != (ref in alts):
                    issues.append(f"{label}: {tag} enzyme {ref}: " + ("alternative enzymes not drawn as alternatives" if ref in alts else "drawn as an alternative, the data states none"))
        if alts and sum(1 for p in pills if p.get("data-pc") == "alt" and p.get("data-p") == tag) < len(alts) - sum(1 for g, refs in alt.items() if len(refs) > 1):
            issues.append(f"{label}: {tag}: alternative enzymes are not joined by 'or'")
        mm = []
        for r in rs:
            for z in r.get("enzyme_mismatch") or []:
                if z not in mm:
                    mm.append(z)
        for z in mm:
            if "entity_key" in z and _ref(z) not in act and E.get((tag, "cat", _ref(z))):
                issues.append(f"{label}: {tag}: enzyme {_ref(z)} (EC does not match the anchored reaction) is drawn as a catalyst")
        if int(el.get("data-mism") or 0) != len(mm):
            issues.append(f"{label}: {tag}: {len(mm)} enzyme(s) flagged as a mismatch, the drawing notes {el.get('data-mism') or 0}")
        nc = all((r.get("completion") or {}).get("source") == "none" for r in rs)
        if (el.get("data-nc") == "1") != nc:
            issues.append(f"{label}: {tag}: " + ("completion found nothing, no 'not completed' mark" if nc else "marked 'not completed' but a database reaction completed it"))
        pbs = [r.get("place_basis") or "" for r in rs]
        pb = pbs[0] if len(set(pbs)) == 1 and pbs[0] in ("pathway", "not_stated") else ""
        if (el.get("data-pb") or "") != pb:
            issues.append(f"{label}: {tag}: place basis {pb or 'stated / shared'!r} in the data, drawn {el.get('data-pb') or 'unmarked'!r}")
    for n in nodes:  # a molecule drawing that wears the whole-node "added" mark is touched by no stated transport
        for tok in (n.get("data-p") or "").split():
            if n.get("data-add") is not None and tok in tmerged and not jn[tok][0].get("data-prov"):
                issues.append(f"{label}: {n.get('data-ent')} is marked as added from a database, but transport {tok} states it")
    for tag, ts in tmerged.items():
        el = jn[tag][0]
        tb = []
        for t in ts:
            b = {x.get(k) for x in t.get("transport_elements", []) for k in ("left_place_basis", "right_place_basis")}
            tb.append("not_stated" if "not_stated" in b else "pathway" if "pathway" in b else "")
        tpb = tb[0] if len(set(tb)) == 1 else ""
        if (el.get("data-pb") or "") != tpb:
            issues.append(f"{label}: {tag} transport: place basis {tpb or 'stated / shared'!r} in the data, drawn {el.get('data-pb') or 'unmarked'!r}")
        pv = [t.get("provenance") or "" for t in ts]
        expect = "" if "" in pv else pv[0]
        if (el.get("data-prov") or "") != expect:
            issues.append(f"{label}: {tag} transport: provenance {expect or 'stated'!r} in the data, drawn {el.get('data-prov') or 'stated'!r}")
        tp = {}
        for t in ts:
            for x in t.get("transporters", []):
                tp.setdefault(_ref(x), []).append(x.get("provenance") or "")
        for ref, p in tp.items():
            expect = "" if "" in p else p[0]
            for ed in E.get((tag, "cat", ref), []):
                if (ed.get("data-prov") or "") != expect:
                    issues.append(f"{label}: {tag} transporter {ref}: provenance {expect or 'stated'!r} in the data, drawn {ed.get('data-prov') or 'stated'!r}")
    # a complex of one protein is drawn as a protein, never as a hexagon
    single = {f'protein_complex:{e["key"]}' for e in ir["entities"].get(ENT_KEYS["protein_complex"], []) if e.get("single_protein")}
    for n in nodes:
        if n.get("data-ent") in single and ("complex" in _cls(n) or "protein" not in _cls(n)):
            issues.append(f"{label}: {n.get('data-ent')} is one protein but is drawn as a complex")
    # OQ-F5: a molecule or protein the data says has no database id wears the mark, and no other one does
    noid = {f'{t}:{e["key"]}' for t, k in ENT_KEYS.items() for e in ir["entities"].get(k, []) if e.get("no_database_id")}
    for n in nodes:
        if n.get("data-ent") and (n.get("data-ent") in noid) != (n.get("data-noid") == "1"):
            issues.append(f"{label}: {n.get('data-ent')} " + ("has no database id in the data but wears no mark" if n.get("data-ent") in noid else "is marked 'no database id' but the data gives it one"))
    # legend: a line for each thing the drawing uses, and no line for one it does not
    leg = " ".join(t for g in view.iter(NS + "g") if "legend" in _cls(g) for t in g.itertext())
    legs = next((g for g in view.iter(NS + "g") if "legend" in _cls(g)), None)
    has_cx = any("complex" in _cls(n) for n in nodes)
    leg_cx = legs is not None and any("complex" in _cls(g) for g in legs.iter(NS + "g"))
    if has_cx != leg_cx:
        issues.append(f"{label}: the legend " + ("lacks" if has_cx else "has") + " a line for complexes, which the drawing " + ("has" if has_cx else "has none of"))
    jns = [g for g in view.iter(NS + "g") if "jn" in _cls(g) and g.get("data-k")]
    anyatt = lambda a: any(g.get(a) is not None for g in view.iter() if "legend" not in _cls(g))  # noqa: E731  (the legend symbols carry no data-*)
    for text, used in (("added from Rhea", anyatt("data-add")),
                       ("actor the paper does not state", any(n.get("data-prov") for n in nodes)),
                       ("no database id", any(n.get("data-noid") for n in nodes)),
                       ("possible transport:", any("transport" in _cls(g) and g.get("data-prov") for g in jns)),
                       ("not completed", any(g.get("data-nc") for g in jns)),
                       ("reversible step", any(g.get("data-dir") == "<>" and not g.get("data-dq") for g in jns)),
                       ("both ways, not stated", any(g.get("data-dq") for g in jns)),
                       ("backward step", any(g.get("data-dir") == "<" for g in jns)),
                       ("number of molecules", any(p.get("data-pc") == "coef" for p in pills)),
                       ("alternative enzymes", any(p.get("data-pc") == "alt" for p in pills)),
                       ("the paper does not say where", any(g.get("data-pb") for g in jns))):
        if (text in leg) != used:
            issues.append(f"{label}: the legend " + ("has no line for" if used else "has a line for") + f" {text!r}, which the drawing " + ("uses" if used else "does not use"))
    # a box whose every state has a default place says so in its caption
    boxes = {}
    cn_, drawn_ = comp_names(ir), {n.get("data-comp") for n in nodes}  # OQ-12b review S4: only a box this view draws a node in
    for s in ir.get("biological_states", []):
        if cn_.get(s["key"]) in drawn_:
            boxes.setdefault((s.get("subcellular_location_key"), s.get("cell_type_key")), []).append(bool(s.get("place_is_default")))
    vtxt = " ".join(view.itertext())
    text = "place not stated in the paper (default)"
    want_ = any(all(b) for b in boxes.values())
    if want_ and text not in vtxt:
        issues.append(f"{label}: a box whose place is a default does not say so in its caption")
    if not want_ and text in vtxt:
        issues.append(f"{label}: a caption says {text!r} but no box has that basis")
    if NOT_STATED in drawn_ and NOT_STATED not in vtxt:  # OQ-50m5 (ruling 21): the box a step of an unstated place is drawn in says so
        issues.append(f"{label}: a box for a place the paper does not state is drawn without its label {NOT_STATED!r}")
    # what the paper names and gives no step: one note under the legend, never nodes
    ents = {e["key"]: e for lst in ir["entities"].values() for e in lst}
    drawn = {re.sub(r"\W+", "", (ents.get(n.get("data-ent", ":").split(":", 1)[1]) or {}).get("name", "").casefold()) for n in nodes}
    mg = next((g for g in view.iter(NS + "g") if "mnp" in _cls(g)), None)
    title = next((t.text or "" for t in mg if t.tag == NS + "title"), "") if mg is not None else ""
    named = [x for x in ir.get("mentioned_not_placed") or [] if x.get("name") and re.sub(r"\W+", "", x["name"].casefold()) not in drawn]
    for x in named:
        if x["name"] not in title:
            issues.append(f"{label}: {x['name']!r} is named by the paper and given no step, but the note under the legend does not say so")
    if mg is not None and not named:
        issues.append(f"{label}: a note under the legend lists names the paper gives no step, but the data has none")
    if any((x.get("role") or "") == "transporter" for x in named) and "implicated transporters" not in title:
        issues.append(f"{label}: a transporter the paper implicates is not named as one")


def check_view(ir, root, view, label, hidden_keys, issues):
    P = ir["processes"]
    ents = {}
    for k, lst in ir["entities"].items():
        for e in lst:
            ents[e["key"]] = e
    cn = comp_names(ir)
    jn, edges, nodes = scan(view)
    by_key = {}
    for tag, els in jn.items():
        if len(els) > 1:
            issues.append(f"{label}: junction tag {tag} drawn {len(els)} times")
        for k in els[0].get("data-k").split():
            by_key[k] = (tag, els[0])
    pe = {}
    for e in edges:
        if e.get("data-p"):
            pe.setdefault((e.get("data-p"), e.get("data-ek")), []).append(e.get("data-e"))
    node_set = {(n.get("data-ent"), n.get("data-comp"), tok) for n in nodes for tok in (n.get("data-p") or "").split()}
    node_comps = {n.get("data-comp") for n in nodes}

    def need(tag, kind, ref, comp, what):
        if ref not in pe.get((tag, kind), []):
            issues.append(f"{label}: {what}: no {kind} edge for {ref} on {tag}")
        elif (ref, comp, tag) not in node_set:
            issues.append(f"{label}: {what}: {ref} not drawn in compartment {comp!r} for {tag}")

    drawn_ik = {}
    for e in edges:
        for k in (e.get("data-ik") or "").split():  # one line may carry several keys (identical copies of a step stating one modifier)
            drawn_ik.setdefault(k, []).append(e)
    for p in ir["entities"].get("proteins", []):  # a box of several enzymes (out/onebox.py): each is printed or in its hover text
        for g in (g for g in view.iter(NS + "g") if p.get("enzymes") and g.get("data-ent") == f"protein:{p['key']}"):
            said = " ".join("".join(g.itertext()).split())
            issues += [f"{label}: enzyme {n[:40]!r} is neither printed nor in its box's hover text"
                       for n in p["enzymes"] if " ".join(n.split()) not in said]
    # reactions: substrates, products, every enzyme of every copy, in the reaction's compartment
    merged = {}
    for r in P.get("reactions", []):
        hit = by_key.get(r["key"])
        if hit is None:
            issues.append(f'{label}: reaction {r["key"]} ({r.get("name")}) not drawn')
            continue
        tag, el = hit
        merged.setdefault(tag, []).append(r)
        comp = cn.get(r.get("biological_state_key"), NOT_STATED)
        for x in r["left"]:
            need(tag, "sub", _ref(x), comp, f'reaction {r["key"]} substrate')
        for x in r["right"]:
            need(tag, "prod", _ref(x), comp, f'reaction {r["key"]} product')
        for x in r.get("enzymes", []):
            need(tag, "cat", _ref(x), comp, f'reaction {r["key"]} enzyme')
        if len(r.get("left", [])) == 0 or len(r.get("right", [])) == 0:
            issues.append(f'{label}: reaction {r["key"]} has an empty side in the IR')
        # OQ-13: every modifier the model holds for the step is a drawn link onto it (rxn_N.mK, activator / inhibitor / labelled), or is
        # in the hidden list of a view that hides regulation
        for g in r.get("regulators", []):
            es = drawn_ik.get(g["key"])
            if not es:
                if g["key"] not in hidden_keys:
                    issues.append(f'{label}: reaction {r["key"]} modifier {g["key"]} ({g.get("role")}, {_ref(g)}) neither drawn nor in the hidden list')
            elif (es[0].get("data-ea"), es[0].get("data-eb")) != (_ref(g), f"step:{tag}"):
                issues.append(f'{label}: reaction {r["key"]} modifier {g["key"]} drawn between the wrong molecule and step')
            elif ("act" if icls(g.get("role")) == "act" else "inh" if icls(g.get("role")) == "inh" else "assoc") not in _cls(es[0]):
                issues.append(f'{label}: reaction {r["key"]} modifier {g["key"]} ({g.get("role")}) drawn with the wrong kind of link')
    for tag, rs in merged.items():
        if len(rs) > 1:
            if not re.search(rf"\u00d7{len(rs)} in data", " ".join(t for g in view.iter(NS + "g") if g.get("data-p") == tag for t in g.itertext())):
                issues.append(f"{label}: {tag} stands for {len(rs)} identical steps but has no x{len(rs)} badge")
    # transports: cargo on both sides in the right compartments, every transporter. Identical transports (same cargo, from-place and
    # to-place) are one drawn step carrying every transporter of every copy and the xN note (OQ-13)
    tmerged = {}
    for t in P.get("transports", []):
        hit = by_key.get(t["key"])
        if hit is None:
            issues.append(f'{label}: transport {t["key"]} not drawn')
            continue
        tag, el = hit
        tmerged.setdefault(tag, []).append(t)
        for x in t.get("transport_elements", []):
            ca = cn.get(x.get("left_biological_state_key"), NOT_STATED)
            cb = cn.get(x.get("right_biological_state_key"), NOT_STATED)
            need(tag, "xin", _ref(x), ca, f'transport {t["key"]} cargo (from)')
            need(tag, "xout", _ref(x), cb, f'transport {t["key"]} cargo (to)')
        ends = {cn.get(x.get(f), NOT_STATED) for x in t.get("transport_elements", [])
                for f in ("left_biological_state_key", "right_biological_state_key")}
        mem = el.get("data-mem")  # the membrane the junction is drawn in; absent for a plain crossing
        if mem and mem not in ends:
            issues.append(f'{label}: transport {t["key"]} drawn in membrane {mem!r}, which is not named for either end')
        for x in t.get("transporters", []):
            if _ref(x) not in pe.get((tag, "cat"), []):
                issues.append(f'{label}: transport {t["key"]} transporter {_ref(x)} not drawn')
    for tag, ts in tmerged.items():
        if len(ts) > 1 and not re.search(rf"×{len(ts)} in data", " ".join(t for g in view.iter(NS + "g") if g.get("data-p") == tag for t in g.itertext())):
            issues.append(f"{label}: {tag} stands for {len(ts)} identical transports but has no x{len(ts)} badge")
    check_marks(ir, view, label, issues, merged, tmerged, jn, root)
    # interactions
    for it in P.get("interactions", []):
        k = it["key"]
        es = drawn_ik.get(k)
        if es:
            e = es[0]
            if (e.get("data-ea"), e.get("data-eb")) != (_ref(it["left"]), _ref(it["right"])):
                issues.append(f"{label}: interaction {k} drawn between the wrong molecules")
            continue
        if k not in hidden_keys:
            issues.append(f'{label}: interaction {k} ({it.get("interaction_type")}) neither drawn nor in the hidden list')
    for k in hidden_keys:  # only a view that hides regulation is given a hidden list
        if k in drawn_ik:
            issues.append(f"{label}: interaction {k} is both drawn and listed as hidden")
    # compartments of every state a process refers to
    used = set()
    for r in P.get("reactions", []):
        used.add(r.get("biological_state_key"))
    for t in P.get("transports", []):
        for x in t.get("transport_elements", []):
            used.update((x.get("left_biological_state_key"), x.get("right_biological_state_key")))
        for x in t.get("transporters", []):
            used.add(x.get("biological_state_key"))
    for it in P.get("interactions", []):
        if it["key"] not in hidden_keys:
            used.add(it.get("biological_state_key"))
    for g in view.iter():
        if g.get("data-role") == "organelle" and re.sub(r"\s+", " ", (g.get("data-comp") or "").strip().lower()) in CYTOPLASM:
            issues.append(f'{label}: {g.get("data-comp")!r} is the cell interior but is drawn as an organelle')
    texts = {t.strip() for t in view.itertext() if t.strip()}
    for s in used:
        name = cn.get(s, NOT_STATED)
        if name not in node_comps and not any(name == (g.get("data-comp") or "") for g in view.iter(NS + "g")):
            issues.append(f"{label}: compartment {name!r} (state {s}) not represented")


def check_svg(ir, svg):
    """Returns a list of issue strings (empty = every IR item is represented)."""
    issues = []
    if re.search(r"[ ,\"]NaN[ ,\"]", svg):
        issues.append("svg contains NaN coordinates")
    try:
        root = ET.fromstring(svg)
    except ET.ParseError as e:
        return [f"svg is not well-formed XML: {e}"]
    P = ir["processes"]
    full, core = view_of(root, "view-full"), view_of(root, "view-core")
    hidden = [k for k in (root.get("data-hidden") or "").split() if k]
    if core is None:
        return ["svg has no view-core group (old renderer output)"] + issues
    sp = root.get("data-style") == "spine"
    if full is None:
        check_view(ir, root, core, "plain", set(), issues)
        check_geometry(core, sp, "plain", issues)
        check_overlaps(core, "plain", issues)
    else:
        # D-OQ3: view-core is the view shown first. Up to REG_DEFAULT_MAX regulation links it draws them (data-reg-default "shown") and
        # view-full is the view that hides them; above that it is the other way round. ``hidden`` lists the links the hiding view omits.
        want = "shown" if 0 < len(hidden) <= REG_DEFAULT_MAX else "hidden"
        if root.get("data-reg-default") != want:
            issues.append(f"{len(hidden)} regulation links: the default view should be {want!r}, the svg says {root.get('data-reg-default')!r}")
        shown_first = root.get("data-reg-default") == "shown"
        hiding, drawing = (full, core) if shown_first else (core, full)
        check_view(ir, root, drawing, "core" if shown_first else "full", set(), issues)
        check_view(ir, root, hiding, "full" if shown_first else "core", set(hidden), issues)
        check_geometry(full, sp, "full", issues)
        check_geometry(core, sp, "core", issues)
        check_overlaps(full, "full", issues)  # OQ-60: both views, not only the one shown first
        check_overlaps(core, "core", issues)
        keys = {i["key"] for i in P.get("interactions", [])} | {g["key"] for r in P.get("reactions", []) for g in r.get("regulators", [])}
        for k in hidden:
            if k not in keys:
                issues.append(f"hidden list names {k}, which is not an interaction or a reaction modifier of the IR")
        txt = " ".join(t for t in hiding.itertext())
        m = re.search(r"(\d+) regulation links? hidden", txt)
        if not m or int(m.group(1)) != len(hidden):
            issues.append(f"count line says {m.group(1) if m else 'nothing'} hidden, list has {len(hidden)}")
        for v, nm in ((core, "core"), (full, "full")):
            if not any("regtoggle" in _cls(g) for g in v.iter(NS + "g")):
                issues.append(f"the {nm} view has no regulation toggle")
    return issues
