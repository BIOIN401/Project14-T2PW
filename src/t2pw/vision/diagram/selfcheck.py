"""Self-check: does the drawn SVG show everything the IR says?  Reads the IR and the SVG independently
(only the data-* attributes the renderer writes), never the renderer model. check_svg(ir, svg) returns a list of issues.
Moved from the v2 prototype; the batch CLI was dropped."""
import re
import xml.etree.ElementTree as ET

from .render import REG_DEFAULT_MAX, icls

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
                    nm = next((t.text for t in g if t.tag == NS + "title"), "") or g.get("data-p") or "a node"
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
            nm = next((t.text for t in g if t.tag == NS + "title"), "") or "an enzyme"
            issues.append(f"{label}: enzyme {nm[:40]!r} stands next to step {adj[0]}, which it does not catalyse")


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
