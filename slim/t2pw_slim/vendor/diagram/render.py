"""T2PW pathway diagram prototype: one automatic layout engine, three styles.

Input : a finished run's pwml_ir.json (read only).  Output: SVG strings.
Everything is derived from the data. No per-paper coordinates, no per-paper cases.
Run:  python t2pw_diagrams.py   (see build_page.py for the page builder)
"""
import heapq
import math
import re
from collections import defaultdict, Counter
from functools import cache
from xml.sax.saxutils import escape

from PIL import ImageFont

from ..currency import CARBONLESS, CURRENCY, INORGANIC, family, is_currency, is_subject, pair_group  # noqa: F401  one list with checks/layout_metrics
from .stubs import clear_stubs


def _font(size):
    """Text-width measuring font. The prototype used Segoe UI; layout widths depend on it, so output is only
    byte-identical to the prototype where that font exists. Order: T2PW_DIAGRAM_FONT, Segoe UI if present, the bundled
    DejaVu Sans (VD-9, so Linux output is fixed), PIL's default."""
    import os
    for p in (os.environ.get("T2PW_DIAGRAM_FONT"), "C:/Windows/Fonts/segoeui.ttf",
              os.path.join(os.path.dirname(__file__), "fonts", "DejaVuSans.ttf")):
        if p and os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:  # exists but is not a font: try the next one
                continue
    return ImageFont.load_default(size)


_FONT = _font(12)
_FONT_S = _font(10)


def tw(s, small=False):
    return (_FONT_S if small else _FONT).getlength(s) * 1.06  # 6% safety for other fonts


def wrap(text, maxw, maxlines=3, small=False):
    """Greedy wrap on spaces and hyphens. Returns (lines, truncated)."""
    toks = re.findall(r"[^\s-]+-?|\s+", text.strip())
    toks = [t for t in re.split(r"(?<=[ -])", text.strip()) if t != ""]
    lines, cur = [], ""
    for t in toks:
        if cur and tw((cur + t).rstrip(), small) > maxw:
            lines.append(cur.rstrip())
            cur = t
        else:
            cur += t
    if cur.strip():
        lines.append(cur.rstrip())
    trunc = False
    if len(lines) > maxlines:
        lines = lines[:maxlines]
        lines[-1] = lines[-1].rstrip() + "\u2026"
        trunc = True
    return lines, trunc


# --------------------------------------------------------------------------- model
ENT_KEYS = {"compound": "compounds", "protein": "proteins", "protein_complex": "protein_complexes",
            "nucleic_acid": "nucleic_acids", "element_collection": "element_collections", "bound": "bounds"}
KIND = {"compound": "compound", "protein": "protein", "protein_complex": "complex", "nucleic_acid": "nucleic"}


def norm_name(s):
    s = re.sub(r"[^a-z0-9 ]", "", (s or "").lower())
    return " ".join(w[:-1] if len(w) > 3 and w.endswith("s") else w for w in s.split())


# shown (and written to data-comp) for a state with no place; selfcheck.py spells the same string
NOT_STATED = "location not stated"  # OQ-50: one name for it in the drawing, the SBML and the checks


def comp_role(name, auto=False):
    n = re.sub(r"\s+", " ", name.lower().strip())
    if auto:
        return "auto", -1.0
    if n in ("cell", "whole cell"):
        return "cell", 3.6
    if SYNONYM_FAMILY.get(n) == "cytoplasm":  # cytoplasm, cytosol, intracellular ...: the cell interior, never an organelle
        return "cytosol", 4.0
    if re.search(r"\bsynapses?\b", n):  # the gap between two cells; "synaptic vesicle" is not matched and stays an organelle
        return "extra", 0.0
    if "membrane" in n or "leaflet" in n:
        if "outer" in n:
            return "membrane", 1.0
        if "periplasmic" in n:
            return "membrane", 2.9
        if "cytoplasmic" in n:
            return "membrane", 3.1
        return "membrane", 3.0
    if "periplasm" in n:
        return "periplasm", 2.0
    if any(k in n for k in ("extracellular", "saliva", "blood", "lumen", "cleft", "medium", "serum", "outside",
                            "apoplast", "interstitial", "urine", "bile", "csf", "space")) or n == "plasma":
        return "extra", 0.0
    if n.startswith("cyto") or n in ("cytosol", "cytoplasm"):
        return "cytosol", 4.0
    return "organelle", 5.0


def icls(t):
    t = (t or "").lower()
    if any(k in t for k in ("inhibit", "repress", "downregul", "suppress", "inactivat", "deactivat")):  # before "activat", which these contain
        return "inh"
    if any(k in t for k in ("activat", "stimulat", "upregul", "induc")):
        return "act"
    if "catalyz" in t:
        return "enz"
    return "assoc"


# interaction types that name a direction (left acts on right) but carry no activate/inhibit sign: drawn with an arrowhead
DIRECTED = ("regulat", "modul", "modif", "substrate", "transport", "compet", "component", "cofactor_of", "cofactor of",
            "phosphopantetheinyl", "degrad", "provides", "aids")


def is_directed(t):
    t = (t or "").lower()
    return any(k in t for k in DIRECTED)


class Node:
    def __init__(self, nid, kind, label, comp=None, ent=None, cls="", full=None):
        self.id, self.kind, self.label, self.comp, self.ent, self.cls = nid, kind, label, comp, ent, cls
        self.full = full or label
        self.layer = 0
        self.x = self.y = 0.0
        self.region = None
        self.row = None
        self.tag = ""
        self.note = ""
        self.et = ""
        self.merge_note = ""
        self.truncated = False
        self.side, self.fam, self.pair_role, self.mate = False, None, None, None
        self.shift = False
        self.slot, self.slot_side = None, 0 # side stubs: the group drawn side by side beside one step, and above (-1) or below (+1) it
        self.dbadd = None   # OQ-60: {accession ...} when every step this drawing takes part in added it from a database (not stated in the paper)
        self.prov = ""      # OQ-60: "inferred" | "default" | "db" for an actor (enzyme, transporter) the paper does not state outright
        self.noid = False   # OQ-F5: the entity's row has no UniProt id (protein) / no ChEBI id (molecule)
        self.measure()

    def measure(self):
        if self.kind == "junction":
            tw_ = tw(self.label, True) + 12
            self.lines = [self.label]
            self.w, self.h = max(30, tw_), 20
            return
        maxw = 150 if self.kind != "compound" else 128
        # D10: a long name gets a wider node first, then a fourth line; it is cut only past a very wide node (the full
        # name is always in the node's <title>)
        for extra, nl in ((0, 3), (30, 3), (60, 4), (120, 4), (180, 4), (260, 4)):
            self.lines, self.truncated = wrap(self.label, maxw + extra, nl)
            if not self.truncated:
                break
        lw = max(tw(l) for l in self.lines)
        self.h = 14 * len(self.lines) + 14
        pad = {"compound": 24, "protein": 18, "complex": 34, "nucleic": 36}[self.kind]
        self.w = lw + pad

    def make_side(self, fam):
        """A side molecule (cofactor, water, ion ...): a small stub drawn on its own step, in a smaller type."""
        self.side, self.cur, self.fam = True, True, fam
        self.lines, self.truncated = wrap(self.label, 260, 2, True)
        self.h = 12 * len(self.lines) + 10
        self.w = max(tw(l, True) for l in self.lines) + 14

    def rect(self, pad=0):
        return (self.x - self.w / 2 - pad, self.y - self.h / 2 - pad, self.x + self.w / 2 + pad, self.y + self.h / 2 + pad)


class Edge:
    def __init__(self, a, b, kind, tip="", badge="", withheld=False, rev=False):
        self.a, self.b, self.kind, self.tip, self.badge, self.withheld, self.rev = a, b, kind, tip, badge, withheld, rev
        self.pts = None
        self.poss = False    # the paper calls this step possible / unclear: drawn dashed
        self.nb = False      # slim: a neighbour step (another pathway the paper describes): drawn paler
        self.nofwd = False   # OQ-60: a step that runs backward has its arrowhead at the substrate end only
        self.coef = self.coef_src = self.added = None  # OQ-60: coefficient (and who gave it) and database-added info of this participant
        self.cpill = None    # OQ-60: (text, css class) of a small pill drawn on the line: a coefficient, or "or" between alternative enzymes
        self.dbadd = False   # OQ-60: this line is added from a database while its molecule is also stated by the paper in another step
        self.prov = ""       # OQ-60: a catalysis line of an actor the paper does not state outright
        self.alt = None      # OQ-60: alternative group (OQ-41): the catalysis lines of one step with the same value are "either"


class Model:
    pass


def ent_family(e, pathway_name):
    """Currency family of a compound entity (None = not a side molecule). The name decides first; the ChEBI or KEGG id
    only when the name says nothing. A molecule the pathway is about (CoA in a CoA pathway) is never a side molecule."""
    if not e:
        return None
    mi = e.get("mapped_ids") or {}
    fam = family(e.get("name"), e.get("chebi_id") or mi.get("chebi"), e.get("kegg_id") or mi.get("kegg"))  # one call: the id-name guard needs the name
    return None if is_subject(fam, pathway_name) else fam


def build(ir):
    m = Model()
    m.route = ir.get("main_route") or []  # slim job 215: the reaction keys of the pathway's own main route, in order
    m.clear = bool(ir.get("clear_labels"))  # slim job 259: set by diagram._draw on the drawing it chose
    ent = {}
    for t, k in ENT_KEYS.items():
        for e in ir["entities"].get(k, []):
            ent[(t, e["key"])] = e
    ctype = {c["key"]: c["name"] for c in ir.get("cell_types", [])}
    loc = {l["key"]: l["name"] for l in ir.get("subcellular_locations", [])}
    comps = {}
    state2comp = {}
    for s in ir.get("biological_states", []):
        # an auto state that names a location is drawn in that location; only one without a place is "unknown"
        auto = s["name"].startswith("__auto") and s.get("subcellular_location_key") not in loc
        lname = NOT_STATED if auto else loc.get(s.get("subcellular_location_key"), s["name"])
        role, rank = comp_role(lname, auto)
        grp = ctype.get(s.get("cell_type_key"))
        ck = ("auto",) if auto else (s.get("subcellular_location_key"), s.get("cell_type_key"))
        if ck not in comps:
            comps[ck] = dict(key=ck, name=lname, role=role, rank=rank, group=grp, nodes=[], states=[])
        comps[ck]["states"].append(s["key"])
        comps[ck].setdefault("basis", []).append("default" if s.get("place_is_default") else "")
        state2comp[s["key"]] = ck
    if ("none",) not in comps:
        comps[("none",)] = dict(key=("none",), name=NOT_STATED, role="auto", rank=-1.0, group=None, nodes=[], states=[])
    for c in comps.values():  # OQ-60: a box whose every state has a default place says so in its caption (display only)
        c["note"] = "place not stated in the paper (default)" if set(c.get("basis") or [""]) == {"default"} else ""
    m.comps, m.state2comp = comps, state2comp
    m.nodes, m.edges, m.procs = {}, [], []
    m.skipped = 0
    m.stats = Counter()

    def cof(state):
        return state2comp.get(state, ("none",))

    def inst(etype, ekey, ck, sfx=None):
        key = (etype, ekey, ck) if sfx is None else (etype, ekey, ck, sfx)
        if key in m.nodes:
            return m.nodes[key]
        e = ent.get((etype, ekey))
        if e is None or etype not in KIND:
            return None
        name = e.get("name") or ekey
        if name.strip().lower() == "unknown":
            name = "Unknown protein"
        cls = e.get("class") or e.get("type") or ""
        # OQ-60: a complex of exactly one protein is that protein: drawn as one (the legend says "complex" only for a real one)
        n = Node(key, "protein" if etype == "protein_complex" and e.get("single_protein") else KIND[etype], name, ck, ekey, cls if etype == "compound" else "")
        n.et = etype
        if n.kind == "protein" and etype == "protein_complex":
            n.w += 16  # the room the hexagon's points took: the layout of a drawing keeps what it was, only the shape changes
        if e.get("fold_note"):  # drawing_model: data rows folded into this one; shown in the node's tooltip (an IR has no such key)
            n.note = e["fold_note"]
        n.full = entity_hover(e, etype, name)
        n.noid = bool(e.get("no_database_id"))  # the mark carries its own hover text (node_svg); the node's title keeps its name on line 1 only
        if etype == "compound":
            n.fam = ent_family(e, pw_name)  # side-molecule family (small drawing) even when shared, e.g. transport cargo
        m.nodes[key] = n
        comps[ck]["nodes"].append(n)
        return n

    def junction(label, ck, kind_):
        n = Node(("J", label), "junction", label, ck)
        n.jkind = kind_
        m.nodes[n.id] = n
        comps[ck]["nodes"].append(n)
        return n

    P = ir.get("processes", {})
    pw_name = ((ir.get("pathway") or {}).get("name") or "").lower()
    # transport cargo keeps its single drawing in each compartment it moves between: a local copy would cut the link
    # between the transport and the reactions that use what it delivers (H+ pumped into the matrix, then used there)
    cargo = {(el["entity_type"], el["entity_key"], cof(el.get(side)))
             for t in P.get("transports", []) for el in t.get("transport_elements", [])
             for side in ("left_biological_state_key", "right_biological_state_key")}
    def fam_of(x):
        return ent_family(ent.get(("compound", x["entity_key"])), pw_name) if x["entity_type"] == "compound" else None

    def all_side(items):  # a side of a step with no molecule but side molecules: they ARE its substrates or products
        return all(fam_of(x) for x in items)

    # a side molecule one step makes and another uses (UMP -> UDP -> UTP, SAM / SAH in a methionine cycle) is a link of the
    # chain when the step making it has nothing else on that side, or the step using it nothing else on its side: it
    # then stays one main drawing, never a stub on each step
    made, used = defaultdict(list), defaultdict(list)
    def pk(x, r):  # slim job 433: a participant may be written in another place than its step ("biological_state_key" on it)
        return cof(x.get("biological_state_key") or r.get("biological_state_key"))
    for i, r in enumerate(P.get("reactions", [])):
        for x in r["right"]:
            if fam_of(x):
                made[(x["entity_key"], pk(x, r))].append((i, all_side(r["right"])))
        for x in r["left"]:
            if fam_of(x):
                used[(x["entity_key"], pk(x, r))].append((i, all_side(r["left"])))
    # only the steps that form the link stay main, and a step with other molecules on its side counts only when it is the
    # sole maker / user: catalase making water must not turn water into one hub for every step that uses it
    linked = set()
    for k in made:
        for a, pa in made[k]:
            for b, pb in used.get(k, []):
                if a != b and (pa and pb or pa and len(used[k]) == 1 or pb and len(made[k]) == 1):
                    linked |= {(k[0], k[1], a), (k[0], k[1], b)}
    sigs = defaultdict(list)
    late_regs = []  # OQ-50 B: regulators are linked after every main node exists, so a regulator that is also drawn is ONE node

    def anchor(et, ek, ck):
        """The node an entity already has in this place: its main drawing, else its first enzyme / regulator drawing (never a side stub)."""
        n = m.nodes.get((et, ek, ck))
        if n is not None:
            return n
        return next((v for k, v in m.nodes.items() if len(k) == 4 and k[:3] == (et, ek, ck) and not (isinstance(k[3], tuple) and k[3][0] == "cur")), None)

    def add_regulators(r, J, ck):
        """OQ-13: what the data states a step is regulated by. An activator / inhibitor is the same link a regulation interaction of that
        kind is (arrow / bar); any other role is a link labelled with the role. The molecule is drawn in the step's place, one copy
        per step, and the link carries the key ``rxn_N.mK`` so the hidden list and the selfcheck can name it."""
        for g in r.get("regulators", []):
            z = (anchor(g["entity_type"], g["entity_key"], ck)
                 or m.nodes.get((g["entity_type"], g["entity_key"], ck, ("cur", J.proc["key"])))
                 or inst(g["entity_type"], g["entity_key"], ck, ("reg", J.proc["key"])))  # one node per entity per place (OQ-50 B)
            if z is None:
                m.skipped += 1
                continue
            cl = icls(g["role"])
            kind = cl if cl in ("act", "inh") else "assoc"
            same = next((x for x in J.regs if x.a is z and x.kind == kind and (kind != "assoc" or x.badge == g["role"])), None)
            if same is not None:  # the same molecule, the same kind of link, stated by another copy of the step: one line, every key on it
                same.keys.append(g["key"])
                continue
            lab = {"act": "activates", "inh": "inhibits"}.get(cl, g["role"])
            e = Edge(z, J, kind, tip=f"{z.label} {lab} {r.get('name', '')}" + (f": {g['evidence']}" if g.get("evidence") else ""))
            e.key, e.keys, e.tag, e.onstep = g["key"], [g["key"]], J.label, True
            if kind == "assoc":
                e.badge = g["role"]
            J.regs.append(e)
            m.edges.append(e)
    def mark_actor(z, e, x, again=False):
        """OQ-60: an enzyme the paper does not state outright (provenance inferred / default / database) wears a mark. When another
        copy of the same step states it, the paper's statement wins and the mark goes. ``alternative_group`` (OQ-41) joins the enzymes
        of one step that are alternatives of each other."""
        pv = x.get("provenance") or ""
        if again:
            if not pv:
                z.prov = ""
                if e is not None:
                    e.prov = ""
            return
        z.prov = pv
        if e is not None:
            e.prov = pv
            e.alt = x.get("alternative_group")

    def merge_notes(e, x):
        """A second copy of a step names the same participant: the paper's statement beats a database addition."""
        if not x.get("added"):
            e.added = None
        if e.coef is None and x.get("coef"):
            e.coef, e.coef_src = x["coef"], x.get("coef_src")

    # reactions
    msig, tsig = {}, {}
    for i, r in enumerate(P.get("reactions", [])):
        ck = cof(r.get("biological_state_key"))
        tag = "R" + re.sub(r"\D", "", r["key"])
        # I3: identical steps (same compartment, same substrates and products, same direction) are drawn once;
        # every enzyme of every copy is kept and the data is untouched.
        ms = (frozenset((x["entity_type"], x["entity_key"]) for x in r["left"]),
              frozenset((x["entity_type"], x["entity_key"]) for x in r["right"]), ck, r.get("direction") or ">")
        J0 = msig.get(ms)
        if J0 is not None:
            for x in r.get("enzymes", []):
                z = inst(x["entity_type"], x["entity_key"], ck, J0.proc["key"])
                if z and z not in J0.enz:
                    J0.enz.append(z)
                    ce = Edge(z, J0, "cat")
                    m.edges.append(ce)
                    mark_actor(z, ce, x)
                elif z:
                    mark_actor(z, next((e for e in m.edges if e.kind == "cat" and e.a is z and e.b is J0), None), x, again=True)
            for side, kind in (("left", "sub"), ("right", "prod")):  # a copy of the step: what it adds to the participants' notes
                for x in r[side]:
                    for e in J0.part_edges.get((kind, x["entity_type"], x["entity_key"]), []):
                        merge_notes(e, x)
            late_regs.append((r, J0, ck))
            J0.csrcs.append((r.get("completion") or {}).get("source"))
            J0.pbs.append(r.get("place_basis") or "")
            J0.recorded += r.get("recorded") or []
            J0.mism += [z for z in r.get("enzyme_mismatch") or [] if z not in J0.mism]
            J0.merged.append(r)
            if not r.get("possible"):  # a step the paper states plainly beside a possible copy: drawn plain
                for es_ in J0.part_edges.values():
                    for e_ in es_:
                        e_.poss = False
            J0.dq = J0.dq and r.get("direction_stated") is False  # one quoted copy makes the drawn step stated (as merge_notes does)
            J0.mtags.append(tag)
            J0.tip += " | also stated as " + tag + ": " + r.get("name", "")
            J0.merge_note = f"×{len(J0.merged)} in data"
            continue
        J = junction(tag, ck, "reaction")
        J.merged = [r]
        J.mtags = [tag]
        J.merge_note = ""
        msig[ms] = J
        J.proc = r
        # side molecules (H+, water, ATP, NAD(P)H, SAM, ions ...) always get a small local copy on the step that uses them,
        # as curated maps draw them, however often they are used; a molecule the pathway is about stays a main node
        sideall = {"left": all_side(r["left"]), "right": all_side(r["right"])}

        def has_carbon(x):  # by formula; with none, by family (a molecule of no family is taken to hold carbon)
            f = (ent.get((x["entity_type"], x["entity_key"])) or {}).get("formula")
            return bool(re.search(r"C(?![a-z])", f)) if f else fam_of(x) not in CARBONLESS
        organic = {s: any(has_carbon(x) for x in r[s]) for s in ("left", "right")}

        def cur(x, side):
            return (fam_of(x) is not None and (x["entity_type"], x["entity_key"], pk(x, r)) not in cargo
                    and (fam_of(x) in INORGANIC and organic[side]
                         or not sideall[side] and (x["entity_key"], pk(x, r), i) not in linked))
        lx = [(x, inst(x["entity_type"], x["entity_key"], pk(x, r), ("cur", r["key"]) if cur(x, "left") else None)) for x in r["left"]]
        px = [(x, inst(x["entity_type"], x["entity_key"], pk(x, r), ("cur", r["key"]) if cur(x, "right") else None)) for x in r["right"]]
        for _, n in lx + px:
            if n is not None and len(n.id) == 4 and n.id[3][0] == "cur":
                n.make_side(n.fam)
        # I2: one enzyme drawing per catalysed reaction (suffix = the reaction key), so it sits beside its reaction
        ex = [(x, inst(x["entity_type"], x["entity_key"], ck, r["key"])) for x in r.get("enzymes", [])]
        subs, prods = [n for _, n in lx if n], [n for _, n in px if n]
        # OQ-60: a step stated "<" is drawn with its arrowhead at the substrate end only; "<>" has one at each end
        d = r.get("direction") or ">"
        rev = "<" in d
        J.part_edges = defaultdict(list)
        for side_, kind_, pairs_ in (("left", "sub", lx), ("right", "prod", px)):
            for x, n in pairs_:
                if n is None:
                    continue
                e = Edge(n, J, "sub", rev=rev) if kind_ == "sub" else Edge(J, n, "prod")
                e.nofwd = kind_ == "prod" and d == "<"
                e.poss = bool(r.get("possible"))
                if x.get("coef"):
                    e.coef, e.coef_src = x["coef"], x.get("coef_src")
                if x.get("added"):
                    e.added = x["added"]
                m.edges.append(e)
                J.part_edges[(kind_, x["entity_type"], x["entity_key"])].append(e)
        enz = []
        for x, z in ex:
            if z is None:
                continue
            if z in enz:
                mark_actor(z, next((e for e in m.edges if e.kind == "cat" and e.a is z and e.b is J), None), x, again=True)
                continue
            enz.append(z)
            ce = Edge(z, J, "cat")
            m.edges.append(ce)
            mark_actor(z, ce, x)
        J.enz = enz
        J.regs = []
        late_regs.append((r, J, ck))
        J.subs, J.prods = subs, prods
        J.tip = r.get("name", "")
        if r.get("db_step"):  # F19: the step itself is from a database
            J.tip += " | added from %s (%s), not stated in the paper" % (str(r["db_step"].get("source") or "a database").replace("rhea", "Rhea"), r["db_step"]["accession"])
        J.dir = d
        J.dq = d == "<>" and r.get("direction_stated") is False  # two-way without its quote (a model that does not say: as before, stated)
        cm = r.get("completion") or {}
        J.csrcs, J.pbs = [cm.get("source")], [r.get("place_basis") or ""]  # one entry per copy of the step (see decorate)
        J.recorded = list(r.get("recorded") or [])  # slim job 190: [[place, source]] recorded for the step's enzymes, none chosen
        J.cinfo = cm
        J.mism = list(r.get("enzyme_mismatch") or [])
        if J.mism:
            J.tip += " | enzyme not drawn (its EC differs from the anchored reaction): " + "; ".join(
                z["name"] + (f" (EC {z['ec']}" + (f", the record's EC {z['anchor_ec']}" if z.get("anchor_ec") else "") + ")" if z.get("ec") else "") for z in J.mism)
        sigs[("rx", frozenset(norm_name(s.label) for s in subs), frozenset(norm_name(p.label) for p in prods), ck)].append(J)
        m.procs.append(dict(tag=tag, kind="reaction", name=r.get("name", ""), where=comps[ck]["name"], node=J,
                            spont=r.get("spontaneous"), det=" + ".join(s.label for s in subs) + " → " + " + ".join(p.label for p in prods),
                            enz=[z.label for z in enz]))
    # transports
    for t in P.get("transports", []):
        tag = "T" + re.sub(r"\D", "", t["key"])
        pairs = []
        for el in t.get("transport_elements", []):
            a = cof(el.get("left_biological_state_key"))
            b = cof(el.get("right_biological_state_key"))
            pairs.append((el, a, b))
        trs = t.get("transporters", [])
        # OQ-13: identical transports (same cargo, same from-place, same to-place) are drawn once, like identical reactions; every
        # transporter of every copy stays on the step and the data is untouched. A transport with no cargo is never merged.
        tms = frozenset((el["entity_type"], el["entity_key"], a, b) for el, a, b in pairs)
        J0 = tsig.get(tms) if tms else None
        if J0 is not None:
            for x in trs:
                te = (x["entity_type"], x["entity_key"], cof(x.get("biological_state_key")))
                if te not in J0.trn_ents:
                    J0.trn_ents.append(te)
                    J0.trs.append(x)
            if not t.get("provenance"):  # another copy of the move is stated by the paper: the mark goes
                J0.prov = ""
            J0.merged.append(t)
            J0.pbs.append(_tbasis(t))
            J0.pwhy = getattr(J0, "pwhy", "") or _twhy(t)
            J0.mtags.append(tag)
            J0.tip += " | also stated as " + tag + ": " + t.get("name", "")
            J0.merge_note = f"×{len(J0.merged)} in data"
            pr = J0.procrec
            pr["enz"] = [ent[(e[0], e[1])]["name"] for e in J0.trn_ents if (e[0], e[1]) in ent]
            pr["notr"] = not J0.trs
            continue
        J = Node(("J", tag), "junction", tag, None)
        J.merged, J.mtags, J.merge_note = [t], [tag], ""
        J.pbs = [_tbasis(t)]
        J.pwhy = _twhy(t)
        if tms:
            tsig[tms] = J
        J.jkind = "transport"
        J.proc = t
        J.pairs = pairs
        J.trs = list(trs)  # a copy: a merged transport adds its transporters here, never to the data
        J.tip = t.get("name", "")
        J.prov, J.basis = t.get("provenance") or "", t.get("basis") or ""  # OQ-60: "inferred" = no transport stated in the paper
        if J.prov:
            J.tip += " | " + (J.basis or {"inferred": "inferred: no transport stated in the paper"}.get(J.prov, J.prov))
        J.srcs, J.dsts = [], []
        m.nodes[J.id] = J
        # comps assigned in layout stage (membrane choice); keep ends here
        for el, a, b in pairs:
            s = inst(el["entity_type"], el["entity_key"], a)
            d = inst(el["entity_type"], el["entity_key"], b)
            if s and d:
                J.srcs.append(s)
                J.dsts.append(d)
                ein, eout = Edge(s, J, "xin"), Edge(J, d, "xout")
                ein.noop = eout.noop = s is d  # D14: the cargo is on the same place on both sides
                m.edges += [ein, eout]
        J.trn_ents = [(x["entity_type"], x["entity_key"], cof(x.get("biological_state_key"))) for x in trs]
        sigs[("tr", frozenset(norm_name(ent[(e[0], e[1])]["name"]) for e in J.trn_ents if (e[0], e[1]) in ent),
              # same move = same cargo from the same place to the same place (opposite directions are different moves)
              frozenset((norm_name((ent.get((el["entity_type"], el["entity_key"])) or {}).get("name") or el["entity_key"]), a, b)
                        for el, a, b in pairs))].append(J)
        J.procrec = dict(tag=tag, kind="transport", name=t.get("name", ""),
                         where=" | ".join(f"{comps[a]['name']} \u2192 {comps[b]['name']}" for _, a, b in pairs), node=J,
                         det=", ".join(s.label for s in J.srcs),
                         enz=[ent[(e[0], e[1])]["name"] for e in J.trn_ents if (e[0], e[1]) in ent],
                         notr=not trs)
        m.procs.append(J.procrec)
    for e in m.edges:  # slim: the lines of a possible transport are dashed like a possible step's (a stated copy merged in clears J.prov)
        if e.kind in ("xin", "xout"):
            e.poss = (e.b if e.kind == "xin" else e.a).prov == "possible"
    for r, J, ck in late_regs:
        add_regulators(r, J, ck)
    # interactions
    ni = 0
    for it in P.get("interactions", []):
        l, r = it["left"], it["right"]
        ck = cof(it.get("left_biological_state_key", it.get("biological_state_key")))
        ck2 = cof(it.get("right_biological_state_key", it.get("biological_state_key")))
        a = anchor(l["entity_type"], l["entity_key"], ck) or inst(l["entity_type"], l["entity_key"], ck)
        b = anchor(r["entity_type"], r["entity_key"], ck2) or inst(r["entity_type"], r["entity_key"], ck2)
        if not a or not b:
            m.skipped += 1
            continue
        ni += 1
        tag = "I" + re.sub(r"\D", "", it["key"])
        cl = icls(it.get("interaction_type"))
        wh = it.get("export_status") == "withheld"
        e = Edge(a, b, cl, tip=f"{it.get('name', '')} ({it.get('interaction_type')})", withheld=wh)
        e.tag = tag
        e.key = it["key"]
        e.directed = cl == "assoc" and is_directed(it.get("interaction_type"))
        m.edges.append(e)
        sigs[("int", cl, norm_name(a.label), norm_name(b.label), ck)].append(e)
        m.procs.append(dict(tag=tag, kind="interaction", name=it.get("name", ""), where=comps[ck]["name"], edge=e,
                            itype=it.get("interaction_type"), cls=cl, withheld=wh, det=f"{a.label} \u2192 {b.label}"))
    # duplicate marking: same signature -> draw both, add a note
    m.dups = []
    for sig, items in sigs.items():
        if len(items) > 1:
            tags = [(x.label if isinstance(x, Node) else x.tag) for x in items]
            for x in items:
                others = [t for t in tags if t != (x.label if isinstance(x, Node) else x.tag)]
                pre = "same as "
                if isinstance(x, Node):
                    x.note = pre + ", ".join(others)
                else:
                    x.badge = pre + ", ".join(others)
            m.dups.append(tags)
    for p in m.procs:
        for g in m.dups:
            if p["tag"] in g:
                p["dup"] = [t for t in g if t != p["tag"]]
    decorate(m, ir, ent)
    # sign unknown regulation count
    m.stats.update(t=len(P.get("transports", [])), r=len(P.get("reactions", [])), i=ni)
    if ir.get("captions"):  # slim job 257: set by diagram._draw on the drawing it chose; the box grows by the caption's line
        for n, t in also_at(m).items():
            n.cap, n.h, n.w = t, n.h + CAP_H, max(n.w, tw(t, True) + (30 if n.kind == "nucleic" else 18))
    # drop comps without content
    return m


def also_at(m):
    """Slim job 257: {molecule drawing: "also at R5, R9"}. A main molecule with two or more step drawings that confirmed (not dashed) steps
    touch: under each drawing, the confirmed steps at its other drawings that do not touch this one. Side molecules, carriers, currency and
    a drawing that only a regulation link names get none."""
    at, copies = defaultdict(set), defaultdict(list)  # drawing -> its confirmed steps; entity -> drawings a step touches
    for e in m.edges:
        if e.kind in ("sub", "prod", "xin", "xout"):
            n, j = (e.a, e.b) if e.kind in ("sub", "xin") else (e.b, e.a)
            if n.kind in ("compound", "nucleic") and not n.side and not n.fam:
                if n not in at:
                    copies[(n.et, n.ent)].append(n)
                at[n].update([] if e.poss else [j.label])
    m.dashed_only = any(len(ns) > 1 and sum(bool(at[n]) for n in ns) < 2 for ns in copies.values())  # slim job 262: for the legend
    out = {}
    for ns in copies.values():
        if sum(bool(at[n]) for n in ns) > 1:
            for n in ns:
                tags = sorted(set().union(*(at[o] for o in ns if o is not n)) - at[n], key=lambda t: (t[0], int(t[1:])))
                if tags:
                    out[n] = "also at " + ", ".join(tags[:3]) + (f", +{len(tags) - 3} more" if len(tags) > 3 else "")
    return out


def entity_hover(e, etype, name):
    """The hover text of an entity drawing (a node, or a transporter pill): its name, the rows folded into it, then database name, gene, EC numbers,
    the protein of a one-protein complex and the known-place note (OQ-76: a transporter pill gets the same text as every other drawing of the entity)."""
    full = "%s (%s)" % (name, e["fold_note"]) if e.get("fold_note") else name  # drawing_model: data rows folded into this one (an IR has no such key)
    info = e.get("info") or {}  # OQ-60: the hover text of an enzyme: database name, gene symbol, EC numbers, the protein of a one-protein complex
    dbn = e.get("db_name") or info.get("db_name")  # OQ-50 puts the database's name on the entity record, OQ-60 the UniProt name in ``info``: ONE line
    more = [("database name: %s" % dbn) if dbn else "", ("gene: %s" % info["gene"]) if info.get("gene") else "",
            ("EC %s" % ", ".join(info["ec"])) if info.get("ec") else "",
            ("one protein: %s" % info["single"]) if etype == "protein_complex" and isinstance(info.get("single"), str) else "",
            ("known place: %s" % e["place_note"]) if e.get("place_note") else ""]  # OQ-50 round 6: the string the SBML annotation carries
    return "\n".join([full] + [x for x in more if x])


def _cf(c):
    return f"{c:g}" if isinstance(c, float) else str(c)


def _twhy(t):
    """F25: why an end of the transport has no place, when its state is one the payload does not have ("'x' is not a stated place: ..."), else ""."""
    return next((w for el in t.get("transport_elements", []) for w in (el.get("left_place_why"), el.get("right_place_why"))
                 if isinstance(w, str) and "is not a stated place" in w), "")


def _tbasis(t):
    """OQ-60 / OQ-50: how the place of a transport's ends was decided (``left_place_basis`` / ``right_place_basis`` on its elements, written by
    the drawing model of OQ-50): "not_stated" when an end is not stated, else "pathway" when an end is the pathway's default place, else ""
    (stated, shared, or a model that carries no basis: nothing is marked)."""
    b = {el.get(k) for el in t.get("transport_elements", []) for k in ("left_place_basis", "right_place_basis")}
    return "not_stated" if "not_stated" in b else "pathway" if "pathway" in b else ""


REC_W = 190  # px of a "recorded in" badge line: every place is named, over as many lines as it takes, so no place looks chosen


def recorded_note(j):
    """slim job 190: a step with no place says in its place badge where its enzymes are recorded; the hover text holds every place and its source."""
    rows = {n.casefold(): (n, s) for n, s in sorted(getattr(j, "recorded", []), key=lambda x: x[1] == "UniProt")}  # UniProt wins over GO
    if not rows:
        return
    every = sorted(rows.values(), key=lambda x: x[1] != "UniProt")
    for w in range(REC_W, 100 * REC_W, REC_W):  # a stack that would run past 4 lines is laid wider instead of taller
        lines = ["recorded in: " + every[0][0]]  # every name is written; a line that would pass w breaks, one badge per line
        for n, _ in every[1:]:
            if tw(lines[-1] + ", " + n, True) <= w:
                lines[-1] += ", " + n
            else:
                lines[-1] += ","
                lines.append(n)
        if len(lines) <= 4:
            break
    j.pbnote = "\n".join(lines)
    by = [(src, [n for n, s in every if s == src]) for src in ("UniProt", "GO")]
    j.tip += " | recorded in, none chosen: " + "; ".join(f"{', '.join(ns)} ({src})" for src, ns in by if ns)


def decorate(m, ir, ent):
    """OQ-60: what the drawing says about each step and participant besides its shape. Everything here reads fields the drawing model
    carried through (coefficient, database addition, provenance, alternatives, completion, place basis); nothing is derived."""
    part = defaultdict(list)  # molecule drawing -> its sub / prod lines
    touch = defaultdict(list)  # molecule drawing -> every line that ends at it, of any kind
    for e in m.edges:
        if e.kind in ("sub", "prod"):
            part[id(e.a if e.kind == "sub" else e.b)].append(e)
        if e.kind in ("xin", "xout") and (e.b if e.kind == "xin" else e.a).prov:
            continue  # a transport the paper does not state (inferred) says nothing about the molecule
        touch[id(e.a)].append(e)
        touch[id(e.b)].append(e)
    for n in m.nodes.values():
        es = part.get(id(n), [])
        if not es or n.kind == "junction":
            continue
        # a database-added molecule: the whole drawing wears the mark when EVERY line that ends at it (a step, a stated transport, a
        # regulation link) is a step line that added it; when the paper states it anywhere else, the lines of the added step carry the
        # mark and the drawing stays as the paper has it
        added = [e for e in es if e.added]
        if added and len(added) == len(es) == len(touch[id(n)]):
            n.dbadd = added[0].added
            n.full += "\nadded from %s%s, not stated in the paper" % ((n.dbadd.get("source") or "a database").replace("rhea", "Rhea"),
                                                                       " (%s)" % n.dbadd["accession"] if n.dbadd.get("accession") else "")
        else:
            for e in added:
                e.dbadd = True
        cs = {e.coef for e in es}
        if cs != {None} and None not in cs and len(cs) == 1 and n.side:  # a stub of its own step: "2 ATP"
            n.label = f"{_cf(next(iter(cs)))} {n.label}"
            n.make_side(n.fam)
        else:
            for e in es:
                if e.coef:
                    e.cpill = (f"{_cf(e.coef)}×", "coef")  # "2×", never "×2": the duplicate-step badge reads "×2 in data"
    # alternative enzymes of one step (OQ-41): "either"
    groups = defaultdict(list)
    for e in m.edges:
        if e.kind == "cat" and e.alt is not None:
            groups[(id(e.b), e.alt)].append(e)
    for es in groups.values():
        if len(es) > 1:
            for k, e in enumerate(es):
                e.altg = True
                if k:
                    e.cpill = ("or", "alt")
    for j in m.nodes.values():
        if j.kind == "junction" and j.jkind in ("reaction", "transport"):
            if j.jkind == "reaction":
                cs = getattr(j, "csrcs", [])
                j.nocomp = bool(cs) and all(c == "none" for c in cs)
            pb = [p for p in getattr(j, "pbs", [])]
            j.pbnote = {"pathway": "place: from the pathway", "not_stated": "place: not stated"}.get(pb[0], "") if pb and all(p == pb[0] for p in pb) else ""
            if j.pbnote == "place: not stated" and getattr(j, "pwhy", ""):  # F25: the end names a state the data does not have
                j.pbnote = "place: not a stated place"
            recorded_note(j)
    # what the paper names and gives no step (OQ-20): a note under the legend, never nodes. A name already drawn is not repeated.
    keys = {(n.et, n.ent) for n in m.nodes.values() if n.kind != "junction"}
    keys |= {(t[0], t[1]) for n in m.nodes.values() if n.kind == "junction" for t in getattr(n, "trn_ents", [])}  # transporters (drawn as pills)
    drawn = {norm_name(ent[k].get("name") or "") for k in keys if k in ent}
    m.mnp = [x for x in ir.get("mentioned_not_placed") or [] if x.get("name") and norm_name(x["name"]) not in drawn]


def finalize_comps(m):
    """Transport junctions are placed later; remove empty compartments afterwards."""
    pass


# --------------------------------------------------------------------------- layering
def return_steps(m):
    """Ids of the reaction steps that are the exact reverse of another step (A -> B drawn, B -> A stated again) and
    whose product feeds nothing else, while the forward step's product does: the forward one leads on to the end
    product, the other is the way back. Pairs where both or neither lead on are left alone."""
    subs, prods, uses = defaultdict(set), defaultdict(set), defaultdict(set)
    for e in m.edges:
        if e.kind == "sub" and not e.a.side:
            subs[e.b.id].add(e.a.id)
            uses[e.a.id].add(e.b.id)
        elif e.kind == "prod" and not e.b.side:
            prods[e.a.id].add(e.b.id)
    js = sorted((j for j in subs if subs[j] and prods[j]), key=str)
    back = set()
    for i, a in enumerate(js):
        for b in js[i + 1:]:
            if subs[a] == prods[b] and prods[a] == subs[b] and subs[a] != prods[a]:
                lead = [any(u not in (a, b) for p in prods[j] for u in uses[p]) for j in (a, b)]
                if lead[0] != lead[1]:
                    back.add(b if lead[0] else a)
    return back


def assign_layers(m, style=None):
    nodes = list(m.nodes.values())
    cons = []  # (u, v, gap)
    proc_kinds = ("sub", "prod", "xin", "xout", "act", "inh", "cat")
    has_proc = set()
    for e in m.edges:
        if e.kind in proc_kinds:
            has_proc.add(e.a.id)
            has_proc.add(e.b.id)
    # satellites: an enzyme-like molecule whose only links are 'acts on / binds' links to a compound or to a
    # molecule that is part of a process. It is drawn next to that partner instead of in its own column.
    for n in nodes:
        n.sat = None
    for e in m.edges:
        if e.kind in ("assoc", "enz"):
            for p, q in ((e.a, e.b), (e.b, e.a)):
                if (p.kind in ("protein", "complex") and p.id not in has_proc and p.sat is None
                        and (q.kind == "compound" or q.id in has_proc) and q.kind != "nucleic"):
                    p.sat = q
    back = return_steps(m)
    for e in m.edges:
        if e.kind == "cat":
            continue
        if e.kind in ("sub", "prod") and (e.a if e.kind == "prod" else e.b).id in back:
            # the return step of an exact reverse pair is laid out as the forward step's mirror (its product first), so
            # its arrows run back along the main flow instead of its end turning the flow around
            cons.append((e.b, e.a, 1))
            continue
        if e.kind in ("assoc", "enz") and (e.a.sat is e.b or e.b.sat is e.a):
            continue
        if e.kind in ("assoc", "enz") and (e.a.sat is not None or e.b.sat is not None):
            continue
        # a transport is drawn straight across the membrane: cargo, transport and cargo copy share one column
        cons.append((e.a, e.b, 0 if e.kind in ("xin", "xout") and style != "spine" else 1))  # spine pins the chain on one row
    # copies of one molecule in two compartments with no transport between them: the copy nothing produces is drawn
    # no further left than a produced copy, so a downstream step continues the flow instead of restarting at the left
    has_in = {v.id for u, v, g in cons}
    cargo = {x.id for e in m.edges if e.kind in ("xin", "xout") for x in (e.a, e.b)}
    copies = defaultdict(list)
    for n in nodes:
        if n.kind != "junction" and not getattr(n, "cur", False) and len(n.id) == 3:
            copies[(n.et, n.ent)].append(n)
    for cs in copies.values():
        made = [c for c in cs if c.id in has_in]
        for c in cs:
            if made and c.id not in has_in and c.id not in cargo and c.comp != made[0].comp:
                cons.append((made[0], c, 0))
    adj = defaultdict(list)
    indeg = Counter()
    # break cycles by DFS back-edge removal (deterministic order)
    out = defaultdict(list)
    for u, v, g in cons:
        out[u.id].append((v, g))
    state = {}
    keep = []

    def dfs(start):
        stack = [(start, iter(out[start.id]))]
        state[start.id] = 1
        while stack:
            u, it = stack[-1]
            for v, g in it:
                if state.get(v.id) == 1:
                    continue  # back edge, dropped
                keep.append((u, v, g))
                if state.get(v.id) is None:
                    state[v.id] = 1
                    stack.append((v, iter(out[v.id])))
                    break
            else:
                state[u.id] = 2
                stack.pop()

    for n in nodes:
        if state.get(n.id) is None:
            dfs(n)
    import sys
    sys.setrecursionlimit(10000)

    def longest(keep):
        preds = defaultdict(list)
        for u, v, g in keep:
            preds[v.id].append((u, g))
        layer = {}

        def L(n):
            if n.id in layer:
                return layer[n.id]
            layer[n.id] = 0
            best = 0
            for u, g in preds[n.id]:
                best = max(best, L(u) + g)
            layer[n.id] = best
            return best

        for n in nodes:
            L(n)
        return layer

    layer = longest(keep)
    # two transports in one membrane band must not share a column (their straight lines would lie on top of each other)
    def reaches(a, b, out):
        todo, done = [a.id], set()
        while todo:
            x = todo.pop()
            if x == b.id:
                return True
            if x not in done:
                done.add(x)
                todo += [v.id for v in out.get(x, ())]
        return False

    for _ in range(8):
        seen, extra = {}, []
        out = defaultdict(list)
        for u, v, g in keep:
            out[u.id].append(v)
        for n in sorted((n for n in nodes if n.kind == "junction" and n.jkind == "transport" and n.comp is not None),
                        key=lambda n: (layer[n.id], str(n.id))):
            k = (name_tokens(m.comps[n.comp]["name"]) if n.comp in m.comps else n.comp, layer[n.id])  # spellings share a lane
            if k in seen:
                # these edges come after cycle breaking: never close a cycle. When n already leads to the transport
                # seen first (chained transports through one membrane), order them the way the flow runs instead.
                extra.append((n, seen[k], 1) if reaches(n, seen[k], out) else (seen[k], n, 1))
                out[extra[-1][0].id].append(extra[-1][1])
            seen[k] = n
        if not extra:
            break
        keep += extra
        layer = longest(keep)
    # sources hang off the step that uses them: a node whose every input is such a source, and that feeds exactly one
    # node, is drawn just before it instead of in column 0
    succ, pred_of = defaultdict(list), defaultdict(list)
    for u, v, g in keep:
        succ[u.id].append((v, g))
        pred_of[v.id].append(u)
    indeg = Counter(v.id for u, v, g in keep)
    topo, queue = [], [n for n in nodes if not indeg[n.id]]
    while queue:
        n = queue.pop(0)
        topo.append(n)
        for v, g in succ[n.id]:
            indeg[v.id] -= 1
            if not indeg[v.id]:
                queue.append(v)
    pulled = {}
    for n in topo:  # a pure source with several users goes just before the first of them
        pulled[n.id] = bool(succ[n.id]) and (not pred_of[n.id] or len(succ[n.id]) == 1 and all(pulled.get(p.id) for p in pred_of[n.id]))
    for n in reversed(topo):
        if pulled[n.id]:
            layer[n.id] = max(layer[n.id], min(layer[v.id] - g for v, g in succ[n.id]))
    for n in nodes:
        n.layer = layer[n.id]
        n.stub_of = None
    # side molecules (cofactors, water, ions: the local copies build() made) are short stubs on their own step, in its
    # column, on rows beside it that its enzymes leave free; never on a main row, substrate or product
    src = {n.id for n in nodes if not pred_of[n.id]}
    for j in nodes:
        j.stubs, j.pair, j.slots = [], None, None
    for j in nodes:
        if j.kind != "junction" or j.jkind != "reaction":
            continue
        side = list(dict.fromkeys(s for s in j.subs + j.prods if s.side))
        # one cofactor pair (ATP in / ADP out, NADH in / NAD+ out, SAM in / SAH out) is ONE small curved arrow
        pair = None
        for a in (s for s in j.subs if s.side):
            for b in sorted((p for p in j.prods if p.side), key=lambda p: p.fam in ("ppi", "pi")):  # ATP -> ADP before Pi
                ga = pair_group(a.fam)
                if ga and ga == pair_group(b.fam) and a is not b and (a.fam != b.fam or a.label != b.label):
                    pair = (a, b)
                    break
            if pair:
                break
        if pair:
            a, b = pair
            a.pair_role, b.pair_role, a.mate, b.mate = "in", "out", b, a
            j.pair = pair
            side = [a, b] + [s for s in side if s is not a and s is not b]
        # (older rule, unchanged) a source used only by this step is a short stub on a whole row beside it
        old = [s for s in j.subs if s.id in src and len(succ[s.id]) == 1 and s.kind == "compound" and not s.side]
        mainsub = [s for s in j.subs if s not in old and not s.side] or [s for s in old][:1]
        old = [s for s in old if s not in mainsub][:{0: 2, 1: 1}.get(len(j.enz), 0)]
        side = side + old
        j.stubs = side
        for s in side:
            s.stub_of = j
            s.layer = j.layer
    for _ in range(3):
        for n in nodes:
            if n.sat is not None:
                n.layer = n.sat.layer
    # catalysts sit in the layer of (the first of) their reaction junction
    first = {}
    for e in m.edges:
        if e.kind == "cat":
            first[e.a.id] = min(first.get(e.a.id, 10 ** 9), e.b.layer)
    for e in m.edges:
        if e.kind == "cat":
            e.a.layer = first[e.a.id]
    # transporter pills: layer of their junction
    for n in nodes:
        if n.kind == "junction" and n.jkind == "transport":
            pass
    m.keep = keep


# --------------------------------------------------------------------------- routing (grid A*)
CELL = 10
XCOST = 12


class Router:
    """Cells are numbered x * rows + y on a grid with two spare cells on every side, blocked, so the search needs no edge test."""

    def __init__(self, W, H):
        self.gw, self.gh = int(W // CELL) + 2, int(H // CELL) + 2
        self.rows = self.gh + 4
        n = (self.gw + 4) * self.rows
        self.block = bytearray(b"\x01") * n
        for gx in range(self.gw):
            i = (gx + 2) * self.rows + 2
            self.block[i:i + self.gh] = bytes(self.gh)
        self.own_h, self.own_v = [None] * n, [None] * n  # per used cell: the ids of the molecules whose edges run along it

    def add_rect(self, r, val=1):
        x0, y0, x1, y1 = r
        for gx in range(max(0, int(x0 // CELL)), min(self.gw, int(x1 // CELL) + 1)):
            for gy in range(max(0, int(y0 // CELL)), min(self.gh, int(y1 // CELL) + 1)):
                self.block[(gx + 2) * self.rows + gy + 2] += val

    def route(self, a, b, own, sp=None, tp=None, limit=60000, mine=None, step=None):
        """a, b nodes; own = rects (cell ranges) allowed to be crossed. sp / tp = (x, y, dir) of a port cell just outside
        a / b (sp: dir leaves the node, tp: dir enters it); without them the route runs centre to centre."""
        gw, gh, rows = self.gw, self.gh, self.rows
        sx, sy = int((sp or (a.x, a.y))[0] // CELL), int((sp or (a.x, a.y))[1] // CELL)
        tx, ty = int((tp or (b.x, b.y))[0] // CELL), int((tp or (b.x, b.y))[1] // CELL)
        d0, into = sp[2] if sp else -1, tp[2] if tp else None
        if not (-1 <= sx <= gw and -1 <= sy <= gh):  # no neighbour of the start is on the grid
            return [(sx * CELL + CELL / 2, sy * CELL + CELL / 2)] if (sx, sy, d0) == (tx, ty, d0 if into is None else into) else None
        blk = bytearray(self.block)  # this route's grid: its own two nodes are open
        for n in (a, b):
            x0, y0, x1, y1 = n.rect(7)
            for gx in range(max(0, int(x0 // CELL)), min(gw, int(x1 // CELL) + 1)):
                for gy in range(max(0, int(y0 // CELL)), min(gh, int(y1 // CELL) + 1)):
                    blk[(gx + 2) * rows + gy + 2] = 0
        for gx, gy in ((sx, sy), (tx, ty)):
            if 0 <= gx < gw and 0 <= gy < gh:
                blk[(gx + 2) * rows + gy + 2] = 0
        mine = mine or {a.id, b.id}
        first = (sx + 2) * rows + sy + 2
        goal_cell = (tx + 2) * rows + ty + 2 if (0 <= tx < gw and 0 <= ty < gh) or (tx, ty) == (sx, sy) else -1
        TX, TY = tx + 2, ty + 2
        start = first * 5 + d0 + 1  # a state: cell * 5 + the direction it was entered by (+1, 0 = none); it sorts as (x, y, dir)
        pq = [(0, 0, start)]
        best = {start: 0}  # by state; only what the search reaches, however large the canvas
        prev = {}
        moves = ((0, rows, self.own_h, self.own_v), (1, -rows, self.own_h, self.own_v),
                 (2, 1, self.own_v, self.own_h), (3, -1, self.own_v, self.own_h))
        push, pop = heapq.heappush, heapq.heappop
        goal = None
        n_exp = 0
        while pq:
            f, g, s = pop(pq)
            if g > best[s]:
                continue
            i, d = divmod(s, 5)
            d -= 1
            if i == goal_cell and (into is None or d == into):
                goal = s
                break
            n_exp += 1
            if n_exp > limit:
                break
            x, y = divmod(i, rows)
            h = abs(x - TX) + abs(y - TY)
            hs = (h + 1 if x >= TX else h - 1, h + 1 if x <= TX else h - 1,
                  h + 1 if y >= TY else h - 1, h + 1 if y <= TY else h - 1)
            for nd, di, along, across in moves:
                j = i + di
                if blk[j]:
                    continue
                c = g + 1 if d == nd or d == -1 else g + 6
                o = along[j]
                if o is not None:  # a line laid over another edge's looks like a shared path: 40; over the lines of
                    c += 3 if o & mine else 7 if step in o else 40  # the step it catalyses (a catalysis line, spine): 7
                elif across[j] is not None:  # crossing a line: dearer than a detour
                    c += XCOST
                ns = j * 5 + nd + 1
                if c < best.get(ns, 1e18):
                    best[ns] = c
                    prev[ns] = s
                    push(pq, (c + hs[nd], c, ns))
        if goal is None:
            return None
        path = [goal]
        while path[-1] in prev:
            path.append(prev[path[-1]])
        path.reverse()
        cells = [(x - 2, y - 2) for x, y in (divmod(p // 5, rows) for p in path)]
        self.mark(cells, mine)
        pts = [(c[0] * CELL + CELL / 2, c[1] * CELL + CELL / 2) for c in cells]
        return simplify(pts)

    def mark(self, cells, mine):
        """Record a routed line (consecutive grid cells) as used, owned by the molecule ids ``mine``."""
        for i in range(1, len(cells)):
            (x0, y0), (x1, y1) = cells[i - 1], cells[i]
            own = self.own_h if y0 == y1 else self.own_v
            for x, y in ((x1, y1), (x0, y0)):
                k = (x + 2) * self.rows + y + 2
                if own[k] is None:
                    own[k] = set(mine)
                else:
                    own[k] |= mine

    def mark_pts(self, pts, mine):
        """``mark`` for a line given by its corner points (cell centres, as ``route`` returns it)."""
        cells = [(int(x // CELL), int(y // CELL)) for x, y in pts]
        full = cells[:1]
        for (x0, y0), (x1, y1) in zip(cells, cells[1:]):
            dx, dy = (x1 > x0) - (x1 < x0), (y1 > y0) - (y1 < y0)
            while (x0, y0) != (x1, y1):
                x0, y0 = x0 + dx, y0 + dy
                full.append((x0, y0))
        self.mark(full, mine)


def simplify(pts):
    if len(pts) < 3:
        return pts
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        a, b, c = out[-1], pts[i], pts[i + 1]
        if (a[0] == b[0] == c[0]) or (a[1] == b[1] == c[1]):
            continue
        out.append(b)
    out.append(pts[-1])
    return out


def clip_start(pts, r):
    """Drop the part of the polyline inside rect r at its start."""
    x0, y0, x1, y1 = r
    inside = lambda p: x0 <= p[0] <= x1 and y0 <= p[1] <= y1
    k = 0
    while k < len(pts) and inside(pts[k]):
        k += 1
    if k == 0 or k >= len(pts):
        return pts
    a, b = pts[k - 1], pts[k]
    if a[0] == b[0]:  # vertical
        y = y1 if b[1] > a[1] else y0
        c = (a[0], y)
    else:
        x = x1 if b[0] > a[0] else x0
        c = (x, a[1])
    return [c] + pts[k:]


def clip_end(pts, r):
    return list(reversed(clip_start(list(reversed(pts)), r)))


def path_d(pts, rad=9):
    if len(pts) < 2:
        return ""
    d = f"M{pts[0][0]:.1f},{pts[0][1]:.1f}"
    for i in range(1, len(pts) - 1):
        p0, p1, p2 = pts[i - 1], pts[i], pts[i + 1]
        l1 = math.dist(p0, p1)
        l2 = math.dist(p1, p2)
        r = min(rad, l1 / 2, l2 / 2)
        a = (p1[0] + (p0[0] - p1[0]) * r / l1, p1[1] + (p0[1] - p1[1]) * r / l1)
        b = (p1[0] + (p2[0] - p1[0]) * r / l2, p1[1] + (p2[1] - p1[1]) * r / l2)
        d += f" L{a[0]:.1f},{a[1]:.1f} Q{p1[0]:.1f},{p1[1]:.1f} {b[0]:.1f},{b[1]:.1f}"
    d += f" L{pts[-1][0]:.1f},{pts[-1][1]:.1f}"
    return d


# --------------------------------------------------------------------------- regions / layout
CAP_H = 8  # slim job 257: the "also at" line of a molecule's box
ROWGAP, COLGAP, TIERGAP = 22, 47, 40  # DRAW-RENDERER: more room so arrows run straight (was 16, 40); VIS-29a: 56 -> 47 so lipid-a fits 3000 px
SLOT_GAP = 16  # between side stubs sharing a slot beside one step


def row_height(nodes):
    """Row pitch: the tallest node plus a gap; wider when side stubs hang half a row off their steps, so their legs have room."""
    nodes = list(nodes)
    return max(n.h for n in nodes) + ROWGAP + (8 if any(getattr(n, "slots", None) for n in nodes) else 0)


class Region:
    def __init__(self, key, label, role, sub="", kind="band"):
        self.key, self.label, self.role, self.sub, self.kind = key, label, role, sub, kind
        self.note = ""  # OQ-60: "place not stated in the paper (default)" etc., shown after the label of a cell-style box
        self.nodes = []
        self.x = self.y = self.w = self.h = 0
        self.nrows = 1
        self.minrow = 0


def membrane_for(m, ca, cb):
    """The membrane a transport between compartments ca and cb is drawn in: only one named for an end of the move
    (never an unrelated membrane of the pathway), else None and the move is a plain crossing."""
    A, B = m.comps[ca], m.comps[cb]
    for c in (B, A):
        if c["role"] == "membrane":
            return c["key"]
    return None


def same_place(A, B):
    """Two compartments that display_family names as spellings of one place (same cell type)."""
    fa = display_family(A["name"], A["role"])
    return fa[0] == "syn" and fa == display_family(B["name"], B["role"]) and A["group"] == B["group"]


def eff_group(m, c):
    """Cell type of a compartment for display: a state with no cell type takes the cell type of the one same-named
    compartment that has one, and only when the pathway names exactly one cell type (the data is untouched)."""
    if c["group"] or c["role"] in ("extra", "auto"):
        return c["group"]
    if len({d["group"] for d in m.comps.values() if d["group"]}) != 1:
        return None
    tok = name_tokens(c["name"])
    same = {d["group"] for d in m.comps.values() if d["group"] and name_tokens(d["name"]) == tok}
    return next(iter(same)) if len(same) == 1 else None


def place_transports(m, style):
    """Give every transport junction (and its transporter pills) a home compartment or an interface band."""
    m.ifaces = {}
    for n in list(m.nodes.values()):
        if n.kind != "junction" or n.jkind != "transport":
            continue
        pairs = n.pairs
        if style == "spine":
            n.comp = None
            n.iface = None
            n.pills = [(et, ek, ck) for et, ek, ck in n.trn_ents]
            continue
        ca, cb = pairs[0][1], pairs[0][2]
        home = membrane_for(m, ca, cb)
        n.iface = None
        if home is None and (ca == cb or same_place(m.comps[ca], m.comps[cb])):
            home = ca  # one place on both sides, or two spellings of it (cytoplasm / intracellular): no boundary
        if home is None:
            # boundary glyph: an interface band (no compartment is invented, it is only a crossing line)
            A, B = m.comps[ca], m.comps[cb]
            if style == "cell":
                g = None
                for c in (B, A):
                    if c["role"] not in ("extra", "auto"):
                        g = c["group"] or "cell"
                        break
                if A["role"] in ("extra", "auto") or B["role"] in ("extra", "auto"):
                    key = ("iface", "cell", g)
                else:
                    key = ("iface", "in", ca if A["role"] == "organelle" else cb)
            else:
                lo = ca if A["rank"] <= B["rank"] else cb
                key = ("iface", lo, ca, cb) if False else ("iface", lo)
            n.iface = key
            home = key
        n.comp = home
        n.pills = [(et, ek, ck) for et, ek, ck in n.trn_ents]
    return


def make_pills(m, ent_lookup):
    pass


def layout(m, style, tiers=1, order="flow"):
    """Returns canvas dict with regions, boxes, size. Mutates node x,y."""
    ring, style = style == "ring", "cell" if style == "ring" else style  # OQ-61: the ring is a panel laid out after the cell style's preparation
    place_transports(m, style)
    # attach transporter pill nodes
    ent = m._ent
    pill_edges = []
    for n in list(m.nodes.values()):
        if n.kind == "junction" and n.jkind == "transport":
            n.pillnodes = []
            for et, ek, pck in n.pills:
                if ("pill", n.id, et, ek) in m.nodes:  # F1: same transporter listed twice (idx 128 tr_2): draw one pill
                    continue
                e = ent[(et, ek)]
                pn = Node(("pill", n.id, et, ek), KIND[et], e.get("name") or ek, pck if style == "spine" else n.comp, ek)
                pn.attached = n
                pn.et = et
                pn.full = entity_hover(e, et, pn.label)
                pn.stated = m.comps[pck]['name'] if pck in m.comps else ''
                if style != "spine" and pn.stated and pn.stated != NOT_STATED and m.comps.get(n.comp, {}).get("name") == NOT_STATED:
                    # OQ-76: a transporter drawn in the "location not stated" band says the place the paper states for it, beside its box (the spine prints
                    # it below, inside the node; here it takes no room, so no layout moves: the same pathway's crossings went 1 -> 3 with a 14 px chip,
                    # and above the box it ran into the band's name)
                    pn.chip_up = (m.comps[pck].get("group") if pn.stated.lower() in ("cell", "whole cell") else "") or pn.stated
                    pb = [x.get("place_basis") or "" for x in n.trs if x["entity_type"] == et and x["entity_key"] == ek]
                    pn.chip_sfx = " (inferred)" if pb and pb[0] not in ("", "stated") else ""  # the place is not a statement of the paper
                    pn.full += "\nplace: " + pn.chip_up + pn.chip_sfx  # the caption beside the box may be cut to the room there is: the hover has the whole place
                if style != "spine" and pn.stated == NOT_STATED:  # F25: a transporter whose place is not stated sits in the "location not stated" box
                    why = next((x.get("place_why") for x in n.trs if x["entity_type"] == et and x["entity_key"] == ek and x.get("place_basis") == "not_stated" and x.get("place_why")), "")
                    pn.full += ("\nplace: " + why) if why else ""
                    pn.comp = pck  # the pill is drawn in the box that says so, with its label (a box is drawn for every place something is in)
                pv = [x.get("provenance") or "" for x in n.trs if x["entity_type"] == et and x["entity_key"] == ek]
                pn.prov = "" if not pv or "" in pv else pv[0]  # OQ-60: a transporter the paper does not state outright wears the mark
                pn.noid = bool(e.get("no_database_id"))  # F2: a transporter without an id wears the "!" mark as a pill too
                m.nodes[pn.id] = pn
                n.pillnodes.append(pn)
                ce = Edge(pn, n, "cat")
                ce.prov = pn.prov
                m.edges.append(ce)
    # slim: a neighbour step (another pathway the paper describes) is drawn faded: its junction when every copy is a
    # neighbour, every line on that junction, and every node whose lines all belong to neighbour steps
    for n in m.nodes.values():
        n.nb = n.kind == "junction" and bool(getattr(n, "merged", None)) and all(x.get("neighbour") for x in n.merged)
    lines = defaultdict(list)
    for e in m.edges:
        e.nb = any(getattr(x, "nb", False) for x in (e.a, e.b) if x.kind == "junction")
        lines[id(e.a)].append(e.nb)
        lines[id(e.b)].append(e.nb)
    for n in m.nodes.values():
        if n.kind != "junction" and lines.get(id(n)) and all(lines[id(n)]):
            n.nb = True
    assign_layers(m, style)
    # transporter pills share the layer of their junction
    for n in m.nodes.values():
        if n.kind == "junction" and n.jkind == "transport":
            for pn in n.pillnodes:
                pn.layer = n.layer
    # reaction junction compartments / enzymes stay with their reaction compartment
    # collect region membership
    if ring:
        return layout_ring(m, order)
    if style == "spine":
        return layout_spine(m, tiers)
    if style == "bands":
        return layout_bands(m, tiers, order)
    return layout_cell(m)


def node_region_key(m, n):
    return n.comp


def compartments_with_content(m):
    used = defaultdict(list)
    for n in m.nodes.values():
        used[n.comp].append(n)
    return used


def order_key(c):
    return (c["rank"], c["group"] or "", c["name"])


def cw_of(n):
    """Width a node asks of its column. The side stubs of one step sit side by side in one slot, so the first asks for all."""
    if n.slot:
        if n is not n.slot[0]:
            return 0
        return slot_width(n.slot) if not n.stub_of.shift else 2 * (14 + slot_width(n.slot))
    return n.w


def slot_width(mem):
    return sum(s.w for s in mem) + SLOT_GAP * (len(mem) - 1)


def scope_columns(nodes_by_region, x0):
    layers = sorted({n.layer for ns in nodes_by_region for n in ns})
    colw = {}
    for ns in nodes_by_region:
        for n in ns:
            colw[n.layer] = max(colw.get(n.layer, 0), cw_of(n))
    cx = {}
    x = x0
    for L in layers:
        cx[L] = x + colw[L] / 2
        x += colw[L] + COLGAP
    return cx, x - COLGAP - x0 if layers else 0


def assign_rows(nodes, rowrelax=True):
    """Place nodes (all in one region) into integer rows per layer, near their predecessors."""
    occ = set()
    preds = defaultdict(list)
    for e in nodes[0].m_edges if False else []:
        pass


def rows_for(region_nodes, edges_in, scope_nodes_all):
    """Assign .row for nodes of one region."""
    order = sorted(region_nodes, key=lambda n: (n.layer, 0 if n.kind == "junction" else 1 if n.kind == "compound" else 2, str(n.id)))
    occ = set()
    pred = defaultdict(list)
    for a, b in edges_in:
        pred[b.id].append(a)
    jcat = defaultdict(list)
    for a, b in edges_in:
        pass
    rs = set(n.id for n in region_nodes)
    for n in order:
        pref = None
        # catalysts: next to their junction
        att = getattr(n, "attached", None)
        if att is not None and att.row is not None and att.id in rs:
            k = att.pillnodes.index(n)
            off = (k // 2 + 1) * (-1 if k % 2 == 0 else 1)
            pref = att.row + off
        elif n.kind != "junction":
            # catalyst of a junction in this region?
            for j in getattr(n, "cat_of", []):
                if j.row is not None and j.id in rs:
                    k = j.enz.index(n) if hasattr(j, "enz") and n in j.enz else 0
                    off = (k // 2 + 1) * (-1 if k % 2 == 0 else 1)
                    pref = j.row + off
                    break
        if pref is None:
            ps = [p.row for p in pred[n.id] if p.row is not None and p.id in rs and getattr(p, "attached", None) is None
                  and not (p.kind != "junction" and n.kind == "junction" and False)]
            # exclude catalyst predecessors for junction/compound preference
            ps = [p.row for p in pred[n.id] if p.row is not None and p.id in rs and p.id not in getattr(n, "catids", ())]
            pref = int(round(sum(ps) / len(ps))) if ps else 0
        r, step = pref, 0
        while (n.layer, r) in occ:
            step += 1
            r = pref + ((step + 1) // 2) * (1 if step % 2 else -1)
        occ.add((n.layer, r))
        n.row = r


def prep_edges(m):
    for n in m.nodes.values():
        n.cat_of = []
        n.catids = set()
    for e in m.edges:
        if e.kind == "cat":
            e.a.cat_of.append(e.b)
            e.b.catids.add(e.a.id)
    pred = defaultdict(list)
    for e in m.edges:
        if e.kind != "cat":
            pred[e.b.id].append(e.a)
        else:
            pred[e.b.id]  # junction ignores catalysts for preference
    return pred


def region_rows(m, nodes, pred_list, pinned=()):
    """Row assignment for the nodes of one region (rows are integers, collisions resolved per layer)."""
    rs = {n.id: n for n in nodes}
    order = sorted(nodes, key=lambda n: (n.layer, 0 if n.kind == "junction" else 1 if n.kind == "compound" else 2, str(n.id)))
    # I2: a reaction's own enzyme copies take the rows next to it before the next reaction does
    seq, done = [], set()
    for n in order:
        if n.id in done:
            continue
        seq.append(n)
        done.add(n.id)
        for z in getattr(n, "enz", []) if n.kind == "junction" else []:
            if z.id in rs and z.id not in done and len(z.cat_of) == 1:
                seq.append(z)
                done.add(z.id)
        for z in getattr(n, "stubs", []) if n.kind == "junction" else []:
            if z.id in rs and z.id not in done:
                seq.append(z)
                done.add(z.id)
    order = seq
    occ = set()
    for n in nodes:
        if n.id in pinned:
            occ.add((n.layer, n.row))
    sat_count = defaultdict(int)

    def alt(k):
        return (k // 2 + 1) * (-1 if k % 2 == 0 else 1)

    socc = set()  # half-row spots (layer, 2 * row + side) taken by side stubs

    def assign_slots(j):
        """Side stubs of step j sit side by side in a spot half a row above or below it, on a side its enzymes leave free.
        A cofactor pair goes first, alone if a second side is free. No free side: the stubs take whole rows instead."""
        enz_sides = {1: 0, -1: 0}
        for z in j.enz:
            if z.row is not None and z.id in rs:
                enz_sides[1 if z.row > j.row else -1] += 1
        free = [s for s in (1, -1) if not enz_sides[s] and (j.layer, 2 * j.row + s) not in socc]
        j.slots, j.shift = {}, False
        if not free:  # enzymes on both sides: hang the stubs just right of the enzyme link, on the side with fewer
            both = [s for s in (1, -1) if (j.layer, 2 * j.row + s) not in socc]
            if both:
                free, j.shift = [min(both, key=lambda s: enz_sides[s])], True
        if not free:
            j.pair = None
            for s in j.stubs:
                s.pair_role = s.mate = s.slot = None
            return
        groups = ([list(j.pair)] if j.pair else []) + [[s] for s in j.stubs if s.side and not (j.pair and s in j.pair)]
        slots = {s: [] for s in free}
        for k, g in enumerate(groups):
            slots[free[k] if k < len(free) else min(free, key=lambda s: len(slots[s]))] += g
        for side, mem in slots.items():
            if mem:
                socc.add((j.layer, 2 * j.row + side))
                j.slots[side] = mem
                for s in mem:
                    s.slot, s.slot_side = mem, side

    for n in order:
        if n.id in pinned:
            continue
        pref = None
        att = getattr(n, "attached", None)
        sat = getattr(n, "sat", None)
        stub = getattr(n, "stub_of", None)
        if att is not None and att.row is not None and att.id in rs:
            pref = att.row + alt(att.pillnodes.index(n))
        elif stub is not None and stub.row is not None and stub.id in rs:
            if stub.slots is None:
                assign_slots(stub)
            if n.slot:  # half a row above or below its step; nothing else takes that spot
                n.row = stub.row + 0.5 * n.slot_side
                continue
            taken = {alt(k) for k in range(len(stub.enz))}
            free = [d for d in (1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6) if d not in taken]
            pref = stub.row + free[min([s for s in stub.stubs if not s.slot].index(n), len(free) - 1)]  # collision walk does the rest
        elif sat is not None and sat.row is not None and sat.id in rs:
            pref = sat.row + alt(sat_count[sat.id])
            sat_count[sat.id] += 1
        else:
            for j in n.cat_of:
                if j.row is not None and j.id in rs and hasattr(j, "enz") and n in j.enz:
                    pref = j.row + alt(j.enz.index(n))
                    break
        if pref is None:
            ps = [p.row for p in pred_list[n.id] if p.row is not None and p.id in rs]
            pref = int(round(sum(ps) / len(ps))) if ps else 0
        r, step = pref, 0
        while (n.layer, r) in occ:
            step += 1
            r = pref + ((step + 1) // 2) * (1 if step % 2 else -1)
        occ.add((n.layer, r))
        n.row = r


def refine_rows(m, groups, pinned=(), sweeps=4):
    """Crossing reduction over the rows region_rows gave (Sugiyama style). groups = node lists of the regions in the order
    they stack. Rows are swapped only between units of the same shape (a node with its own enzyme / stub / pill rows in
    the same layer), so every occupied row stays occupied, pinned rows stay put and enzymes stay beside their reaction.
    A sweep orders each (region, layer) by the barycentre of its neighbours, then tries adjacent swaps; a change is kept
    only if the straight-line crossings of the lines it touches go down (or stay and get shorter). Deterministic."""
    base, reg, off = 0, {}, {}
    for gi, ns in enumerate(groups):
        if not ns:
            continue
        lo, hi = min(n.row for n in ns), max(n.row for n in ns)
        off[gi] = base - lo
        base += hi - lo + 2
        for n in ns:
            reg[n.id] = gi
    edges = [e for e in m.edges if e.a is not e.b and e.a.id in reg and e.b.id in reg]
    if not edges:
        return
    ypos = lambda n: off[reg[n.id]] + n.row  # noqa: E731
    span = [(min(e.a.layer, e.b.layer), max(e.a.layer, e.b.layer)) for e in edges]
    cand = [[j for j, (l0, l1) in enumerate(span) if j != i and l0 <= span[i][1] and span[i][0] <= l1 and
             e.a is not edges[j].a and e.a is not edges[j].b and e.b is not edges[j].a and e.b is not edges[j].b]
            for i, e in enumerate(edges)]
    inc = defaultdict(list)
    for i, e in enumerate(edges):
        inc[e.a.id].append(i)
        inc[e.b.id].append(i)

    def seg(i):
        e = edges[i]
        return (e.a.layer, ypos(e.a)), (e.b.layer, ypos(e.b))

    def cross(p1, p2, q1, q2):
        d1 = (p2[0] - p1[0]) * (q1[1] - p1[1]) - (p2[1] - p1[1]) * (q1[0] - p1[0])
        d2 = (p2[0] - p1[0]) * (q2[1] - p1[1]) - (p2[1] - p1[1]) * (q2[0] - p1[0])
        d3 = (q2[0] - q1[0]) * (p1[1] - q1[1]) - (q2[1] - q1[1]) * (p1[0] - q1[0])
        d4 = (q2[0] - q1[0]) * (p2[1] - q1[1]) - (q2[1] - q1[1]) * (p2[0] - q1[0])
        return d1 * d2 < 0 and d3 * d4 < 0

    def cost(ids):
        """(crossings, total vertical run) of the lines in ids against every line."""
        ids, n_x, dy = set(ids), 0, 0.0
        for i in sorted(ids):
            p1, p2 = seg(i)
            dy += abs(p1[1] - p2[1])
            for j in cand[i]:
                if j in ids and j < i:
                    continue
                if cross(p1, p2, *seg(j)):
                    n_x += 1
        return n_x, dy

    # units: a head node with the satellites that sit beside it
    parent, ids = {}, defaultdict(set)
    for gi, ns in enumerate(groups):
        for n in ns:
            ids[gi].add(n.id)
    for gi, ns in enumerate(groups):
        for n in ns:
            q = getattr(n, "attached", None)
            if q is None:
                q = getattr(n, "stub_of", None)
            if q is None:
                q = getattr(n, "sat", None)
            if q is None:
                for j in sorted(getattr(n, "cat_of", []), key=lambda j: (j.layer, str(j.id))):
                    if hasattr(j, "enz") and n in j.enz and j.id in ids[gi]:
                        q = j
                        break
            if q is not None and q.id in ids[gi]:
                parent[n.id] = q
    kids = defaultdict(list)
    for gi, ns in enumerate(groups):
        for n in ns:
            if n.id in parent:
                kids[parent[n.id].id].append(n)
    keyed = defaultdict(list)  # (region, layer, shape) -> units
    for gi, ns in enumerate(groups):
        for n in ns:
            if n.id in parent or n.row is None:
                continue
            mem = [n] + kids.get(n.id, [])
            if any(k.id in kids or k.layer != n.layer or k.id in pinned or k.row is None for k in mem[1:]) or n.id in pinned:
                continue
            keyed[(gi, n.layer, tuple(sorted(k.row - n.row for k in mem)))].append(mem)
    for us in keyed.values():
        us.sort(key=lambda u: u[0].row)
    layers = sorted({k[1] for k in keyed})
    nbrs = defaultdict(list)
    for e in edges:
        nbrs[e.a.id].append(e.b)
        nbrs[e.b.id].append(e.a)

    def place(order, anchors):
        for u, a in zip(order, anchors):
            d = a - u[0].row
            for k in u:
                k.row += d

    def touched(us):
        return {i for u in us for k in u for i in inc[k.id]}

    for sw in range(sweeps):
        fwd = sw % 2 == 0
        for L in (layers if fwd else reversed(layers)):
            for key in [k for k in keyed if k[1] == L]:
                us = keyed[key]
                if len(us) < 2:
                    continue
                anchors = [u[0].row for u in us]
                inside = {k.id for u in us for k in u}

                def bary(u):
                    ns_ = [o for k in u for o in nbrs[k.id] if o.id not in inside]
                    pref = [o for o in ns_ if (o.layer < L if fwd else o.layer > L)] or ns_
                    return sum(ypos(o) for o in pref) / len(pref) if pref else ypos(u[0])
                order = sorted(us, key=lambda u: (bary(u), u[0].row, str(u[0].id)))
                if order != us:
                    ti = touched(us)
                    before = cost(ti)
                    place(order, anchors)
                    if cost(ti) < before:
                        us[:] = order
                    else:
                        place(us, anchors)
                for _ in range(2):
                    moved = False
                    for i in range(len(us) - 1):
                        pair = [us[i], us[i + 1]]
                        ti = touched(pair)
                        before = cost(ti)
                        place(pair[::-1], [anchors[i], anchors[i + 1]])
                        if cost(ti) < before:
                            us[i], us[i + 1] = us[i + 1], us[i]
                            moved = True
                        else:
                            place(pair, [anchors[i], anchors[i + 1]])
                    if not moved:
                        break


def finish_region(reg, rowh, pad_top, pad_bot):
    rows = [n.row for n in reg.nodes]
    reg.minrow = min(rows) if rows else 0
    reg.nrows = (max(rows) - reg.minrow + 1) if rows else 1
    reg.h = reg.nrows * rowh + pad_top + pad_bot
    return reg.h


def layout_bands(m, tiers=1, order="flow"):
    pred = prep_edges(m)
    used = compartments_with_content(m)
    regs = {}
    for ck, ns in used.items():
        if isinstance(ck, tuple) and ck and ck[0] == "iface":
            # a crossing between two places with no membrane of their own: captioned with the move, not a membrane name
            caps = list(dict.fromkeys(f"{m.comps[a]['name']} → {m.comps[b]['name']}" for n in ns
                                      if n.kind == "junction" and n.jkind == "transport" for _, a, b in n.pairs[:1]))
            regs[ck] = Region(ck, "; ".join(caps) or "boundary", "iface", kind="iface")
        else:
            c = m.comps[ck]
            sub = c["group"] or ""  # caption: only the cell type this state itself has (never one borrowed for placement)
            if c.get("note"):  # OQ-60: the place of this box is a default / the pathway's: the caption says so
                sub = f"{sub} · {c['note']}" if sub else c["note"]
            regs[ck] = Region(ck, c["name"], c["role"], sub)
        regs[ck].nodes = ns
    # order bands
    def okey(r):
        if r.kind == "iface":
            lo = r.key[1]
            c = m.comps[lo]
            return (c["rank"] + 0.05, c["group"] or "", "~")
        c = m.comps[r.key]
        return order_key(c)
    # I7: lanes follow the flow. The lane the main chain mostly runs in comes first, the others in the order the
    # flow first reaches them (layer of their first process); lanes without a process keep the fixed outside-to-inside order.
    chain = main_chain(m)
    m.chain = chain
    flow = {}
    if len(chain) >= 2:
        for ck, ns in used.items():
            ls = [n.layer for n in ns if n.kind == "junction"]
            if ls:
                flow[ck] = min(ls)
        cnt = Counter(j.comp for j in chain)
        first = {}
        for k, j in enumerate(chain):
            first.setdefault(j.comp, k)
        main = max(cnt, key=lambda c: (cnt[c], -first[c]))
    def fkey0(r):
        if not flow or order == "anat":  # anat: outside to inside, so a transport crosses into the neighbouring band
            return (0, 0, okey(r))
        return (0 if r.key == main else 1 if r.key in flow else 2, flow.get(r.key, 0) if r.key != main else 0, okey(r))
    # VIS-45: with two or more cell types each cell type's lanes sit together (its organelles next to its cytosol), the
    # cell types in the order their first lane gets by the rule above; every lane without a cell type (outside lanes and
    # untyped intracellular ones alike) goes first, above all cell types.
    def gof(r):
        return eff_group(m, m.comps[r.key[1] if r.kind == "iface" else r.key])
    multi = len({gof(r) for r in regs.values()} - {None}) >= 2
    gpos = {}
    for r in sorted(regs.values(), key=fkey0) if multi else ():
        if gof(r) is not None:
            gpos.setdefault(gof(r), len(gpos))
    def fkey(r):
        return (gpos.get(gof(r), -1),) + fkey0(r) if multi else fkey0(r)
    # DRAW-RENDERER (PO-approved display grouping): spellings of one compartment share a lane, and the leaflets of one
    # membrane (or near-synonyms such as cytoplasm / intracellular) are lanes of one band. Every verbatim name stays on
    # the drawing and in each node's data-comp; nothing is merged in the data.
    lanes, band_of = {}, {}
    for r in sorted(regs.values(), key=fkey):
        if r.kind == "iface":
            lk = fk = r.key
        else:
            c = m.comps[r.key]
            g = eff_group(m, c)
            lk, fk = (name_tokens(c["name"]), g), (display_family(c["name"], c["role"]), g)
        if lk not in lanes:
            lanes[lk] = Region(lk, r.label, r.role, r.sub, kind=r.kind)
            lanes[lk].names, lanes[lk].ranks = [], []
            band_of[lk] = fk
        L = lanes[lk]
        if not L.sub:  # the caption takes a cell type some drawn state of the lane has
            L.sub = r.sub
        L.nodes = L.nodes + r.nodes
        L.names.append(r.label)
        L.ranks.append(okey(r))
    groups = {}
    for lk, L in lanes.items():  # bands keep the flow order of their first lane
        groups.setdefault(band_of[lk], []).append(L)
    bands = []
    for fk, ls in groups.items():
        ls.sort(key=lambda L: min(L.ranks))
        bands.append(dict(key=fk, lanes=ls, role=ls[0].role, kind=ls[0].kind))
    for b in bands:
        for L in b["lanes"]:
            region_rows(m, L.nodes, pred)
    refine_rows(m, [L.nodes for b in bands for L in b["lanes"]])
    rowh = row_height(m.nodes.values())
    GUT = 190
    # D5/D6: one packed column grid shared by all bands (a step stays in the same column in every band, so no arrow runs
    # against the flow), packed by row conflicts (nodes of other lanes/rows never meet); tiers are cut by layer for
    # every band; wrapped runs read left to right
    alln = [n for b in bands for L in b["lanes"] for n in L.nodes]
    for b in bands:
        for L in b["lanes"]:
            for n in L.nodes:
                n.lanekey = id(L)
    tb, span = place_tiers(alln, tiers, GUT + 50, m.edges)
    for n in alln:
        n.tier = tb[n.layer]
    ntiers = max(tb.values(), default=0) + 1
    W = GUT + 50 + span + 60
    y = 20
    m.bands, m.regions = [], []
    for t in range(ntiers):  # a wrapped drawing repeats only the bands that hold something in that tier
        y += TIERGAP if t else 0
        for b0 in bands:
            ls = []
            for L0 in b0["lanes"]:
                ns = [n for n in L0.nodes if n.tier == t]
                if ns:
                    L = Region(L0.key, L0.label, L0.role, L0.sub, kind=L0.kind)
                    L.names, L.nodes = L0.names, ns
                    L.cont = t > 0 and any(n.tier < t for n in L0.nodes)  # only a lane already drawn in an earlier tier
                    ls.append(L)
            if not ls:
                continue
            b = dict(b0, lanes=ls, y=y, tier=t)
            multi, mem = len(ls) > 1, b["role"] == "membrane"
            for k, L in enumerate(ls):
                top = 22 if mem and k == 0 else 14 if not multi else 8
                bot = 22 if mem and k == len(ls) - 1 else 14 if not multi else 8
                finish_region(L, rowh, top, bot)
                L.text = lane_text(L, GUT - 36)
                L.h = max(L.h, (70 if L.kind != "iface" else 56) if not multi else 40, 16 * len(L.text) + top + bot)
                L.x, L.y, L.w = 0, y, W
                for n in L.nodes:
                    n.y = L.y + (L.h - L.nrows * rowh) / 2 + (n.row - L.minrow + 0.5) * rowh
                y += L.h
            b["h"] = y - b["y"]
            m.bands.append(b)
            m.regions += ls
    H = y + 20
    return dict(W=W, H=H, kind="bands", gut=GUT, tiers=ntiers, order=order)


def place_tiers(nodes, tiers, x0, edges=()):
    """Packed columns for ``nodes`` from x0 (a column is as wide as its widest node). With tiers > 1 the columns are cut
    into that many consecutive runs of about equal width, stacked top to bottom; EVERY run reads left to right (a carriage
    return, no mirrored snake), so no arrow is drawn backwards inside a run. The cut sits where the fewest product
    arrows (step -> product, transport -> cargo) would have to jump to the next run. Sets n.x; returns ({layer: tier}, widest run)."""
    colw = {}
    for n in nodes:
        colw[n.layer] = max(colw.get(n.layer, 0), cw_of(n))
    layers = sorted(colw)
    pos = {L: i for i, L in enumerate(layers)}
    cum = [0.0]  # cum[i] = width of the columns before layers[i]
    for L in layers:
        cum.append(cum[-1] + colw[L] + COLGAP)
    total = cum[-1] or 1
    ids = {n.id for n in nodes}
    jump = [0] * (len(layers) + 1)  # jump[i]: product arrows between a column before i and one from i on
    for e in edges:
        if e.kind in ("prod", "xout") and e.a.id in ids and e.b.id in ids and pos[e.a.layer] < pos[e.b.layer]:
            for i in range(pos[e.a.layer] + 1, pos[e.b.layer] + 1):
                jump[i] += 1
    cuts, prev = [], 0
    for k in range(1, tiers):
        target = total * k / tiers
        lo = [i for i in range(prev + 1, len(layers)) if abs(cum[i] - target) <= 0.25 * total / tiers]
        lo = lo or [i for i in range(prev + 1, len(layers))]
        if not lo:
            break
        prev = min(lo, key=lambda i: (jump[i], abs(cum[i] - target)))
        cuts.append(prev)
    tier = {}
    for L in layers:
        tier[L] = sum(1 for c in cuts if pos[L] >= c)
    # a column starts where the nodes of its own rows end, not where the widest node of the previous column ends: a wide
    # enzyme above or below a step does not push the next molecule of the main row away (nodes of other rows never meet)
    by_layer = defaultdict(list)
    for n in nodes:
        by_layer[n.layer].append(n)
    cx, span = {}, 0.0
    for t in range(len(cuts) + 1):
        right, prevx = {}, None
        for L in (L for L in layers if tier[L] == t):
            x = max(x0 + n.w / 2 for n in by_layer[L])
            if prevx is not None:
                x = max(x, prevx + 60)
            for n in by_layer[L]:
                r = right.get((getattr(n, "lanekey", None), n.row))
                if r is not None:
                    x = max(x, r + COLGAP + n.w / 2)
            cx[L] = prevx = x
            for n in by_layer[L]:
                k = (getattr(n, "lanekey", None), n.row)
                right[k] = max(right.get(k, 0), x + n.w / 2)
        span = max(span, max(right.values(), default=x0) - x0)
    for n in nodes:
        n.x = cx[n.layer]
    return tier, span


LEAF_WORDS = {"leaflet", "periplasmic", "cytoplasmic", "cytosolic", "exoplasmic", "luminal", "lumenal", "extracellular",
              "intracellular", "side", "face"}
STOP_WORDS = {"of", "the", "a", "an"}
SYNONYM_FAMILY = {"cytoplasm": "cytoplasm", "cytosol": "cytoplasm", "intracellular": "cytoplasm", "cytoplasmic": "cytoplasm",
                  "intracellular space": "cytoplasm", "extracellular": "extracellular", "extracellular space": "extracellular",
                  "extracellular region": "extracellular", "extracellular medium": "extracellular", "medium": "extracellular"}


def name_tokens(name):
    """Order-free spelling key: 'periplasmic leaflet of the inner membrane' == 'inner membrane periplasmic leaflet'."""
    return frozenset(w for w in re.findall(r"[a-z0-9]+", (name or "").lower()) if w not in STOP_WORDS)


def display_family(name, role):
    """Which band a compartment is drawn in: a membrane's leaflets join the membrane; known near-synonyms join."""
    n = re.sub(r"\s+", " ", (name or "").strip().lower())
    if n in SYNONYM_FAMILY:
        return ("syn", SYNONYM_FAMILY[n])
    if role == "membrane":
        return ("mem", frozenset(name_tokens(n) - LEAF_WORDS) or name_tokens(n))
    return ("lane", name_tokens(n))


def lane_text(L, maxw):
    """Gutter lines of one lane: its first name, then every other spelling ('= …'), then the cell type."""
    out = [(l, "blabel") for l in wrap(L.names[0] + (" (continued)" if getattr(L, "cont", False) else ""), maxw, 3)[0]]
    others = list(dict.fromkeys(nm for nm in L.names[1:] if nm != L.names[0]))
    if others:  # D11: one line, however many spellings; the full list is the tooltip (L.alias_tip)
        L.alias_tip = "also spelled: " + "; ".join(others)
        tail = f", +{len(others) - 1} spellings" if len(others) > 1 else ""
        head = others[0]
        while len(head) > 1 and tw("= " + head + tail) > maxw:
            head = head.rstrip("…")[:-1].rstrip() + "…"
        out.append(("= " + head + tail, "bsub"))
    if L.sub:
        out += [(l, "bsub") for l in wrap(L.sub, maxw, 2)[0]]
    return out


def layout_cell(m):
    pred = prep_edges(m)
    used = compartments_with_content(m)
    regs = {}
    for ck, ns in used.items():
        if ck and ck[0] == "iface":
            kind_ = ck[1]
            label = "cell boundary" if kind_ == "cell" else ""  # an inner crossing is a plain line: no organelle is assumed
            regs[ck] = Region(ck, label, "iface", kind="iface")
        else:
            c = m.comps[ck]
            regs[ck] = Region(ck, c["name"], c["role"], c["group"] or "")
            regs[ck].note = c.get("note", "")
            regs[ck].names = [c["name"]]
            regs[ck].owng = {c["group"]} - {None}
        regs[ck].nodes = ns
    # spellings of one place (cytoplasm / intracellular / cytosol) are one box; every name is listed on it
    # (a state with no cell type joins the same-named place of the one named cell type)
    first = {}
    for ck in sorted((k for k in regs if regs[k].kind != "iface"), key=lambda k: m.comps[k]["group"] is None):
        r = regs[ck]
        c = m.comps[ck]
        f = display_family(c["name"], c["role"])
        if f[0] not in ("syn", "lane"):
            continue
        k = (f, eff_group(m, c))
        if k in first:
            h = regs[first[k]]
            h.nodes = h.nodes + r.nodes
            h.names += [x for x in r.names if x not in h.names]
            h.owng |= r.owng
            del regs[ck]
        else:
            first[k] = ck
    for r in regs.values():
        if r.kind != "iface" and len(r.names) > 1:
            r.label = r.names[0] + " = " + ", ".join(r.names[1:])
    for r in regs.values():
        region_rows(m, r.nodes, pred)
    refine_rows(m, [r.nodes for r in sorted(regs.values(), key=lambda r: -0.5 if r.kind == "iface" else m.comps[r.key]["rank"])])
    rowh = row_height(m.nodes.values())
    # group into cells
    named = {d["group"] for d in m.comps.values() if d["group"]}  # counted like eff_group: every compartment, drawn or not
    def grp(r):
        if r.kind == "iface":
            g0 = r.key[2] if r.key[1] == "cell" else m.comps[r.key[2]]["group"]
            return g0 or (next(iter(named)) if len(named) == 1 else "cell")
        c = m.comps[r.key]
        if c["role"] in ("extra",):
            return "__out"
        if c["role"] == "auto":
            return "__auto"
        g = c["group"]
        if not g:
            g = next(iter(named)) if len(named) == 1 else "cell"
        return g
    top, cells = [], defaultdict(list)
    for r in regs.values():
        g = grp(r)
        if g in ("__out", "__auto"):
            top.append(r)
        else:
            cells[g].append(r)
    # shared columns within each scope
    PADX = 34
    def lay_scope(rs, x0):
        cx, span = scope_columns([r.nodes for r in rs], x0)
        for r in rs:
            for n in r.nodes:
                n.x = cx[n.layer]
        return span
    def rank_of(r):
        if r.kind == "iface":
            return -0.6 if r.key[1] == "cell" else -0.5  # the cell boundary stays the outermost line, above unlabelled inner ones
        return m.comps[r.key]["rank"]
    LABEL_W = 0
    boxes = []
    # extracellular strip
    top.sort(key=lambda r: (rank_of(r), r.label))
    top_span = lay_scope(top, 40) if top else 0
    cellinfo = []
    joint = False
    for g in sorted(cells, key=lambda g: min(n.layer for r in cells[g] for n in r.nodes) if any(r.nodes for r in cells[g]) else 0):
        rs = cells[g]
        # VIS-45: a line between the cytosol and an organelle (iface "in") is the last lane of the stack, next to the organelle row
        org_line = lambda r: r.kind == "iface" and r.key[1] == "in" and m.comps[r.key[2]]["role"] == "organelle"  # noqa: E731
        stack = sorted([r for r in rs if r.role != "organelle"], key=lambda r: (99 if org_line(r) else rank_of(r), r.label))
        orgs = sorted([r for r in rs if r.role == "organelle"], key=lambda r: r.label)
        joint = len(cells) == 1 and bool(top)  # one cell: the outside strip shares its columns, so transports run straight
        span = lay_scope(stack + (top if joint else []), 0) if stack or joint else 0
        # organelles: own scope each
        # the title names a cell type only when a drawn state of this cell has it (the grouping key g is unchanged)
        info = dict(name=g if any(g in getattr(r, "owng", ()) for r in rs) else "cell", stack=stack, orgs=orgs, span=span)
        cellinfo.append(info)
    # vertical sizes
    y = 24
    for r in top:
        finish_region(r, rowh, 26, 14)
        r.h = max(r.h, 70)
        r.y = y
        for n in r.nodes:
            n.y = r.y + (r.h - r.nrows * rowh) / 2 + (n.row - r.minrow + 0.5) * rowh
        y += r.h + 6
    y_cells = y + 26
    # horizontal arrangement of cells
    xcur = 30
    maxh_cells = 0
    cell_boxes = []
    for info in cellinfo:
        stack, orgs = info["stack"], info["orgs"]
        # organelle widths
        org_w = []
        for o in orgs:
            span = lay_scope([o], 0)
            org_w.append(span + 2 * 30)
        inner_w = max([info["span"] + 2 * PADX] + [sum(org_w) + 24 * (len(orgs) - 1) + 2 * 20 if orgs else 0])
        cw = inner_w
        # shift stack columns
        ox = xcur + (cw - info["span"]) / 2
        for r in stack + (top if joint else []):
            for n in r.nodes:
                n.x += ox
        yy = y_cells + 46
        for r in stack:
            finish_region(r, rowh, 28 if r.role == "membrane" else 16, 28 if r.role == "membrane" else 16)
            r.h = max(r.h, 62 if r.kind != "iface" else 50)
            r.x, r.w = xcur, cw
            r.y = yy
            for n in r.nodes:
                n.y = r.y + (r.h - r.nrows * rowh) / 2 + (n.row - r.minrow + 0.5) * rowh
            yy += r.h
        if orgs:
            oy = yy + 22
            oh = 0
            xo = xcur + (cw - (sum(org_w) + 24 * (len(orgs) - 1))) / 2
            for o, wv in zip(orgs, org_w):
                finish_region(o, rowh, 40, 22)
                o.h = max(o.h, 100)
                oh = max(oh, o.h)
            for o, wv in zip(orgs, org_w):
                for n in o.nodes:
                    n.x += xo + 30
                o.x, o.w, o.y = xo, wv, oy
                o.h = oh
                for n in o.nodes:
                    n.y = o.y + 22 + (o.h - 22 - 18 - o.nrows * rowh) / 2 + (n.row - o.minrow + 0.5) * rowh
                xo += wv + 24
            yy = oy + oh + 22
        cell_boxes.append(dict(x=xcur, y=y_cells, w=cw, h=yy - y_cells + 8, name=info["name"]))
        xcur += cw + 36
        maxh_cells = max(maxh_cells, yy - y_cells + 8)
    # extracellular strip regions widen to canvas
    W = max(xcur + 10, 40 + (0 if joint else top_span) + 60, 400)
    for r in top:
        r.x, r.w = 0, W
    H = y_cells + maxh_cells + 30 if cellinfo else y + 20
    # nodes are placed relative to scope origin 0 for stack; shift extracellular strip nodes already at x0=40
    m.regions = top + [r for info in cellinfo for r in info["stack"]] + [o for info in cellinfo for o in info["orgs"]]
    m.cell_boxes = cell_boxes
    return dict(W=W, H=H, kind="cell")


# ---- spine
def layout_spine(m, tiers=1):
    pred = prep_edges(m)
    nodes = list(m.nodes.values())
    J = [n for n in nodes if n.kind == "junction"]
    chain, m.chain_name = main_row(m)
    m.chain = chain
    # pin the main chain on row 0: its junctions and the compounds that link consecutive steps
    for n in nodes:
        n.row = None
    pin = set()
    for j in chain:
        j.row = 0
        pin.add(j.id)
    outs = defaultdict(list)
    ins = defaultdict(list)
    for e in m.edges:
        if e.kind in ("prod", "xout"):
            outs[e.a.id].append(e.b)
        if e.kind in ("sub", "xin"):
            ins[e.b.id].append(e.a)
    taken = {(j.layer, 0) for j in chain}
    for k, j in enumerate(chain):
        if k + 1 < len(chain):
            link = [p for p in outs[j.id] if any(q is chain[k + 1] for q in [e.b for e in m.edges if e.kind in ("sub", "xin") and e.a is p])]
            for p in link[:1]:
                if (p.layer, 0) in taken:  # VIS-38: two pinned nodes never share one spot (they were drawn on top of each other)
                    continue
                taken.add((p.layer, 0))
                p.row = 0
                pin.add(p.id)
    if chain:
        for n in ([x for x in ins[chain[0].id] if getattr(x, "stub_of", None) is None][:1]
                  + [x for x in outs[chain[-1].id] if getattr(x, "stub_of", None) is None][:1]):
            if (n.layer, 0) in taken and n.id not in pin:
                continue
            taken.add((n.layer, 0))
            n.row = 0
            pin.add(n.id)
    # no repeated captions: the compartment most molecules are in is named once, in the main-chain label; only
    # molecules elsewhere carry a caption
    cnt = Counter(n.comp for n in nodes if n.kind != "junction" and n.comp in m.comps)
    m.main_comp = max(cnt, key=lambda c: (cnt[c], str(c))) if cnt else None
    for n in nodes:
        n.chip = m.comps[n.comp]["name"] if (n.kind != "junction" and n.comp in m.comps and n.comp != m.main_comp) else None
        if n.chip:
            n.h += 14
            n.w = max(n.w, tw(n.chip, True) + 10)
    region_rows(m, nodes, pred, pinned=pin)
    refine_rows(m, [nodes], pinned=pin)
    own_enzyme_rows(nodes, pin)
    rowh = row_height(nodes)
    tier, span = place_tiers(nodes, tiers, 100, m.edges)
    y, spine_rows = 46, []
    for t in range(tiers):
        ns = [n for n in nodes if tier[n.layer] == t]
        if not ns:
            continue
        y += TIERGAP if spine_rows else 0
        lo, hi = min(min(n.row for n in ns), 0), max(max(n.row for n in ns), 0)
        for n in ns:
            n.y = y + (n.row - lo + 0.5) * rowh
        if any(j in ns for j in chain):
            spine_rows.append(y + (0 - lo + 0.5) * rowh)
        y += (hi - lo + 1) * rowh
    W = 100 + span + 70
    H = y + 30
    m.regions = []
    return dict(W=W, H=H, kind="spine", rowh=rowh, spine_rows=spine_rows, tiers=tiers,
                main_comp=m.comps[m.main_comp]["name"] if m.main_comp else "")


def own_enzyme_rows(nodes, pin):
    """VIS-38: when several steps share one column, an enzyme can land next to a step it does not catalyse (it reads as that
    step's enzyme). In such a column only, each step takes its own enzymes (and stubs) as one block, blocks stack one after
    another around the anchor step (the main-chain one if any), so the nearest step to every enzyme is its own."""
    by = defaultdict(list)
    for n in nodes:
        by[n.layer].append(n)
    for ns in by.values():
        js = sorted([n for n in ns if n.kind == "junction"], key=lambda n: n.row)
        if len(js) < 2:
            continue
        own = {j.id: [z for z in ns if z.kind in ("protein", "complex") and z.cat_of == [j]] for j in js}
        bad = False
        for j in js:
            for z in own[j.id]:  # a step on the row above / below the enzyme, and none of them its own
                adj = [k for k in ns if k is not z and k.kind == "junction" and abs(k.row - z.row) <= 1 and
                       not any(q is not z and q is not k and min(k.row, z.row) < q.row < max(k.row, z.row) for q in ns)]
                bad = bad or (adj and j not in adj and abs(j.row - z.row) > 1)  # its own step one row off (stub between) is fine
        if not bad:
            continue
        anchor = next((j for j in js if j.id in pin), js[0])
        if any(n.id in pin and n is not anchor for n in ns):  # a second pinned node: its row must stay
            continue
        blocks, taken = [], set()  # (row it had, nodes top to bottom, its step or None, nodes that ride along at half rows)
        for j in js:
            kids = [k for k in ns if k is not j and k not in own[j.id] and
                    (getattr(k, "stub_of", None) is j or getattr(k, "attached", None) is j or getattr(k, "sat", None) is j)]
            zs = sorted(own[j.id], key=lambda z: (z.row, str(z.id)))
            whole = sorted([k for k in kids if float(k.row).is_integer()], key=lambda k: (k.row, str(k.id)))
            k_up = len(zs) // 2  # half above, half below: an outer enzyme is never the only thing between two steps
            seq = zs[:k_up] + [j] + zs[k_up:] + whole  # whole-row stubs trail the enzymes
            blocks.append((j.row, seq, j, [k for k in kids if k not in whole]))
            taken.update(k.id for k in seq + blocks[-1][3])
        for n in ns:  # whatever else stands on a whole row keeps its place in the order
            if n.id not in taken and float(n.row).is_integer():
                blocks.append((n.row, [n], None, []))
        blocks.sort(key=lambda b: (b[0], str(b[1][0].id)))
        kind = lambda n: "J" if n.kind == "junction" else "E" if n.kind in ("protein", "complex") else "C"  # noqa: E731
        spare = lambda x, y: {kind(x), kind(y)} == {"J", "E"}  # noqa: E731  an enzyme touching a step that is not its own
        ia = next(i for i, b in enumerate(blocks) if b[2] is anchor)
        new = {}
        cur = anchor.row - blocks[ia][1].index(anchor)
        for i in range(ia, len(blocks)):  # the anchor's block and every block below it
            _, seq, j, kids = blocks[i]
            if i > ia and spare(blocks[i - 1][1][-1], seq[0]):
                cur += 1
            for r, z in enumerate(seq):
                new[z.id] = cur + r
            for k in kids:
                new[k.id] = k.row + (new[j.id] - j.row)
            cur += len(seq)
        cur = anchor.row - blocks[ia][1].index(anchor) - 1
        for i in range(ia - 1, -1, -1):  # the blocks above it, nearest first
            _, seq, j, kids = blocks[i]
            if spare(seq[-1], blocks[i + 1][1][0]):
                cur -= 1
            for r, z in enumerate(reversed(seq)):
                new[z.id] = cur - r
            for k in kids:
                new[k.id] = k.row + (new[j.id] - j.row)
            cur -= len(seq)
        moved = {n.id: new.get(n.id, n.row) for n in ns}
        whole = [moved[n.id] for n in ns if float(moved[n.id]).is_integer()]
        # whole rows are checked for collisions; half-row nodes are only ever a stub riding with its moved step (same offset), so a
        # half-row node that is not one (it would now sit between rows other nodes took) makes us leave the column as it was
        if len(whole) != len(set(whole)) or any(n.id not in taken and not float(n.row).is_integer() for n in ns):
            continue
        for n in ns:
            n.row = moved[n.id]


def main_row(m):
    """(steps of the marked row, its label), spine only: the given main route (slim job 215) when the row can hold every step of it
    (each in a later column than the one before), else the longest chain, which is then not called the main one."""
    at = {r["key"]: n for n in m.nodes.values() if n.kind == "junction" for r in getattr(n, "merged", [])}
    way = list(dict.fromkeys(at.get(k) for k in m.route))
    if way and None not in way and all(a.layer < b.layer for a, b in zip(way, way[1:])):
        return way, "main chain"
    chain = main_chain(m)
    return chain, "main chain" if not way or set(way) == set(chain) else "longest chain"


def main_chain(m):
    """Longest chain of processes (junctions) linked by a shared molecule instance. Data only."""
    J = [n for n in m.nodes.values() if n.kind == "junction"]
    outs = defaultdict(list)
    ins = defaultdict(list)
    for e in m.edges:
        if e.kind in ("prod", "xout"):
            outs[e.a.id].append(e.b.id)
        if e.kind in ("sub", "xin"):
            ins[e.a.id].append(e.b)
    byid = {j.id: j for j in J}
    nxt = defaultdict(list)
    for j in J:
        for p in outs[j.id]:
            for k in ins[p]:
                if k.layer > j.layer:
                    nxt[j.id].append(k)
    memo = {}

    def lp(j):
        if j.id in memo:
            return memo[j.id]
        best = (1, None)
        for k in nxt[j.id]:
            c = lp(k)[0] + 1
            if c > best[0]:
                best = (c, k)
        memo[j.id] = best
        return best

    if not J:
        return []
    start = max(J, key=lambda j: (lp(j)[0], -j.layer))
    chain = [start]
    while memo[chain[-1].id][1] is not None:
        chain.append(memo[chain[-1].id][1])
    return chain


# --------------------------------------------------------------------------- closed loops (OQ-61)
RING_MIN = 4       # a loop has at least this many steps (a transport is a step)
RING_MAXLEN = 30   # longest loop looked for
RING_BUDGET = 20000  # extension attempts per model; past it the search stops with the loops found so far (``m.loops_truncated`` says so)


def find_loops(m):
    """Closed loops of the main-molecule graph, longest first: [{"steps": [junction ...], "mols": [node ...]}]. A loop is a ring of at
    least RING_MIN distinct steps in which each step's main product is the next step's main substrate and the last returns to the
    first. ``mols[i]`` is that shared molecule between ``steps[i]`` and ``steps[i + 1]`` (the first of them in id order; a loop that
    would need one molecule at two places is not a ring and is skipped). A side stub (cofactor copy) never links two steps, and a
    step whose own product is its substrate (a cargo drawn the same on both sides) is no link, and neither is a step stated "<" (it runs product to substrate). Data only: reads the model's edges,
    changes nothing but ``m.loops_truncated``. Past RING_BUDGET attempts the search stops and returns the loops found so far (maybe none, maybe
    shorter than the longest; a graph that dense has no readable ring) and ``m.loops_truncated`` is True."""
    ins, outs, users, J = defaultdict(dict), defaultdict(dict), defaultdict(set), {}
    for n in m.nodes.values():
        if n.kind == "junction":
            J[n.id] = n
    for e in m.edges:
        if e.kind in ("sub", "xin") and not e.a.side and e.b.id in J:
            ins[e.b.id][e.a.id] = e.a
            users[e.a.id].add(e.b.id)
        elif e.kind in ("prod", "xout") and not e.b.side and e.a.id in J:
            outs[e.a.id][e.b.id] = e.b
    # a step stated "<" runs product -> substrate: it carries no flow the loop needs, so it is no link ("<>" still is)
    link = {j: (set(outs[j]) & set(ins[j])) or ({None} if getattr(J[j], "dir", ">") == "<" else set()) for j in J}
    ok = sorted((j for j in J if not link[j]), key=str)
    nxt = {j: sorted({k for p in outs[j] for k in users[p] if k != j and not link[k]}, key=str) for j in ok}
    idx = {j: i for i, j in enumerate(ok)}
    found, budget = [], [RING_BUDGET]

    def close(path):
        used, mols = set(), []
        for a, b in zip(path, path[1:] + path[:1]):
            pick = [p for p in sorted(set(outs[a]) & set(ins[b]), key=str) if p not in used]
            if not pick:
                return
            used.add(pick[0])
            mols.append(outs[a][pick[0]])
        found.append({"steps": [J[j] for j in path], "mols": mols})

    def walk(s, path, seen):
        for k in nxt[path[-1]]:
            budget[0] -= 1
            if budget[0] < 0:
                return
            if k == s:
                if len(path) >= RING_MIN:
                    close(path)
            elif idx[k] > idx[s] and k not in seen and len(path) < RING_MAXLEN:
                walk(s, path + [k], seen | {k})

    for s in ok:
        walk(s, [s], {s})
        if budget[0] < 0:
            break
    m.loops_truncated = budget[0] < 0
    found.sort(key=lambda L: (-len(L["steps"]), [str(j.id) for j in L["steps"]]))
    return found


def _cell_group(m, ck):
    """The cell a compartment is drawn in (layout_cell's grouping): its cell type, else the pathway's one named cell type, else "cell"."""
    c = m.comps[ck]
    if c["role"] in ("extra", "auto"):
        return "__" + c["role"]
    named = {d["group"] for d in m.comps.values() if d["group"]}
    return c["group"] or (next(iter(named)) if len(named) == 1 else "cell")


def _place_key(m, ck):
    """The box the cell style draws a compartment in: spellings of one place (cytoplasm / cytosol / intracellular) are one box."""
    c = m.comps[ck]
    f = display_family(c["name"], c["role"])
    return (f, eff_group(m, c)) if f[0] in ("syn", "lane") else ck


def ring_plan(m, loop):
    """Can this loop be drawn as a ring? -> (plan, "") or (None, why). The ring has one place, or two: an organelle and the cell interior
    of the same cell, side by side, the two transports that cross between them on the border (the loop leaves the organelle by one and
    comes back by the other). Anything else (a third place, a loop that crosses more than twice, an outer membrane, an unplaced
    molecule) is left to the ordinary layouts. plan: ``seq`` the ring's drawings in flow order (step, molecule, step ...); ``R`` / ``L``
    the two arcs (right: the cell interior or the first half, flow runs down; left: the organelle, flow runs up) with ``tr`` the transport
    on the top border and the one on the bottom border (None when the ring has one place), ``places`` the boxes' keys."""
    steps, mols = loop["steps"], loop["mols"]
    k = len(steps)
    if any(x.comp not in m.comps for x in mols):
        return None, "a molecule of the loop has no compartment"
    reg = [_place_key(m, x.comp) for x in mols]
    role = {rk: m.comps[x.comp]["role"] for rk, x in zip(reg, mols)}
    if len(set(reg)) == 1:
        if role[reg[0]] in ("extra", "auto", "membrane"):
            return None, "the loop lies in a place the cell style draws as a strip or a membrane"
        seq = [x for pair in zip(steps, mols) for x in pair]
        return dict(seq=seq, R=seq[:k], L=seq[k:], tr=None, places=[reg[0]], loop=loop), ""
    if len(set(reg)) != 2:
        return None, "the loop crosses three or more places"
    org = [rk for rk in role if role[rk] == "organelle"]
    cyt = [rk for rk in role if role[rk] in ("cytosol", "cell")]
    if len(org) != 1 or len(cyt) != 1:
        return None, "the two places are not one organelle and one cell interior"
    O, C = org[0], cyt[0]
    ca = next(x.comp for x in mols if _place_key(m, x.comp) == O)
    cb = next(x.comp for x in mols if _place_key(m, x.comp) == C)
    if _cell_group(m, ca) != _cell_group(m, cb):
        return None, "the two places belong to two cells"
    changes = [i for i in range(k) if reg[i - 1] != reg[i]]  # step i lies between mols[i - 1] and mols[i]
    if len(changes) != 2 or any(steps[i].jkind != "transport" for i in changes):
        return None, "the loop does not cross between the places exactly twice, by a transport each"
    a = next(i for i in changes if reg[i - 1] == O)  # leaves the organelle: the top border, flow runs clockwise
    b = next(i for i in changes if i != a)
    S, M = steps[a:] + steps[:a], mols[a:] + mols[:a]
    j = (b - a) % k  # S[0] is the top transport, S[j] the bottom one
    R, L = [], []
    for i in range(k):
        (R if i < j else L).append(M[i])
        if 0 < i + 1 < k and i + 1 != j:
            (R if i < j else L).append(S[i + 1])
    return dict(seq=[x for pair in zip(S, M) for x in pair], R=R, L=L, tr=(S[0], S[j]), places=[O, C], loop=loop), ""


def ring_pick(m):
    """The ring a model can be drawn as: (plan, "") for its longest eligible loop, else (None, why)."""
    why = "no closed loop of four steps or more"
    for L in find_loops(m):
        plan, w = ring_plan(m, L)
        if plan:
            return plan, ""
        why = w
    return None, ("the loop search ran out of its budget (RING_BUDGET); " + why) if getattr(m, "loops_truncated", False) else why


RING_GAP, RING_HOP, RING_VP = 60, 56, 96  # px: between two drawings of a row / from the border to the first one / between rows of an arc's side
RING_SHAPES = ("wide", "tall")  # wide: an arc has a top row, a side and a bottom row; tall: an arc is one column of its drawings


def _ring_split(n, shape):
    """(drawings on the first row, on the side, on the last row) of an arc of n drawings."""
    if shape == "tall" or n <= 2:
        return 0, n, 0
    s = 1 if n % 2 else 2
    return (n - s) // 2, s, (n - s) // 2


def ring_family(m, plan, nb):
    """Ids of the drawings that belong to the ring's panel: every molecule and step placed in one of its boxes, a transport whose cargo
    lies only in them, and the transporter pills of such a step."""
    places, F = set(plan["places"]), set()
    for n in m.nodes.values():
        if n.kind != "junction":
            if n.comp in m.comps and _place_key(m, n.comp) in places:
                F.add(n.id)
        elif n.jkind == "reaction":
            if n.comp in m.comps and _place_key(m, n.comp) in places:
                F.add(n.id)
        else:
            cargo = [z for z, e in nb[n.id] if e.kind in ("xin", "xout")]
            if cargo and all(z.comp in m.comps and _place_key(m, z.comp) in places for z in cargo):
                F.add(n.id)
    for n in m.nodes.values():
        if getattr(n, "attached", None) is not None and n.attached.id in F:
            F.add(n.id)
    return F


RING_BIAS = 150  # px of preference for the upstream / downstream side of a step along the ring's flow (60 left the urea's step 2 with one crossing)
_RING_CANDS = sorted(((1.3 * 16 * k + 22 * abs(t), k, t) for k in range(40) for t in range(-8, 9)), key=lambda c: (c[0], c[1], c[2]))


def layout_ring(m, shape="wide"):
    """OQ-61: a closed loop drawn as a ring. The ring is a panel: the cell box of the loop's cell, with the loop's one or two places as
    boxes side by side and the loop's steps around a rounded rectangle, flow clockwise; the transports that cross between the two places
    sit on the border between the boxes (top and bottom). What hangs off the loop (enzymes, side molecules, the other molecules of a step,
    branch steps) is placed outward from its step; what has no link to the loop but lies in the same boxes goes in rows under it.
    Everything else (other cells, other places) is laid out by the cell style below the panel. Needs ``place_transports`` / ``assign_layers``
    to have run with the cell style. ValueError when the model has no ring it can draw."""
    plan, why = ring_pick(m)
    if plan is None:
        raise ValueError("no ring: " + why)
    nodes = list(m.nodes.values())
    nb = defaultdict(list)
    for e in m.edges:
        if e.a is not e.b:
            nb[e.a.id].append((e.b, e))
            nb[e.b.id].append((e.a, e))
    F = ring_family(m, plan, nb)
    fam = [n for n in nodes if n.id in F]
    for n in fam:  # a cofactor pair is drawn as one curved arrow only where the row layout gave the step slots; here each stub has its own line
        n.pair = None if n.kind == "junction" else getattr(n, "pair", None)
        n.pair_role = n.mate = None
    two = plan["tr"] is not None
    TA, TB = plan["tr"] if two else (None, None)
    O = plan["places"][0] if two else None

    def side_of(z):  # -1: the organelle's side of the border, +1: the cell interior's, 0: free
        if not two or z.kind == "junction" and z.jkind == "transport" or z.comp not in m.comps:
            return 0
        return -1 if _place_key(m, z.comp) == O else 1

    # ---- the ring: left arc flows up, right arc flows down, the border at x = 0, the top row at y = 0
    vp = max(RING_VP, max(z.h for z in plan["seq"]) + 44)
    need = 2 * vp
    for arc in (plan["R"], plan["L"]):
        f, s, l = _ring_split(len(arc), shape)
        need = max(need, (s + 1) * vp if f or l else (s - 1) * vp)
    H = need
    g_top = (TA.w / 2 if two else 0) + (RING_HOP if two else RING_HOP / 2)
    g_bot = (TB.w / 2 if two else 0) + (RING_HOP if two else RING_HOP / 2)
    slot = {}  # id -> (x, y, outward ux, uy)

    def arc_slots(arc, sigma, y_first, g_first, g_last):
        f, s, l = _ring_split(len(arc), shape)
        row_f, side, row_l = arc[:f], arc[f:f + s], arc[f + s:]
        y_last = H - y_first
        down = y_first < y_last
        xs, x = [], g_first
        for z in row_f:
            xs.append(x + z.w / 2)
            x += z.w + RING_GAP
        ef = x - RING_GAP if row_f else 0
        xl, x = [], g_last
        for z in row_l[::-1]:
            xl.append(x + z.w / 2)
            x += z.w + RING_GAP
        el = x - RING_GAP if row_l else 0
        wmax = max((z.w for z in side), default=0)
        xside = (max(ef, el) + RING_GAP + wmax / 2) if (row_f or row_l) else (max(g_first, g_last) + wmax / 2)
        for z, x in zip(row_f, xs):
            slot[z.id] = (sigma * x, y_first, 0, -1 if down else 1)
        for z, x in zip(row_l[::-1], xl):
            slot[z.id] = (sigma * x, y_last, 0, 1 if down else -1)
        lo, hi = 0, H
        if f or l:
            ya = [lo + (i + 1) * (hi - lo) / (s + 1) for i in range(s)]
        else:
            ya = [lo + i * (hi - lo) / (s - 1) for i in range(s)] if s > 1 else [(lo + hi) / 2]
        for z, y in zip(side, ya if down else ya[::-1]):
            slot[z.id] = (sigma * xside, y, sigma, 0)

    arc_slots(plan["R"], 1, 0, g_top, g_bot)
    arc_slots(plan["L"], -1, H, g_bot, g_top)
    if two:
        slot[TA.id] = (0, 0, 0, -1)
        slot[TB.id] = (0, H, 0, 1)
    for z in plan["seq"] + ([TA, TB] if two else []):
        z.x, z.y = slot[z.id][0], slot[z.id][1]
    ring_ids = set(slot)
    rects = [z.rect(0) for z in nodes if z.id in ring_ids]
    # the inside of the ring is kept free
    lefts = [z.x + z.w / 2 for z in plan["L"] if slot[z.id][2] == -1]
    rights = [z.x - z.w / 2 for z in plan["R"] if slot[z.id][2] == 1]
    xi0 = max(lefts) + 8 if lefts else -RING_HOP
    xi1 = min(rights) - 8 if rights else RING_HOP
    holes = [(xi0, 34, xi1, H - 34)] if xi0 < xi1 and H > 68 else []

    # ---- what hangs off the ring, outward, nearest free spot (enzymes first, then side molecules, steps, molecules)
    udir = {i: (slot[i][2], slot[i][3]) for i in slot}
    rank = lambda z: 0 if z.kind in ("protein", "complex") else 1 if z.side else 2 if z.kind == "junction" else 3  # noqa: E731
    gapz = {0: 30, 1: 22, 2: 56, 3: 56}
    placed = set(ring_ids)

    def box(z, x, y, pad=9):
        return (x - z.w / 2 - pad, y - z.h / 2 - pad, x + z.w / 2 + pad, y + z.h / 2 + pad)

    def free(z, x, y):
        r = box(z, x, y)
        if two:
            sd = side_of(z)
            if sd < 0 and x + z.w / 2 > -22 or sd > 0 and x - z.w / 2 < 22:
                return False
        return not any(r[0] < b[2] and b[0] < r[2] and r[1] < b[3] and b[1] < r[3] for b in rects + holes)

    def spot(a, z, u, bias=0):  # bias -1: z feeds a, so it sits upstream along the flow; +1: a feeds z, downstream; 0: straight out
        ext = lambda q: abs(u[0]) * q.w / 2 + abs(u[1]) * q.h / 2  # noqa: E731
        d0 = ext(a) + gapz[rank(z)] + ext(z)
        for _, kk, t in sorted(_RING_CANDS, key=lambda c: c[0] + (RING_BIAS if bias * c[2] < 0 else 0)):
            d, tt = d0 + kk * 16, t * 22
            x, y = a.x + u[0] * d - u[1] * tt, a.y + u[1] * d + u[0] * tt
            if free(z, x, y):
                return x, y
        return None

    queue = [z for z in plan["seq"]] + ([TA, TB] if two else [])
    qi = 0
    while qi < len(queue):
        a = queue[qi]
        qi += 1
        bias = {}
        for z, e in nb[a.id]:
            bias.setdefault(z.id, 0 if e.kind in ("cat", "act", "inh", "assoc", "enz") else -1 if e.a is z else 1)
        for z in sorted((z for z, e in nb[a.id] if z.id in F and z.id not in placed), key=lambda z: ((0, 2, 1, 1)[rank(z)], str(z.id))):
            if z.id in placed:
                continue
            p = spot(a, z, udir[a.id], bias[z.id])
            if p is None:
                raise ValueError("no room next to " + str(a.label))
            z.x, z.y = p
            rects.append(z.rect(0))
            placed.add(z.id)
            udir[z.id] = udir[a.id]
            queue.append(z)
    # ---- what lies in the boxes but is joined to the loop by nothing in them: rows under the rest. An island that reaches over the border
    # (a transport between the two places) is laid out one half per box; its transports (and their transporter pills) go on the border.
    def on_border(q):
        return two and (q.kind == "junction" and q.jkind == "transport" or getattr(q, "attached", None) is not None and q.attached.jkind == "transport")

    def pack(cur):  # a small column layout of its own: the steps' columns left to right, one above another in a column -> (width, height)
        cols = defaultdict(list)
        for q in cur:
            cols[q.layer].append(q)
        x, hei = 0.0, 0.0
        for ly in sorted(cols):
            col = sorted(cols[ly], key=lambda q: (rank(q), str(q.id)))
            cw, y = max(q.w for q in col), 0.0
            for q in col:
                q.x, q.y = x + cw / 2, y + q.h / 2
                y += q.h + 30
            hei, x = max(hei, y - 30), x + cw + RING_GAP
        return x - RING_GAP, hei

    islands, seen, edge = [], set(), []
    for z in sorted((z for z in fam if z.id not in placed), key=lambda z: (z.layer, str(z.id))):
        if z.id in seen:
            continue
        cur, todo = [], [z]
        seen.add(z.id)
        while todo:
            q = todo.pop()
            cur.append(q)
            for r_, e in nb[q.id]:
                if r_.id in F and r_.id not in placed and r_.id not in seen:
                    seen.add(r_.id)
                    todo.append(r_)
        edge += [q for q in cur if on_border(q)]
        for sd in ((-1, 1) if two else (1,)):
            part = [q for q in cur if not on_border(q) and (not two or side_of(q) == sd or sd == 1 and side_of(q) == 0)]
            if part:
                wid, hei = pack(part)
                islands.append((part, wid, hei, sd))
    xmin = min([q.x - q.w / 2 for q in nodes if q.id in placed] or [0])
    xmax = max([q.x + q.w / 2 for q in nodes if q.id in placed] or [0])
    ytop = max([q.y + q.h / 2 for q in nodes if q.id in placed] or [H]) + 70
    start = {-1: -30.0, 1: 30.0 if two else xmin}
    cx, cy, ch = dict(start), {-1: ytop, 1: ytop}, {-1: 0.0, 1: 0.0}
    for cur, wid, hei, sd in islands:
        if sd < 0:  # the organelle's islands grow leftwards from the border
            x0 = cx[sd] - wid
            if x0 < xmin - 200 and cx[sd] != start[sd]:
                cy[sd], ch[sd], cx[sd] = cy[sd] + ch[sd] + 50, 0.0, start[sd]
                x0 = start[sd] - wid
            cx[sd] = x0 - 50
        else:
            x0 = cx[sd]
            if x0 + wid > xmax + 200 and x0 != start[sd]:
                cy[sd], ch[sd], cx[sd] = cy[sd] + ch[sd] + 50, 0.0, start[sd]
                x0 = start[sd]
            cx[sd] = x0 + wid + 50
        ch[sd] = max(ch[sd], hei)
        for q in cur:
            q.x, q.y = x0 + q.x, cy[sd] + q.y
            placed.add(q.id)
    mid_y = {}  # the transports of the islands, on the border, level with what they carry (one above another when that is the same level)
    for z in (q for q in edge if q.kind == "junction"):
        ys = [q.y for q, e in nb[z.id] if q.id in placed and q.kind != "junction"]
        mid_y[z.id] = sum(ys) / len(ys) if ys else ytop
    last = None
    for z in sorted((q for q in edge if q.kind == "junction"), key=lambda q: (mid_y[q.id], str(q.id))):
        z.x, z.y = 0.0, mid_y[z.id] if last is None else max(mid_y[z.id], last + 110)  # 110: the node, its pill above it and a gap
        last = z.y
        placed.add(z.id)
        for q in fam:
            if getattr(q, "attached", None) is z and q.id not in placed:
                q.x, q.y = 0.0, z.y - z.h / 2 - q.h / 2 - 18
                placed.add(q.id)
    for z in edge:  # a pill whose transport is not in the family
        if z.id not in placed:
            z.x, z.y = 0.0, ytop
            placed.add(z.id)
    # ---- the boxes, then the panel in the canvas
    for z in fam:
        z.x, z.y = math.floor(z.x / CELL) * CELL + CELL / 2, math.floor(z.y / CELL) * CELL + CELL / 2
    x0, x1 = min(z.x - z.w / 2 for z in fam), max(z.x + z.w / 2 for z in fam)
    y0, y1 = min(z.y - z.h / 2 for z in fam), max(z.y + z.h / 2 for z in fam)
    top, bot = y0 - 40, y1 + 24  # room for a box's name above its drawings
    regs = []
    for pk in plan["places"]:
        cks = [ck for ck in m.comps if m.comps[ck]["role"] not in ("extra", "auto", "membrane") and _place_key(m, ck) == pk
               and any(n.comp == ck and n.id in F for n in nodes)]
        c = m.comps[cks[0]]
        r = Region(pk, c["name"], c["role"], c["group"] or "")
        r.names = list(dict.fromkeys(m.comps[ck]["name"] for ck in cks))
        r.owng = {m.comps[ck]["group"] for ck in cks} - {None}
        r.note = c.get("note", "")
        if len(r.names) > 1:
            r.label = r.names[0] + " = " + ", ".join(r.names[1:])
        r.nodes = [n for n in fam if n.comp in m.comps and _place_key(m, n.comp) == pk and not (n.kind == "junction" and n.jkind == "transport")]
        r.y, r.h = top, bot - top
        regs.append(r)
    plan_regs = list(regs)
    xl, xr = x0 - 28, x1 + 28
    if two:  # the organelle left of the border (x = 0), the cell interior right of it: its band is drawn 10 px in from its x
        xl, xr = min(xl, -28.0), max(xr, 28.0)
        regs[0].x, regs[0].w = xl, -xl
        regs[1].x, regs[1].w = -10.0, xr + 20.0
        regs = [regs[1], regs[0]]  # the cell interior first: the organelle is drawn over it
    elif regs[0].role == "organelle":
        regs[0].x, regs[0].w = xl, xr - xl
    else:
        regs[0].x, regs[0].w = xl - 10, xr - xl + 20
    cell = dict(x=xl - 24, y=top - 46, w=xr - xl + 48, h=(bot + 20) - (top - 46))
    named = {g for rr in regs for g in rr.owng}
    cell["name"] = next(iter(named)) if len(named) == 1 else "cell"
    dx, dy = 30 - cell["x"], 24 - cell["y"]
    for z in fam:
        z.x += dx
        z.y += dy
    for r in regs:
        r.x += dx
        r.y += dy
    cell["x"] += dx
    cell["y"] += dy
    Wp, Hp = cell["x"] + cell["w"] + 30, cell["y"] + cell["h"]
    # ---- everything else: the cell style, below
    rest = [n for n in nodes if n.id not in F]
    m.regions, m.cell_boxes = list(regs), [cell]
    W, H_ = Wp, Hp + 10
    if rest:
        sh = Model()
        sh.comps, sh.nodes = m.comps, {n.id: n for n in rest}
        sh.edges = [e for e in m.edges if e.a.id not in F and e.b.id not in F]
        sh._ent = getattr(m, "_ent", {})
        lay = layout_cell(sh)
        off = Hp + 20 - 24
        for n in rest:
            n.y += off
        for r in sh.regions:
            r.y += off
        for cb in sh.cell_boxes:
            cb["y"] += off
        W = max(Wp, lay["W"])
        for r in sh.regions:
            if r.role in ("extra", "auto"):
                r.x, r.w = 0, W
        m.regions += sh.regions
        m.cell_boxes += sh.cell_boxes
        H_ = lay["H"] + off
    m.ring = dict(steps=[z.label for z in plan["seq"] if z.kind == "junction"], places=[r.label for r in plan_regs],
                  shape=shape, family=len(F), rest=len(rest))
    return dict(W=max(W, 400), H=H_, kind="ring", tiers=1, order=shape)


# --------------------------------------------------------------------------- obstacles and ports
def caption_boxes(nodes):
    """The rectangles of the captions drawn under the step junctions (the "x2 in data" badge, notes, a spine transport's crossing caption)."""
    out = []
    for n in nodes:
        if getattr(n, "kind", "") != "junction":
            continue
        cdx, cdy = getattr(n, "capo", (0, 0))  # OQ-76: where place_captions moved the stack
        py = n.y + n.h / 2 + 1 + cdy
        for bt in (n.merge_note, n.note, *getattr(n, "pbnote", "").split("\n")):
            if bt:
                out.append((n.x - n.w / 2 + cdx, py, n.x - n.w / 2 + cdx + tw(bt, True) + 10, py + 14))
                py += 15
        cross = getattr(n, "cross", "")
        if cross:
            cw = tw(cross, True) / 2 + 3
            out.append((n.x - cw + cdx, py - 1, n.x + cw + cdx, py + 11))
    return out


def place_captions(nodes, edges, W):
    """OQ-76: the captions under a step (place, merge, note, the spine crossing caption) are drawn under its box; where that covers an arrowhead, a catalysis
    end, an "or"/coefficient pill, another box (a touch of up to 30 px2 is allowed) or a line that is not the step's own, the stack takes the nearest spot
    (below, above, aside) that covers none of them, else the least covered; a stack that covers nothing does not move (``n.capo`` = offset)."""
    hz = []
    for e in edges:
        if not e.pts or len(e.pts) < 2:
            continue
        if e.kind in ARROW_END or e.kind == "cat":
            hz.append((e.pts[-1][0] - 7, e.pts[-1][1] - 7, e.pts[-1][0] + 7, e.pts[-1][1] + 7))
        if e.kind == "sub" and e.rev:
            hz.append((e.pts[0][0] - 7, e.pts[0][1] - 7, e.pts[0][0] + 7, e.pts[0][1] + 7))
        if e.cpill:
            px_, py_ = pill_at(e)
            pw_ = tw(e.cpill[0], True) + 8
            hz.append((px_ - pw_ / 2, py_ - 7, px_ + pw_ / 2, py_ + 7))

    def ov(a, rs):
        return sum(max(0.0, min(a[2], r[2]) - max(a[0], r[0])) * max(0.0, min(a[3], r[3]) - max(a[1], r[1])) for r in rs)
    lines = [(e, (min(a[0], b[0]) - 4, min(a[1], b[1]) - 4, max(a[0], b[0]) + 4, max(a[1], b[1]) + 4))  # a caption keeps 4 px off a line that is not its step's
             for e in edges if e.pts and len(e.pts) > 1 for a, b in zip(e.pts[:-1], e.pts[1:])]
    placed = []
    for n in nodes:
        texts = [t for t in (getattr(n, "merge_note", ""), getattr(n, "note", ""), *getattr(n, "pbnote", "").split("\n")) if t]
        cross = getattr(n, "cross", "")  # the spine crossing caption ("a -> b") belongs to the stack and moves with it
        if getattr(n, "kind", "") != "junction" or not (texts or cross):
            continue
        x0, y0 = n.x - n.w / 2, n.y + n.h / 2 + 1
        parts = [(0.0, 15.0 * i, tw(t, True) + 10, 14.0) for i, t in enumerate(texts)]  # (x offset from x0, y offset from y0, w, h)
        if cross:
            cw = tw(cross, True) / 2  # the text itself (caption_boxes keeps its 3 px of air for the routing)
            parts.append((n.w / 2 - cw, 15.0 * len(texts) - 1, 2 * cw, 12.0))
        sw, sh = max(q[0] + q[2] for q in parts), max(q[1] + q[3] for q in parts)
        boxes = [o.rect() for o in nodes if o is not n]
        foreign = [r for e, r in lines if e.a is not n and e.b is not n]

        def rects(dx, dy):
            return [(x0 + dx + q[0], y0 + dy + q[1], x0 + dx + q[0] + q[2], y0 + dy + q[1] + q[3]) for q in parts]

        def covered(dx, dy):
            rs = rects(dx, dy)
            off = 1000.0 if any(r[0] < 0 or r[2] > W or r[1] < 0 for r in rs) else 0.0
            if getattr(n, "recorded", ()):  # slim job 190: a longer badge crosses a line before it covers a box
                off += 1e6 * sum(max(0.0, ov(r, boxes) - 30) + ov(r, placed) + max(0.0, ov(r, hz) - 30) for r in rs)
            return sum(ov(r, hz) + ov(r, placed) + max(0.0, ov(r, boxes) - 30) for r in rs) * 10 + sum(ov(r, foreign) for r in rs) * 25 + off

        best = (0.0, 0, 0)
        if covered(0, 0) > 0:  # the usual spot is clear of everything: nothing moves
            best = (covered(0, 0), 0, 0)
            for dx in (0, 24, -24, n.w / 2 + 4 + sw / 2, -(n.w / 2 + 4 + sw / 2), sw / 2 + 4, -(sw / 2 + 4)) + ((-60, 60, -90, 90) if getattr(n, "recorded", ()) else ()):
                for dy in (0, 8, 16, 24, 32, -(n.h + sh + 2), -(n.h + sh + 18)) + (tuple(range(48, 321, 16)) if getattr(n, "recorded", ()) else ()):
                    sc = covered(dx, dy) + 0.01 * (abs(dx) + abs(dy))
                    if sc < best[0]:
                        best = (sc, dx, dy)
        if (best[1], best[2]) != (0, 0):
            n.capo = (best[1], best[2])
        placed.extend(rects(*getattr(n, "capo", (0, 0))))


def iface_label_x(r, nodes):
    """Where the "cell boundary" label of an interface band starts: after any node box on its line, so no pill covers it (OQ-50 round 7, B3)."""
    w, y, x = tw(r.label, True) + 4, r.y + r.h / 2 - 5, r.x + 22
    for _ in range(len(nodes) + 1):
        hit = [b for b in (n.rect(3) for n in nodes) if b[0] < x + w and x < b[2] and b[1] < y + 3 and y - 10 < b[3]]
        if not hit:
            return x
        x = max(b[2] for b in hit) + 4
    return r.x + 22


def text_boxes(m, lay, style, nodes):
    """Text the lines must keep off (router obstacles): step captions under junctions, band / lane titles, region
    labels, cell titles, spine captions. Node labels and chips are inside the node rectangles already."""
    out = caption_boxes(nodes)
    if style == "bands":
        for b in m.bands:
            ls = b["lanes"]
            for L, y0, h in ([(ls[0], b["y"], b["h"])] if len(ls) == 1 else [(L, L.y, L.h) for L in ls]):
                ty = y0 + h / 2 - (len(L.text) - 1) * 8 + 4
                for i, (t, _) in enumerate(L.text):
                    out.append((18, ty + i * 16 - 12, 18 + tw(t, True) + 4, ty + i * 16 + 4))
    elif style in ("cell", "ring"):
        for r in getattr(m, "regions", []):
            if r.kind == "iface":
                if not r.label:
                    continue
                y, x = r.y + r.h / 2 - 5, iface_label_x(r, nodes)
                out.append((x, y - 10, x + tw(r.label, True) + 4, y + 3))
            else:
                out.append((r.x + 14, r.y + 4, r.x + 14 + tw(r.label + (" · " + r.note if r.note else ""), True) + 16, r.y + (36 if r.role == "membrane" else 26)))
        for cb in m.cell_boxes:
            t = "cell \u00b7 " + cb["name"] if cb["name"] != "cell" else "cell"
            out.append((cb["x"] + 34, cb["y"] + 16, cb["x"] + 34 + tw(t, True) * 1.15 + 8, cb["y"] + 34))
    else:
        for r in getattr(m, "regions", []):
            out.append((r.x + 14, r.y + 4, r.x + 14 + tw(r.label, True) + 16, r.y + (36 if r.role == "membrane" else 26)))
        out.append((10, 8, 10 + 260, 24))  # "all in <compartment> unless labelled"
        for sy in lay.get("spine_rows", [])[:1]:
            out.append((10, sy - lay["rowh"] / 2 + 2, 10 + 80, sy - lay["rowh"] / 2 + 18))  # "main chain"
    return out


ARROW_END = ("prod", "xout", "act", "inh", "assoc", "enz")


def _head_at_start(e):
    """A substrate line of a backward ("<") or two-way ("<>") step carries its arrowhead at the substrate end (OQ-72)."""
    return e.kind == "sub" and bool(e.rev)


def route_edges(order, W, H, rects, ports):
    """Route every edge on a fresh grid; with ports, the ends listed there leave / enter their node at that port.
    VIS-38: draw_view sets e.nodes_all (every node, for the last-resort retry of an edge that finds no way round the
    obstacles) and e.apart (a spine catalysis line, kept off its step's other lines) on the edges."""
    nodes = order[0].nodes_all if order and hasattr(order[0], "nodes_all") else None
    R = Router(W, H)
    for r in rects:
        R.add_rect(r)
    R2 = None
    nfail = 0
    for e in order:
        j, s = (e.b, e.a) if e.kind == "sub" else (e.a, e.b) if e.kind == "prod" else (None, None)
        if j is not None and s.slot and s.stub_of is j:
            # a side stub hangs off its step by a short leg; stubs sharing a slot leave the step side by side, and a cofactor
            # pair's two legs meet under the step as ONE small curved arrow (in-label at the tail, out-label at the head)
            k, i, sy = len(s.slot), s.slot.index(s), s.slot_side
            off = 6 + i * 8 if j.shift else (i - (k - 1) / 2) * 8
            jy, yb = j.y + sy * j.h / 2, j.y + sy * (j.h / 2 + 4)
            se = s.y - sy * (s.h / 2 + (3 if e.kind != "sub" or _head_at_start(e) else 1))
            pts = simplify([(j.x + off, jy), (j.x + off, yb), (s.x, yb), (s.x, se)] if k > 1 or j.shift else [(j.x, jy), (j.x, se)])
            e.pts = pts[::-1] if e.kind == "sub" else pts
            e.pairleg = bool(s.pair_role)
            continue
        if getattr(e, "noop", False):  # drawn as a loop by draw_view
            continue
        if e.a is e.b:  # an interaction of a molecule with itself: a small loop over the node
            n = e.a
            x0, y0 = n.x, n.y - n.h / 2
            e.pts = [(x0 + n.w / 4, y0), (x0 + n.w / 4, y0 - 16), (x0 - n.w / 4, y0 - 16), (x0 - n.w / 4, y0)]
            continue
        ps, pt = (ports or {}).get((id(e), 0)), (ports or {}).get((id(e), 1))
        # VIS-38: a catalysis line is not "its junction's own": it must not run along that step's substrate / product lines
        mn = {e.a.id, ("cat", e.b.id)} if getattr(e, "apart", False) else None  # spine only: elsewhere it costs more crossings than it saves
        sj = e.b.id if mn else None
        p = R.route(e.a, e.b, None, ps and ps[0], pt and pt[0], mine=mn, step=sj)
        if p is None and (ps or pt):
            ps = pt = None
            p = R.route(e.a, e.b, None, mine=mn, step=sj)
        if p is None and nodes:  # VIS-38: boxed in by captions and margins: retry among the bare node boxes only, never straight through a node
            if R2 is None:
                R2 = Router(W, H)
                for n in nodes:
                    R2.add_rect(n.rect(1))
            p = R2.route(e.a, e.b, None, limit=150000)
            ps = pt = None
            if p is not None:  # the main grid must know this line too, or later lines lie on it at no cost
                R.mark_pts(p, {e.a.id, e.b.id})
        if p is None:
            nfail += 1
            p = [(e.a.x, e.a.y), (e.a.x, e.b.y), (e.b.x, e.b.y)] if e.a.x != e.b.x and e.a.y != e.b.y else [(e.a.x, e.a.y), (e.b.x, e.b.y)]
        else:
            p = ([ps[1]] if ps else []) + p + ([pt[1]] if pt else [])
        p = simplify(p)
        if not ps:
            p = clip_start(p, e.a.rect(3 if _head_at_start(e) else 1))  # OQ-72: room for the arrowhead of a backward / two-way step
        if not pt:
            p = clip_end(p, e.b.rect(3 if e.kind in ARROW_END else 1))
        e.pts = p
        e.raw = p if ports is None else getattr(e, "raw", p)
    return nfail


def cat_shares(order):
    """Number of places where a catalysis line runs along (more than 8 px of) one of its own step's substrate / product lines."""
    def segs(p):
        for a, b in zip(p, p[1:]):
            if abs(a[1] - b[1]) < .5 and abs(a[0] - b[0]) > .5:
                yield "h", a[1], min(a[0], b[0]), max(a[0], b[0])
            elif abs(a[0] - b[0]) < .5 and abs(a[1] - b[1]) > .5:
                yield "v", a[0], min(a[1], b[1]), max(a[1], b[1])
    by = defaultdict(list)
    for e in order:
        if e.pts and e.kind in PROC_KINDS:
            by[id(e.b if e.b.kind == "junction" else e.a)].append(e)
    n = 0
    for es in by.values():
        for c in es:
            if c.kind == "cat":
                for o in es:
                    if o.kind != "cat":
                        n += sum(1 for a in segs(c.pts) for b in segs(o.pts) if a[0] == b[0] and abs(a[1] - b[1]) < 1 and min(a[3], b[3]) - max(a[2], b[2]) > 8)
    return n


def plan_ports(order):
    """Hub nodes: where two or more lines meet one side of a node (as routed centre to centre), give each its own port
    along that side, ordered by where the line comes from so ports do not cross. {(id(edge), end): ((x, y, dir), (bx, by))}
    with (x, y, dir) the grid cell just outside the side and (bx, by) the point on the side where the line is drawn."""
    groups = defaultdict(list)
    for e in order:
        p = getattr(e, "raw", None)
        if e.a is e.b or getattr(e, "noop", False) or not p or len(p) < 2:
            continue
        for end, n, u, v in ((0, e.a, p[0], p[1]), (1, e.b, p[-1], p[-2])):
            dx, dy = v[0] - u[0], v[1] - u[1]
            if dx and dy:
                continue
            side = ("R" if dx > 0 else "L") if abs(dx) > abs(dy) else ("B" if dy > 0 else "T")
            groups[(n.id, side)].append((e, end, n))
    ports = {}
    for (_, side), lst in groups.items():
        k, n = len(lst), lst[0][2]
        pointed = n.kind in ("complex", "nucleic") or n.et == "protein_complex"  # a one-protein complex keeps the ports it had as a hexagon
        if k < 2 or (side in "LR" and pointed):
            continue
        lim = (n.h if side in "LR" else n.w - (26 if pointed else 0)) / 2 - 3
        for step in (20, 10):
            offs = [(i - (k - 1) / 2) * step if step == 20 or k % 2 else (i - k // 2) * step for i in range(k)]
            if max(abs(o) for o in offs) <= lim:
                break
        else:
            continue
        horiz = side in "LR"
        lst.sort(key=lambda t: ((t[0].b if t[1] == 0 else t[0].a).y if horiz else (t[0].b if t[1] == 0 else t[0].a).x,
                                str((t[0].b if t[1] == 0 else t[0].a).id)))
        for off, (e, end, _) in zip(offs, lst):
            clr = 3 if (end == 1 and e.kind in ARROW_END) or (end == 0 and _head_at_start(e)) else 1
            if side == "R":
                bx = n.x + n.w / 2
                cell, bp, d = (int((bx + 8) // CELL) * CELL + CELL / 2, n.y + off, 0), (bx + clr, n.y + off), (0, 1)
            elif side == "L":
                bx = n.x - n.w / 2
                cell, bp, d = (int((bx - 8) // CELL) * CELL + CELL / 2, n.y + off, 1), (bx - clr, n.y + off), (1, 0)
            elif side == "B":
                by = n.y + n.h / 2
                cell, bp, d = (n.x + off, int((by + 8) // CELL) * CELL + CELL / 2, 2), (n.x + off, by + clr), (2, 3)
            else:
                by = n.y - n.h / 2
                cell, bp, d = (n.x + off, int((by - 8) // CELL) * CELL + CELL / 2, 3), (n.x + off, by - clr), (3, 2)
            ports[(id(e), end)] = ((cell[0], cell[1], d[0] if end == 0 else d[1]), bp)
    return ports


# --------------------------------------------------------------------------- drawing
def badge_pos(e):
    """(x, y, width) of the caption pill on an edge: the middle of its longest segment."""
    (p0, p1) = max(zip(e.pts[:-1], e.pts[1:]), key=lambda sg: math.dist(*sg))
    mx, my = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
    return (mx, my - 13, tw(e.badge, True) + 10) if p0[1] == p1[1] else (mx + 22, my, tw(e.badge, True) + 10)


def _clear_tag(x, y, w, placed, paths, own=None, boxes=()):
    """OQ-76: where a 16 px tag centred at (x, y) goes. Its own spot is scored too (overlap with a tag placed before, a box or caption, any
    line but its own); it stays unless a spot of a few candidates (none on its own line) scores strictly better, so a move never makes it worse."""
    def ov(bx, by, rs):
        return sum(max(0.0, min(bx + w / 2, r[2]) - max(bx - w / 2, r[0])) * max(0.0, min(by + 8, r[3]) - max(by - 8, r[1])) for r in rs)

    def segs(ps):
        return [(min(a[0], b[0]) - 1, min(a[1], b[1]) - 1, max(a[0], b[0]) + 1, max(a[1], b[1]) + 1) for p in ps for a, b in zip(p[:-1], p[1:])]
    others, every = segs([p for p in paths if p is not own]), segs(paths)
    best = (ov(x, y, placed) * 100 + ov(x, y, boxes) * 100 + ov(x, y, others), x, y)
    if not best[0]:
        return x, y
    for dx in (0, -(w + 8), w + 8):
        for dy in (26, -26, 16, -16, 42, -42):
            sc = (ov(x + dx, y + dy, placed) + ov(x + dx, y + dy, boxes)) * 100 + ov(x + dx, y + dy, every)
            if sc < best[0]:
                best = (sc, x + dx, y + dy)
    return best[1], best[2]


def _hit(a, b):
    ra, rb = a.rect(), b.rect()
    return ra[0] < rb[2] and rb[0] < ra[2] and ra[1] < rb[3] and rb[1] < ra[3]


def unoverlap(nodes):
    """OQ-60: snapping the centres to the routing grid moves two neighbours by up to one cell each, which can push a side stub (its row is
    only half a row high) a few px into the main drawing beside it. A stub group that overlaps one is moved by one grid cell, away from
    it (a cell, else half a cell), when that leaves fewer overlaps; a drawing with no overlap is not touched."""
    movable = list(nodes)  # every drawing counts (a step too); only stubs are moved
    for _ in range(4):
        pairs = [(a, b) for i, a in enumerate(movable) for b in movable[i + 1:] if _hit(a, b)]
        if not pairs:
            return
        done = False
        for a, b in pairs:
            s, o = (a, b) if a.side and not b.side else (b, a) if b.side and not a.side else (None, None)
            if s is None and a.side and b.side:  # OQ-50m3: two stubs of neighbouring steps (a slot is wider than the step spacing): slide the later slot sideways
                ra, rb = a.rect(), b.rect()
                s, o, moves = b, a, [(math.ceil((min(ra[2], rb[2]) - max(ra[0], rb[0]) + 4) / CELL) * CELL * (1 if b.x >= a.x else -1), 0)]
            else:
                moves = None
            if s is None or not _hit(s, o):
                continue
            grp = list(s.slot) if getattr(s, "slot", None) else [s]
            before = sum(1 for i, x in enumerate(movable) for y in movable[i + 1:] if _hit(x, y))
            away = 1 if s.y >= o.y else -1
            for dx, dy in moves or [(0, d) for d in (away * CELL, -away * CELL, away * CELL / 2, -away * CELL / 2)]:  # a cell, else half a cell (two rows can be 30 px apart)
                for g in grp:
                    g.x, g.y = g.x + dx, g.y + dy
                after = sum(1 for i, x in enumerate(movable) for y in movable[i + 1:] if _hit(x, y))
                if after < before:
                    done = True
                    break
                for g in grp:
                    g.x, g.y = g.x - dx, g.y - dy
        if not done:
            return


def pill_at(e, dist=26):
    """Where a small pill sits on a line: `dist` px along it from the molecule's end (a line shorter than 2 x dist: its middle)."""
    pts = e.pts if e.kind in ("sub", "cat") else list(reversed(e.pts))  # sub / cat lines start at the molecule, a prod line ends at it
    L = sum(math.dist(a, b) for a, b in zip(pts[:-1], pts[1:]))
    d = min(dist, L / 2)
    for a, b in zip(pts[:-1], pts[1:]):
        s = math.dist(a, b)
        if s >= d and s > 0:
            return (a[0] + (b[0] - a[0]) * d / s, a[1] + (b[1] - a[1]) * d / s)
        d -= s
    return pts[-1]


def clear_stub_slots(nodes):
    """OQ-50: a side stub hangs half a row off its step, a few px clear of the next row's node, and snapping each to the
    grid can close that gap; it can also sit over a step's caption (the "x2 in data" badge under the step). Slide the whole slot
    one cell toward, else away from, its step (else two cells away) until it meets nothing (nothing moves when it is already clear)."""
    caps = caption_boxes(nodes)

    def meets(mem, rest, dy):
        for s in mem:
            a = s.rect()
            for b in [n.rect() for n in rest] + caps:
                if a[0] < b[2] and b[0] < a[2] and a[1] + dy < b[3] and b[1] < a[3] + dy:
                    return True
        return False
    for j in nodes:
        for side, mem in (getattr(j, "slots", None) or {}).items():
            rest = [n for n in nodes if n not in mem]
            dy = next((d for d in (0, -side * CELL, side * CELL, 2 * side * CELL) if not meets(mem, rest, d)), 0)
            for s in mem:
                s.y += dy




def place_view(m, lay):
    """The final node positions of a laid-out model (routing moves no node). Once per model, before draw_view."""
    style = lay["kind"]
    nodes = list(m.nodes.values())
    for j in nodes:  # side stubs of one step: side by side under (or over) it, what goes in first along the flow
        for side, mem in (getattr(j, "slots", None) or {}).items():
            fw = [p.x - j.x for p in j.prods if not p.side] or [1]
            bw = [p.x - j.x for p in j.subs if not p.side] or [-1]
            sg = 1 if sum(fw) / len(fw) >= sum(bw) / len(bw) else -1
            mem.sort(key=lambda s: (0 if s.pair_role else 1, 0 if s in j.subs else 1))  # a pair first, in before out
            if sg < 0:
                mem.reverse()
            x = j.x + 14 if j.shift else j.x - slot_width(mem) / 2
            for s in mem:
                s.x = x + s.w / 2
                x += s.w + SLOT_GAP
    for n in nodes:  # snap centres to the routing grid so edges meet nodes orthogonally
        n.x = math.floor(n.x / CELL) * CELL + CELL / 2
        n.y = math.floor(n.y / CELL) * CELL + CELL / 2
    unoverlap(nodes)
    clear_stub_slots(nodes)
    if getattr(m, "clear", False):  # slim job 259
        areas = [(r.x, r.y, r.x + r.w, r.y + r.h) for r in getattr(m, "regions", [])]
        clear_stubs(nodes, text_boxes(m, lay, style, nodes), areas, lay["W"], lay["H"], CELL)
    for n in nodes:
        if style == "spine" and n.kind == "junction" and n.jkind == "transport":
            n.cross = cross_caption(m, n)


def draw_view(m, lay, vcls):
    """Route and draw one placed model. Returns an SVG <g class=vcls> string (canvas, regions, edges, nodes, legend)."""
    W, H = lay["W"], lay["H"]
    style = lay["kind"]
    nodes = list(m.nodes.values())
    rects = [n.rect(4) for n in nodes] + text_boxes(m, lay, style, nodes)
    # route short edges first
    order = sorted(m.edges, key=lambda e: abs(e.a.x - e.b.x) + abs(e.a.y - e.b.y))
    for e in order:
        if getattr(e, "noop", False):  # D14: a transport whose cargo is the same drawing on both sides: a small loop on it
            n = e.a if e.kind == "xin" else e.b
            j = e.b if e.kind == "xin" else e.a
            loops = n.__dict__.setdefault("loops", {})
            k = loops.setdefault(j.label, len(loops))
            y0 = n.y - n.h / 2
            ytop = max(y0 - 16 - 12 * k, min(30, y0 - 8))  # stacked loops stay on the canvas, with room for the caption
            dx = n.w / 4 + 6 * k  # wider loops for later transports, so clamped ones do not lie on each other
            if e.kind == "xin":
                e.pts = [(n.x + dx, y0), (n.x + dx, ytop), (n.x, ytop)]
            else:
                e.pts = [(n.x, ytop), (n.x - dx, ytop), (n.x - dx, y0)]
                e.badge = f"{j.label} · same place on both sides"
            for (xa, ya), (xb, yb) in zip(e.pts[:-1], e.pts[1:]):  # the loop and its caption are obstacles for the other lines
                rects.append((min(xa, xb) - 3, min(ya, yb) - 3, max(xa, xb) + 3, max(ya, yb) + 3))
            if e.badge:
                mx, my, bw = badge_pos(e)
                best = None  # the caption takes the nearest spot that overlaps nothing placed; if none is free, the least overlap
                for ddx in (0, -(bw / 2 + 24), bw / 2 + 24):
                    for dy in (0, -18, -36, 18, 36, -54):
                        box = (mx + ddx - bw / 2, my + dy - 8, mx + ddx + bw / 2, my + dy + 8)
                        if box[1] < 2 or box[0] < 0 or box[2] > W:
                            continue
                        jr = j.rect(2)  # never on the transport junction it names
                        if box[0] < jr[2] and jr[0] < box[2] and box[1] < jr[3] and jr[1] < box[3]:
                            continue
                        area = sum(max(0.0, min(box[2], r[2]) - max(box[0], r[0])) * max(0.0, min(box[3], r[3]) - max(box[1], r[1])) for r in rects)
                        if best is None or (area, abs(ddx) + abs(dy)) < best[0]:
                            best = ((area, abs(ddx) + abs(dy)), ddx, dy)
                if best:
                    mx, my = mx + best[1], my + best[2]
                e.badge_at = (mx, my, bw)
                rects.append((mx - bw / 2, my - 8, mx + bw / 2, my + 8))
    for e in order:
        e.nodes_all, e.apart = nodes, False
    nfail = route_edges(order, W, H, rects, None)
    ports = plan_ports(order)  # hubs: one port per line on the side it arrived at, so arrowheads never pile up
    if ports:
        nfail = route_edges(order, W, H, rects, ports)
    if style == "spine" and cat_shares(order):  # VIS-38: a catalysis line along its step's own lines: route again keeping them apart
        old = [(e.pts, getattr(e, "raw", None)) for e in order], nfail, cat_shares(order)
        for e in order:
            e.apart = e.kind == "cat"
        nfail = route_edges(order, W, H, rects, None)
        ports = plan_ports(order)
        if ports:
            nfail = route_edges(order, W, H, rects, ports)
        if cat_shares(order) >= old[2] or nfail > old[1]:  # no better: keep the first drawing
            for e, (pts, raw) in zip(order, old[0]):
                e.pts = pts
                if raw is not None:
                    e.raw = raw
    # OQ-13: the role label of a modifier stated on a step sits on its line, where the least of any node (or earlier label) is covered
    taken = [(e.pts[-1][0] - 16, e.pts[-1][1] - 12, e.pts[-1][0] + 16, e.pts[-1][1] + 12) for e in order if e.pts]  # no label on an arrowhead
    for e in order:
        if getattr(e, "onstep", False) and e.badge and e.pts and len(e.pts) > 1:
            bw, best = tw(e.badge, True) + 10, None
            for i, (p0, p1) in enumerate(sorted(zip(e.pts[:-1], e.pts[1:]), key=lambda sg: -math.dist(*sg))):
                for k, f in enumerate((0.5, 0.35, 0.65, 0.2, 0.8)):
                    mx, my = p0[0] + (p1[0] - p0[0]) * f, p0[1] + (p1[1] - p0[1]) * f
                    box = (mx - bw / 2, my - 8, mx + bw / 2, my + 8)
                    area = sum(max(0.0, min(box[2], r[2]) - max(box[0], r[0])) * max(0.0, min(box[3], r[3]) - max(box[1], r[1])) for r in rects + taken)
                    if best is None or (area, i, k) < best[0]:
                        best = ((area, i, k), mx, my)
            e.badge_at = (best[1], best[2], bw)
            taken.append((best[1] - bw / 2, best[2] - 8, best[1] + bw / 2, best[2] + 8))
    # which steps each molecule drawing belongs to (hover highlight)
    pids = defaultdict(list)
    for e in m.edges:
        if e.kind in PROC_KINDS:
            jn, mol = (e.b, e.a) if e.b.kind == "junction" else (e.a, e.b)
            if jn.label not in pids[id(mol)]:
                pids[id(mol)].append(jn.label)
    for n in nodes:
        n.pids = " ".join(pids.get(id(n), []))
    out = [f'<g class="{vcls}">']
    out.append(f'<rect class="canvas" x="0" y="0" width="{W:.0f}" height="{H:.0f}"/>')
    # regions
    if style == "bands":
        gut = lay["gut"]

        def labels(L, y0, h):
            ty = y0 + h / 2 - (len(L.text) - 1) * 8 + 4
            tip = getattr(L, "alias_tip", "")
            return "".join((f'<g><title>{escape(tip)}</title>' if tip and c == "bsub" and l.startswith("= ") else "<g>")
                           + f'<text class="{c}" x="18" y="{ty + i * 16:.1f}">{escape(l)}</text></g>' for i, (l, c) in enumerate(L.text))

        for b in m.bands:
            ls, y0, h = b["lanes"], b["y"], b["h"]
            mt = membrane_type(" ".join(n for L in ls for n in L.names))
            out.append(f'<g class="band {b["role"]}{" " + mt if mt else ""}" data-role="{b["role"]}" data-comp="{escape(ls[0].names[0])}">'
                       f'<rect class="bg" x="0" y="{y0:.1f}" width="{W:.1f}" height="{h:.1f}"/>')
            if b["role"] == "membrane":
                out.append(f'<rect x="0" y="{y0:.1f}" width="{W:.1f}" height="14" fill="url(#lipidTop)"/>')
                out.append(f'<rect x="0" y="{y0 + h - 14:.1f}" width="{W:.1f}" height="14" fill="url(#lipidBot)"/>')
            elif mt in DOUBLE:  # nucleus, mitochondrion, plastid: an envelope of two membranes
                for yy in (y0 + 2, y0 + 6, y0 + h - 6, y0 + h - 2):
                    out.append(f'<line class="mline2" x1="0" x2="{W:.1f}" y1="{yy:.1f}" y2="{yy:.1f}"/>')
            elif mt:
                for yy in (y0 + 2, y0 + h - 2):
                    out.append(f'<line class="mline1" x1="0" x2="{W:.1f}" y1="{yy:.1f}" y2="{yy:.1f}"/>')
            out.append(f'<line class="sep" x1="0" x2="{W:.1f}" y1="{y0:.1f}" y2="{y0:.1f}"/>')
            if len(ls) == 1:
                out.append(labels(ls[0], y0, h))
            out.append("</g>")
            if len(ls) > 1:
                for k, L in enumerate(ls):
                    out.append(f'<g class="lane" data-role="{L.role}" data-comp="{escape(L.names[0])}"><rect class="bg" x="0" y="{L.y:.1f}" width="{W:.1f}" height="{L.h:.1f}"/>'
                               + (f'<line class="lanesep" x1="{gut}" x2="{W:.1f}" y1="{L.y:.1f}" y2="{L.y:.1f}"/>' if k else "")
                               + labels(L, L.y, L.h) + "</g>")
        out.append(f'<line class="gutline" x1="{gut}" x2="{gut}" y1="0" y2="{lay.get("Hc", H):.0f}"/>')
    elif style in ("cell", "ring"):
        for r in [x for x in m.regions if x.role in ("extra", "auto")]:
            out.append(f'<g class="band {r.role}"><rect class="bg" x="0" y="{r.y:.1f}" width="{r.w:.1f}" height="{r.h:.1f}" rx="0"/></g>')
        for cb in m.cell_boxes:
            out.append(f'<g class="cellbox"><rect class="cellfill" x="{cb["x"]:.1f}" y="{cb["y"]:.1f}" width="{cb["w"]:.1f}" height="{cb["h"]:.1f}" rx="34"/></g>')
        for r in m.regions:
            if r.role in ("extra", "auto"):
                continue
            if r.role == "organelle":
                mt = membrane_type(r.label)
                out.append(f'<rect class="orgblob {mt}" data-role="organelle" data-comp="{escape(r.names[0])}" x="{r.x:.1f}" y="{r.y:.1f}" width="{r.w:.1f}" height="{r.h:.1f}" rx="26"/>')
                if mt in DOUBLE:
                    out.append(f'<rect class="orgline2 {mt}" x="{r.x + 4:.1f}" y="{r.y + 4:.1f}" width="{r.w - 8:.1f}" height="{r.h - 8:.1f}" rx="22"/>')
            elif r.role == "membrane":
                out.append(f'<g class="band membrane {membrane_type(r.label)}"><rect class="bg" x="{r.x:.1f}" y="{r.y:.1f}" width="{r.w:.1f}" height="{r.h:.1f}"/>'
                           f'<rect x="{r.x:.1f}" y="{r.y:.1f}" width="{r.w:.1f}" height="14" fill="url(#lipidTop)"/>'
                           f'<rect x="{r.x:.1f}" y="{r.y + r.h - 14:.1f}" width="{r.w:.1f}" height="14" fill="url(#lipidBot)"/></g>')
            elif r.role == "iface":
                out.append(f'<line class="ifaceline" x1="{r.x + 20:.1f}" x2="{r.x + r.w - 20:.1f}" y1="{r.y + r.h / 2:.1f}" y2="{r.y + r.h / 2:.1f}"/>')
            else:
                out.append(f'<g class="band {r.role}"><rect class="bg" x="{r.x + 10:.1f}" y="{r.y:.1f}" width="{r.w - 20:.1f}" height="{r.h:.1f}" rx="10"/></g>')
        for cb in m.cell_boxes:
            out.append(f'<rect class="cellline" x="{cb["x"]:.1f}" y="{cb["y"]:.1f}" width="{cb["w"]:.1f}" height="{cb["h"]:.1f}" rx="34"/>')
            out.append(f'<text class="celltitle" x="{cb["x"] + 34:.1f}" y="{cb["y"] + 30:.1f}">{escape("cell \u00b7 " + cb["name"] if cb["name"] != "cell" else "cell")}</text>')
        for r in m.regions:
            if r.kind == "iface":
                continue
            lab = r.label
            if r.role not in ("organelle", "membrane") and lab == "cell" and m.cell_boxes and all(cb["name"] == "cell" for cb in m.cell_boxes) and not r.note:
                continue  # the cell outline already says "cell": no second, identical heading inside it
            if r.note:
                lab = f"{lab} · {r.note}"  # OQ-60: this box's place is a default / the pathway's
            out.append(f'<text class="rlabel {r.role}" x="{r.x + 16:.1f}" y="{r.y + (17 if r.role not in ("organelle", "membrane") else 21 if r.role == "organelle" else 31):.1f}">{escape(lab)}</text>')
            if r.sub and r.role in ("extra",):
                pass
        for r in m.regions:
            if r.kind == "iface" and r.label:
                out.append(f'<text class="rlabel ifacelbl" x="{iface_label_x(r, nodes):.1f}" y="{r.y + r.h / 2 - 5:.1f}">{escape(r.label)}</text>')
    else:
        ch = getattr(m, "chain", [])
        for k, sy in enumerate(lay["spine_rows"] if ch else []):
            out.append(f'<rect class="spine" x="0" y="{sy - lay["rowh"] / 2:.1f}" width="{W:.1f}" height="{lay["rowh"]:.1f}"/>')
            if k == 0:
                out.append(f'<text class="spinelbl" x="10" y="{sy - lay["rowh"] / 2 + 14:.1f}">{m.chain_name}</text>')
        if lay.get("main_comp"):  # named once here instead of under every molecule
            mn = m.comps[m.main_comp].get("note", "") if m.main_comp in m.comps else ""
            out.append(f'<text class="spinecomp" x="10" y="20">all in {escape(lay["main_comp"])}{escape(" (" + mn + ")" if mn else "")} unless labelled</text>')
    # edges
    out.append('<g class="edges">')
    placed_tags = []
    # OQ-76: the place caption beside a transporter's box takes the free room to the next box or the canvas edge: shortened to fit (the "(inferred)"
    # stays), left out when that leaves fewer than three letters. The transporter's hover text carries the whole place.
    for n in nodes:
        n.chip_txt = ""
        if getattr(n, "chip_up", None):
            x0, lim = n.x + n.w / 2 + 5, W - 4
            for o in nodes:
                r = o.rect()
                if o is not n and r[0] >= n.x and r[1] < n.y + 4 and r[3] > n.y - 8:
                    lim = min(lim, r[0] - 4)
            sfx, t = getattr(n, "chip_sfx", ""), n.chip_up
            if x0 + tw(t + sfx, True) <= lim:
                n.chip_txt = t + sfx
            else:
                while t and x0 + tw(t + chr(8230) + sfx, True) > lim:
                    t = t[:-1].rstrip()
                n.chip_txt = t + chr(8230) + sfx if len(t) >= 3 else ""
    # OQ-76: the boxes (a chip caption sits inside its box) and the place captions beside a box: a "same as" tag must not hide under one
    tag_obst = [r for n in nodes for r in [n.rect()] + ([(n.x + n.w / 2 + 5, n.y - 8, n.x + n.w / 2 + 5 + tw(n.chip_txt, True), n.y + 4)] if n.chip_txt else [])]
    for e in m.edges:
        if not e.pts or len(e.pts) < 2:
            continue
        cls = (f"e {e.kind}" + (" wh" if e.withheld else "") + (" nb" if getattr(e, "nb", False) else "") + (" pair" if getattr(e, "pairleg", False) else "")
               + (" dbadd" if e.dbadd else "") + (f" prov-{e.prov}" if e.prov else "") + (" alt" if getattr(e, "altg", False) else ""))
        mk = ""
        if e.kind == "prod" and e.nofwd:
            mk = ""  # a step stated backward ("<") has its arrowhead at the substrate end only
        elif e.kind in ("prod", "xout"):
            mk = ' marker-end="url(#arr)"'
        elif e.kind == "sub" and e.rev:
            mk = ' marker-start="url(#arrs)"'
        elif e.kind == "act":
            mk = ' marker-end="url(#act)"'
        elif e.kind == "inh":
            mk = ' marker-end="url(#inh)"'
        elif e.kind in ("cat", "enz"):
            mk = ' marker-end="url(#cat)"'
        elif e.kind == "assoc" and getattr(e, "directed", False):
            cls += " dir"
            mk = ' marker-end="url(#arrd)"'
        elif e.kind == "assoc":
            mk = ' marker-end="url(#dot)" marker-start="url(#dot)"'
        tip = f"<title>{escape(e.tip)}</title>" if e.tip else ""
        if e.kind in PROC_KINDS:
            jn, mol = (e.b, e.a) if e.b.kind == "junction" else (e.a, e.b)
            da = f' data-p="{escape(jn.label)}" data-ek="{e.kind}" data-e="{mol.et}:{mol.ent}"'
            if e.coef:
                da += f' data-coef="{_cf(e.coef)}"' + (f' data-coef-src="{e.coef_src}"' if e.coef_src else "")
            if e.added or e.dbadd:
                da += f' data-add="{escape((e.added or {}).get("source") or "db")}"'
            if e.prov:
                da += f' data-prov="{e.prov}"'
            if getattr(e, "altg", False):
                da += ' data-alt="1"'
        elif getattr(e, "onstep", False):  # OQ-13: a regulator stated on a step (rxn_N.mK); data-eb names the step it acts on
            da = f' data-ik="{escape(" ".join(e.keys))}" data-ea="{e.a.et}:{e.a.ent}" data-eb="step:{escape(e.b.label)}"'
        else:
            da = f' data-ik="{escape(getattr(e, "key", ""))}" data-ea="{e.a.et}:{e.a.ent}" data-eb="{e.b.et}:{e.b.ent}"'
        if e.poss:
            da += ' stroke-dasharray="6 4" data-poss="1"'
        out.append(f'<path class="{cls}"{da} d="{path_d(e.pts)}"{mk}>{tip}</path>')
        if e.badge:
            bx, by_, bw = getattr(e, "badge_at", None) or badge_pos(e)
            if not getattr(e, "badge_at", None):  # OQ-76: a "same as" tag over another tag moves to the nearest spot clear of the other tags and of every line
                bx, by_ = _clear_tag(bx, by_, bw, placed_tags, [x.pts for x in m.edges if x.pts and len(x.pts) > 1], e.pts, tag_obst)
            placed_tags.append((bx - bw / 2, by_ - 8, bx + bw / 2, by_ + 8))
            mid = (bx, by_)
            out.append(f'<g class="badge"><rect x="{mid[0] - bw / 2:.1f}" y="{mid[1] - 8:.1f}" width="{bw:.1f}" height="16" rx="8"/><text x="{mid[0]:.1f}" y="{mid[1] + 3.5:.1f}" text-anchor="middle">{escape(e.badge)}</text></g>')
        if e.cpill:  # OQ-60: a coefficient ("×2") or "or" (alternative enzymes), drawn on the line next to the molecule
            ptxt, pcls = e.cpill
            px_, py_ = pill_at(e)
            pw_ = tw(ptxt, True) + 8
            out.append(f'<g class="cpill {pcls}" data-pc="{pcls}" data-p="{escape(e.b.label if e.a.kind != "junction" else e.a.label)}" data-e="{(e.a if e.a.kind != "junction" else e.b).et}:{(e.a if e.a.kind != "junction" else e.b).ent}">'
                       f'<rect x="{px_ - pw_ / 2:.1f}" y="{py_ - 7:.1f}" width="{pw_:.1f}" height="14" rx="7"/>'
                       f'<text x="{px_:.1f}" y="{py_ + 3.5:.1f}" text-anchor="middle">{escape(ptxt)}</text></g>')
    out.append("</g>")
    out.append(hops_svg(m, lay))
    # nodes
    place_captions(nodes, m.edges, W)
    out.append('<g class="nodes">')
    for n in nodes:
        out.append(f'<g class="nbwrap">{node_svg(n, style, m)}</g>' if getattr(n, "nb", False) else node_svg(n, style, m))
    out.append("</g>")
    out.append(legend_svg(m, lay))
    out.append("</g>")
    return "\n".join(out)


PROC_KINDS = ("sub", "prod", "xin", "xout", "cat")
HOP = 5


def _bg_at(m, lay, x, y):
    """CSS class of the background under (x, y), so a line bridge's gap is painted in the colour it sits on."""
    if lay["kind"] == "bands":
        for b in m.bands:
            if b["y"] <= y <= b["y"] + b["h"]:
                return f'g-{b["role"]} ' + membrane_type(" ".join(n for L in b["lanes"] for n in L.names))
        return ""
    if lay["kind"] == "spine":
        return "g-spine" if any(abs(y - sy) <= lay["rowh"] / 2 for sy in lay["spine_rows"]) else ""
    best = None
    for r in m.regions:
        if r.role != "iface" and r.x <= x <= r.x + r.w and r.y <= y <= r.y + r.h and (best is None or r.w * r.h < best.w * best.h):
            best = r
    if best is not None:
        return f"g-{best.role} " + (membrane_type(best.label) if best.role in ("organelle", "membrane") else "")
    return "g-cell" if any(c["x"] <= x <= c["x"] + c["w"] and c["y"] <= y <= c["y"] + c["h"] for c in m.cell_boxes) else ""


def hops_svg(m, lay):
    """'Speed bumps': where a horizontal line still crosses a vertical one, the horizontal line bridges over it.
    Drawn as an overlay; the edge paths (and every metric read from them) are unchanged."""
    H, V = [], []
    for e in m.edges:
        for (x0, y0), (x1, y1) in zip(e.pts or [], (e.pts or [])[1:]):
            if abs(y0 - y1) < 0.5 and abs(x0 - x1) > 0.5:
                H.append((min(x0, x1), max(x0, x1), y0, e))
            elif abs(x0 - x1) < 0.5 and abs(y0 - y1) > 0.5:
                V.append((min(y0, y1), max(y0, y1), x0, e))
    def tips(e):  # where the arrowheads of a line are
        pts = e.pts
        return ([pts[-1]] if (e.kind in ARROW_END or e.kind == "cat") and not getattr(e, "nofwd", False) else []) + ([pts[0]] if e.kind == "sub" and e.rev else [])

    heads = [t for e in m.edges if e.pts for t in tips(e)]
    out = []
    for hx0, hx1, hy, he in H:
        for vy0, vy1, vx, ve in V:
            # VIS-38: no bridge within 22 px of any arrowhead (it would sit on the arrow): a plain crossing there
            if he is not ve and hx0 + HOP + 1 < vx < hx1 - HOP - 1 and vy0 + HOP < hy < vy1 - HOP and not any(math.dist((vx, hy), t) < 22 for t in heads):
                bg = _bg_at(m, lay, vx, hy)
                out.append(f'<path class="hopgap {bg}" d="M{vx - HOP - 1:.1f},{hy:.1f} L{vx + HOP + 1:.1f},{hy:.1f}"/>'
                           f'<path class="hopv k-{ve.kind}" d="M{vx:.1f},{hy - 4:.1f} L{vx:.1f},{hy + 4:.1f}"/>'
                           f'<path class="hop k-{he.kind}" d="M{vx - HOP:.1f},{hy:.1f} A{HOP},{HOP} 0 0 1 {vx + HOP:.1f},{hy:.1f}"/>')
    return '<g class="hops">' + "".join(out) + "</g>"

# membrane / compartment type -> CSS class (colour); DOUBLE = envelopes of two membranes. Nucleus words only: the
# bacterial nucleoid and the nucleolus have no membrane.
MTYPES = (("mt-er", ("endoplasmic", "reticulum", " er ", "sarcoplasmic")), ("mt-golgi", ("golgi",)),
          ("mt-mito", ("mitochond",)), ("mt-nuc", ("nucleus", "nuclear", "nucleoplasm")), ("mt-plastid", ("chloroplast", "plastid", "thylakoid", "stroma")),
          ("mt-vac", ("vacuol", "tonoplast")), ("mt-lyso", ("lysosom", "endosom")), ("mt-perox", ("peroxisom", "glyoxysom")),
          ("mt-outer", ("outer membrane",)), ("mt-plasma", ("plasma membrane", "cell membrane", "apical", "basolateral")))
DOUBLE = ("mt-mito", "mt-nuc", "mt-plastid")


def membrane_type(names):
    n = " " + re.sub(r"[^a-z]+", " ", (names or "").lower()) + " "
    if "thylakoid" in n:  # the thylakoid is a single membrane inside the plastid
        return "mt-plastid1"
    return next((c for c, keys in MTYPES if any(k in n for k in keys)), "")


def cross_caption(m, j):
    """I9: spine style draws no compartments, so a transport says which two it joins."""
    seen = []
    for el, a, b in j.pairs:
        t = (m.comps[a]["name"], m.comps[b]["name"])
        if t not in seen:
            seen.append(t)
    if not seen:
        return ""
    a, b = seen[0]
    cut = lambda x: x if len(x) <= 18 else x[:17] + "\u2026"
    return f"{cut(a)} \u2192 {cut(b)}" + (f" +{len(seen) - 1}" if len(seen) > 1 else "")


ROLE_LABEL = {}


NOID_WHAT = {"compound": "no ChEBI id in the data", "protein": "no UniProt id in the data", "protein_complex": "no UniProt id in the data"}


def node_svg(n, style, m=None):
    x, y, w, h = n.x, n.y, n.w, n.h
    chip = getattr(n, "chip", None)
    cap = getattr(n, "cap", "")  # slim job 257: a last small line inside the shape
    body_h = h - (14 if chip else 0)
    by = y - h / 2
    if n.kind == "junction":
        cls = "jn " + n.jkind + (f" prov-{n.prov}" if n.prov else "")
        merged = getattr(n, "merged", None) or [n.proc]
        keys = " ".join(r["key"] for r in merged)
        tipt = getattr(n, "tip", "")
        if n.jkind == "reaction" and len(merged) > 1:
            names = list(dict.fromkeys(z.label for z in n.enz))
            tipt += f"  |  {len(merged)} identical steps in the data ({', '.join(n.mtags)}); enzymes: " + (", ".join(names) or "none stated")
        elif n.jkind == "transport" and len(merged) > 1:
            ents = getattr(m, "_ent", {})
            names = list(dict.fromkeys(ents[(e[0], e[1])]["name"] for e in n.trn_ents if (e[0], e[1]) in ents))
            tipt += f"  |  {len(merged)} identical transports in the data ({', '.join(n.mtags)}); transporters: " + (", ".join(names) or "none stated")
        cinfo = getattr(n, "cinfo", None) or {}
        if getattr(n, "nocomp", False):
            tipt += "  |  not completed: " + (cinfo.get("reason") or "no database reaction found; the paper's participants are all that is drawn")
        if n.jkind == "reaction" and getattr(n, "dir", ">") == "<>":
            tipt += "  |  both ways, not stated by the paper" if getattr(n, "dq", False) else "  |  both ways, stated by the paper"
        pbn = getattr(n, "pbnote", "")
        tip = f"<title>{escape(tipt)}</title>"
        da = f' data-p="{escape(n.label)}" data-k="{escape(keys)}"'
        if n.jkind == "reaction":
            if getattr(n, "dir", ">") != ">":  # absent = forward: a drawing of data that states nothing is byte for byte what it was
                da += f' data-dir="{escape(n.dir)}"'
            if getattr(n, "dq", False):
                da += ' data-dq="1"'  # two-way without its quote (the legend has its own line)
            if getattr(n, "nocomp", False):
                da += ' data-nc="1"'
            if getattr(n, "mism", None):
                da += f' data-mism="{len(n.mism)}"'
        if pbn:  # a step, or a transport with an end, whose place is the pathway's or not stated
            da += f' data-pb="{escape(getattr(n, "pbs", [""])[0])}"'
            tipt += "  |  place: " + ((getattr(n, "pwhy", "") or "not stated by the paper") if n.pbs[0] == "not_stated" else "from " + (n.merged[0].get("place_from") or "the pathway")) + (" (an end of the transport)" if n.jkind == "transport" else "")
            tip = f"<title>{escape(tipt)}</title>"
        if n.prov:
            da += f' data-prov="{n.prov}"'
        if n.jkind == "transport" and m is not None and n.comp in m.comps and m.comps[n.comp]["role"] == "membrane":
            da += f' data-mem="{escape(m.comps[n.comp]["name"])}"'  # the membrane it is drawn in (selfcheck: named for an end)
        if n.jkind == "transport":
            s = f'<g class="{cls}"{da}>{tip}<rect x="{x - w / 2:.1f}" y="{y - h / 2:.1f}" width="{w:.1f}" height="{h:.1f}" rx="10"/>' \
                f'<rect class="inner" x="{x - w / 2 + 3:.1f}" y="{y - h / 2 + 3:.1f}" width="{w - 6:.1f}" height="{h - 6:.1f}" rx="7"/>'
        else:
            s = f'<g class="{cls}"{da}>{tip}<rect x="{x - w / 2:.1f}" y="{y - h / 2:.1f}" width="{w:.1f}" height="{h:.1f}" rx="10"/>'
        s += f'<text x="{x:.1f}" y="{y + 3.6:.1f}" text-anchor="middle">{escape(n.label)}</text>'
        cdx, cdy = getattr(n, "capo", (0, 0))
        py = y + h / 2 + 1 + cdy
        if getattr(n, "nocomp", False):  # OQ-60: honest gap: no database reaction completed this step
            s += (f'<g class="nocomp"><circle cx="{x + w / 2:.1f}" cy="{y - h / 2:.1f}" r="5"/>'
                  f'<path d="M{x + w / 2 - 3:.1f},{y - h / 2:.1f} L{x + w / 2 + 3:.1f},{y - h / 2:.1f}"/></g>')
        for bt, bc in ((n.merge_note, " merged"), (n.note, ""), *((t, " pbnote") for t in pbn.split("\n"))):
            if bt:
                s += f'<g class="badge{bc}"><rect x="{x - w / 2 + cdx:.1f}" y="{py:.1f}" width="{tw(bt, True) + 10:.1f}" height="14" rx="7"/>' \
                     f'<text x="{x - w / 2 + cdx + 5:.1f}" y="{py + 10.5:.1f}">{escape(bt)}</text></g>'
                py += 15
        cross = getattr(n, "cross", "")
        if cross:
            s += f'<text class="xcap" x="{x + cdx:.1f}" y="{py + 9:.1f}" text-anchor="middle">{escape(cross)}</text>'
        return s + "</g>"
    pvt = {"inferred": "inferred: the paper does not state it", "default": "default: the paper does not state it",
           "db": "from a database: the paper does not state it"}.get(n.prov, "") if n.prov else ""
    tip = f"<title>{escape(n.full)}{(' [' + n.cls + ']') if n.cls else ''}{chr(10) + pvt if pvt else ''}</title>"
    cx0 = y - h / 2 + (body_h - (CAP_H if cap else 0)) / 2
    shape = ""
    if n.kind == "compound":
        cl = ("n compound" + (" small" if n.cls in ("ion", "cofactor") or n.fam else "") + (" cur" if getattr(n, "cur", False) else "")
              + (" side" if n.side else ""))
        shape = f'<rect x="{x - w / 2:.1f}" y="{by:.1f}" width="{w:.1f}" height="{body_h:.1f}" rx="{min(body_h / 2, 14) if cap else body_h / 2:.1f}"/>'
    elif n.kind == "protein":
        cl = "n protein"
        shape = f'<rect x="{x - w / 2:.1f}" y="{by:.1f}" width="{w:.1f}" height="{body_h:.1f}" rx="3"/>'
    elif n.kind == "complex":
        cl = "n complex"
        k = min(12, body_h / 2)
        x0, x1, y0, y1 = x - w / 2, x + w / 2, by, by + body_h
        pts = f"{x0 + k:.1f},{y0:.1f} {x1 - k:.1f},{y0:.1f} {x1:.1f},{(y0 + y1) / 2:.1f} {x1 - k:.1f},{y1:.1f} {x0 + k:.1f},{y1:.1f} {x0:.1f},{(y0 + y1) / 2:.1f}"
        shape = f'<polygon points="{pts}"/>'
    else:
        cl = "n nucleic"
        k = 10
        x0, x1, y0, y1 = x - w / 2, x + w / 2, by, by + body_h
        pts = f"{x0 + k:.1f},{y0:.1f} {x1:.1f},{y0:.1f} {x1 - k:.1f},{y1:.1f} {x0:.1f},{y1:.1f}"
        shape = f'<polygon points="{pts}"/>'
    cname = getattr(n, "stated", None) or (m.comps[n.comp]["name"] if (m is not None and n.comp in m.comps) else "")
    # OQ-60: the marks (one family): a database-added molecule wears a rose outline and a "+", an actor the paper does not state a "?"
    marks = [("+", "dbadd")] if n.dbadd else []
    if n.prov:
        marks.append(("?", "inf"))
    if n.noid:  # OQ-F5: a molecule or protein with no database id (grey disc "!", not the rose family: it is not about where the part came from)
        marks.append(("!", "noid"))
    mk = "".join(f" {c}" for _, c in marks) + (f" prov-{n.prov}" if n.prov else "")
    da = (f' data-add="{escape(n.dbadd.get("source") or "db")}"' if n.dbadd else "") + (f' data-prov="{n.prov}"' if n.prov else "") + (' data-noid="1"' if n.noid else "")
    s = f'<g class="{cl}{mk}" data-ent="{n.et}:{n.ent}" data-comp="{escape(cname)}" data-p="{n.pids}"{da}>{tip}{shape}'
    lh = 12 if n.side else 14
    ly = cx0 - (len(n.lines) - 1) * lh / 2 + 4
    for i, l in enumerate(n.lines):
        s += f'<text x="{x:.1f}" y="{ly + i * lh:.1f}" text-anchor="middle">{escape(l)}</text>'
    if cap:
        s += f'<text class="chip" x="{x:.1f}" y="{by + body_h - 5:.1f}" text-anchor="middle">{escape(cap)}</text>'
    for k, (ch, c) in enumerate(marks):  # small discs on the top-right corner, after the shape and the text
        hov = "<title>no database id: %s</title>" % NOID_WHAT.get(n.et, "no database id in the data") if c == "noid" else ""
        s += (f'<g class="mark {c}">{hov}<circle cx="{x + w / 2 - 2 - 11 * k:.1f}" cy="{by + 1:.1f}" r="5"/>'
              f'<text x="{x + w / 2 - 2 - 11 * k:.1f}" y="{by + 4.2:.1f}" text-anchor="middle">{ch}</text></g>')
    if chip:
        s += f'<text class="chip" x="{x:.1f}" y="{y + h / 2 - 2:.1f}" text-anchor="middle">{escape(chip if tw(chip, True) < w + 20 else chip[:int(w / 5)] + chr(8230))}</text>'
    if getattr(n, "chip_txt", None):  # OQ-76: beside the box (right, vertically centred), outside the layout; draw_view fitted the text
        s += f'<text class="chip" x="{x + w / 2 + 5:.1f}" y="{y + 3.5:.1f}">{escape(n.chip_txt)}</text>'
    return s + "</g>"


DEFS = """<defs>
<marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path class="mk-fill" d="M0,0 L10,5 L0,10 z"/></marker>
<marker id="arrs" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path class="mk-fill" d="M0,0 L10,5 L0,10 z"/></marker>
<marker id="act" viewBox="0 0 12 12" refX="11" refY="6" markerWidth="10" markerHeight="10" orient="auto"><path class="mk-act" d="M1,1.5 L11,6 L1,10.5 z"/></marker>
<marker id="inh" viewBox="0 0 12 12" refX="8" refY="6" markerWidth="10" markerHeight="10" orient="auto"><path class="mk-inh" d="M8,0.5 L8,11.5"/></marker>
<marker id="cat" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="7" markerHeight="7" orient="auto"><circle class="mk-cat" cx="5" cy="5" r="3.2"/></marker>
<marker id="arrd" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto"><path class="mk-dir" d="M0,0 L10,5 L0,10 z"/></marker>
<marker id="dot" viewBox="0 0 8 8" refX="4" refY="4" markerWidth="5" markerHeight="5"><circle class="mk-dot" cx="4" cy="4" r="3"/></marker>
<pattern id="lipidTop" width="12" height="14" patternUnits="userSpaceOnUse"><circle class="lipid-h" cx="6" cy="4" r="3"/><path class="lipid-t" d="M4.6,7 L4.6,13 M7.4,7 L7.4,13"/></pattern>
<pattern id="lipidBot" width="12" height="14" patternUnits="userSpaceOnUse"><circle class="lipid-h" cx="6" cy="10" r="3"/><path class="lipid-t" d="M4.6,1 L4.6,7 M7.4,1 L7.4,7"/></pattern>
</defs>"""


# --------------------------------------------------------------------------- checks + stats
def node_overlaps(m):
    ns = list(m.nodes.values())
    ov = 0
    for i in range(len(ns)):
        a = ns[i].rect()
        for j in range(i + 1, len(ns)):
            b = ns[j].rect()
            if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                ov += 1
    return ov


def metrics(ir):
    """Numbers used by the auto-pick rule, from the data alone."""
    P = ir["processes"]
    m = build(ir)
    used = {n.comp for n in m.nodes.values() if n.kind != "junction"} | {ck for p in m.procs if p["kind"] == "transport" for _, a, b in p["node"].pairs for ck in (a, b)}
    placed = [ck for ck in used if m.comps[ck]["role"] != "auto"]
    # longest chain of processes (substrate -> product links), data only
    prods = defaultdict(list)
    for e in m.edges:
        pass
    J = [n for n in m.nodes.values() if n.kind == "junction"]
    out_ = defaultdict(list)
    for e in m.edges:
        if e.kind in ("prod", "xout"):
            out_[e.a.id].append(e.b)
    nxt = defaultdict(set)
    ins = defaultdict(list)
    for e in m.edges:
        if e.kind in ("sub", "xin"):
            ins[e.a.id].append(e.b.id)
    for j in J:
        for p in out_[j.id]:
            for k in ins[p.id]:
                nxt[j.id].add(k)
    memo = {}

    def lp(j, stack=()):
        if j in memo:
            return memo[j]
        if j in stack:
            return 1
        b = 1
        for k in nxt[j]:
            b = max(b, 1 + lp(k, stack + (j,)))
        memo[j] = b
        return b

    chain = max([lp(j.id) for j in J], default=0)
    reg = sum(1 for e in m.edges if e.kind in ("act", "inh"))
    n_ent = sum(1 for n in m.nodes.values() if n.kind != "junction")
    return dict(n_transport=len(P.get("transports", [])), n_reaction=len(P.get("reactions", [])),
                n_interaction=len(P.get("interactions", [])), n_regulation=reg, n_compartments=len(placed),
                chain=chain, n_nodes=n_ent)


def pick_style(k):
    """Auto-pick rule: computed from counts only."""
    if k["chain"] >= 4 and k["n_compartments"] <= 3:
        return "spine", f"longest substrate\u2192product chain is {k['chain']} steps in only {k['n_compartments']} compartment(s): one main chain carries the story"
    if k["n_compartments"] >= 3 and k["n_transport"] >= 1 and k["n_nodes"] <= 30:
        return "cell", f"{k['n_compartments']} compartments and {k['n_transport']} transport(s) with {k['n_nodes']} molecule drawings: small enough that a drawn cell stays readable"
    return "bands", f"{k['n_compartments']} compartments, {k['n_nodes']} molecule drawings, chain of {k['chain']}: too large or too flat for a cell drawing, so bands keep compartments legible"


REG_KINDS = ("act", "inh", "assoc", "enz")
# D-OQ3. The rule the code applies, in one sentence: regulation is drawn by default when the number of links the toggle hides (every
# REG_KINDS link: activation, inhibition, binds / acts on, enzyme interaction, and every reaction modifier, whatever its role) is
# REG_DEFAULT_MAX or fewer, and hidden behind the toggle above that. (D-OQ3's text counts only activation and inhibition; see OQ-13 RESULT.)
REG_DEFAULT_MAX = 12


def hide_regulation(m):
    """I1: move regulation/binding links, and molecules that exist only for them, out of the default view.
    Nothing is deleted from the data: the keys and counts are returned so the page can say what is hidden."""
    hid_e = [e for e in m.edges if e.kind in REG_KINDS]
    m.edges = [e for e in m.edges if e.kind not in REG_KINDS]
    used = {id(x) for e in m.edges for x in (e.a, e.b)}
    reg_nodes = {id(x) for e in hid_e for x in (e.a, e.b)}
    hid_n = [n for n in m.nodes.values() if n.kind != "junction" and id(n) not in used and id(n) in reg_nodes]
    for n in hid_n:
        del m.nodes[n.id]
        m.comps[n.comp]["nodes"].remove(n)
    shown = {(n.et, n.ent) for n in m.nodes.values() if n.kind != "junction"}
    only = {(n.et, n.ent) for n in hid_n} - shown
    ks = lambda e: getattr(e, "keys", None) or [e.key]  # noqa: E731  a line drawn for identical copies of a step carries every copy's key
    keys = [k for e in hid_e for k in ks(e)]
    return dict(edges=len(keys), keys=keys, nodes=len(hid_n), molecules=len(only),  # "edges" = links the data states
                act=sum(len(ks(e)) for e in hid_e if e.kind == "act"), inh=sum(len(ks(e)) for e in hid_e if e.kind == "inh"),
                other=sum(len(ks(e)) for e in hid_e if e.kind in ("assoc", "enz")),
                steps=sum(len(ks(e)) for e in hid_e if getattr(e, "onstep", False)),  # OQ-13: stated on a step (a reaction modifier), not an interaction
                exported=sum(not e.withheld and not getattr(e, "onstep", False) for e in hid_e), withheld=sum(e.withheld for e in hid_e))


# ---------------------------------------------------------------- legend (I4) and regulation toggle (I1)
LEG_ROW = 24
SYM_W = 32

TOGGLE_JS = ("var s=this.ownerSVGElement,f=s.classList.toggle('show-reg'),d=s.getAttribute(f?'data-full':'data-core').split(' ');"
             "s.setAttribute('viewBox','0 0 '+d[0]+' '+d[1]);s.setAttribute('width',d[0]);s.setAttribute('height',d[1])")
TOGGLE_KEY_JS = "if(event.key==='Enter'||event.key===' '){event.preventDefault();this.dispatchEvent(new MouseEvent('click'))}"
HOVER_JS = ("var s=this,j=event.target.closest('.nodes .jn');s.querySelectorAll('.on').forEach(function(e){e.classList.remove('on')});"
            "s.classList.toggle('hl',!!j);if(j){s.querySelectorAll('[data-p~='+j.dataset.p+']').forEach(function(e){e.classList.add('on')})}")


def _sym(kind, x, y):
    """Small legend drawing, left edge x, vertical centre y."""
    if kind == "compound":
        return f'<g class="n compound"><rect x="{x}" y="{y - 7}" width="26" height="14" rx="7"/></g>'
    if kind == "small":
        return f'<g class="n compound small"><rect x="{x + 3}" y="{y - 6}" width="20" height="12" rx="6"/></g>'
    if kind == "cur":
        return f'<g class="n compound small cur"><rect x="{x}" y="{y - 7}" width="26" height="14" rx="7"/></g>'
    if kind == "pair":
        return (f'<path class="e prod" d="M{x + 3},{y + 6} V{y - 1} Q{x + 3},{y - 5} {x + 8},{y - 5} H{x + SYM_W - 13} '
                f'Q{x + SYM_W - 8},{y - 5} {x + SYM_W - 8},{y - 1} V{y + 4}" marker-end="url(#arr)"/>')
    if kind == "protein":
        return f'<g class="n protein"><rect x="{x}" y="{y - 7}" width="26" height="14" rx="3"/></g>'
    if kind == "complex":
        return f'<g class="n complex"><polygon points="{x + 6},{y - 7} {x + 20},{y - 7} {x + 26},{y} {x + 20},{y + 7} {x + 6},{y + 7} {x},{y}"/></g>'
    if kind == "nucleic":
        return f'<g class="n nucleic"><polygon points="{x + 5},{y - 7} {x + 26},{y - 7} {x + 21},{y + 7} {x},{y + 7}"/></g>'
    if kind == "reaction":
        return f'<g class="jn reaction"><rect x="{x}" y="{y - 8}" width="28" height="16" rx="8"/><text x="{x + 14}" y="{y + 3.6}" text-anchor="middle">R#</text></g>'
    if kind == "transport":
        return (f'<g class="jn transport"><rect x="{x}" y="{y - 8}" width="28" height="16" rx="8"/><rect class="inner" x="{x + 3}" y="{y - 5}" '
                f'width="22" height="10" rx="5"/><text x="{x + 14}" y="{y + 3.6}" text-anchor="middle">T#</text></g>')
    if kind == "merged":
        return f'<g class="badge"><rect x="{x}" y="{y - 7}" width="30" height="14" rx="7"/><text x="{x + 15}" y="{y + 3.5}" text-anchor="middle">×N</text></g>'
    if kind == "same":
        return f'<g class="badge"><rect x="{x}" y="{y - 7}" width="30" height="14" rx="7"/><text x="{x + 15}" y="{y + 3.5}" text-anchor="middle">same</text></g>'
    if kind == "xcap":
        return f'<text class="xcap" x="{x + 14}" y="{y + 3.5}" text-anchor="middle">a → b</text>'
    if kind == "dbadd":
        return (f'<g class="n compound dbadd"><rect x="{x}" y="{y - 7}" width="26" height="14" rx="7"/></g>'
                f'<g class="mark dbadd"><circle cx="{x + 24}" cy="{y - 6}" r="5"/><text x="{x + 24}" y="{y - 2.8}" text-anchor="middle">+</text></g>')
    if kind == "inf":
        return (f'<g class="n protein inf"><rect x="{x}" y="{y - 7}" width="26" height="14" rx="3"/></g>'
                f'<g class="mark inf"><circle cx="{x + 24}" cy="{y - 6}" r="5"/><text x="{x + 24}" y="{y - 2.8}" text-anchor="middle">?</text></g>')
    if kind == "noid":
        return (f'<g class="n compound noidsym"><rect x="{x}" y="{y - 7}" width="26" height="14" rx="7"/></g>'
                f'<g class="mark noid"><circle cx="{x + 24}" cy="{y - 6}" r="5"/><text x="{x + 24}" y="{y - 2.8}" text-anchor="middle">!</text></g>')
    if kind == "xinf":
        return (f'<g class="jn transport prov-inferred"><rect x="{x}" y="{y - 8}" width="28" height="16" rx="8"/><rect class="inner" x="{x + 3}" y="{y - 5}" '
                f'width="22" height="10" rx="5"/><text x="{x + 14}" y="{y + 3.6}" text-anchor="middle">T#</text></g>')
    if kind == "nocomp":
        return (f'<g class="jn reaction"><rect x="{x}" y="{y - 8}" width="28" height="16" rx="8"/><text x="{x + 14}" y="{y + 3.6}" text-anchor="middle">R#</text></g>'
                f'<g class="nocomp"><circle cx="{x + 28}" cy="{y - 8}" r="5"/><path d="M{x + 25},{y - 8} L{x + 31},{y - 8}"/></g>')
    if kind in ("rev", "revu", "back"):
        return (f'<path class="e prod" d="M{x},{y} h{SYM_W - 4}" marker-start="url(#arrs)"' + (' marker-end="url(#arr)"' if kind != "back" else "") + "/>")
    if kind in ("coef", "alt"):
        t = "2×" if kind == "coef" else "or"
        return f'<g class="cpill {kind}"><rect x="{x + 3}" y="{y - 7}" width="26" height="14" rx="7"/><text x="{x + 16}" y="{y + 3.5}" text-anchor="middle">{t}</text></g>'
    if kind == "pb":
        return f'<g class="badge pbnote"><rect x="{x}" y="{y - 7}" width="30" height="14" rx="7"/><text x="{x + 15}" y="{y + 3.5}" text-anchor="middle">place</text></g>'
    cls, mk, extra = {
        "flow": ("e prod", "arr", ""), "cat": ("e cat", "cat", ""), "act": ("e act", "act", ""), "inh": ("e inh", "inh", ""),
        "poss": ("e prod", "arr", ' stroke-dasharray="6 4"'), "assoc": ("e assoc", "dot", ""), "dir": ("e assoc dir", "arrd", ""), "wh": ("e assoc wh", "", ""),
        "nb": ("e prod nb", "arr", ""),
    }[kind]
    mm = f' marker-end="url(#{mk})"' + (' marker-start="url(#dot)"' if mk == "dot" else "") if mk else ""
    return f'<path class="{cls}" d="M{x},{y} h{SYM_W - 4}"{mm}{extra}/>'


def mnp_lines(items, width, cap=3):
    """OQ-60: the note under the legend for what the paper names and gives no step (`mentioned_not_placed`): (lines, full text), or None.
    A transporter the paper implicates has its own wording. These are never drawn as nodes."""
    groups = {"other": [], "transporter": []}
    for x in items:
        g = groups["transporter" if (x.get("role") or "") == "transporter" else "other"]
        if x["name"] not in g:
            g.append(x["name"])
    paras = [p for p in (("named by the paper, not assigned to a step: " + ", ".join(groups["other"])) if groups["other"] else "",
                         ("implicated transporters: " + ", ".join(groups["transporter"])) if groups["transporter"] else "") if p]
    if not paras:
        return None
    lines = []
    for p in paras:
        cur = ""
        for w in p.split(" "):
            if cur and tw(cur + " " + w, True) > width:
                lines.append(cur)
                cur = w
            else:
                cur = (cur + " " + w) if cur else w
        lines.append(cur)
    if len(lines) > cap:
        lines = lines[:cap]
        lines[-1] = lines[-1].rstrip(", ") + " … (the full list is in the hover text)"
    return lines, "\n".join(paras)


def legend_plan(m, lay):
    """Work out the legend rows for canvas width lay['W'] and extend lay['H'] by their height (rows wrap on narrow canvases)."""
    W = lay["W"]
    kinds = {n.kind for n in m.nodes.values()}
    jk = {n.jkind for n in m.nodes.values() if n.kind == "junction"}
    ek = {e.kind for e in m.edges}
    items = []
    if "compound" in kinds:
        items.append(("compound", "molecule"))
    if any(n.kind == "compound" and n.cls in ("ion", "cofactor") for n in m.nodes.values()):
        items.append(("small", "small white = ion or cofactor"))
    if any(getattr(n, "cap", "") for n in m.nodes.values()):
        items.append(("compound", "also at R#, T# = drawn again at these confirmed steps; some repeats lack it" if getattr(m, "dashed_only", False)  # slim job 262:
                      else "also at R#, T# = the same molecule is drawn again, at these confirmed steps"))  # never the wider one, so no row is added
    if "protein" in kinds:
        items.append(("protein", "protein / enzyme"))
    if any(str(n.ent).startswith("box_") for n in m.nodes.values()):
        items.append(("protein", "+N more = N more enzymes of the same step; the hover text names them all"))
    if any(e.kind in REG_KINDS and any(str(n.ent).startswith("box_") for n in (e.a, e.b)) for e in m.edges):
        items.append(("protein", "a regulation line to such a box may act on one of its enzymes only"))
    if "complex" in kinds:
        items.append(("complex", "complex"))
    if "nucleic" in kinds:
        items.append(("nucleic", "nucleic acid"))
    if "reaction" in jk:
        items.append(("reaction", "reaction step (R + number from the data)"))
    if "transport" in jk:
        items.append(("transport", "transport"))
    if ek & {"sub", "prod", "xin", "xout"}:
        items.append(("flow", "substrate → product"))
    if "cat" in ek:
        items.append(("cat", "catalyses"))
    if "act" in ek:
        items.append(("act", "activates"))
    if "inh" in ek:
        items.append(("inh", "inhibits"))
    if any(e.kind == "assoc" and not getattr(e, "directed", False) for e in m.edges):
        items.append(("assoc", "binds / other link"))
    if any(e.kind == "assoc" and getattr(e, "directed", False) for e in m.edges):
        items.append(("dir", "acts on (direction stated)"))
    if any(e.poss for e in m.edges):
        items.append(("poss", "possible step: unclear, unconfirmed, or not in the paper"))
    if any(e.withheld for e in m.edges):
        items.append(("wh", "paler = in the text, withheld from the export"))
    if any(getattr(e, "nb", False) for e in m.edges):
        items.append(("nb", "faded = neighbour step: stated, but part of another pathway"))
    if any(getattr(n, "merge_note", "") for n in m.nodes.values()):
        items.append(("merged", "×N in data = N identical steps drawn once"))
    if any(n.note for n in m.nodes.values() if n.kind == "junction") or any(e.badge for e in m.edges if not getattr(e, "onstep", False)):
        items.append(("same", "same as R# = same molecules, listed as a separate step"))
    if any(getattr(n, "cur", False) for n in m.nodes.values()):
        items.append(("cur", "dashed = side molecule, drawn on each step that uses it (ATP, NADH, water, H+, ions ...)"))
    if any(getattr(n, "pair", None) for n in m.nodes.values()):
        items.append(("pair", "curved arrow = cofactor pair: in at its start, out at its end"))
    if lay["kind"] == "spine" and "transport" in jk:
        items.append(("xcap", "compartments a transport joins"))
    # OQ-60: what the drawing says about where each part comes from; a line is in the legend only when the drawing uses it
    mol = [n for n in m.nodes.values() if n.kind != "junction"]
    if any(n.dbadd for n in mol) or any(e.dbadd for e in m.edges):
        items.append(("dbadd", "added from Rhea, not stated in the paper"))
    if any(n.prov for n in mol):
        items.append(("inf", "actor the paper does not state (inferred, default or from a database)"))
    if any(n.noid for n in mol):
        items.append(("noid", "no database id: no ChEBI id (molecule) or UniProt id (protein) in the data"))
    if any(n.jkind == "transport" and n.prov for n in m.nodes.values() if n.kind == "junction"):
        items.append(("xinf", "possible transport: unclear, or no database record on it"))
    if any(getattr(n, "nocomp", False) for n in m.nodes.values() if n.kind == "junction"):
        items.append(("nocomp", "not completed: no database reaction found, only the paper's molecules"))
    rev_ = [e for e in m.edges if e.kind == "sub" and e.rev and not any(p.nofwd for p in m.edges if p.kind == "prod" and p.a is e.b)]
    if any(not getattr(e.b, "dq", False) for e in rev_):
        items.append(("rev", "reversible step (stated by the paper)"))
    if any(getattr(e.b, "dq", False) for e in rev_):
        items.append(("revu", "both ways, not stated by the paper"))
    if any(e.nofwd for e in m.edges if e.kind == "prod"):
        items.append(("back", "backward step: the arrow points at the substrate"))
    if any(e.cpill and e.cpill[1] == "coef" for e in m.edges):
        items.append(("coef", "N× = number of molecules in the step"))
    if any(e.cpill and e.cpill[1] == "alt" for e in m.edges):
        items.append(("alt", "or = alternative enzymes, either one"))
    if any(getattr(n, "pbnote", "") for n in m.nodes.values() if n.kind == "junction"):
        items.append(("pb", "place: the paper does not say where the step happens"))
    if any(getattr(n, "recorded", ()) for n in m.nodes.values() if n.kind == "junction"):
        items.append(("pb", "recorded in: places the databases give for the step's enzymes, none chosen; the hover text names them"))
    rows, x, y, row_h = [], 16, 0, LEG_ROW
    pos = []
    for k, label in items:
        wd = SYM_W + 6 + tw(label) + 22
        if x > 16 and x + wd - 22 > W - 16:
            x, y = 16, y + row_h
        pos.append((k, label, x, y))
        x += wd
    h = (y + row_h if items else 0) + 12
    mnp = mnp_lines(getattr(m, "mnp", []), W - 32)
    mnp_y = h - 12 + 6  # the note lines start under the legend rows
    if mnp:
        h += 16 * len(mnp[0]) + 6
    reg = getattr(m, "reg", None)
    if reg and reg["edges"]:
        h += 2 * 20 + 4
    lay["Hc"] = lay["H"]
    lay["leg"] = dict(pos=pos, h=h, mnp=mnp, mnp_y=mnp_y)
    lay["H"] = lay["H"] + h


def legend_svg(m, lay):
    leg = lay["leg"]
    y0, W = lay["Hc"], lay["W"]
    out = [f'<g class="legend"><rect class="legendbg" x="0" y="{y0:.1f}" width="{W:.1f}" height="{leg["h"]:.1f}"/>'
           f'<line class="sep" x1="0" x2="{W:.1f}" y1="{y0:.1f}" y2="{y0:.1f}"/>']
    for k, label, x, y in leg["pos"]:
        cy = y0 + 18 + y
        out.append(_sym(k, x, cy))
        out.append(f'<text x="{x + SYM_W + 6}" y="{cy + 4}">{escape(label)}</text>')
    if leg.get("mnp"):  # OQ-60: named by the paper, not assigned to a step (never nodes); the hover text holds the whole list
        lines, full = leg["mnp"]
        out.append(f'<g class="mnp" data-n="{len(full.splitlines())}"><title>{escape(full)}</title>')
        for i, t in enumerate(lines):
            out.append(f'<text class="mnptext" x="16" y="{y0 + leg["mnp_y"] + 12 + 16 * i:.1f}">{escape(t)}</text>')
        out.append("</g>")
    reg = getattr(m, "reg", None)
    if reg and reg["edges"]:
        n = reg["edges"]
        word = "link" if n == 1 else "links"
        full = getattr(m, "view", "") == "shown"  # this view draws the regulation links (the toggle hides them)
        ly = y0 + leg["h"] - 2 * 20 - 4 + 16
        head = f"Showing all {n} regulation {word}" if full else f"{n} regulation {word} hidden"
        btn = "Hide regulation links" if full else "Show regulation links"
        hw = tw(head) + 6
        bw = tw(btn, True) + 22
        out.append(f'<text class="reghead" x="16" y="{ly:.1f}">{escape(head)}</text>')
        out.append(f'<g class="regtoggle" role="button" tabindex="0" aria-label="{btn}" onclick="{TOGGLE_JS}" onkeydown="{TOGGLE_KEY_JS}">'
                   f'<rect x="{16 + hw + 10:.1f}" y="{ly - 14:.1f}" width="{bw:.1f}" height="20" rx="10"/>'
                   f'<text x="{16 + hw + 10 + bw / 2:.1f}" y="{ly:.1f}" text-anchor="middle">{btn}</text></g>')
        bits = []
        if reg["act"]:
            bits.append(f'{reg["act"]} activate')
        if reg["inh"]:
            bits.append(f'{reg["inh"]} inhibit')
        if reg["other"]:
            bits.append(f'{reg["other"]} bind or act on')
        det = ", ".join(bits)
        if reg.get("steps"):
            det += f'; {reg["steps"]} stated on a reaction step'
        if reg["molecules"]:
            det += f'; {reg["molecules"]} molecule{"s" if reg["molecules"] != 1 else ""} appear only in them'
        out.append(f'<text class="regdet" x="16" y="{ly + 20:.1f}">{escape(det)}</text>')
    out.append("</g>")
    return "".join(out)


def render(ir, style, ident, hide_reg=True, tiers=1, order="flow"):
    """Returns (svg, model of the default view, layout of the default view).
    With regulation links present (and some reaction or transport to show) the SVG holds two views and a toggle: ``view-core`` is the
    one shown first, ``view-full`` the other. D-OQ3: with REG_DEFAULT_MAX links or fewer the first view draws them (data-reg-default
    "shown") and the button hides them; with more, the first view hides them (data-reg-default "hidden") and the button shows them.
    model.full / model.lay_full hold the other view. It is placed but not routed, and the SVG returned holds the first view only;
    model.whole() routes it and gives the SVG with both views."""
    ent = {}
    for t, k in ENT_KEYS.items():
        for e in ir["entities"].get(k, []):
            ent[(t, e["key"])] = e
    P = ir.get("processes", {})
    nproc = len(P.get("reactions", [])) + len(P.get("transports", []))

    def make(hide):
        m = build(ir)
        m._ent = ent
        m.reg = hide_regulation(m) if hide else None
        return m

    mc = make(False)  # every link drawn
    hideable = hide_reg and nproc > 0 and any(e.kind in REG_KINDS for e in mc.edges)
    mf = None  # the other view (the toggle's)
    reg_default = ""
    hid = {"keys": []}
    if hideable:
        mh = make(True)  # regulation links hidden
        mc.reg = dict(mh.reg)
        hid = mh.reg
        shown = mh.reg["edges"] <= REG_DEFAULT_MAX
        mc.view, mh.view = "shown", "hidden"
        reg_default = "shown" if shown else "hidden"
        mc, mf = (mc, mh) if shown else (mh, mc)  # mc is the first view (view-core), mf the other (view-full)
    else:
        mc.view = "plain"
    layc = layout(mc, style, tiers, order)
    legend_plan(mc, layc)
    place_view(mc, layc)
    core = draw_view(mc, layc, "view-core")
    layf = None
    if mf is not None:
        layf = layout(mf, style, tiers, order)
        legend_plan(mf, layf)
        place_view(mf, layf)
    mc.full, mc.lay_full, mc.reg_default = mf, layf, reg_default
    W, H = layc["W"], layc["H"]
    attrs = f'data-style="{style}" data-tiers="{layc.get("tiers", 1)}" data-order="{layc.get("order", "")}" data-core="{W:.0f} {H:.0f}"'
    if layf:
        # data-hidden = the keys the HIDING view leaves out, whichever view is shown first (data-reg-default says which that is);
        # it does not mean "hidden by default". The selfcheck reads it; a consumer must read data-reg-default too.
        attrs += f' data-full="{layf["W"]:.0f} {layf["H"]:.0f}" data-hidden="{" ".join(hid["keys"])}" data-reg-default="{reg_default}"'

    def page(*views):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" class="dg" viewBox="0 0 {W:.0f} {H:.0f}" width="{W:.0f}" height="{H:.0f}" '
                f'role="img" aria-labelledby="{ident}-t" {attrs} onmouseover="{HOVER_JS}" onmouseleave="this.classList.remove(\'hl\')">\n'
                f'<title id="{ident}-t">{escape(ident)}</title>\n{DEFS}\n' + "\n".join(views) + "\n</svg>")

    @cache
    def whole():
        return page(core) if mf is None else page(core, draw_view(mf, layf, "view-full"))

    mc.whole = whole
    return page(core), mc, layc


def geometry(m, lay):
    """Read-only (VIS-37 phase 2): what ``draw_view`` computed for one model, as plain data for the SBML layout. Changes nothing.
    Boxes are the drawn shapes (x, y = top-left corner); a node's ``h`` is its shape's height, as in the SVG. ``comps`` lists the
    model's compartments with the state keys they hold; ``regions`` / ``cell_boxes`` are the drawn place boxes; edges carry the
    routed polyline ``pts`` exactly as the SVG path draws it."""
    nodes = list(m.nodes.values())
    nix = {id(n): i for i, n in enumerate(nodes)}
    cks = list(m.comps)
    cix = {ck: i for i, ck in enumerate(cks)}
    ent = getattr(m, "_ent", {})
    out_nodes = []
    for n in nodes:
        d = dict(i=nix[id(n)], kind=n.kind, label=n.label, comp=cix.get(n.comp), x=n.x - n.w / 2, y=n.y - n.h / 2, w=n.w,
                 h=n.h - (14 if getattr(n, "chip", None) else 0), side=bool(n.side))
        if n.kind == "junction":
            d["jkind"] = n.jkind
            if n.jkind == "reaction":
                d["dir"], d["dq"] = getattr(n, "dir", ">"), bool(getattr(n, "dq", False))  # what the drawing says of the arrow (OQ-72: stated or not)
                d["members"] = [dict(payload_index=r.get("payload_index"), left=[[x["entity_type"], x["entity_key"]] for x in r["left"]],
                                     right=[[x["entity_type"], x["entity_key"]] for x in r["right"]],
                                     enz=[[x["entity_type"], x["entity_key"]] for x in r.get("enzymes", [])],
                                     # OQ-13: what the data states regulates this step, with the class its line is drawn in (act / inh / assoc)
                                     reg=[[x["entity_type"], x["entity_key"], x["role"], icls(x["role"]) if icls(x["role"]) in ("act", "inh") else "assoc"]
                                          for x in r.get("regulators", [])]) for r in n.merged]
            else:  # transports drawn as this one step (OQ-13): each is a reaction of the SBML and gets its own glyph on it
                d["payload_index"] = n.proc.get("payload_index")
                d["members"] = [dict(payload_index=t.get("payload_index"), transport=True) for t in n.merged]
        else:
            d.update(et=n.et or "", ent=n.ent, name=(ent.get((n.et, n.ent)) or {}).get("name") or n.label)
        out_nodes.append(d)
    return dict(
        style=lay["kind"], W=lay["W"], H=lay["H"], nodes=out_nodes,
        comps=[dict(i=i, name=m.comps[ck]["name"], group=m.comps[ck]["group"], role=m.comps[ck]["role"], states=list(m.comps[ck]["states"])) for i, ck in enumerate(cks)],
        edges=[dict(kind=e.kind, a=nix[id(e.a)], b=nix[id(e.b)], pts=[list(p) for p in (e.pts or [])], withheld=bool(e.withheld)) for e in m.edges],
        regions=[dict(kind=r.kind, role=r.role, label=r.label, x=r.x, y=r.y, w=r.w, h=r.h, nodes=[nix[id(n)] for n in r.nodes if id(n) in nix])
                 for r in getattr(m, "regions", [])],
        cell_boxes=[dict(cb) for cb in getattr(m, "cell_boxes", [])])
