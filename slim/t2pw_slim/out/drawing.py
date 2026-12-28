"""Drawing: Pathway -> the vendored renderer's input -> pathway.svg and pathway.html.

The renderer (vendor/diagram, copied from src/t2pw/vision/diagram at 7d6d9dce; edits listed in vendor/__init__.py)
reads the drawing model that src/t2pw/vision/drawing_model.py:1113-1298 (from_payload) builds. This file builds the same shape straight
from the Pathway, with no resolution step, because the Pathway already holds resolved elements.
Everything is drawn but the steps sbml.shown leaves out and, above DRAW_MAX steps, the possible ones but the unconfirmed (see draw): possible steps and possible transports dashed (by the renderer), proteins without UniProt with the no-id mark, flagged checks in hover.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from ..lookup.db_place import place_names
from ..model import Pathway, clean
from .onebox import one_box
from .sbml import RECORDS, shown

AUTO = "__auto_state__"
DRAW_MAX = 40  # steps drawn with every style tried; above it see draw()
UNCONFIRMED = "no database record on it"


def _clean(name: str) -> str:
    """Control characters (a PDF's \x1c for gamma in "cystathionine gamma-lyase") make the renderer's text layout raise; the name in
    pathway.json is not changed."""
    return clean(name)


def _scrub(x: Any) -> Any:
    """_clean on every string of the drawing model (a name, a synonym, a note or a quote may carry the control character)."""
    if isinstance(x, str):
        return _clean(x)
    if isinstance(x, list):
        return [_scrub(i) for i in x]
    return {k: _scrub(v) for k, v in x.items()} if isinstance(x, dict) else x


def _flags(pw: Pathway) -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    for ck in pw.checks:
        if ck.verdict == "flag":
            out[ck.about].append(f"{ck.name}: {ck.detail}" if ck.detail else ck.name)
    return out


def _other_paper(pw: Pathway) -> dict[str, str]:
    """Steps the gap search added from another paper (llm/gap_papers.py): {step id: the words drawn after its name}."""
    sp = {**((pw.run.get("agent") or {}).get("papers") or {}), **((pw.run.get("gap_search") or {}).get("papers") or {})}
    gap = {p.id for p in pw.papers if p.found_by in ("gap_search", "agent")}  # B5: the search loop's papers are drawn the same way
    out = {}
    for r in pw.reactions:
        pid = next((e.paper for e in r.evidence[:1] if e.paper in gap), None)
        if pid:
            other = "" if (sp.get(pid) or {}).get("same_species", True) else f", {sp[pid].get('organism')}"
            out[r.id] = f"from another paper: {pid}{other}"
    return out


def to_drawing_model(pw: Pathway) -> dict[str, Any]:
    flags = _flags(pw)
    other = _other_paper(pw)
    complexes = {p.id for p in pw.proteins if p.members}
    ents: dict[str, list[dict]] = {"compounds": [], "proteins": [], "protein_complexes": [], "nucleic_acids": []}
    etype: dict[str, str] = {}
    for c in pw.compounds:
        if moved := pw.protein_named(c):
            etype[c.id] = "protein"
            ents["proteins"].append({"key": c.id, "name": _clean(c.name), "uniprot_id": moved.uniprot, "info": {},
                                     "no_database_id": not (moved.uniprot or moved.pathbank)})
            continue
        t = "nucleic_acid" if c.nucleic else "compound"
        etype[c.id] = t
        rec = {"key": c.id, "name": _clean(c.name), "chebi_id": c.chebi, "formula": c.formula, "no_database_id": not any(
            (c.chebi, c.pubchem, c.hmdb, c.kegg, c.pathbank)), "info": {}}
        if c.synonyms:
            rec["db_name"] = c.synonyms[0] if c.chebi else None
        if flags.get(c.id):
            rec["fold_note"] = "flagged: " + "; ".join(flags[c.id])[:300]
        ents["nucleic_acids" if c.nucleic else "compounds"].append(rec)
    for p in pw.proteins:
        t = "protein_complex" if p.id in complexes else "protein"
        etype[p.id] = t
        rec = {"key": p.id, "name": _clean(p.name), "uniprot_id": p.uniprot, "no_database_id": not (p.uniprot or p.pathbank),
               "info": {"gene": p.gene, "ec": list(p.ec)}}
        if t == "protein_complex":
            rec["members"] = list(p.members)
            if len(p.members) == 1:
                rec["single_protein"] = True
        if flags.get(p.id):
            rec["fold_note"] = "flagged: " + "; ".join(flags[p.id])[:300]
        ents["protein_complexes" if t == "protein_complex" else "proteins"].append(rec)

    locs, ctypes, states = [], [], []
    state_of: dict[str, str] = {}
    used = {r.place for r in pw.reactions} | {p for t in pw.transports for p in (t.from_place, t.to_place)}
    for pl in pw.places:
        if pl.kind == "tissue" and pl.key not in used:
            continue  # a tissue or species that no step names is context, not an area (F4)
        if pl.kind in ("compartment", "tissue"):
            locs.append({"key": f"scl_{pl.key}", "name": pl.name})
            states.append({"key": f"bs_{pl.key}", "name": pl.name, "subcellular_location_key": f"scl_{pl.key}",
                           "cell_type_key": None, "place": pl.name,
                           "place_basis": "inferred" if pl.inferred else "stated"})
        else:
            ctypes.append({"key": f"ct_{pl.key}", "name": pl.name})
            states.append({"key": f"bs_{pl.key}", "name": pl.name, "subcellular_location_key": None,
                           "cell_type_key": f"ct_{pl.key}", "place": pl.name,
                           "place_basis": "inferred" if pl.inferred else "stated"})
        state_of[pl.key] = f"bs_{pl.key}"
    need_auto = [False]

    def skey(place: Any) -> str:
        if place in state_of:
            return state_of[place]
        need_auto[0] = True
        return "bs_auto"

    def ref(eid: str) -> dict:
        return {"entity_type": etype.get(eid, "compound"), "entity_key": eid}

    reactions = []
    steps = [r for r in pw.reactions if shown(r)]
    for r in steps:
        filled = {e.accession for e in r.evidence if e.kind == "db" and e.db == "Rhea"}
        db = _db_only(r)
        quote = next((e.quote for e in r.evidence if e.quote), "")
        left = [dict(ref(p.ref), coef=p.coef, added=_added(pw, r.id, p.ref)) for p in r.inputs]
        right = [dict(ref(p.ref), coef=p.coef, added=_added(pw, r.id, p.ref)) for p in r.outputs]
        name = " + ".join(_n(pw, p.ref) for p in r.inputs) + " -> " + " + ".join(_n(pw, p.ref) for p in r.outputs)
        rec = {"key": f"rxn_{r.id}", "type": "reaction", "name": name[:200],
               "direction": "<>" if r.reversible else ">", "direction_stated": bool(r.reversible and quote),
               "biological_state_key": skey(r.place), "place_basis": _pbasis(r),
               "left": left, "right": right, "enzymes": [ref(e) for e in r.enzymes], "regulators": [],
               "spontaneous": False}
        if r.status == "possible":
            rec["possible"] = True
        if r.place_from:  # who gave the place, shown in the hover text
            rec["place_from"] = r.place_from
        if not r.place and r.status != "possible" and len(names := place_names(r.recorded_places)) > 1:
            rec["recorded"] = names  # job 190: shown on the step; the step stays where it is
        if db is not None:  # F19: the step itself is from a database, not from the paper
            rec["db_step"] = {"source": db.db, "accession": f"{db.accession}, {(db.note or '').split(' (')[0]}"}
        if r.scope == "neighbour":
            rec["neighbour"] = True
        if r.rhea:
            rec["completion"] = {"source": "rhea", "rhea_id": r.rhea, "ec": ", ".join(r.ec) or None}
        elif filled:
            rec["completion"] = {"source": "rhea"}
        if r.id in other:
            rec["name"] += f" [{other[r.id]}]"
        if r.why:
            rec["name"] += f" [{r.why}]"
        if r.unconfirmed:
            rec["name"] += f" [{UNCONFIRMED}]"
        if flags.get(r.id):
            rec["name"] += " [flagged: " + "; ".join(flags[r.id])[:200] + "]"
        reactions.append(rec)
    by_rx = {f"rxn_{r.id}": rec for r, rec in zip(steps, reactions)}
    drawn_at: dict[str, Any] = {}  # element -> the place of the first step that draws it
    for r in steps:
        for eid in [p.ref for p in r.inputs + r.outputs] + r.enzymes:
            drawn_at.setdefault(eid, r.place)
    for t in pw.transports:
        for eid in t.cargo:
            drawn_at.setdefault(eid, t.from_place)
    molecules = {x.id for x in pw.compounds} | {x.id for x in pw.proteins}
    interactions = []
    for g in pw.regulations:
        role = {"activates": "activator", "inhibits": "inhibitor"}.get(g.effect, "modifier")
        quote = next((e.quote for e in g.evidence if e.quote), "")
        if f"rxn_{g.target}" in by_rx:
            rx = by_rx[f"rxn_{g.target}"]
            rx["regulators"].append(dict(ref(g.regulator), key=f"{rx['key']}.m{len(rx['regulators']) + 1}",
                                         role=role, evidence=quote or ""))
        elif g.target in molecules:  # else its step is not drawn: nothing to point at
            # each end goes where a step already draws it (one node, not a second one in "location not stated")
            a = skey(drawn_at.get(g.regulator, drawn_at.get(g.target)))
            b = skey(drawn_at.get(g.target, drawn_at.get(g.regulator)))
            interactions.append({"key": f"int_{g.id}", "type": "interaction", "name": f"{_n(pw, g.regulator)} {g.effect}",
                                 "interaction_type": {"activates": "activation", "inhibits": "inhibition"}.get(
                                     g.effect, "interaction"),
                                 "biological_state_key": b, "left_biological_state_key": a,
                                 "right_biological_state_key": b, "left": ref(g.regulator), "right": ref(g.target)})
    transports = []
    for t in pw.transports:
        a, b = skey(t.from_place), skey(t.to_place)
        rec = {"key": f"tr_{t.id}", "type": "transport", "name": "transport of " + ", ".join(_n(pw, c) for c in t.cargo),
               "transport_elements": [dict(ref(c), left_biological_state_key=a, right_biological_state_key=b,
                                           left_place_basis=_tbasis(t, "from"), right_place_basis=_tbasis(t, "to"))
                                      for c in t.cargo],
               "transporters": [dict(ref(x), biological_state_key=a, place_basis=_tbasis(t, "from")) for x in t.transporters]}
        db = _db_only(t)
        if db is not None:
            rec["name"] += f" | added from {db.db} ({db.accession}), not stated in the paper"
        if t.scope == "neighbour":
            rec["neighbour"] = True
        if t.status == "possible":
            rec["provenance"] = "possible"
            rec["basis"] = f"possible: {UNCONFIRMED}" if t.unconfirmed else "possible: the paper does not state this transport plainly"
        transports.append(rec)
    if need_auto[0]:
        states.append({"key": "bs_auto", "name": AUTO, "subcellular_location_key": None, "cell_type_key": None,
                       "place": "", "place_basis": "not_stated"})
    return _scrub(one_box({"pathway": {"name": pw.name}, "entities": ents, "cell_types": ctypes, "subcellular_locations": locs,
            "biological_states": states,
            "processes": {"reactions": reactions, "transports": transports, "interactions": interactions},
            "drawing_source": "slim", "main_route": [f"rxn_{i}" for i in ((pw.run.get("main_route") or {}).get("routes") or [[]])[0]]}))


def _n(pw: Pathway, eid: str) -> str:
    el = pw.by_id().get(eid)
    return getattr(el, "name", eid)


def _db_only(step: Any) -> Any:
    """The database record a step comes from when no paper quote backs it, else None."""
    if step.status == "stated" or any(e.kind == "paper" for e in step.evidence):
        return None
    return next((e for e in step.evidence if e.kind == "db" and e.db in RECORDS), None)


def _pbasis(r: Any) -> str:
    """The renderer's words for a place: "pathway" draws the step in that group with a "place" badge."""
    if not r.place:
        return "not_stated"
    return "pathway" if r.place_inferred else "stated"


def _tbasis(t: Any, side: str) -> str:
    """Like _pbasis for one side of a transport: "pathway" is the side taken from the other side of the membrane (F5)."""
    if not getattr(t, side + "_place"):
        return "not_stated"
    return "pathway" if t.inferred_side == side else "stated"


def _added(pw: Pathway, rid: str, cid: str) -> dict | None:
    """{"source": "rhea"} when Rhea added this participant (kept in run['rhea_added']), else None.

    The copied drawing code reads this as a dict (render.py dbadd.get("source")), so it must never be a bool."""
    return {"source": "rhea"} if cid in (pw.run.get("rhea_added", {}).get(rid) or []) else None


CAP_ROW = 18  # px per line of the cap notice


def _post(svg: str, title: str, cap: str) -> str:
    """The renderer's SVG, finished: the canvas widened when a legend line or a box runs off the right edge, the cap notice (cap, ""
    for none) on a strip above the drawing, and the title. The canvas grows for each; nothing is drawn over the drawing. Both
    views (regulation shown / hidden) are done."""
    import html
    import re

    from ..vendor import diagram
    tw = diagram._R.tw
    head, *views = re.split(r'(?=<g class="view-(?:core|full)")', svg)
    dims = {k: [float(x) for x in m.groups()] for k in ("core", "full") if (m := re.search(rf'data-{k}="([\d.]+) ([\d.]+)"', head))}
    out = []
    for v in views:
        k = re.match(r'<g class="view-(core|full)"', v).group(1)
        v = v.rstrip().removesuffix("</svg>")
        li = v.find('<g class="legend">')
        w, h = dims[k]
        need = max(float(x) + tw(html.unescape(t)) for x, t in re.findall(r'<text x="([\d.]+)" y="[\d.]+">([^<]*)</text>', v[li:])) + 16
        box = max((float(x) + float(wd) for x, wd in re.findall(r'<rect x="([\d.]+)" y="[-\d.]+" width="([\d.]+)"', v[:li])), default=0)
        w2 = max(w, int(need) + 1, int(box) + 9 if box > w else 0)  # the layout can put a side molecule past the right edge
        if w2 > w:  # the canvas and every band that reached the old right edge grow with it, so no seam shows
            def grow(m):
                at = dict(re.findall(r' (\w+)="([^"]*)"', m.group(0)))
                x, wd = float(at.get("x", -99)), float(at.get("width", 0))
                return re.sub(r' width="[\d.]+"', f' width="{wd + w2 - w}"', m.group(0)) if min(abs(x + wd - w), abs(x + wd - w + 10)) < 1 else m.group(0)
            v = re.sub(r'<rect [^>]*>', grow, v)
            v = re.sub(r'(<line class="sep" x1="0" x2=")[\d.]+"', lambda m: m.group(1) + f'{w2}"', v)
        dims[k] = [w2, h]
        out.append([k, v])
    S = 0
    note = ""
    if cap:
        wmin = min(d[0] for d in dims.values()) - 32
        lines = diagram._R.wrap(cap, wmin, 9)[0]
        S = len(lines) * CAP_ROW + 14
        wmax = max(d[0] for d in dims.values())
        note = (f'<g class="capnote"><rect class="legendbg" x="0" y="0" width="{wmax:.0f}" height="{S}"/>'
                f'<line class="sep" x1="0" x2="{wmax:.0f}" y1="{S}" y2="{S}"/>'
                + "".join(f'<text x="16" y="{18 + i * CAP_ROW}" style="font-size:13px;font-weight:600">{html.escape(t)}</text>'
                          for i, t in enumerate(lines)) + "</g>\n")
    body = ""
    for k, v in out:
        dims[k][1] += S
        body += (v.replace(f'<g class="view-{k}"', f'<g class="view-{k}" transform="translate(0,{S})"', 1) if S else v) + "\n"
    for k, d in dims.items():
        head = re.sub(rf'data-{k}="[\d.]+ [\d.]+"', f'data-{k}="{d[0]:.0f} {d[1]:.0f}"', head, count=1)
    d = dims[out[0][0]]
    head = re.sub(r'viewBox="0 0 \d+ \d+" width="\d+" height="\d+"', f'viewBox="0 0 {d[0]:.0f} {d[1]:.0f}" width="{d[0]:.0f}" height="{d[1]:.0f}"', head, count=1)
    head = re.sub(r'(<title id="[^"]*">)[^<]*(</title>)', lambda m: m.group(1) + html.escape(title) + m.group(2), head, count=1)
    return head + note + body + "</svg>"


def draw(pw: Pathway, out_dir: Path) -> list[str]:
    """Write pathway.svg and pathway.html from one render. Returns problems (empty when both were written).
    Above DRAW_MAX steps only the solid and the unconfirmed steps (job 126, dashed) are drawn, in the one style the renderer
    picks from counts. A problem line says how many dashed steps were left out, and so does a notice on the picture (pathway.json holds every step;
    the SBML holds only the steps that are not possible)."""
    import contextlib
    import copy
    import re
    from html import unescape

    from ..vendor import diagram
    from .apart import under
    from .mainroute import marked
    from .overview import write_overview
    from .placewords import badges
    with contextlib.suppress(OSError):  # an old one is not this drawing's; one held open must not cost the drawing
        (out_dir / "overview.svg").unlink(missing_ok=True)
    problems: list[str] = []
    style, title, cap = None, pw.name, ""
    steps = [r for r in pw.reactions if shown(r)]
    n = len(steps) + len(pw.transports)
    if n > DRAW_MAX:  # job 29: the renderer's routing grows steeply with steps (55 steps took ~19 min with every style tried)
        q = copy.copy(pw)
        q.reactions = [r for r in steps if r.status != "possible" or r.unconfirmed]
        q.transports = [t for t in pw.transports if t.status != "possible" or t.unconfirmed]
        left = n - len(q.reactions) - len(q.transports)
        if left == n:  # no solid step: an empty drawing fails, so the first DRAW_MAX (all dashed) are drawn
            q.reactions = steps[:DRAW_MAX]
            q.transports = pw.transports[:DRAW_MAX - len(q.reactions)]
            what = f"only the first {DRAW_MAX} of {n} steps are drawn, all dashed (possible)"
            title += f" [{DRAW_MAX} dashed steps of {n} drawn]"
        elif left:
            also = " and those with no database record" if any(s.unconfirmed for s in q.reactions + q.transports) else ""
            what = f"{left} dashed (possible) steps of {n} are not drawn: a drawing of more than {DRAW_MAX} steps shows only the solid ones{also}"
            title += f" [{left} dashed steps of {n} not drawn]"
        else:
            what = f"all {n} steps are drawn"
        dm = to_drawing_model(q)
        cap = f"{what}. pathway.json lists every step." if left else ""
        problems.append(f"{n} steps are more than {DRAW_MAX}: {what}, and one style was used so it renders in useful time; "
                        "pathway.json holds every step, pathway.sbml only the steps that are not possible")
    else:
        dm = to_drawing_model(pw)
    idle = [r for r in pw.reactions if not shown(r) and not r.summary_of]
    if idle:  # said, not dropped in silence: the step's enzyme may be in no output
        line = "Not drawn and not in the SBML, because no compound changes: " + "; ".join(
            f"{r.id.upper()} ({' + '.join(_n(pw, p.ref) for p in r.inputs)} -> {' + '.join(_n(pw, p.ref) for p in r.outputs)}"
            + (f", enzyme {', '.join(_n(pw, e) for e in r.enzymes)})" if r.enzymes else ")") for r in idle)
        cap = f"{cap} {line}.".strip()
        problems.append(line)  # after the cap line: problems[0] gets the style
    if not steps and not pw.transports:  # job 106: the renderer raises on an empty drawing
        return problems + ["There is no step to draw, so no pathway.svg or pathway.html was written."]
    need = ", ".join(f"PMID {k}" for k in pw.run.get("needs_pdf") or {})
    try:
        if n > DRAW_MAX:
            style = diagram._R.pick_style(diagram._R.metrics(dm))[0]
            problems[0] += f" (style {style})"
        title += f" [ABSTRACT ONLY, needs PDF: {need}]" if need else ""
        html = diagram.render_html(dm, title=title, style=style)
        m = re.search(r'<div class="scroll">(<svg .*</svg>)</div></body>', html, re.S)  # the same drawing, as render_svg wraps it
        if m is None:
            raise ValueError("no svg in the page")
        svg = m.group(1)
        if kept := re.match(r'<svg data-kept="([^"]*)"', svg):  # slim job 262: never a silent fallback
            problems.append(f'no "also at" lines and no label repair on the map: {unescape(kept[1])}')
        try:
            svg = _post(svg, title, cap)
        except Exception as e:  # the picture is then the renderer's own; never lose both files
            problems.append(f"drawing notice not added: {e.__class__.__name__}: {e}")
        try:
            svg = under(svg, pw)
        except Exception as e:  # a list must never cost the drawing
            problems.append(f"list of unjoined dashed steps not added: {e.__class__.__name__}: {e}")
        try:  # job 278: the drawing is chosen, so the badges can say their source
            svg = badges(svg, pw)
        except Exception as e:
            problems.append(f"place badges not reworded: {e.__class__.__name__}: {e}")
        try:  # last: it adds one legend row and moves nothing above it
            svg = marked(svg, pw)
        except Exception as e:
            problems.append(f"main route not marked: {e.__class__.__name__}: {e}")
        (out_dir / "pathway.html").write_text(html[:m.start(1)] + svg + html[m.end(1):], encoding="utf-8")
        (out_dir / "pathway.svg").write_text(re.sub(r"(<svg [^>]*>)", lambda x: x.group(1) + "<style>" + diagram._css() + "</style>",
                                                    svg, count=1), encoding="utf-8")
    except Exception as e:  # the drawing must never stop the run
        problems.append(f"drawing failed: {e.__class__.__name__}: {e}")
        return problems
    try:
        write_overview(pw, out_dir)
    except Exception as e:  # costs the overview, never the run or the full drawing
        problems.append(f"overview not written: {e.__class__.__name__}: {e}")
    return problems
