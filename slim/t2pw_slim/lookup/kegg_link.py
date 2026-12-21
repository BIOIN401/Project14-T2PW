"""KEGG connect (job 21, ERRORS.md B4): a KEGG reaction that joins two compounds the pathway already has.

The paper can name both compounds and give no step between them (DAHP and 3-dehydroquinate in shikimate, uroporphyrinogen III
and coproporphyrinogen III in heme). For every pair of our main compounds with a KEGG id, a KEGG reaction joins them when
one of its RCLASS lines (KEGG's main-pair field) lists the pair, so cofactor links stay out. It is added when no step of ours
already goes from one to the other (one step, or a chain of our steps: a KEGG step that sums up our chain is no gap), and the organism has a gene for one of its EC numbers. Our own steps decide the
direction the way lookup/rhea_ec.py does (a compound a step makes and none uses is upstream): `filled`. When they do not,
the step is `possible` in KEGG's written direction. At most CAP steps are added per run. Nothing of ours is changed.
Everything is fetched before the first step is added, so a FetchError leaves the pathway as it was.
"""
from __future__ import annotations

import re
from typing import Any

from ..build.merge import Merger, name_key
from ..build.name_join import pairs
from ..llm.schema import Enzyme, Part, Step
from ..model import Evidence, Pathway
from ..vendor.currency import is_currency
from .http import FetchError
from .kegg_hold import NEVER_SOLID, unchemical
from ..checks.shape import HUB
from .kegg import BATCH, _get, entries, equation, genes, look_up_added, organism_code

CAP = 10
PAIR = re.compile(r"\b([CG]\d{5})_([CG]\d{5})\b")
CPD = re.compile(r"C\d{5}")


def links(f: Any, ids: list[str], kind: str = "cpd") -> dict[str, set[str]]:
    """link/rn for compound (or ``ec``) ids in batches: {reaction id: the ids it is linked to} (kegg_split.py uses it too)."""
    out: dict[str, set[str]] = {}
    for i in range(0, len(ids), BATCH):
        for line in _get(f, "link/rn/" + "+".join(f"{kind}:{x}" for x in ids[i:i + BATCH])).splitlines():
            x, _, rn = line.partition("\t")
            if rn:
                out.setdefault(rn.removeprefix("rn:"), set()).add(x.removeprefix(kind + ":"))
    return out


def connect(pw: Pathway, f: Any, texts: Any) -> dict:
    """Add the joining KEGG steps and always record what happened in run["kegg_connect"]."""
    try:
        plan = _plan(pw, f)
    except FetchError as e:
        pw.run["kegg_connect"] = {"added": [], "error": str(e)}
        pw.note("pathway", "warn", f"KEGG connect: KEGG could not be reached ({e}), so no step was added.")
        return {}
    if not plan["code"]:
        pw.run["kegg_connect"] = {"organism_code": None, "added": []}
        return {}
    old_c, old_p = {c.id for c in pw.compounds}, {p.id for p in pw.proteins}
    out = _add(pw, plan)
    if out["added"]:
        try:
            look_up_added(pw, f, texts, old_c, old_p)
        except FetchError as e:
            pw.note("pathway", "warn", f"KEGG connect: the lookups of the added elements stopped ({e}).")
    return out


def _plan(pw: Pathway, f: Any) -> dict:
    """Everything KEGG has to say, nothing changed. "code" is None when there is no KEGG organism code (a note says so)."""
    plan: dict = {"code": None, "picks": [], "more": [], "no_gene": [], "skipped": 0, "names": {}, "ours": {}}
    code = organism_code(f, pw.organism) if pw.organism else None
    if not code:
        pw.note("pathway", "info", f'KEGG connect: no KEGG organism code for "{pw.organism}", so it was not run.')
        return plan
    plan["code"] = code
    used = {p.ref for r in pw.reactions for p in r.inputs + r.outputs}
    ours: dict[str, Any] = {}  # KEGG id -> our first main compound with it, in our order (it names the part)
    for c in pw.compounds:
        if c.kegg and CPD.fullmatch(c.kegg) and not c.side and not is_currency(c.name) and c.id in used:
            ours.setdefault(c.kegg, c)
    plan["ours"] = ours
    ids_of = {k: {c.id for c in pw.compounds if c.kegg == k} for k in ours}  # every compound of ours with that id
    wide = _loose(pw, ours, ids_of)
    linked = links(f, list(ours))  # reaction -> our compounds (KEGG ids) it is linked to
    both = sorted(r for r, cs in linked.items() if len(cs) >= 2)
    rn = entries(f, "rn", both)
    order = {k: i for i, k in enumerate(ours)}
    found = []  # (our order, reaction, A, B, left, right)
    for rid in both:
        eq = equation(" ".join(rn[rid].get("EQUATION", []))) if rid in rn else ([], [])
        left, right = ({c for c, _ in s} for s in eq)
        for line in rn.get(rid, {}).get("RCLASS", []):
            for a, b in PAIR.findall(line):
                if a in ours and b in ours and a != b and ((a in left and b in right) or (a in right and b in left)):
                    found.append((min(order[a], order[b]), rid, a, b, left, right))
    sides = [{p.ref for p in r.inputs + r.outputs} for r in pw.reactions]
    edges: dict[str, set[str]] = {}  # main compound of ours -> the main compounds a stated or filled step makes from it
    uses: dict[str, int] = {}
    for r in pw.reactions:
        for p in r.inputs + r.outputs:
            uses[p.ref] = uses.get(p.ref, 0) + 1
    hubs = {c for c, n in uses.items() if n >= HUB}  # a chain does not pass through a compound many steps use
    for r in (r for r in pw.reactions if r.status != "possible"):
        for i in (p.ref for p in r.inputs if (c := pw.compound(p.ref)) and not c.side):
            edges.setdefault(i, set()).update(p.ref for p in r.outputs if (c := pw.compound(p.ref)) and not c.side)

    def joined(a, b):  # a step has both, on any side, or a chain of our steps runs from one to the other (job 27: a KEGG
        # step A -> D that sums up our A -> B -> C -> D is no gap; R10067 GA12 -> kaurenoic acid was drawn backwards)
        ea, eb = (ids_of[a], ids_of[b]) if wide[a] & wide[b] else (wide[a], wide[b])
        return any(s & ea and s & eb for s in sides) or _reach(edges, ea, eb, hubs) or _reach(edges, eb, ea, hubs)
    # job 29: only stated and filled steps say which way a compound runs; a dashed step (a map reaction in KEGG's written
    # direction) made R04391 run backwards: R02972 eats pantothenoyl-cysteine, so it looked downstream of its own product
    weak = set(pw.run.get("weak_direction", []))  # class-map and chained map steps: KEGG's written direction, decided by no step of ours
    solid = [r for r in pw.reactions if r.status != "possible" and r.id not in weak]
    def roles(rs):  # +: a step of rs makes the compound and none eats it. A hub compound (Glu) decides nothing.
        made, eaten = {p.ref for r in rs for p in r.outputs}, {p.ref for r in rs for p in r.inputs}
        return lambda k: sum((c in made and c not in eaten) - (c in eaten and c not in made) for c in ids_of[k] - hubs)
    role, role_stated = roles(solid), roles([r for r in solid if r.status == "stated"])
    taken, cand = set(), []  # one step per reaction id: its first pair that no step of ours already joins
    for _, rid, a, b, left, right in sorted(found, key=lambda t: t[:2]):
        if rid in taken or rid in NEVER_SOLID:  # job 36: R00220 is never solid
            continue
        if joined(a, b):
            plan["skipped"] += 1
            continue
        taken.add(rid)
        cand.append((rid, a, b, left, right))
    ecs = {rid: [x for ln in rn[rid].get("ENZYME", []) for x in ln.split()] for rid, *_ in cand}
    gene = genes(f, code, list(dict.fromkeys(x for v in ecs.values() for x in v))) if cand else {}
    picks, seen = [], set()  # the first reaction with a gene (by EC) for a pair
    for rid, a, b, left, right in cand:
        got = [x for x in ecs[rid] if gene.get(x)]
        if not got:
            plan["no_gene"].append(rid)
        elif frozenset((a, b)) not in seen:
            seen.add(frozenset((a, b)))
            side = lambda g: sum(g(c) for c in left if c in ours) - sum(g(c) for c in right if c in ours)  # > 0: left is upstream
            turn, said = side(role), side(role_stated)
            # job 29b: KEGG writes many reactions against the cell's way, so a stated step (or two database signals) turns a step
            # and fills it; one database signal alone, either way, leaves it possible in KEGG's direction (R02237, R00782)
            flip = (said < 0 or (said == 0 and turn <= -2)) and not unchemical(left, set(got))  # job 56: not a turn that makes O2 from an oxygenase
            sure = said > 0 or (said == 0 and turn >= 2) or flip
            frm, to = (right, left) if flip else (left, right)
            picks.append({"rid": rid, "a": ours[a].name, "b": ours[b].name, "ecs": got, "from": frm, "to": to, "flip": flip,
                          "against": turn < 0 and not sure, "sure": sure, "genes": {x: gene[x] for x in got}, "pair": (a, b)})
    keep = picks[:CAP]
    cids = sorted({c for p in keep for c in p["from"] | p["to"]})
    for pre, grp in (("cpd", [c for c in cids if c[0] == "C"]), ("gl", [c for c in cids if c[0] == "G"])):
        for cid, e in entries(f, pre, grp).items():
            plan["names"][cid] = [n.rstrip(";").strip() for n in e.get("NAME", []) if n.strip()]
    for p in keep:  # the equation again, with the stoichiometry and in the chosen direction
        lf, rt = equation(" ".join(rn[p["rid"]].get("EQUATION", [])))
        p["lf"], p["rt"] = (lf, rt) if p["from"] == {c for c, _ in lf} else (rt, lf)
    plan["picks"], plan["more"] = keep, [p["rid"] for p in picks[CAP:]]
    return plan


def _reach(edges: dict, src: set, dst: set, hubs: set = frozenset()) -> bool:
    """Does a chain of steps (edges: compound -> the compounds a step makes from it) lead from one of ``src`` to one of ``dst``,
    without passing through a hub compound?"""
    seen, todo = set(src), list(src)
    while todo:
        for n in edges.get(todo.pop(), ()):
            if n in dst:
                return True
            if n not in seen and n not in hubs:
                seen.add(n)
                todo.append(n)
    return False


def _bare(name: str) -> str:
    """The name key without a leading D-, L- or DL-: the paper's "galactose" and KEGG's "D-galactose" (job 27, A14)."""
    return name_key(re.sub(r"^(?:dl|d|l)-", "", name.casefold().strip()))


def _loose(pw: Pathway, ours: dict, ids_of: dict) -> dict:
    """ids_of widened, for the decision "does a step of ours already join A and B" only: a compound of ours whose bare name
    is one of A's names counts as A, so a paper step raffinose -> galactose keeps KEGG R01103 (D-galactose + sucrose ->
    raffinose, drawn backwards in job 25) out. Nothing is merged. A pair whose widened sets overlap (D-serine and
    L-serine, or the paper's "galactose" and "D-galactose") keeps the strict sets, so a racemase is still joined."""
    out = {}
    for k, c in ours.items():
        bare = {_bare(n) for n in [c.name, *c.synonyms]}
        out[k] = ids_of[k] | {d.id for d in pw.compounds if not d.side and _bare(d.name) in bare}
    return out


def _add(pw: Pathway, plan: dict) -> dict:
    code, names, ours = plan["code"], plan["names"], plan["ours"]
    joins = [(a, b) for a, b, _ in pairs([n[0] for n in names.values() if n] + [c.name for c in pw.compounds])]
    joins += [(n[0], x) for n in names.values() for x in n[1:4]]
    m = Merger(pw, joins)
    for c in pw.compounds:
        for s in c.synonyms:
            m.comp_by_key.setdefault(m.keys.find(name_key(s)), c)
    known = lambda cid: ours.get(cid) or next((c for c in pw.compounds if c.kegg == cid), None) or next(  # noqa: E731
        (c for n in names.get(cid, []) if (c := m.comp_by_key.get(m.keys.find(name_key(n))))), None)
    part = lambda xs: [Part(k.name if (k := known(c)) else (names.get(c) or [f"KEGG {c}"])[0], v) for c, v in xs]  # noqa: E731
    done = []
    for p in plan["picks"]:
        a, b = p["pair"]
        gl = ", ".join(f"{code}:{g}" for x in p["ecs"] for g in p["genes"][x])
        why = (f"KEGG {p['rid']} (EC {' '.join(p['ecs'])}, {gl}) joins {p['a']} and {p['b']}, which the pathway already has")
        if p["flip"]:
            why += "; the pathway's steps run it the other way, so KEGG's written direction is turned"
        elif p["against"]:
            why += "; the pathway's steps suggest the reverse of KEGG's direction, which is kept, so the step is only possible"
        elif not p["sure"]:
            why += "; the pathway does not say which way it runs, so KEGG's written direction is used and the step is only possible"
        ev = Evidence(kind="db", db="KEGG", accession=p["rid"], note=why)
        one = lambda x: p["genes"][x][0] if len(p["genes"][x]) == 1 and not p["genes"][x][0].isdigit() else None  # noqa: E731
        have = lambda x: next((q for q in pw.proteins if x in q.ec), None)  # noqa: E731  as rhea_ec.fill_enzymes does
        enz = [Enzyme(q.name, q.gene, x) if (q := have(x)) else Enzyme(f"EC {x}", one(x), x) for x in p["ecs"]]
        old_p = {q.id for q in pw.proteins}
        main = lambda c: c in (a, b)  # noqa: E731
        lf = sorted(p["lf"], key=lambda t: not main(t[0]))
        rt = sorted(p["rt"], key=lambda t: not main(t[0]))
        was, n0 = {c.id for c in pw.compounds}, len(pw.reactions)
        m.add_step(Step(kind="reaction", inputs=part(lf), outputs=part(rt), enzymes=enz, place=None, from_place=None,
                        to_place=None, cargo=[], reversible=None, certainty="possible", quote="", scope="core"), ev)
        for c, _ in lf + rt:
            if (k := known(c)) is not None:
                k.kegg = k.kegg or c
                k.synonyms += [x for x in names.get(c, [])[1:4] if x != k.name and x not in k.synonyms]
                if k.id not in was and not main(c):
                    k.side = True  # a cofactor of the step, not a link of the chain
        if len(pw.reactions) == n0:
            continue  # the Merger found an old step with the same main compounds and place: it only gained the evidence
        r = pw.reactions[-1]
        r.status = "filled" if p["sure"] else "possible"  # the Step is always sent as possible: nothing here becomes `stated`
        for q in pw.proteins:
            if q.id not in old_p:
                pw.note(q.id, "info", f"No protein of the run carries this EC number, so it is named from KEGG: {r.id}'s "
                        f"EC {', '.join(p['ecs'])}; {code} genes: {gl}.")
        pw.note(r.id, "info", why + ".")
        done.append({"reaction": p["rid"], "step": r.id, "from": p["a"] if a in p["from"] else p["b"], "to": p["b"] if a in p["from"] else p["a"],
                     "status": r.status, "ec": p["ecs"], "direction": "turned" if p["flip"] else "kept"})
    out = {"organism_code": code, "added": done, "not_added_cap": plan["more"], "no_gene": plan["no_gene"],
           "already_had_step": plan["skipped"]}
    pw.run["kegg_connect"] = out
    pw.note("pathway", "info", f"KEGG connect: {len(done)} step(s) joining compounds the pathway already has were added from "
            f"KEGG ({', '.join(d['reaction'] for d in done) or 'none'})"
            + (f"; {len(plan['more'])} more were found and not added (cap {CAP}): {', '.join(plan['more'])}" if plan["more"] else "")
            + (f"; {len(plan['no_gene'])} had no gene in {code}" if plan["no_gene"] else "") + ".")
    return out
