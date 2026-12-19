"""Split lumped steps (job 31): a stated or filled step A -> C that KEGG writes as A -> B -> C (2 or 3 reactions).

The paper often gives one broad step ("pyridoxine -> pyridoxal 5'-phosphate", "phytoene -> zeta-carotene") where KEGG lists the
sub-steps. For the main input A and main output C of such a step (both with a KEGG compound id) the chain comes from the
reactions linked to A, to C and to the step's EC numbers: an edge joins two compounds that one reaction lists as a main
pair (RCLASS) on opposite sides, and a chain is a path of 2 or 3 edges whose middle compounds are no currency. When KEGG has
one reaction for A -> C itself, or the paper says the step is one reaction, nothing is split. The shortest chain wins, then the
one that shares an EC with the step, then the one the organism has most genes for (genes of the EC numbers, as the connect
check does). The sub-steps are added as ``filled`` when the organism has a gene for their EC, else ``possible``; a sub-step
the pathway already has is joined, and a possible one with no paper evidence is promoted when its gene is there. The broad
step stays as the paper gave it, with a note; build/summary.py then marks it as a summary when the chain is stated or filled.
Everything is fetched first, so a FetchError changes nothing.
"""
from __future__ import annotations

import re
from itertools import product
from typing import Any

from ..build.merge import Merger, name_key
from ..build.name_join import pairs
from ..llm.schema import Enzyme, Part, Step
from ..model import Evidence, Pathway
from ..vendor.currency import is_currency
from .http import FetchError
from .kegg import BATCH, _get, _q, entries, equation, genes, look_up_added, organism_code
from .kegg_link import CPD, PAIR
from .kegg_look import ec_of

CAP = 12       # lumped steps looked at per run
MAX_RN = 80    # reactions read per step
ALT = 3        # chains of the same length taken for one lumped step
ONE = re.compile(r"(?i)\b(?:single|one)[\s-]+(?:enzymatic\s+)?(?:step|reaction)\b|\bin a single\b")


def split(pw: Pathway, f: Any, texts: Any) -> dict:
    """Add the sub-steps and always record what happened in run["kegg_split"]."""
    try:
        code = organism_code(f, pw.organism) if pw.organism else None
        plans = _plan(pw, f, code)
    except FetchError as e:
        pw.run["kegg_split"] = {"added": [], "error": str(e)}
        pw.note("pathway", "warn", f"KEGG split: KEGG could not be reached ({e}), so no step was split.")
        return {}
    old_c, old_p = {c.id for c in pw.compounds}, {p.id for p in pw.proteins}
    out = _add(pw, plans, code, list(texts))
    if out["split"]:
        try:
            look_up_added(pw, f, texts, old_c, old_p)
        except FetchError as e:
            pw.note("pathway", "warn", f"KEGG split: the lookups of the added elements stopped ({e}).")
    return out


def _paths(adj: dict, a: str, c: str) -> list[list[tuple[str, str]]]:
    """Every path of 2 or 3 reactions from a to c as [(compound reached, reaction id)], no compound twice."""
    out = []
    def walk(x: str, path: list[tuple[str, str]]) -> None:
        for y, rid in adj.get(x, ()):
            if y == c and len(path) >= 1:
                out.append(path + [(y, rid)])
            elif y != c and y != a and y not in {p[0] for p in path} and len(path) < 2:
                walk(y, path + [(y, rid)])
    walk(a, [])
    return out


# carriers that is_currency does not know by KEGG id and that sit beside the main substrate: plastoquinone/-ol, quinone/hydroquinone,
# ubiquinone/-ol, FMN/FMNH2, ferredoxins, the acceptor pair (the carriers of score.py's CURRENCY_IDS, plus the ids KEGG gave the run)
CARRIERS = {"C02061", "C16693", "C10385", "C16695", "C00472", "C00530", "C15602", "C15603", "C00399", "C00390", "C00061", "C01847",
            "C00138", "C00139", "C00028", "C00030"}


def _graph(rn: dict) -> tuple[dict, dict]:
    """(adjacency: compound -> [(compound, reaction)], reaction -> (left, right)). An edge x -> y: the reaction is written with x
    on the left and y on the right, they are a main pair (RCLASS), and x is the only compound on the left that is no
    currency or carrier (a step like IPP + FPP -> GGPP is no conversion of IPP)."""
    adj: dict[str, list[tuple[str, str]]] = {}
    sides = {}
    for rid, e in rn.items():
        left, right = ({c for c, _ in s} for s in equation(" ".join(e.get("EQUATION", []))))
        sides[rid] = (left, right)
        main = {c for c in left if c not in CARRIERS and not is_currency("", kegg=c)}
        for line in e.get("RCLASS", []):
            for x, y in PAIR.findall(line):
                for u, v in ((x, y), (y, x)):
                    if u in left and v in right and main == {u}:
                        adj.setdefault(u, []).append((v, rid))
    return adj, sides


def _links(f: Any, kind: str, ids: list[str]) -> set[str]:
    out: set[str] = set()
    for i in range(0, len(ids), BATCH):
        for ln in _get(f, "link/rn/" + "+".join(f"{kind}:{x}" for x in ids[i:i + BATCH])).splitlines():
            if "\t" in ln:
                out.add(ln.partition("\t")[2].removeprefix("rn:"))
    return out


def _by_name(f: Any, names: list[str]) -> Any:
    """The KEGG compound that lists one of these names exactly (find/compound), else None; KEGG's 400 for an odd name is no outage."""
    for name in names:
        try:
            lines = _get(f, "find/compound/" + _q(name)).splitlines()
        except FetchError as e:
            if e.status == 400:
                continue
            raise
        for ln in lines:
            cid, _, nm = ln.partition("\t")
            if name.casefold() in [n.strip().casefold() for n in nm.split(";")]:
                return cid.removeprefix("cpd:")
    return None


def _plan(pw: Pathway, f: Any, code: Any) -> list[dict]:
    """One dict per lumped step with a chain: the broad step, the chain's reactions, names, genes. Nothing is changed."""
    used = {p.ref for r in pw.reactions for p in r.inputs + r.outputs}
    def kid(p: Any) -> Any:  # the KEGG id of a main compound: its own, else the KEGG compound that has its name (a missing id is no reason to skip)
        c = pw.compound(p.ref)
        if not c or c.side or is_currency(c.name, kegg=c.kegg) or c.id not in used:
            return None
        if c.kegg:
            return c.kegg if CPD.fullmatch(c.kegg) else None
        if c.id not in by_name:
            by_name[c.id] = _by_name(f, [c.name, *c.synonyms[:3]])
        return by_name[c.id]
    by_name: dict[str, Any] = {}
    plans: list[dict] = []
    seen: set[tuple] = set()
    for r in pw.reactions:
        if r.status == "possible" or r.summary_of or len(plans) >= CAP:
            continue
        quotes = " ".join(e.quote or "" for e in r.evidence if e.kind == "paper")
        if ONE.search(quotes):
            continue
        ins = list(dict.fromkeys(k for p in r.inputs if (k := kid(p))))
        outs = list(dict.fromkeys(k for p in r.outputs if (k := kid(p))))
        for a, c in list(product(ins, outs))[:3]:
            if a == c or (a, c) in seen:
                continue
            seen.add((a, c))
            ecs = sorted(ec_of(pw, r))
            rns = sorted(_links(f, "cpd", [a, c]) | _links(f, "ec", ecs))[:MAX_RN]
            rn = entries(f, "rn", rns)
            adj, sides = _graph(rn)
            if not _paths(adj, a, c) and 0 < len({y for y, _ in adj.get(a, ())}) <= 12:  # a 3-chain: its middle reaction touches neither
                extra = _links(f, "cpd", sorted({y for y, _ in adj[a]}))
                rn.update(entries(f, "rn", sorted(extra - set(rn))[:MAX_RN]))
                adj, sides = _graph(rn)
            if any(y == c for y, _ in adj.get(a, ())):
                continue  # KEGG has one reaction for A -> C: the step is not lumped
            chains = _paths(adj, a, c)
            if not chains:
                continue
            gene = genes(f, code, sorted({x for ch in chains[:30] for _, rid in ch for ln in rn[rid].get("ENZYME", []) for x in ln.split()})) if code else {}
            share = lambda ch: len({x for _, rid in ch for ln in rn[rid].get("ENZYME", []) for x in ln.split()} & set(ecs))  # noqa: E731
            have = lambda ch: sum(any(gene.get(x) for ln in rn[rid].get("ENZYME", []) for x in ln.split()) for _, rid in ch)  # noqa: E731
            ranked = sorted(chains, key=lambda ch: (len(ch), -share(ch), -have(ch), [rid for _, rid in ch]))
            ranked = list({tuple(y for y, _ in ch): ch for ch in ranked[::-1]}.values())  # dict keeps one chain per route of compounds, the best ranked
            ranked.sort(key=lambda ch: (len(ch), -share(ch), -have(ch), [rid for _, rid in ch]))
            solid = have(ranked[0]) == len(ranked[0])
            # the best chain; when it is solid, the other solid chains as long as it too (KEGG's alternative routes), at most ALT in all
            for best in [ch for ch in ranked if len(ch) == len(ranked[0]) and (ch is ranked[0] or (solid and have(ch) == len(ch)))][:ALT]:
                mids = [y for y, _ in best[:-1]]
                names = {cid: [n.rstrip(";").strip() for n in e.get("NAME", []) if n.strip()] for cid, e in entries(f, "cpd", [a, c, *mids]).items()}
                if any(is_currency(names.get(m, [m])[0], kegg=m) for m in mids):
                    continue
                nodes = [a] + [y for y, _ in best]
                steps = []
                for (x, y), (_, rid) in zip(zip(nodes, nodes[1:]), best):
                    ecs_r = [e for ln in rn[rid].get("ENZYME", []) for e in ln.split()]
                    lf, rt = equation(" ".join(rn[rid].get("EQUATION", [])))
                    steps.append({"rid": rid, "from": x, "to": y, "lf": lf, "rt": rt, "ecs": ecs_r,
                                  "genes": {e: gene[e] for e in ecs_r if gene.get(e)}})
                side = sorted({k for s in steps for k, _ in s["lf"] + s["rt"]} - set(nodes))
                for pre, grp in (("cpd", [k for k in side if k[0] == "C"]), ("gl", [k for k in side if k[0] == "G"])):
                    for cid, e in entries(f, pre, grp).items():
                        names[cid] = [n.rstrip(";").strip() for n in e.get("NAME", []) if n.strip()]
                plans.append({"broad": r.id, "a": a, "c": c, "nodes": nodes, "steps": steps, "names": names, "share": share(best) > 0})
    return plans


def _add(pw: Pathway, plans: list[dict], code: Any, texts: Any) -> dict:
    done: list[dict] = []
    blob = " ".join(texts).casefold()
    for pl in plans:
        names = pl["names"]
        joins = [(x, y) for x, y, _ in pairs([n[0] for n in names.values() if n] + [c.name for c in pw.compounds])]
        joins += [(n[0], x) for n in names.values() for x in n[1:4]]
        m = Merger(pw, joins)
        for c in pw.compounds:
            for s in c.synonyms:
                m.comp_by_key.setdefault(m.keys.find(name_key(s)), c)
        known = lambda cid: next((c for c in pw.compounds if c.kegg == cid), None) or next(  # noqa: E731
            (c for n in names.get(cid, []) if (c := m.comp_by_key.get(m.keys.find(name_key(n))))), None)
        part = lambda xs: [Part(k.name if (k := known(c)) else (names.get(c) or [f"KEGG {c}"])[0], v) for c, v in xs]  # noqa: E731
        chain = " -> ".join((names.get(k) or [k])[0] for k in pl["nodes"])
        got = []
        # the chain is backed when the step's own EC is in it, or when the pathway or a paper names every middle compound of it:
        # else KEGG may only know another route from A to C (S7P -> S1,7BP -> E4P for a transketolase step), and the sub-steps are possible
        named = pl["share"] or all(known(k) is not None or any(len(n) > 4 and n.casefold() in blob for n in names.get(k, [])[:4])
                                   for k in pl["nodes"][1:-1])
        for s in pl["steps"]:
            sure = bool(s["genes"]) and named
            gl = ", ".join(f"{code}:{g}" for x in s["ecs"] for g in s["genes"].get(x, []))
            why = (f"KEGG {s['rid']} (EC {' '.join(s['ecs']) or 'none'}) is one of {len(pl['steps'])} reactions that KEGG lists for "
                   f"{chain}, which the pathway gives as the one step {pl['broad']}; "
                   + (f"{code} genes: {gl}" if sure else f"{code or 'no organism'} has no gene for it, so it is only possible" if not s["genes"]
                      else f"{code} genes: {gl}; but neither the pathway nor a paper names the middle compound of the chain and the step has no EC in it, so it is only possible"))
            ev = Evidence(kind="db", db="KEGG", accession=s["rid"], note=why)
            have = lambda x: next((q for q in pw.proteins if x in q.ec), None)  # noqa: E731
            one = lambda x: s["genes"][x][0] if len(s["genes"].get(x, [])) == 1 and not s["genes"][x][0].isdigit() else None  # noqa: E731
            enz = [Enzyme(q.name, q.gene, x) if (q := have(x)) else Enzyme(f"EC {x}", one(x), x) for x in s["ecs"]]
            main = {s["from"], s["to"]}
            lf = sorted(s["lf"], key=lambda t: t[0] not in main)
            rt = sorted(s["rt"], key=lambda t: t[0] not in main)
            was, n0 = {c.id for c in pw.compounds}, len(pw.reactions)
            m.add_step(Step(kind="reaction", inputs=part(lf), outputs=part(rt), enzymes=enz, place=None, from_place=None,
                            to_place=None, cargo=[], reversible=None, certainty="possible", quote="", scope="core"), ev)
            for cid, _ in lf + rt:
                if (k := known(cid)) is not None:
                    k.kegg = k.kegg or cid
                    k.synonyms += [x for x in names.get(cid, [])[1:4] if x != k.name and x not in k.synonyms]
                    if k.id not in was and cid not in pl["nodes"]:
                        k.side = True  # a cofactor of the sub-step, not a link of the chain
            fin = [(known(k).id if known(k) else None) for k in (s["from"], s["to"])]
            r = pw.reactions[-1] if len(pw.reactions) > n0 else next(
                (x for x in pw.reactions if fin[0] in [p.ref for p in x.inputs] and fin[1] in [p.ref for p in x.outputs]), None)
            if r is None:
                continue
            new = len(pw.reactions) > n0
            if new or (r.status == "possible" and not any(e.kind == "paper" for e in r.evidence)):
                r.status = "filled" if sure else "possible"  # a map step with db evidence only: the gene and the direction make it solid
            pw.note(r.id, "info", why + (" (a step the pathway already had, now confirmed)" if not new else "") + ".")
            got.append(r.id)
        if got:
            pw.note(pl["broad"], "info", f"KEGG split: KEGG lists {chain} as {len(pl['steps'])} reactions ({', '.join(s['rid'] for s in pl['steps'])}); "
                    f"{', '.join(got)} stand for them. This step is kept as the paper gave it and is a summary of the chain once every sub-step is solid.")
            done.append({"broad": pl["broad"], "chain": chain, "reactions": [s["rid"] for s in pl["steps"]], "steps": got})
    out = {"organism_code": code, "split": done}
    pw.run["kegg_split"] = out
    pw.note("pathway", "info", f"KEGG split: {len(done)} lumped step(s) were split into KEGG sub-steps"
            + (f" ({', '.join(d['broad'] for d in done)})" if done else "") + ".")
    return out
