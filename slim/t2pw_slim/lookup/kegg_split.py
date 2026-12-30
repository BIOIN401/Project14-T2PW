"""Split lumped steps (job 31): a stated or filled step A -> C that KEGG writes as A -> B -> C (2 or 3 reactions).

The paper often gives one broad step ("pyridoxine -> pyridoxal 5'-phosphate", "phytoene -> zeta-carotene") where KEGG lists the
sub-steps. For the main input A and main output C of such a step (both with a KEGG compound id) the chain comes from the
reactions linked to A, to C and to the step's EC numbers: an edge joins two compounds that one reaction lists as a main
pair (RCLASS) on opposite sides, and a chain is a path of 2 or 3 edges whose middle compounds are no currency. When KEGG has
one reaction for A -> C itself, or the paper says the step is one reaction, nothing is split. The shortest chain wins, then the
one that shares an EC with the step, then the one the organism has most genes for (genes of the EC numbers, as the connect
check does). A reaction that writes 3 or more of a carrier (GGPP + 3 NADPH -> phytyl-PP) is the sum of a chain and does not count as one reaction, unless
KEGG also has a plain one-step reaction. The reaction's KOs count as genes where it has no EC (as promote does). The sub-steps are added as
``filled`` when EVERY part has an organism gene (PO 2026-12-20: the middle compound need not be named), else all are ``possible``; a sub-step
the pathway already has is joined. A part with no complete EC (R08754 has 1.3.1.-) takes the enzyme of the net reaction. The broad step stays as the paper gave it, with
a note; build/summary.py then marks it as a summary. A step that is not split gets a note saying why.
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
from .kegg import _get, _q, entries, equation, genes, look_up_added, organism_code
from .kegg_look import gene_label
from .kegg_link import CPD, PAIR, links
from .kegg_look import ec_of, keep_ecs, unlabelled
from .kegg_parse import ko_genes

CAP = 12       # steps with no single KEGG reaction examined per run (each costs a few KEGG calls, MAX_RN / 10 reaction reads at most), whether or not they split; 5 * CAP pairs are asked
MAX_RN = 80    # reactions read per step
ALT = 3        # chains of the same length taken for one lumped step
ONE = re.compile(r"(?i)\b(?:single|one)[\s-]+(?:enzymatic\s+)?(?:step|reaction)\b|\bin a single\b")


def split(pw: Pathway, f: Any, texts: Any) -> None:
    """Add the sub-steps and always record what happened in run["kegg_split"]."""
    try:
        code = organism_code(f, pw.organism) if pw.organism else None
        plans = _plan(pw, f, code)
    except FetchError as e:
        pw.run["kegg_split"] = {"added": [], "error": str(e)}
        pw.note("pathway", "warn", f"KEGG split: KEGG could not be reached ({e}), so no step was split.")
        return
    old_c, old_p = {c.id for c in pw.compounds}, {p.id for p in pw.proteins}
    if _add(pw, plans, code, list(texts))["split"]:
        try:
            look_up_added(pw, f, texts, old_c, old_p)
        except FetchError as e:
            pw.note("pathway", "warn", f"KEGG split: the lookups of the added elements stopped ({e}).")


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
# glutamate, 2-oxoglutarate, pyruvate, acetyl-CoA, glycine, serine, glutamine, alanine, oxaloacetate, succinate, PEP, succinyl-CoA, aspartate:
# they join nothing and decide no direction (job 41)
GUARD = CARRIERS | {"C00025", "C00026", "C00022", "C00024", "C00037", "C00065", "C00064", "C00041", "C00036", "C00042", "C00074", "C00091", "C00049"}


def _graph_sides(e: dict) -> tuple[set, set]:
    return tuple({c for c, _ in side} for side in equation(" ".join(e.get("EQUATION", []))))  # type: ignore[return-value]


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


def _coefs(e: dict) -> list[int]:
    """The coefficients above 1 that the reaction writes for a carrier or currency on its left (3 for 3 NADPH)."""
    return [int(m.group(1)) for m in re.finditer(r"(?<![\w.])(\d+) (C\d{5})\b", " ".join(e.get("EQUATION", [])).split("<=>")[0])
            if m.group(2) not in ("C00080", "C00001") and (m.group(2) in CARRIERS or is_currency("", kegg=m.group(2)))]


def _lumped(direct: list[dict]) -> int:
    """-1 when KEGG has a plain one-step A -> C reaction among the direct ones (no split, even if a net one exists), else the
    largest carrier coefficient of the net reactions (3 for GGPP -> phytyl-PP), 0 when there is no direct reaction."""
    k = [max(_coefs(e) or [0]) for e in direct]
    return -1 if any(n < 3 for n in k) else max(k, default=0)


def _net_ecs(direct: list[dict]) -> list[str]:
    """The EC numbers of the net reactions: the parts of a net reaction that have no EC of their own take its enzyme."""
    return sorted({x for e in direct if max(_coefs(e) or [0]) >= 3 for ln in e.get("ENZYME", []) for x in ln.split()})


def _genes(f: Any, code: str, rn: dict, rids: list[str], taxon: Any = None) -> tuple[dict, dict]:
    """(EC -> the organism's genes, reaction -> the genes of its KOs): a reaction with no EC (R08754) is checked by its KO, as promote does."""
    gene = genes(f, code, sorted({x for r in rids for ln in rn[r].get("ENZYME", []) for x in ln.split()}), taxon)
    ko, has = ko_genes(f, code, rids)
    return gene, {r: [g for k in ko.get(r, []) for g in has.get(k, [])] for r in rids}


def _by_name(f: Any, names: list[str]) -> Any:
    """The KEGG compound that lists one of these names exactly (find/compound), else None; KEGG's 400 for an odd name is no outage."""
    for name in (n for n in names if len(n) > 1):  # job 67: nor is a one-letter name of ours looked up (kegg_parse)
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
    looked = 0
    for r in pw.reactions:
        if r.status == "possible" or r.summary_of or looked >= CAP or len(seen) >= 5 * CAP:
            continue
        quotes = " ".join(e.quote or "" for e in r.evidence if e.kind == "paper")
        if ONE.search(quotes):
            pw.note(r.id, "info", "KEGG split: not split, the paper calls it one reaction.")
            continue
        ins = list(dict.fromkeys(k for p in r.inputs if (k := kid(p))))
        outs = list(dict.fromkeys(k for p in r.outputs if (k := kid(p))))
        for a, c in list(product(ins, outs))[:3]:
            if a == c or (a, c) in seen or looked >= CAP or len(seen) >= 5 * CAP:
                continue
            seen.add((a, c))
            ecs = sorted(ec_of(pw, r))
            lk = links(f, [a, c])
            both = sorted(x for x, cs in lk.items() if len(cs) == 2)  # first: these decide whether one reaction does A -> C, whatever way it is written
            rn = entries(f, "rn", both)
            direct = [e for e in rn.values() if (a in (s := _graph_sides(e))[0] and c in s[1]) or (c in s[0] and a in s[1])]
            net = _lumped(direct)  # R02063 GGPP + 3 NADPH -> phytyl-PP is the sum of three reductions
            if net < 0:
                pw.note(r.id, "info", f"KEGG split: not split, KEGG has one reaction for {a} -> {c}.")
                continue  # KEGG has one reaction for A and C: the step is not lumped (and costs none of CAP: GGPP -> phytyl-PP was step 13, after 12 of these)
            looked += 1
            rest = sorted((set(lk) | set(links(f, ecs, "ec"))) - set(both))
            rn.update(entries(f, "rn", rest[:max(MAX_RN - len(both), 0)]))
            adj, sides = _graph(rn)
            nxt, prv = {y for y, _ in adj.get(a, ())}, {u for u, vs in adj.items() if any(v == c for v, _ in vs)}
            if not _paths(adj, a, c) and 0 < len(near := min((x for x in (nxt, prv) if x), key=len, default=set())) <= 12:  # a 3-chain: its middle reaction touches neither
                extra = set(links(f, sorted(near)))
                rn.update(entries(f, "rn", sorted(extra - set(rn))[:MAX_RN]))
                adj, sides = _graph(rn)
            chains = [ch for ch in _paths(adj, a, c) if not net or len(ch) == net]
            if not chains:
                pw.note(r.id, "info", f"KEGG split: not split, KEGG lists no chain of {net or '2 or 3'} reactions from {a} to {c}.")
                continue
            gene, kog = _genes(f, code, rn, sorted({rid for ch in chains[:30] for _, rid in ch}), pw.taxon) if code else ({}, {})
            share = lambda ch: len({x for _, rid in ch for ln in rn[rid].get("ENZYME", []) for x in ln.split()} & set(ecs))  # noqa: E731
            have = lambda ch: sum(bool(kog.get(rid)) or any(gene.get(x) for ln in rn[rid].get("ENZYME", []) for x in ln.split()) for _, rid in ch)  # noqa: E731
            ranked: list = []
            for ch in sorted(chains, key=lambda ch: (len(ch), -share(ch), -have(ch), [rid for _, rid in ch])):
                if all(tuple(y for y, _ in ch) != tuple(y for y, _ in k) for k in ranked):  # one chain per route of compounds
                    ranked.append(ch)
            solid = have(ranked[0]) == len(ranked[0])
            # the best chain; when it is solid, the other solid chains as long as it too (KEGG's alternative routes), at most ALT in all
            for best in [ch for ch in ranked if len(ch) == len(ranked[0]) and (ch is ranked[0] or (solid and have(ch) == len(ch)))][:ALT]:
                mids = [y for y, _ in best[:-1]]
                names = {cid: [n.rstrip(";").strip() for n in e.get("NAME", []) if n.strip()] for cid, e in entries(f, "cpd", [a, c, *mids]).items()}
                if hub := [m for m in mids if is_currency(names.get(m, [m])[0], kegg=m) or m in GUARD]:
                    pw.note(r.id, "info", f"KEGG split: not split through {', '.join(hub)} ({a} -> {c}): a currency or hub compound sits in the middle.")
                    continue
                nodes = [a] + [y for y, _ in best]
                steps = []
                for (x, y), (_, rid) in zip(zip(nodes, nodes[1:]), best):
                    ecs_r = [e for ln in rn[rid].get("ENZYME", []) for e in ln.split()]
                    lf, rt = equation(" ".join(rn[rid].get("EQUATION", [])))
                    steps.append({"rid": rid, "from": x, "to": y, "lf": lf, "rt": rt, "ecs": ecs_r,
                                  "genes": {e: gene[e] for e in ecs_r if gene.get(e)}, "ko": kog.get(rid, []), "hide": unlabelled(pw, f, ecs_r, gene)})
                side = sorted({k for s in steps for k, _ in s["lf"] + s["rt"]} - set(nodes))
                for pre, grp in (("cpd", [k for k in side if k[0] == "C"]), ("gl", [k for k in side if k[0] == "G"])):
                    for cid, e in entries(f, pre, grp).items():
                        names[cid] = [n.rstrip(";").strip() for n in e.get("NAME", []) if n.strip()]
                plans.append({"broad": r.id, "a": a, "c": c, "nodes": nodes, "steps": steps, "names": names, "share": share(best) > 0, "via": _net_ecs(direct)})
    return plans


def counted(pw: Pathway, c: Any) -> bool:
    """Does the pathway itself name this compound: a paper is its evidence, or a stated step uses it? (A compound only the KEGG map
    frame added does not count: that would make the check circular.)"""
    return c is not None and (any(e.kind == "paper" for e in c.evidence) or any(
        r.status == "stated" and c.id in [p.ref for p in r.inputs + r.outputs] for r in pw.reactions))


def _add(pw: Pathway, plans: list[dict], code: Any, texts: Any) -> dict:
    done: list[dict] = []
    blob = " ".join(texts).casefold()
    for pl in plans:
        old = {x.id for x in pw.reactions}
        scope = pw.by_id()[pl["broad"]].scope  # job 120: a part of a neighbour step is a neighbour step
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
        # `named` only goes into the notes: whether the step's EC or a paper backs the middle compounds of the chain does not decide solid
        named = pl["share"] or all(counted(pw, known(k)) or any(re.search(r"(?<!\w)" + re.escape(n.casefold()) + r"(?!\w)", blob)
                                                              for n in names.get(k, [])[:4] if len(n) > 4) for k in pl["nodes"][1:-1])
        sure = all(t["genes"] or t["ko"] for t in pl["steps"])  # PO 2026-12-20: a chain with a gene for every part is solid, whether or not its middle compound is named
        lump = pw.by_id()[pl["broad"]].enzymes  # job 133: a label of the lump, or of an enzyme a paper names, is never left out
        kept = {x for q in pw.proteins if q.id in lump or any(e.kind == "paper" for e in q.evidence) for x in q.ec}
        for s in pl["steps"]:
            gl = ", ".join(gene_label(code, g) for g in [g for x in s["ecs"] for g in s["genes"].get(x, [])] + s["ko"])
            why = (f"KEGG {s['rid']} (EC {' '.join(s['ecs']) or 'none'}) is one of {len(pl['steps'])} reactions that KEGG lists for "
                   f"{chain}, which the pathway gives as the one step {pl['broad']}; "
                   + (f"{code} genes: {gl}" if sure else (f"{code} has no gene for it" if code else f'KEGG lists no organism named "{pw.organism}"') + ", so it is only possible" if not (s["genes"] or s["ko"])
                      else f"{code} genes: {gl}; but another part of the chain has no gene, so it is only possible")
                   + ("" if named else "; the middle compound is named by neither the pathway nor a paper"))
            ev = Evidence(kind="db", db="KEGG", accession=s["rid"], note=why)
            have = lambda x: next((q for q in pw.proteins if x in q.ec), None)  # noqa: E731
            one = lambda x: s["genes"][x][0] if len(s["genes"].get(x, [])) == 1 and ":" not in s["genes"][x][0] and not s["genes"][x][0].isdigit() else None  # noqa: E731
            kogene = s["ko"][0] if len(s["ko"]) == 1 and not s["ko"][0].isdigit() else None  # the gene the KO gave, for a part with no EC
            ecs = [x for x in s["ecs"] if "-" not in x] or pl["via"] or s["ecs"]
            shown = [x for x in ecs if x not in s.get("hide", ()) or x in kept] or ecs  # job 133
            enz = [Enzyme(q.name, q.gene, x) if (q := have(x)) else Enzyme(f"EC {x}", one(x), x) for x in shown]
            enz = [Enzyme(e.name, e.gene or kogene, e.ec) for e in enz]
            main = {s["from"], s["to"]}
            lf = sorted(s["lf"], key=lambda t: t[0] not in main)
            rt = sorted(s["rt"], key=lambda t: t[0] not in main)
            was = {c.id for c in pw.compounds}
            step = Step(kind="reaction", inputs=part(lf), outputs=part(rt), enzymes=enz, place=None, from_place=None,
                        to_place=None, cargo=[], reversible=None, certainty="possible", quote="", scope=scope)
            r = m.add_step(step, ev)
            for cid, _ in lf + rt:
                if (k := known(cid)) is not None and (k.id not in was or k.kegg == cid):  # a compound matched by name only gets no KEGG id from here
                    k.kegg = k.kegg or cid
                    k.synonyms += [x for x in names.get(cid, [])[1:4] if x != k.name and x not in k.synonyms]
                    if k.id not in was and cid not in pl["nodes"]:
                        k.side = True  # a cofactor of the sub-step, not a link of the chain
            if r is None:
                continue
            new = r.id not in old
            keep_ecs(m, r, step, ev, ecs, s.get("hide", set()), new)
            # a step joined from before is promoted only when its own EC is one of this sub-step's with an organism gene
            if new or (r.status == "possible" and not any(e.kind == "paper" for e in r.evidence) and set(r.ec) & set(s["genes"])):
                r.status = "filled" if sure else "possible"
            pw.note(r.id, "info", why + (" (a step the pathway already had)" if not new else "") + ".")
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
