"""F19: expand a lumped step into the real reactions of a reaction database (Rhea). OFF in code: ``T2PW_RHEA_EXPANSION=1`` (and the anchoring
switch, whose stage calls this at its end, after every step is anchored and before consolidation).

A step that names several enzymes ("phytoene -> lycopene | PDS; ZDS; Z-ISO; CRTISO") is replaced by Rhea's own steps only when ALL hold:
every enzyme has a UniProt / EC identifier; the step has one main substrate and one main product; the records of the enzymes' accessions / EC
numbers (``uniprot:`` / ``ec:`` queries, the same ones the anchoring asks) form EXACTLY ONE chain from that substrate to that product (simple path,
<= MAX_DEPTH records, each an approved, balanced, plain, concrete record with one main on each side, read along the chain); and every named enzyme owns a
record on it. Anything else leaves the paper's step as it was and says why in the report. No model call; nothing from memory.
Each added step is written through the router's ``write`` (``source_route``: rhea + accession, tier 3, lineage ``database_grounded``, no evidence quote), is
anchored by ``_apply`` (``completion`` rhea), and carries ``expanded_from``. The paper's lumped step goes to ``quarantined_locked_reactions``
(reason ``expanded_by_database``). The consolidation never merges a step with ``source_route`` (``_Consol.views``), so the chain survives it."""
from __future__ import annotations

import copy
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from t2pw.service import final_payload_reactions as R
from t2pw.service import final_payload_router as RT

SWITCH = "T2PW_RHEA_EXPANSION"
MAX_DEPTH = 6
REASON = "expanded_by_database"
_STEREO = re.compile(r"^(?:all-)?(?:[\d,']+-)?(?:cis|trans|z|e)-")


def enabled() -> bool:
    return os.environ.get(SWITCH, "").strip().casefold() in ("1", "true", "yes", "on")


def _records(run: Any, accs: List[str], ecs: List[str], who: Dict[str, str]) -> Tuple[Dict[str, Dict[str, Any]], str]:
    """{rhea id: {"cand", "enz": {enzyme names}, "via": (tier, query)}} of every enzyme identifier's records; ("", reason) when one is unanswered."""
    recs: Dict[str, Dict[str, Any]] = {}
    for tier, ids in (("uniprot", accs[:R.ENZYME_QUERIES_MAX]), ("ec", ecs[:R.ENZYME_QUERIES_MAX])):
        for i in ids:
            cands = run.search(f"{tier}:{i}")
            if cands is None:
                return {}, f"rhea_not_answered ({tier}:{i})"
            for c in cands:
                r = recs.setdefault(c["rhea_id"], {"cand": c, "enz": set(), "via": (tier, f"{tier}:{i}", i)})
                r["enz"].add(who.get(i, ""))
    return recs, ""


def _edges(run: Any, recs: Dict[str, Dict[str, Any]], a: Any, b: Any) -> Tuple[List[Tuple[str, str, str, str]], str]:
    """[(from node, to node, rhea id, orientation)]: a usable record, read both ways. Nodes: "A" the step's substrate, "B" its product, else the molecule's ChEBI family."""
    out: List[Tuple[str, str, str, str]] = []

    def end(s: Any, p: Dict[str, Any]) -> bool:
        """The stated molecule itself, or its stereoisomer: the record's name is the stated name with a stereo prefix ("15-cis-phytoene" for "phytoene")
        AND both sit under one ChEBI parent. Endpoints only; the single-chain guard still has to hold."""
        if run.match(s, p):
            return True
        stem = _STEREO.sub("", p["name"].casefold())
        return bool(p["chebi"] and s.ids and stem != p["name"].casefold() and R._nk(stem) == R._nk(s.label) and run.chebi.parents(s.ids) & run.chebi.parents([p["chebi"]]))

    def node(p: Dict[str, Any]) -> Optional[str]:
        if end(a, p):
            return "A"
        if end(b, p):
            return "B"
        return "c" + min(run.chebi.family(p["chebi"]) or {p["chebi"]}) if p["chebi"] else None

    for rid, r in recs.items():
        c = r["cand"]
        if c.get("status") != "approved" or c.get("transport") or c.get("left") is None or c.get("right") is None:
            continue
        left, right = [run.part(p) for p in c["left"]], [run.part(p) for p in c["right"]]
        if any(p["location"] or p["coef"] is None for p in left + right):
            continue
        conc = {id(p): R._concrete(run, p) for p in left + right}
        if None in conc.values():
            return [], f"chebi_not_answered ({rid})"
        if all(conc.values()) and R._balance(run, [(1, p) for p in left] + [(-1, p) for p in right]).startswith("imbalanced"):
            continue  # (a record with a class placeholder, "a quinone", is not balance-checked, as in the anchoring; its placeholders are never added)
        ml, mr = [p for p in left if conc[id(p)] and not p["cur"]], [p for p in right if conc[id(p)] and not p["cur"]]
        if len(ml) == 1 and len(mr) == 1 and node(ml[0]) and node(mr[0]) and node(ml[0]) != node(mr[0]):
            out += [(node(ml[0]), node(mr[0]), rid, "as_written"), (node(mr[0]), node(ml[0]), rid, "reversed")]
    return out, ""


def _paths(edges: List[Tuple[str, str, str, str]]) -> List[List[Tuple[str, str, str, str]]]:
    found: List[List[Tuple[str, str, str, str]]] = []

    def go(at: str, path: List[Any], seen: set) -> None:
        if at == "B":
            found.append(list(path))
            return
        if len(path) >= MAX_DEPTH:
            return
        for e in edges:
            if e[0] == at and e[1] not in seen:
                go(e[1], path + [e], seen | {e[1]})

    go("A", [], {"A"})
    return found


def _expand_one(run: Any, rx: Dict[str, Any], today: str) -> Dict[str, Any]:
    comp = rx.get("completion")
    if rx.get("source_route") or rx.get("router_added") or rx.get("spontaneous") or (isinstance(comp, dict) and comp.get("source") in (R.SOURCE_SPECIFIC, R.SOURCE_GENERIC)):
        return {}
    accs, ecs, names, _acc_ec, who = R._enzyme_ids(run.payload, rx)
    if len(names) < 2:
        return {}  # one enzyme: the anchoring's step, not a lump
    if R._unevidenced_direction(rx):
        return {"refused": "direction_not_evidenced"}
    if any(n not in set(who.values()) for n in names):
        return {"refused": "enzyme_without_identifier"}
    ins, outs = [m for m in R._stated(run, rx.get("inputs")) if m.main], [m for m in R._stated(run, rx.get("outputs")) if m.main]
    if len(ins) != 1 or len(outs) != 1:
        return {"refused": "needs_one_main_substrate_and_product"}
    recs, why = _records(run, accs, ecs, who)
    edges, why2 = _edges(run, recs, ins[0], outs[0]) if not why else ([], "")
    if why or why2:
        return {"refused": why or why2}
    paths = sorted(_paths(edges), key=len, reverse=True)
    if not paths:
        return {"refused": "no_chain"}
    nodes = lambda p: [e[0] for e in p] + [p[-1][1]]  # noqa: E731
    if len(paths) > 1 and all(set(nodes(q)) < set(nodes(paths[0])) for q in paths[1:]):
        paths = paths[:1]  # the others are one record that spans steps of the longest chain (Rhea's overall record of a two-step conversion), through its own molecules
    if len(paths) > 1:
        return {"refused": "several_chains", "chains": [[e[2] for e in p] for p in paths][:4]}
    path = paths[0]
    if len(path) < 2:
        return {"refused": "one_record_only"}
    if not set(names) <= set().union(*(recs[e[2]]["enz"] for e in path)):
        return {"refused": "enzyme_without_step"}
    undo, reactions = R._snapshot(run, rx), run.payload["processes"]["reactions"]  # _snapshot returns the undo function
    n = len(reactions)
    try:
        added = []
        for k, (_f, _t, rid, orient) in enumerate(path):
            r, cand = recs[rid], recs[rid]["cand"]
            left, right = [run.part(p) for p in cand["left"]], [run.part(p) for p in cand["right"]]
            ia, oa = (left, right) if orient == "as_written" else (right, left)
            ph = {id(p): not R._concrete(run, p) for p in left + right}
            fit = {"cand": cand, "orient": orient, "result": {"matched": [], "paper_only": []}, "in": ia, "out": oa, "generic": any(ph.values()),
                   "balance": "not_checked: generic record" if any(ph.values()) else R._balance(run, [(1, p) for p in left] + [(-1, p) for p in right]), "placeholder": ph}
            main = lambda side: next(p["name"] for p in side if not p["cur"] and not ph[id(p)])  # noqa: E731
            enz = [copy.deepcopy(e) for e in rx.get("enzymes") or [] if (e.get("entity") if isinstance(e, dict) else e) in r["enz"]]
            name = f"{main(ia)} to {main(oa)}"
            row = {"name": name, "inputs": [], "outputs": [], "enzymes": enz, "biological_state": rx.get("biological_state"), "expanded_from": rx.get("name")}
            RT.write(run.payload, {"op": "new_reaction", "row": row}, mode="added", tier=3, source="rhea", accession=rid, retrieved=cand.get("retrieved") or today)
            tier, query, ident = r["via"]
            R._apply(run, reactions[-1], fit, tier, query, ident if tier == "ec" else None, "chain_search", sorted(r["enz"])[0] or None, "identifier", names)
            added.append((reactions[-1]["name"], rid))
    except Exception:
        undo()
        del reactions[n:]
        raise
    reactions[:] = [r for r in reactions if r is not rx]
    order = run.payload.get("reaction_order")
    if isinstance(order, list) and rx.get("name") in order:
        i = order.index(rx["name"])
        order[i:i + 1] = [a[0] for a in added]
    run.payload.setdefault("quarantined_locked_reactions", []).append(
        {"locked_reaction_id": rx.get("locked_reaction_id"),  # strict_quarantine._lock_id reads only the top level; without it the lock counts as unaccounted
         "reaction_name": str(rx.get("name")), "reason": REASON, "action": "removed", "original_reaction": rx, "expanded_into": [{"reaction": a, "rhea_id": r} for a, r in added]})
    return {"expanded_into": added}


def expand_reactions(run: Any, today: str) -> Dict[str, Any]:
    """Every lumped step of ``run.payload``; the report. A step that fails leaves the payload as it was."""
    rep: Dict[str, Any] = {"expanded": 0, "steps_added": 0, "refused": {}, "details": []}
    for rx in [r for r in (run.payload.get("processes") or {}).get("reactions") or [] if isinstance(r, dict)]:
        try:
            out = _expand_one(run, rx, today)
        except R._NoAnswer:
            out = {"refused": "rhea_not_answered"}
        except Exception as exc:  # noqa: BLE001 - one step never stops the others
            out = {"refused": f"error: {type(exc).__name__}: {str(exc)[:120]}"}
        if out.get("expanded_into"):
            rep["expanded"] += 1
            rep["steps_added"] += len(out["expanded_into"])
        elif out.get("refused"):
            rep["refused"][out["refused"].split(" (")[0]] = rep["refused"].get(out["refused"].split(" (")[0], 0) + 1
        if out:
            rep["details"].append({"reaction": rx.get("name"), **out})
    return rep
