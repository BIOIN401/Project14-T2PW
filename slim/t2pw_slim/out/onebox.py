"""One enzyme box per step on the full drawing (job 251). Works on the drawing model only: pathway.json and the SBML are not touched."""
from __future__ import annotations

from typing import Any


def _kind(x: dict) -> tuple[str, str]:
    return x["entity_type"], x["entity_key"]


def _said(rec: dict) -> str:
    """One member in the box's hover text: its full name, every id, its flags."""
    info = rec.get("info") or {}
    more = [f"UniProt {rec['uniprot_id']}" if rec.get("uniprot_id") else "", f"gene {info['gene']}" if info.get("gene") else "",
            f"EC {', '.join(info['ec'])}" if info.get("ec") else "", "no database id" if rec.get("no_database_id") else "",
            rec.get("fold_note") or ""]
    return rec["name"] + (f" [{'; '.join(x for x in more if x)}]" if any(more) else "")


def _first_order(rec: dict) -> tuple[str, tuple[bool, bool]]:
    """The overview's rule (overview._enzyme): a name before a number, a whole number before "2.3.1.-"."""
    name = rec["name"].split(";")[0].strip()
    return name, (name.startswith("EC "), name.endswith("-"))


def one_box(dm: dict[str, Any]) -> dict[str, Any]:
    """The enzymes of each drawn step as one entity "first +N more" (regulated ones named first), and the regulation links that ended at one of them moved to it."""
    ents = dm["entities"]
    rec_of = {(t, e["key"]): e for t, k in (("protein", "proteins"), ("protein_complex", "protein_complexes"),
                                              ("compound", "compounds"), ("nucleic_acid", "nucleic_acids")) for e in ents[k]}
    reactions = dm["processes"]["reactions"]
    steps: dict[tuple, list[dict]] = {}  # the renderer draws identical steps once, so they share one box
    for r in reactions:
        sig = (frozenset(map(_kind, r["left"])), frozenset(map(_kind, r["right"])), r["biological_state_key"], r["direction"])
        steps.setdefault(sig, []).append(r)
    own = {(*_kind(x), r["biological_state_key"]) for r in reactions for x in r["left"] + r["right"]}  # already drawn as itself
    own |= {(*_kind(x), x[side]) for t in dm["processes"]["transports"] for x in t["transport_elements"]
            for side in ("left_biological_state_key", "right_biological_state_key")}
    named = {(*_kind(g), r["biological_state_key"]) for r in reactions for g in r["regulators"]}  # a regulation link names these
    named |= {(*_kind(it[s]), it[f"{s}_biological_state_key"]) for it in dm["processes"]["interactions"] for s in ("left", "right")}
    moved: dict[tuple, dict] = {}  # (enzyme, place) -> the box that stands for it: the first drawing of it, as the renderer picks
    for (_, _, state, _), group in steps.items():
        members = list(dict.fromkeys(_kind(x) for r in group for x in r["enzymes"] if _kind(x) in rec_of))
        if len(members) < 2:
            own |= {(*m, state) for m in members}
            continue
        members.sort(key=lambda m: ((*m, state) not in named, _first_order(rec_of[m])[1]))
        recs = [rec_of[m] for m in members]
        key = f"box_{group[0]['key']}"
        shown = max(1, sum((*m, state) in named for m in members))  # each regulated enzyme is printed by name
        more = f" +{len(recs) - shown} more" if len(recs) > shown else ""
        bare = sum(bool(r.get("no_database_id")) for r in recs)  # the mark is worn when all lack an id; some is said in words
        part = f" ({bare} of {len(recs)} without id)" if 0 < bare < len(recs) else ""
        box = {"key": key, "name": " / ".join(_first_order(x)[0] for x in recs[:shown]) + more + part, "info": {},
               "ids": [m[1] for m in members],  # the text and the chain picture keep this order (out/describe_terms.py)
               "enzymes": [x["name"] for x in recs],  # the selfcheck looks for each of them
               "no_database_id": bare == len(recs),
               "fold_note": f"all {len(recs)} enzymes of this step{part}: " + " | ".join(map(_said, recs))}
        ents["proteins"].append(box)
        for r in group:
            r["enzymes"] = [{"entity_type": "protein", "entity_key": key}]
        for m in members:
            if (*m, state) not in own:
                moved.setdefault((*m, state), {"entity_type": "protein", "entity_key": key})

    for r in reactions:
        for g in r["regulators"]:
            if new := moved.get((*_kind(g), r["biological_state_key"])):
                name = rec_of[_kind(g)]["name"]
                g.update(new, evidence=f"enzyme {name}" + (f": {g['evidence']}" if g.get("evidence") else ""))
    for it in dm["processes"]["interactions"]:
        ends = {s: moved.get((*_kind(it[s]), it[f"{s}_biological_state_key"])) for s in ("left", "right")}
        if ends["left"] and ends["right"] and ends["left"] == ends["right"]:
            continue  # both enzymes in one box: a line to itself would not show, so each keeps its own drawing
        if any(ends.values()):
            it["name"] += " " + rec_of[_kind(it["right"])]["name"]
            it.update({s: v for s, v in ends.items() if v})
    return dm
