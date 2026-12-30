"""Reactions a tool reply listed that the model never wrote down (job 40, ERRORS.md A23).

The search loop asks KEGG for a map, a compound or an EC and the reply lists reactions. The model proposes some of them and forgets
others (job 38: "listed in a map but never made a step"). A KEGG reaction in a reply that connects two compounds already in the
pathway, that no step cites and that the model did not propose becomes a `possible` step: its source is the tool reply (the line is
in the evidence) and a note says where it came from. It is never written solid here. `kegg_promote`, `kegg_free`, `quote_org` and the
organism gene check decide later, as for every other `possible` KEGG step.
"""
from __future__ import annotations

import re

from ..build.merge import Merger, name_key
from ..build.name_join import pairs
from ..checks.shape import HUB
from ..lookup.kegg_hold import REVERSED
from ..model import Evidence, Pathway
from ..vendor.currency import is_currency
from .agent_ground import LOOP, Seen, Verdict
from .schema import Enzyme, Part, Step

MAX_PICKED = 25   # steps taken per run
KEGG_ID = re.compile(r"R\d{5}")
EC = re.compile(r"\d+\.[\d\-]+\.[\d\-]+\.[\dn\-]+")


def _cited(pw: Pathway, items: list) -> set[str]:
    """Reaction ids a step of the pathway or a step the model proposed already cites."""
    return ({e.accession for r in pw.reactions for e in r.evidence if e.accession}
            | {e.accession for _, v, _ in items for e in v.evidence if e.accession})


def pick_up(pw: Pathway, seen: Seen, items: list, offered: set[str] = frozenset()) -> list[tuple[Step, Verdict, str]]:
    """The steps to add, as (step, verdict, text) like the model's own; the caller merges them with the same code.
    ``offered`` (job 152): ids the code showed the model unasked; they are the model's to take, never picked up for it."""
    used: dict[str, int] = {}
    for r in pw.reactions:
        for p in r.inputs + r.outputs:
            used[p.ref] = used.get(p.ref, 0) + 1
    names = [c.name for c in pw.compounds if not c.side] + [s for c in pw.compounds if not c.side for s in c.synonyms]
    ours = [n for c in pw.compounds if not c.side and used.get(c.id, 0) < HUB for n in [c.name, *c.synonyms]]
    every = [x for ids in seen.sides.values() for side in ids for x in side]
    m = Merger(pw, [(a, b) for a, b, _ in pairs(names + every)])
    mine = {m.keys.find(name_key(n)) for n in ours}
    have, out = _cited(pw, items), []
    for rid, (left, right) in seen.sides.items():
        if not KEGG_ID.fullmatch(rid) or rid in have or rid in offered or len(out) >= MAX_PICKED:
            continue
        if rid in REVERSED:
            left, right = right, left
        main = lambda xs: [n for n in xs if not is_currency(n)]  # noqa: E731
        hit = lambda xs: any(m.keys.find(name_key(n)) in mine for n in main(xs))  # noqa: E731
        if not (main(left) and main(right) and hit(left) and hit(right)):
            continue
        line = seen.lines.get(rid, rid)
        ecs = list(dict.fromkeys(EC.findall(line.rsplit("| EC ", 1)[-1]))) if "| EC " in line else []
        step = Step(kind="reaction", inputs=[Part(n) for n in left], outputs=[Part(n) for n in right],
                    enzymes=[Enzyme(f"EC {x}", None, x) for x in ecs], place=None, from_place=None, to_place=None, cargo=[],
                    reversible=None, certainty="possible", quote="")
        ev = Evidence(kind="db", db="KEGG", accession=rid,
                      note=f"KEGG reaction {rid}, {LOOP}: a reply of its kegg tool listed it and the model never proposed it: {line[:200]}")
        out.append((step, Verdict("possible", [ev], [], {"picked"}), " + ".join(left) + " -> " + " + ".join(right)))
    return out
