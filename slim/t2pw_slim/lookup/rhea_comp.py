"""Job 442c: a Rhea polymer participant (rhea-comp id, such as "reduced [adrenodoxin]") has no ChEBI id in the record. When it matches
nothing of the step, its name (brackets dropped) is looked up by an exact ChEBI label; the step's own compound is accepted as the same
participant only when the two ChEBI ids are joined by one direct is_a, in either direction. No shared parents, nothing fuzzier."""
from __future__ import annotations

import re
from typing import Any, Optional

from ..model import Pathway, Reaction
from . import sources as S
from .compounds import chebi_num


def _label(name: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[\[\]]", "", name or "")).strip()


def _exact_id(f: Any, name: str, memo: dict) -> Optional[str]:
    if name not in memo:
        hits = [h for h in S.chebi_by_name(f, name) if h["match_type"] == "exact_label"]
        memo[name] = hits[0]["id"] if len(hits) == 1 else None
    return memo[name]


def _direct_is_a(f: Any, a: str, b: str, memo: dict) -> bool:
    if ("rel", a) not in memo:
        memo["rel", a] = {(x.get("type"), str(x.get("id"))) for x in (S.chebi_compound(f, a) or {}).get("relations") or []}
    return ("is a", b) in memo["rel", a] or ("has child", b) in memo["rel", a]


def link(f: Any, pw: Pathway, r: Reaction, hit: dict, fam: dict, memo: dict) -> Optional[tuple[dict, dict]]:
    """The record with each linked polymer part given its ChEBI id, and the families extended by that link; None when no part links."""
    mine = {n for p in r.inputs + r.outputs if (c := pw.compound(p.ref)) and (n := chebi_num(c.chebi))}
    known = mine.union(*(fam.get(n, []) for n in mine))
    if not any(m.group(1) in known for x in hit["left"] + hit["right"] if (m := re.match(r"chebi:(\d+)", x.get("molid", ""), re.I))):
        return None  # a record that shares no molecule with the step is not looked at (no lookup is spent on it)
    fam2, sides, linked = {k: list(v) for k, v in fam.items()}, {}, False
    for key in ("left", "right"):
        sides[key] = []
        for part in hit[key]:
            if part.get("molid", "").lower().startswith("rhea-comp") and (rid := _exact_id(f, _label(part.get("name") or ""), memo)):
                if n := next((n for n in sorted(mine) if n != rid and _direct_is_a(f, rid, n, memo)), None):
                    fam2.setdefault(n, []).append(rid)
                    part, linked = {**part, "molid": f"chebi:{rid}"}, True
            sides[key].append(part)
    return ({**hit, **sides}, fam2) if linked else None


def pair_tie(qs: list[str], tied: list[dict]) -> bool:
    """Job 442d: several equal records, all found only by the extra ChEBI-pair ask (the step's enzyme queries gave none): different
    reactions of one pair. Nothing is picked from them."""
    return len(tied) > 1 and not any(q.startswith("chebi:") for q in qs) and all(x["query"].startswith("chebi:") for x in tied)


def pair_only(r: Reaction) -> bool:
    """Job 452: the step's only database record is a Rhea record found by a ChEBI-pair ask (its evidence note is the query "chebi:.. chebi:.."). Such a
    record is a last resort, so the KEGG check of quote_org.kegg_lines still treats the step as open."""
    dbs = [e for e in r.evidence if e.kind == "db"]
    return bool(r.rhea and dbs) and all(e.db == "Rhea" and e.accession == r.rhea and (e.note or "").startswith("chebi:") for e in dbs)
