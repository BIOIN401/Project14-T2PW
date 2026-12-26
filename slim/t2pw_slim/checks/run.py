"""Run every check. Checks write Check records and notes; they never add, drop, rename or re-id an element. (Two checks change
a step: shape.route_scope may change its scope label from neighbour to core, job 27, ERRORS.md G1; off_route.run may make
a neighbour step possible, job 46, ERRORS.md D10; both add a note.)
The test tests/unit/test_checks.py holds that: element and id counts are equal before and after."""
from __future__ import annotations

from typing import Any, Optional

from ..lookup import db_place
from ..model import Pathway
from . import evidence, gaps, identity, off_route, rhea, shape


def run_checks(pw: Pathway, f: Any, texts: Optional[dict[str, str]] = None) -> dict[str, int]:
    texts = texts or {}
    before = len(pw.checks)
    for name, fn in (
        ("chebi_agrees", lambda: identity.chebi_agrees(pw, f)),
        ("shared_id", lambda: identity.shared_id(pw)),
        ("id_kind", lambda: identity.id_kind(pw)),
        ("cofactor_used", lambda: identity.cofactor_used(pw)),
        ("class_term", lambda: identity.class_term(pw)),
        ("db_match_rule", lambda: identity.db_match_rule(pw)),
        ("uniprot_organism", lambda: identity.uniprot_organism(pw)),
        ("name_in_text", lambda: evidence.name_in_text(pw, texts)),
        ("paper_supports", lambda: evidence.paper_supports(pw)),
        ("place_inferred", lambda: evidence.place_inferred(pw)),
        ("transport_sides", lambda: evidence.transport_sides(pw)),
        ("rhea", lambda: rhea.run(pw)),
        ("gaps", lambda: gaps.run(pw)),
        ("transporter_is_enzyme", lambda: shape.transporter_is_enzyme(pw)),
        ("junk_name", lambda: shape.junk_name(pw)),
        ("route_scope", lambda: shape.route_scope(pw)),
        ("off_route", lambda: off_route.run(pw)),
        ("recorded_places", lambda: db_place.record(pw, f)),  # job 190: data for the drawing; no place is set
    ):
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - a broken check is a note, never a crash
            pw.note("pathway", "warn", f"check {name} could not run: {type(e).__name__}: {e}")
    counts: dict[str, int] = {"pass": 0, "flag": 0, "unknown": 0}
    for c in pw.checks[before:]:
        counts[c.verdict] = counts.get(c.verdict, 0) + 1
    pw.run["check_counts"] = counts
    return counts
