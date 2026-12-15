"""Run every check. Checks write Check records and notes; they never add, drop, rename or re-id an element.
The test tests/unit/test_checks.py holds that: element and id counts are equal before and after."""
from __future__ import annotations

from typing import Any, Optional

from ..model import Pathway
from . import evidence, gaps, identity, rhea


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
