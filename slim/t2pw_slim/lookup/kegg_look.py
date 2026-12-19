"""Two helpers of the KEGG frame, moved out of kegg.py (job 27) to keep that file under 400 lines; kegg.py re-exports both."""
from __future__ import annotations

from typing import Any, Optional

from ..build.summary import _chain
from ..model import Pathway


def ec_of(pw: Pathway, r: Any) -> set[str]:
    """Every EC number of a reaction of ours: its own and those of its enzymes."""
    by = pw.by_id()
    return set(r.ec) | {e for pid in r.enzymes if (p := by.get(pid)) is not None for e in getattr(p, "ec", [])}


def locate(pw: Pathway, ends: list[tuple[Optional[set[str]], Optional[set[str]]]]) -> tuple[set[int], dict[str, tuple[int, int]]]:
    """Which steps of an ordered database route do our reactions cover? ``ends[i]`` is (main inputs, main outputs) of step i
    as ids of our compounds, None where we do not know one of them; any source with an ordered route can use this (job 17).
    Returns (the indexes of steps one of our reactions matches exactly, {our reaction id: (i, j)}) where a reaction that
    matches no single step starts like step i and ends like step j > i: our lumped A -> C for the route's A -> B -> C. The
    shortest such span is taken. A reaction that a chain of our own steps already sums up (build/summary.py) is no lump:
    the chain is there under other names, and the route's steps would only repeat it."""
    sides = {r.id: ({p.ref for p in r.inputs}, {p.ref for p in r.outputs}) for r in pw.reactions}
    steps = [r for r in pw.reactions if r.status != "possible"]
    hit, lumps = set(), {}
    for rid, (ins, outs) in sides.items():
        exact = {i for i, (a, b) in enumerate(ends) if a and b and a <= ins and b <= outs}
        starts = [i for i, (a, _) in enumerate(ends) if a and a <= ins]
        spans = [(j - i, i, j) for i in starts for j, (_, b) in enumerate(ends) if j > i and b and b <= outs]
        hit |= exact
        if not exact and spans and not _chain(pw, pw.by_id()[rid], steps):  # type: ignore[arg-type]
            lumps[rid] = min(spans)[1:]
    return hit, lumps


def look_up_added(pw: Pathway, f: Any, texts: Any, old_c: set[str], old_p: set[str]) -> None:
    """The compound and protein lookups for only what the check added (job 17). The other elements are hidden from the two
    passes, so nothing is looked up twice (no second evidence entry); chebi_families is merged, not rebuilt."""
    from . import abbrev, compounds, proteins
    all_c, all_p = pw.compounds, pw.proteins
    fam = {k: set(v) for k, v in (pw.run.get("chebi_families") or {}).items()}
    pw.compounds, pw.proteins = [c for c in all_c if c.id not in old_c], [p for p in all_p if p.id not in old_p]
    try:
        table = abbrev.expansions(texts)
        compounds.fill_compounds(pw, f, table)
        proteins.fill_proteins(pw, f, table)
    finally:
        pw.compounds = [c for c in all_c if c.id in old_c] + pw.compounds
        pw.proteins = [p for p in all_p if p.id in old_p] + pw.proteins
        for k, v in (pw.run.get("chebi_families") or {}).items():
            fam.setdefault(k, set()).update(v)
        pw.run["chebi_families"] = {k: sorted(v) for k, v in fam.items() if v}


def reverse_of(pw: Pathway, a: Optional[set[str]], b: Optional[set[str]]) -> Any:
    """Job 29: the paper's own step that runs from b to a, for a database step from a to b (the paper contradicts its direction)."""
    return next((r for r in pw.reactions if r.status == "stated" and a and b and
                 b <= {p.ref for p in r.inputs} and a <= {p.ref for p in r.outputs}), None)
