"""The "Details" lines of description.md that say what backs each drawn step (job 287)."""
from __future__ import annotations

from ..build.scope import LINE, _no_gene
from ..model import Reaction, Transport
from .describe_terms import _and, _spans


def backing(steps: list[Reaction | Transport]) -> list[str]:
    """One line a kind, each step in exactly one. What confirms a step is what build/scope.dash_unconfirmed counts."""
    lines: dict[str, dict[str, list[str]]] = {}  # {head: {words after the numbers: step ids}}
    for s in steps:
        records = [("UniProt" if LINE in (e.note or "") else e.db or "a database", e.note or "") for e in s.evidence if e.kind == "db"]
        dbs = {db for db, note in records if not _no_gene(note)} | ({"Rhea"} if getattr(s, "rhea", None) else set())
        paper = any(e.kind == "paper" for e in s.evidence)
        names = sorted(dbs or {db for db, _ in records})
        words = _and(names) if names else ""
        if dbs == {"Rhea"}:
            head, words = "a Rhea match alone, and Rhea names no organism", "with a paper" * paper
        elif dbs:
            head = "a paper and a database record" if paper else "a database record, no paper"
        elif records:
            head = "a paper and " * paper + "a database record that says the organism has no gene for it"
        else:
            head = "a paper only, no database record" if paper else "no paper and no database record"
        head = ("Dashed, " if s.status == "possible" else "") + head
        lines.setdefault(head[0].upper() + head[1:], {}).setdefault(words, []).append(s.id)
    spans = lambda ids: ", ".join(_spans([i for i in ids if i[0] == k]) for k in dict.fromkeys(i[0] for i in ids))  # noqa: E731  R, then T
    return [f"- {head}: {'; '.join(spans(ids) + (f' ({words})' if words else '') for words, ids in by.items())}."
            for head, by in sorted(lines.items(), key=lambda x: x[0].startswith("Dashed"))]  # solid first
