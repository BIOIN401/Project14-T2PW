"""The human files of a run: notes.md, checks.md and summary.json."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from ..model import Pathway


def _name(pw: Pathway, eid: str) -> str:
    el = pw.by_id().get(eid)
    if el is None:
        return eid
    return getattr(el, "name", None) or eid


def notes_md(pw: Pathway) -> str:
    lines = [f"# Notes for {pw.name or 'unnamed pathway'} ({pw.organism})", ""]
    warn = [n for n in pw.notes if n.level == "warn"]
    info = [n for n in pw.notes if n.level == "info"]
    for title, group in (("Warnings", warn), ("Information", info)):
        if not group:
            continue
        lines += [f"## {title}", ""]
        for n in group:
            about = "" if n.about == "pathway" else f" ({_name(pw, n.about)})"
            lines.append(f"- {n.text}{about}")
        lines.append("")
    if len(lines) == 2:
        lines.append("No notes.")
    return "\n".join(lines) + "\n"


def checks_md(pw: Pathway) -> str:
    """Flags first, then unknown, then a count of passes."""
    lines = [f"# Checks for {pw.name or 'unnamed pathway'}", ""]
    counts = Counter(c.verdict for c in pw.checks)
    lines.append(f"{counts.get('flag', 0)} flagged, {counts.get('unknown', 0)} unknown, "
                 f"{counts.get('pass', 0)} passed. A check never removes anything; flagged items stay in every file.")
    lines.append("")
    for verdict, title in (("flag", "Flagged"), ("unknown", "Could not check")):
        group = [c for c in pw.checks if c.verdict == verdict]
        if not group:
            continue
        lines += [f"## {title}", "", "| check | element | source | detail |", "|---|---|---|---|"]
        for c in sorted(group, key=lambda c: (c.name, c.about)):
            detail = c.detail.replace("|", "/").replace("\n", " ")[:200]
            lines.append(f"| {c.name} | {_name(pw, c.about)} | {c.source} | {detail} |")
        lines.append("")
    passed = Counter(c.name for c in pw.checks if c.verdict == "pass")
    if passed:
        lines += ["## Passed", ""] + [f"- {k}: {v}" for k, v in sorted(passed.items())] + [""]
    return "\n".join(lines) + "\n"


def summary(pw: Optional[Pathway], status: str, stage: str, message: str, timings: dict[str, float],
            extra: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    out: dict[str, Any] = {"status": status, "stage": stage, "message": message,
                           "timings_s": {k: round(v, 2) for k, v in timings.items()}}
    if pw is not None:
        out["pathway"] = pw.name
        out["organism"] = pw.organism
        out["counts"] = {
            "papers": len(pw.papers), "compounds": len(pw.compounds), "proteins": len(pw.proteins),
            "reactions": len([r for r in pw.reactions if r.status != "possible" and not r.summary_of]),
            "summary_steps": len([r for r in pw.reactions if r.summary_of]),
            "transports": len([t for t in pw.transports if t.status != "possible"]),
            "possible_steps": len([s for s in pw.reactions + pw.transports if s.status == "possible"]),
            "neighbour_steps": len([s for s in pw.reactions + pw.transports if s.scope == "neighbour"]),
            "regulations": len(pw.regulations), "notes": len(pw.notes),
            "compounds_with_chebi": len([c for c in pw.compounds if c.chebi]),
            "proteins_with_uniprot": len([p for p in pw.proteins if p.uniprot]),
        }
        out["checks"] = dict(Counter(c.verdict for c in pw.checks))
        out["databases"] = pw.run.get("databases", {})
        out["llm"] = {"model": pw.run.get("model"), "providers": pw.run.get("providers", [])}
    if extra:
        out.update(extra)
    return out


def write_all(pw: Optional[Pathway], run_dir: Path, summ: dict[str, Any]) -> list[str]:
    """Write notes.md, checks.md and summary.json. Returns problems; never raises."""
    problems = []
    if pw is not None:
        for name, fn in (("notes.md", notes_md), ("checks.md", checks_md)):
            try:
                (run_dir / name).write_text(fn(pw), encoding="utf-8")
            except Exception as e:  # noqa: BLE001 - a report file must not stop the others
                problems.append(f"{name} failed: {e}")
    (run_dir / "summary.json").write_text(json.dumps(summ, indent=2, default=str), encoding="utf-8")
    return problems
