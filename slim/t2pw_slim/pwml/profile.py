"""Apply the PWML rules to a copy of a finished run's pathway.json, then write pathway.pwml.

    python -m t2pw_slim pwml runs/<run>

Writes pwml_ready.json (the changed copy plus a "pwml" section), changes.json and changes.md (one record
per change), and pathway.pwml. pathway.json is read once and never written; the run checks that its bytes
are the same afterwards.
"""
from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path

from ..lookup.pathbank_local import data_file
from ..model import Pathway
from ..out.report import unfinished
from .ctx import Ctx, StopProfile
from .rules import RULES

_BROKEN = ("points at missing", "duplicate id", "duplicate place key", "is not a protein")


def profile(pw: Pathway, data=data_file) -> Ctx:
    """Run every rule on a deep copy of pw; pw itself is never changed. Raises StopProfile."""
    broken = [p for p in pw.check() if any(b in p for b in _BROKEN)]
    if broken:
        raise StopProfile("the payload has broken references: " + "; ".join(broken[:5]))
    pw = Pathway.from_dict(copy.deepcopy(pw.to_dict()))
    before = set(pw.check())
    ctx = Ctx(pw, data)
    for rule in RULES:
        ctx.rule = rule
        rule.fn(ctx)
    ctx.rule = None
    problems = self_check(ctx, before)
    if problems:
        raise StopProfile("the PWML profile failed its own check: " + "; ".join(problems[:5]))
    return ctx


def self_check(ctx: Ctx, problems_before: set[str]) -> list[str]:
    out: list[str] = []
    left = {c["element"] for c in ctx.changes if c["action"] == "leave_out" and c["field"] is None}
    for eid in ctx.removed - left:
        out.append(f"{eid} was left out with no record")
    present = set(ctx.pw.by_id()) | {p.key for p in ctx.pw.places}
    for c in ctx.changes:
        if c["element"] not in present and c["element"] not in ctx.removed:
            out.append(f"record {c['rule']} points at unknown {c['element']}")
    out += [p for p in ctx.pw.check() if p not in problems_before]
    return out


def changes_md(pw: Pathway, ctx: Ctx) -> str:
    counts = Counter(c["action"] for c in ctx.changes)
    lines = [f"# PWML changes for {pw.name} ({pw.organism})", "",
             "pathway.json is unchanged. These are the changes made to a copy so PathWhiz can import it.", "",
             "Counts: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) if counts else "No changes.", ""]
    if ctx.pwml["warnings"]:
        lines += ["## Warnings", ""] + [f"- {w}" for w in ctx.pwml["warnings"]] + [""]
    lines += ["## Changes", "", "| rule | element | action | field | before | after | reason |",
              "|---|---|---|---|---|---|---|"]
    for c in ctx.changes:
        cells = [c["rule"], f"{c['name']} ({c['element']})", c["action"], c["field"] or "",
                 _short(c["before"]), _short(c["after"]), c["reason"]]
        lines.append("| " + " | ".join(str(x).replace("|", "/") for x in cells) + " |")
    if ctx.dropped_checks:
        lines += ["", f"{ctx.dropped_checks} checks and notes about left-out elements are not in pwml_ready.json."]
    return "\n".join(lines) + "\n"


def _short(v) -> str:
    s = "" if v is None else json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v
    return s if len(s) <= 60 else s[:57] + "..."


def run_profile(run_dir: Path, write_pwml: bool = True) -> str:
    run_dir = Path(run_dir)
    src = run_dir / "pathway.json"
    if not src.exists():
        return f"stopped: no pathway.json in {run_dir}"
    why = unfinished(run_dir)
    if why == "no finished run":
        return f"stopped: {run_dir} is not a finished run (agent.jsonl but no summary.json)"
    raw = src.read_bytes()
    for stale in ("pwml_stopped.txt", "pwml_problems.txt", "pathway.pwml"):
        (run_dir / stale).unlink(missing_ok=True)
    pw = Pathway.from_dict(json.loads(raw.decode("utf-8")))
    try:
        ctx = profile(pw)
    except StopProfile as e:
        (run_dir / "pwml_stopped.txt").write_text(str(e) + "\n", encoding="utf-8")
        return f"stopped: {e}"
    ready = dict(ctx.pw.to_dict(), pwml=ctx.pwml)
    (run_dir / "pwml_ready.json").write_text(json.dumps(ready, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "changes.json").write_text(json.dumps(ctx.changes, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_dir / "changes.md").write_text(changes_md(ctx.pw, ctx), encoding="utf-8")
    msg = (f"{why}; " if why else "") + f"profile: {len(ctx.changes)} changes, {len(ctx.removed)} elements left out"
    if write_pwml:
        from .validate import validate
        from .writer_xml import write_pwml
        out = run_dir / "pathway.pwml"
        write_pwml(ready, out)
        problems = validate(out)
        msg += f"; wrote {out.name}" + (f" with {len(problems)} problems (see pwml_problems.txt)" if problems else "")
        if problems:
            (run_dir / "pwml_problems.txt").write_text("\n".join(problems) + "\n", encoding="utf-8")
    if src.read_bytes() != raw:  # never expected; a guard for future edits
        return "stopped: pathway.json changed during the profile"
    return msg
