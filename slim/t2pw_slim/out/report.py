"""The human files of a run: notes.md, checks.md and summary.json."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from ..model import Pathway

NOT_REPORTED = "not reported"
FIELDS = {"prompt_tokens": "prompt_tokens", "completion_tokens": "completion_tokens", "cost_credits": "cost"}  # ours: OpenRouter's


def _tally(calls: list) -> dict[str, Any]:
    live = [u for _, cached, _, u in calls if not cached]
    out: dict[str, Any] = {"live_calls": len(live), "cached_calls": len(calls) - len(live),
                           "cut_replies": sum(bool(c[2]) for c in calls)}
    for name, key in FIELDS.items():
        got = [u[key] for u in live if isinstance(u, dict) and isinstance(u.get(key), (int, float))]
        out[name] = round(sum(got), 8) if got or not live else NOT_REPORTED  # no live call: nothing was used
        if got and len(got) < len(live):
            out[f"{name}_missing_from_calls"] = len(live) - len(got)  # the sum is then a floor
    return out


def llm_use(calls: list) -> dict[str, Any]:
    """Totals of one run's model calls (LLM.calls), and the same by prompt kind."""
    return {**_tally(calls), "by_kind": {k: _tally([c for c in calls if c[0] == k]) for k in sorted({c[0] for c in calls})}}


def use_line(use: dict[str, Any]) -> str:
    part = lambda k: f"{use[k]}" + (f" (missing from {n} call(s))" if (n := use.get(f"{k}_missing_from_calls")) else "")  # noqa: E731
    return (f"model calls: {use['live_calls']} live, {use['cached_calls']} cached, {use['cut_replies']} cut; "
            f"tokens in {part('prompt_tokens')}, out {part('completion_tokens')}; cost in credits {part('cost_credits')}")


NOMODEL = "No step comes from the model, and a model call failed."


def cause(llm: Any) -> str:
    """The last model error, for a failed run's message. "" when there is none or the run says why it was refused."""
    err = getattr(llm, "last_error", "")
    return f" Last model error: {err}" if err and not getattr(llm, "refused", "") else ""


def llm_notes(pw: Pathway, llm: Any) -> str:
    """Before the files are written: the run's use goes into pw.run, cut and refused calls into notes.
    Returns why the model refused the run, or ""."""
    calls = getattr(llm, "calls", None)
    if calls is not None:
        pw.run["llm_use"] = use = llm_use(calls)
        if use["cut_replies"]:
            kinds = ", ".join(f"{k} {v['cut_replies']}" for k, v in use["by_kind"].items() if v["cut_replies"])
            pw.note("pathway", "warn", f"{use['cut_replies']} model reply(ies) were cut by the provider at the length "
                    f"limit, so steps may be missing ({kinds}).")
    refused = getattr(llm, "refused", "")
    if refused:
        pw.note("pathway", "warn", f"The run is incomplete: {refused}. No further model call was made.")
    elif cause(llm) and not ((pw.run.get("agent") or {}).get("steps_proposed")
                             or any(e.kind == "paper" for s in pw.reactions + pw.transports for e in s.evidence)):
        pw.note("pathway", "warn", NOMODEL + cause(llm))
    return refused


def unfinished(run_dir: Path) -> str:
    """"" for a finished run folder, else why not. A killed run has the search loop's pathway.json and no summary.json."""
    summ = Path(run_dir) / "summary.json"
    if not summ.exists():
        return "no finished run" if (Path(run_dir) / "agent.jsonl").exists() else ""
    try:
        status = json.loads(summ.read_text(encoding="utf-8")).get("status")
    except (OSError, ValueError):
        return "no finished run"
    return "incomplete run" if status == "incomplete" else ""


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
        if "llm_use" in pw.run:
            out["llm"]["use"] = pw.run["llm_use"]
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
    if use := (summ.get("llm") or {}).get("use"):
        print(use_line(use))
    return problems
