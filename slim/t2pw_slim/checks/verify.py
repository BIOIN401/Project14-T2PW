"""Optional (SLIM_VERIFY=on): one LLM verdict per stated step against its own quote. A check only; nothing changes.
# Small port of src/t2pw/service/reaction_verifier.py at 7d6d9dce (1,005 lines, default off there too):
# the verdict set is kept, the retry, batching and auto-repair are not.
"""
from __future__ import annotations

from typing import Any, Optional

from ..llm.schema import fill, load_prompt
from ..model import Pathway

VERDICTS = {"ok", "incomplete", "vague", "split", "summary", "off_pathway", "reversed", "not_stated"}


def _side(pw: Pathway, parts) -> str:
    return " + ".join((pw.compound(p.ref).name if pw.compound(p.ref) else p.ref) for p in parts)


def describe(pw: Pathway, r) -> str:
    enz = ", ".join(pw.protein(e).name if pw.protein(e) else e for e in r.enzymes)
    return f"{_side(pw, r.inputs)} -> {_side(pw, r.outputs)}" + (f" (enzyme: {enz})" if enz else "")


def verify(pw: Pathway, llm: Any, texts: Optional[dict[str, str]] = None) -> dict[str, int]:
    version, template = load_prompt("verify")
    counts: dict[str, int] = {}
    for r in pw.reactions:
        if r.status != "stated" or r.summary_of:  # a summary step is not shown, so no LLM call is spent on it
            continue
        quote = next((e.quote for e in r.evidence if e.kind == "paper" and e.quote), "")
        if not quote:
            pw.add_check("step_verifier", r.id, "unknown", "llm", "no quote to check against")
            continue
        system = fill(template, pathway=pw.name, organism=pw.organism, step=describe(pw, r), quote=quote)
        rep = llm.ask_json(system, "Give the verdict.", f"{version}:{r.id}", require="verdict")
        v = (rep.data or {}).get("verdict") if isinstance(rep.data, dict) else None
        if v not in VERDICTS:
            pw.add_check("step_verifier", r.id, "unknown", "llm", "the verifier reply could not be read")
            continue
        counts[v] = counts.get(v, 0) + 1
        why = str((rep.data or {}).get("why") or "")[:200]
        pw.add_check("step_verifier", r.id, "pass" if v == "ok" else "flag", "llm", f"{v}: {why}".strip())
    pw.run["verify_counts"] = counts
    return counts
