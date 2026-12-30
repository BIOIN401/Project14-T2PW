"""Job 152: the loose ends of the file, searched once by code when the search loop first stops with calls left.

The loop's own kegg tool runs on each loose end (a main compound a solid step uses and none makes, or makes and none uses; no hub,
currency or carrier). The reactions that have a gene in the run's organism and are not yet a solid step are shown to the model as one
tool result it did not ask for, grouped by loose end. It stays the model's choice: ``offered`` ids are registered as shown, so a cited
id passes the source check as usual, and pick_up never adds them (job 40) just because they were shown. Every search uses one of the
calls left; the text holds MAX_CHARS characters at most, loose ends in file order, and says how many were left out.
"""
from __future__ import annotations

from collections import Counter
from typing import Callable

from ..checks.shape import HUB
from ..lookup.kegg_split import GUARD
from ..model import Compound, Pathway
from ..vendor.currency import is_currency
from .agent_tools import Tools
from .second_look import gaps

LABEL = "kegg (every loose end of the file, searched by code)"
MAX_CHARS = 16000


def loose_ends(pw: Pathway) -> list[Compound]:
    """The compounds `gaps` lists (unmade first, then unused) that can start a search: no hub, currency, GUARD compound or bracketed carrier."""
    unmade, unused = gaps(pw)
    uses = Counter(p.ref for r in pw.reactions if r.status != "possible" for p in r.inputs + r.outputs)
    found = (pw.compound(c) for c in dict.fromkeys(unmade + unused))
    return [c for c in found if c and uses[c.id] < HUB and not is_currency(c.name, kegg=c.kegg) and c.kegg not in GUARD and not c.name.startswith("[")]


def offer(pw: Pathway, tools: Tools, st: dict, offered: set[str], history: list, log: Callable[[dict], None]) -> bool:
    """Once per run, when calls are left: search the loose ends and add the one result to ``history``. False = nothing was added.
    st["loose"] is the turn it was tried. Counts every search in st["calls"]; ids shown go into ``offered``."""
    if st.get("loose") or st["cap"] - st["calls"] <= 0:
        return False
    st["loose"] = st["turns"]
    text = _result(pw, tools, st, offered, log)
    if text:
        history.append((LABEL, text))
    return bool(text)


def _result(pw: Pathway, tools: Tools, st: dict, offered: set[str], log: Callable[[dict], None]) -> str:
    ends, blocks, size, failed, done = loose_ends(pw), [], 0, 0, 0
    solid = {e.accession for r in pw.reactions if r.status != "possible" for e in r.evidence if e.accession}
    for c in ends[:st["cap"] - st["calls"]]:
        known, q = set(tools.seen.lines), c.kegg or c.name
        st["calls"] += 1
        ids, keep, err = [], [], ""
        try:
            ids = tools.call("kegg", {"q": q}).ids
            keep = [i for i in ids if i not in solid and not tools.organism_reason(i)]
        except Exception as e:  # noqa: BLE001 - one failed lookup costs that loose end, never the others
            err, failed = f"{type(e).__name__}: {e}"[:300], failed + 1
        text = f"{c.name} ({c.kegg or 'no KEGG id'}):\n" + "\n".join(tools.seen.lines[i] for i in keep)
        fits = size + len(text) <= MAX_CHARS
        for i in [x for x in tools.seen.lines if x not in known and not (fits and x in keep)]:  # shown to nobody: not registered as shown
            tools.seen.lines.pop(i), tools.seen.parts.pop(i, None), tools.seen.sides.pop(i, None)
        log({"call": st["calls"], "tool": "kegg", "args": {"q": q}, "loose": True, "ok": not err, "error": err, "ids": ids,
             "offered": keep if fits else []})
        if not fits:
            break
        done += 1
        if keep:
            blocks.append(text)
            size += len(text) + 1
            offered.update(i for i in keep if i not in known)  # an id the model found itself stays its own to be picked up
    if not blocks:
        return ""
    return (f"Before you finish: the code searched KEGG once for each loose end of the file and used {st['calls']} of your {st['cap']} calls. "
            f"Below, per loose end, are the reactions that {pw.organism or 'the organism'} has a gene for and that are not solid steps yet. "
            "Cite one by its R number if it belongs to this pathway, or say done again."
            + (f" {len(ends) - done} loose end(s) were left out." if len(ends) > done else "")
            + (f" {failed} search(es) failed." if failed else "") + "\n" + "\n".join(blocks))
