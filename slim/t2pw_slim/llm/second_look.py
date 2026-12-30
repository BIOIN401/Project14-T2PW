"""Second look: after merge, one more LLM call asks the paper text for stated steps that close gaps.

A gap is a main compound that a core step uses and no step makes, or that a core step makes and no step uses.
The inputs of the first step (where the pathway starts) and compounds the title names (what it makes)
are not gaps. The call reads the one text chunk that names the most gap compounds. A returned reaction is kept
only when its quote (six words or more) is found word for word in that chunk, the quote names the gap compound
and one more of the step's compounds or its enzyme, and the step makes an unmade compound or uses an unused one.
Anything else is thrown away with a note, so the model cannot add a step from its own knowledge. A returned step
that repeats a possible step never makes it stated.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

from ..build.merge import Merger, name_key
from ..build.name_join import pairs
from ..model import Pathway
from .client import LLMError
from .extract import chunk_text
from .schema import fill, load_prompt, parse_extraction
from ..vendor.currency import is_currency

MAX_GAPS = 12     # names per list in the prompt
MAX_STEPS = 10    # steps kept from one reply
MAX_LISTED = 40   # known steps shown to the model
MIN_QUOTE = 6     # words
STEREO = re.compile(r"^(\((\d*[RSEZ](,\d*[RSEZ])*|\+|-)\)|D|L|DL|R|S|cis|trans|all-trans)-")


def _name(pw: Pathway, cid: str) -> str:
    c = pw.compound(cid)
    return c.name if c else cid


def gaps(pw: Pathway, all_ends: bool = False) -> tuple[list[str], list[str]]:
    """(unmade, unused) compound ids, main compounds only, in step order. ``all_ends`` keeps the start and the targets."""
    steps = [r for r in pw.reactions if r.status != "possible" and r.scope != "neighbour"]
    main = lambda parts: [p.ref for p in parts if (c := pw.compound(p.ref)) is not None and not c.side]  # noqa: E731
    made = {x for r in steps for x in main(r.outputs)} | {c for t in pw.transports for c in t.cargo}
    used = {x for r in steps for x in main(r.inputs)} | {c for t in pw.transports for c in t.cargo}
    unmade, unused = [], []
    for r in steps:
        unmade += [x for x in main(r.inputs) if x not in made and x not in unmade]
        unused += [x for x in main(r.outputs) if x not in used and x not in unused]
    start = set(main(steps[0].inputs)) if steps and not all_ends else set()
    ends = set() if all_ends else set(title_matches(pw)[1])
    return [x for x in unmade if x not in start], [x for x in unused if x not in ends]


def by_name(pw: Pathway, names: Any) -> list[str]:
    """Compounds whose own name is one of ``names``. A leading L-, D- or DL- does not matter: "Serine" is L-serine."""
    key = lambda n: re.sub(r"^(l|d|dl) ", "", _norm(re.sub(r"<[^>]+>", "", n)))  # noqa: E731
    want = {key(n) for n in names} - {""}
    return [c.id for c in pw.compounds if key(c.name) in want]


def title_matches(pw: Pathway, extra: Any = ()) -> tuple[list[str], list[str]]:
    """(one molecule per product the title names, every molecule that answers to it). Ranks: exact name, exact synonym,
    either without a leading stereo mark, by_name. Two at the first rank that has any are not told apart. A title that
    matches nothing whole is read as "A and B". ``extra`` (the target's other names) counts for own names only."""
    from ..inputs.target import STRIP  # target.py imports this module

    plain = lambda n: _norm(re.sub(r"<[^>]+>", "", n))  # noqa: E731
    bare = lambda n: _norm(STEREO.sub("", re.sub(r"<[^>]+>", "", n)))  # noqa: E731
    levels = ((plain, lambda c: [c.name]), (plain, lambda c: c.synonyms), (bare, lambda c: [c.name, *c.synonyms]))
    held = lambda want, f, names: [c.id for c in pw.compounds if want and want in {f(n) for n in names(c)}]  # noqa: E731
    ranks = lambda part: [held(plain(part), *x) for x in levels] + [by_name(pw, [part])]  # noqa: E731
    title = re.sub(STRIP, " ", pw.name)
    best, every = [], by_name(pw, extra)
    for found in map(ranks, [title] if any(ranks(title)) else re.split(r"\band\b", title)):
        first = next((x for x in found[:3] if x), [])  # by_name alone never names the product
        best += first if len(first) == 1 else []
        every += [c for x in found for c in x]
    return list(dict.fromkeys(best)), list(dict.fromkeys(every))


def _says(quote: str, names) -> bool:
    """True when the folded quote holds one of the names as whole words."""
    return any(len(_norm(n)) >= 2 and f" {_norm(n)} " in f" {quote} " for n in names if n)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.casefold())).strip()


def _describe(pw: Pathway) -> str:
    out = []
    for r in pw.reactions[:MAX_LISTED]:
        out.append("- " + " + ".join(_name(pw, p.ref) for p in r.inputs) + " -> " +
                   " + ".join(_name(pw, p.ref) for p in r.outputs))
    return "\n".join(out) or "(none)"


def _best_chunk(pw: Pathway, papers: list[tuple[str, str, str]], names: list[str], words: int):
    keys = [_norm(n) for n in names if len(_norm(n)) > 2]
    best, score = None, 0
    for pid, _title, text in papers:
        for piece in chunk_text(text, words):
            low = _norm(piece)
            s = sum(1 for k in keys if k in low)
            if s > score:
                best, score = (pid, piece), s
    return best


def second_look(pw: Pathway, papers: list[tuple[str, str, str]], llm: Any, chunk_words: int,
                llm_dir: Optional[Path] = None, fresh: bool = False) -> int:
    """Add stated steps that close gaps. Returns how many were added."""
    unmade, unused = gaps(pw)
    if not unmade and not unused:
        return 0
    names = {cid: [_name(pw, cid)] + list(pw.compound(cid).synonyms) for cid in unmade + unused if pw.compound(cid)}
    found = _best_chunk(pw, papers, [n for v in names.values() for n in v], chunk_words)
    if found is None:
        pw.note("pathway", "info", "Second look: no paper text names the compounds at the gaps, so it was not asked.")
        return 0
    pid, piece = found
    version, template = load_prompt("gap")
    system = fill(template, pathway=pw.name, organism=pw.organism, steps=_describe(pw),
                  unmade="\n".join("- " + _name(pw, c) for c in unmade[:MAX_GAPS]) or "(none)",
                  unused="\n".join("- " + _name(pw, c) for c in unused[:MAX_GAPS]) or "(none)")
    try:
        rep = llm.ask_json(system, f"Paper {pid}\n\n{piece}", version, require="steps", fresh=fresh)
    except LLMError as e:
        pw.note("pathway", "warn", f"Second look: the LLM call failed: {e}")
        return 0
    if llm_dir is not None:
        llm_dir.mkdir(parents=True, exist_ok=True)
        (llm_dir / "second_look.json").write_text(json.dumps(
            {"paper": pid, "provider": rep.provider, "model": rep.model, "cached": rep.cached,
             "problems": rep.problems, "raw": rep.raw}, indent=2, ensure_ascii=False), encoding="utf-8")
    ex = parse_extraction(rep.data if isinstance(rep.data, dict) else {})
    added = accept_steps(pw, ex, [(pid, piece)], names, unmade, unused, "Second look",
                         "found when the paper was read again for the gap at")
    pw.run["second_look"] = {"unmade": len(unmade), "unused": len(unused), "added": len(added), "paper": pid}
    return len(added)


def accept_steps(pw: Pathway, ex: Any, sources: list[tuple[str, str]], names: dict[str, list[str]],
                 unmade: list[str], unused: list[str], label: str, found: str,
                 again: str = "the paper was read again and this step stays possible", merged: str = "") -> list[tuple[Any, str]]:
    """Keep the reply steps that pass the quote rule against ``sources`` ((paper id, text) pairs) and merge them,
    each citing the paper whose text holds its quote. Returns [(new reaction, paper id)]. ``found`` ends the note on
    a new step, with {pid} for its paper. ``again`` is the note on a possible step that stays possible; ``merged``, when
    given, is noted on a step that the new quote only joined (evidence added, no new step). Shared by the second look and the gap search (llm/gap_papers.py)."""
    texts = [(pid, _norm(piece)) for pid, piece in sources]
    reply_names = [p.name for st in ex.steps for p in st.inputs + st.outputs]
    joins = [(a, b) for a, b, _ in pairs(reply_names + [c.name for c in pw.compounds])] + list(ex.synonyms)
    m = Merger(pw, joins)
    gap_keys = {m.keys.find(name_key(n)): cid for cid, v in names.items() for n in v}
    gap = lambda n: gap_keys.get(m.keys.find(name_key(n)))  # noqa: E731
    fills = {cid: "makes" for cid in unmade} | {cid: "uses" for cid in unused}
    for c in pw.compounds:  # names joined at merge stay joined
        for s in c.synonyms:
            m.comp_by_key.setdefault(m.keys.find(name_key(s)), c)
    added: list[tuple[Any, str]] = []
    for st in ex.steps:
        q = _norm(st.quote or "")
        pid = next((p for p, t in texts if f" {q} " in f" {t} "), None)
        closing = [p for p in st.outputs if gap(p.name) in unmade] + [p for p in st.inputs if gap(p.name) in unused]
        closes = [gap(p.name) for p in closing]
        if len(q.split()) < MIN_QUOTE or pid is None:
            pw.note("pathway", "info", f"{label}: a step was thrown away because its quote is not in the text: "
                                       f"{(st.quote or '(no quote)')[:120]}")
            continue
        if st.kind != "reaction" or not closes:
            pw.note("pathway", "info", f"{label}: a step was thrown away because it closes no gap: {st.quote[:120]}")
            continue
        named = [p for p in closing if _says(q, [p.name] + names[gap(p.name)])]
        others = [p.name for p in st.inputs + st.outputs if p not in named[:1] and not is_currency(p.name)]
        if not named or not (_says(q, others) or _says(q, [n for e in st.enzymes for n in (e.name, e.gene)])):
            pw.note("pathway", "info", f"{label}: a step was thrown away because its quote does not name its "
                                       f"compounds: {st.quote[:120]}")
            continue
        if len(added) >= MAX_STEPS:
            break
        st.paper = pid
        before = len(pw.reactions)
        was = {r.id: r.status for r in pw.reactions}
        n_ev = {r.id: len(r.evidence) for r in pw.reactions}
        m.add_step(st)
        for r in pw.reactions:
            if was.get(r.id) == "possible" and r.status != "possible":
                r.status = "possible"  # the second look never settles what the paper itself calls unclear
                pw.note(r.id, "info", f"{label}: {again.format(pid=pid)}.")
        if len(pw.reactions) == before and merged:
            for r in pw.reactions:
                if len(r.evidence) > n_ev.get(r.id, 0):
                    pw.note(r.id, "info", f"{label}: " + merged.format(pid=pid) + ".")
        if len(pw.reactions) > before:
            r = pw.reactions[-1]
            added.append((r, pid))
            pw.note(r.id, "info", f"{label}: " + found.format(pid=pid) + " "
                    + ", ".join(f"{_name(pw, c)} (nothing {fills[c]} it)" for c in dict.fromkeys(closes)) + ".")
    return added
