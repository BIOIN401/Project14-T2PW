"""The paper checker (job 412): papers are chosen by what their full text says about the row's database steps.

A step is a database reaction of the frame with its main (non-side) molecules by every name the frame holds. A paragraph
touches a step when it names a left and a right molecule of it (whole words, case ignored); a paper's plain score is the
number of different steps touched, never the number of hits. The model then reads only the best paragraphs of the best
papers and says which steps they state. No pathway name is searched in full text and no word list is used.
"""
from __future__ import annotations

import re
from typing import Any

from ..llm.client import LLMError
from ..llm.schema import fill, load_prompt
from ..lookup.http import FetchError
from . import pubmed

EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
MAX_STEPS = 25      # database steps searched in full text, reaction order
FETCH_CAP = 12      # full texts fetched per run
JUDGE_PAPERS = 6    # papers whose best paragraphs the model reads
JUDGE_PARAS = 4     # paragraphs per paper
MIN_PARA = 40       # characters: shorter lines are headings and labels


def steps_of(d: dict) -> list[dict]:
    """Database steps of a pathway dict (a frame or pathway.json): {rid, left, right, enz}. left and right hold every name of
    each non-side compound; neighbour steps and steps with no database evidence are left out."""
    cm = {c["id"]: c for c in d.get("compounds") or []}
    pm = {p["id"]: p for p in d.get("proteins") or []}
    names = lambda ps: [n for p in ps if (c := cm.get(p["ref"])) and not c.get("side")  # noqa: E731
                        for n in [c["name"], *(c.get("synonyms") or [])] if n and len(n) >= 3]
    out = []
    for r in d.get("reactions") or []:
        if r.get("scope") == "neighbour" or not any(e.get("kind") == "db" for e in r.get("evidence") or []):
            continue
        left, right = names(r["inputs"]), names(r["outputs"])
        if left and right:
            out.append({"rid": r["id"], "left": left, "right": right,
                        "enz": [pm[e]["name"] for e in r.get("enzymes") or [] if e in pm and pm[e].get("name")]})
    return out


def paragraphs(text: str) -> list[str]:
    """Lines of a paper text that are long enough to state something; section headings ("## ...") are dropped."""
    return [p.strip() for p in text.split("\n") if len(p.strip()) >= MIN_PARA and not p.startswith("## ")]


def _has(text: str, names: list[str]) -> bool:
    return any(re.search(r"(?<![A-Za-z0-9])" + re.escape(n) + r"(?![A-Za-z0-9])", text, re.I) for n in names)


def touched(par: str, steps: list[dict]) -> list[int]:
    """Indexes of the steps whose left and right molecules both stand in the paragraph."""
    return [i for i, s in enumerate(steps) if _has(par, s["left"]) and _has(par, s["right"])]


def plain_score(text: str, steps: list[dict]) -> tuple[int, list[tuple[str, list[int]]]]:
    """(different steps touched in any paragraph, [(paragraph, step indexes)] for the paragraphs that touch any)."""
    hits = [(p, t) for p in paragraphs(text) if (t := touched(p, steps))]
    return len({i for _, t in hits for i in t}), hits


def best_paragraphs(hits: list[tuple[str, list[int]]]) -> list[tuple[str, list[int]]]:
    return sorted(hits, key=lambda h: -len(h[1]))[:JUDGE_PARAS]  # stable: ties keep text order


def body_hits(f: Any, steps: list[dict]) -> tuple[dict[str, set[str]], list[str]]:
    """PMID -> rids of the steps whose body search (Europe PMC, open access) returned it; and the failures. The query form is
    job 410's, so its cached answers serve."""
    q_ = lambda x: x.replace('"', " ").strip()  # noqa: E731
    hits: dict[str, set[str]] = {}
    fails: list[str] = []
    for s in steps[:MAX_STEPS]:
        a, b = q_(s["left"][0]), q_(s["right"][0])
        qs = [f'(BODY:"{a}" AND BODY:"{b}") AND OPEN_ACCESS:y']
        if s["enz"]:
            qs.append(f'BODY:"{q_(s["enz"][0])}" AND BODY:"{b}" AND OPEN_ACCESS:y')
        for q in qs:
            try:
                d = f.get_json(EPMC, {"query": q, "format": "json", "pageSize": 25, "resultType": "lite"})
            except FetchError as e:  # costs this one query, not the stage
                fails.append(f"{s['rid']}: {str(e)[:80]}")
                continue
            for r in ((d or {}).get("resultList") or {}).get("result") or []:
                if str(r.get("pmid") or "").isdigit():
                    hits.setdefault(str(r["pmid"]), set()).add(s["rid"])
    return hits, fails


def _ask(llm: Any, steps: list[dict], pmid: str, pars: list[tuple[str, list[int]]]) -> tuple[list[tuple[int, int]], str]:
    """((step index, paragraph number) pairs the model says the paragraphs state, why the call failed or "")."""
    version, template = load_prompt("paragraph")
    idx = sorted({i for _, t in pars for i in t})
    lines = [f"{n}. {' + '.join(steps[i]['left'][:1])} -> {' + '.join(steps[i]['right'][:1])}"
             + (f" ({steps[i]['enz'][0]})" if steps[i]["enz"] else "") for n, i in enumerate(idx, 1)]
    user = "Steps:\n" + "\n".join(lines) + "\n\nParagraphs:\n" + "\n".join(f"[{n}] {p[:1500]}" for n, (p, _) in enumerate(pars, 1))
    try:
        data = llm.ask_json(fill(template, n=len(idx)), user, f"{version}:{pmid}", require="steps").data
    except LLMError as e:
        return [], f"call failed: {str(e)[:100]}"
    out = []
    for r in (data or {}).get("steps") or [] if isinstance(data, dict) else []:
        try:
            n, k = int(r["step"]), int(r["paragraph"])
        except (KeyError, TypeError, ValueError):
            continue
        if r.get("states") is True and 1 <= n <= len(idx) and 1 <= k <= len(pars) and idx[n - 1] in pars[k - 1][1]:
            out.append((idx[n - 1], k))  # the paragraph must be one that touches the step
    return out, "" if isinstance(data, dict) else "reply could not be read"


def choose(pool: list, limit: int) -> list:
    """Organism, then the model's checked score, then the plain score of a paper the model checked (a rejected paper keeps
    today's place), then today's order (``pool`` order). A paper the relevance call never judged stays only if the model accepted a step."""
    rank = {c.pmid: i for i, c in enumerate(pool)}
    ranked = sorted(pool, key=lambda c: (-c.organism_score, -c.checked, -(c.plain if c.checked else 0), rank[c.pmid]))
    return [c for c in ranked if c.states_steps or c.checked][:limit]


def pick(f: Any, llm: Any, settings: Any, passed: list, steps: list[dict], hits: dict[str, set[str]], limit: int) -> tuple[list, dict]:
    """The ``limit`` papers to read from ``passed`` (candidates that passed the relevance call, today's order), and a record.
    Organism first, then checked score, then plain score, then today's order; a paper with no full text or no step stated
    keeps today's place. Sets c.plain, c.checked and c.accepted on the papers it scored."""
    rank = {c.pmid: i for i, c in enumerate(passed)}  # passed: the pool, today's order
    abstract = lambda c: plain_score(f"{c.title}\n\n{c.abstract}", steps)[0]  # noqa: E731
    order = sorted(passed, key=lambda c: (-len(hits.get(c.pmid, ())), -abstract(c), rank[c.pmid]))
    rec: dict = {"fetched": [], "not_fetched": [c.pmid for c in order[FETCH_CAP:]], "scored": []}
    scored = []
    for c in order[:FETCH_CAP]:
        got = pubmed.fetch(f, settings, c.pmid)
        full = bool(got.text) and got.text_source != "abstract_only"
        rec["fetched"].append({"pmid": c.pmid, "source": got.text_source or "none", "full_text": full, "why": got.fetch_reason})
        if full:
            c.plain, found = plain_score(got.text, steps)
            scored.append((c, found))
    scored.sort(key=lambda x: (-x[0].plain, rank[x[0].pmid]))
    for c, found in scored[:JUDGE_PAPERS]:
        if not c.plain:
            continue
        pars = best_paragraphs(found)
        ok, why = _ask(llm, steps, c.pmid, pars)
        if why:
            rec.setdefault("check_failed", []).append({"pmid": c.pmid, "why": why})
        c.checked = len({i for i, _ in ok})
        c.accepted = [{"rid": steps[i]["rid"], "paragraph": pars[k - 1][0]} for i, k in ok]
    for c, _ in scored:
        rec["scored"].append({"pmid": c.pmid, "plain": c.plain, "checked": c.checked,
                              "steps": sorted({a["rid"] for a in c.accepted})})
    return choose(passed, limit), rec
