"""Job 440: find a database pathway that holds the run's pathway under another name. Two routes, both general.
``named_like``: the database name says the run's words and a making verb, and adds nothing but a source ("from methionine") or a
bracketed gloss that holds the target in another form ("(tocopherols)" for tocopherol). ``by_content``: the pathway that makes the
target, read from what the database says it holds. Where two pathways fit, none is taken."""
from __future__ import annotations

import re
from typing import Any, Callable, Optional

from .http import FetchError

MAKE = {"biosynthesis", "synthesis", "formation", "production", "biosynthetic"}
SOURCE = {"from", "via", "de", "novo", "in"}  # what may follow the words: "from methionine", "de novo"
DONE = re.compile(r"degrad|catabol|signal|receptor|disease|defect|transport|mediated|regulation of|storage|deficien|activation|conjugat")
GLOSS = re.compile(r"\(([^()]*)\)")
MIN_STEM = 9  # shared letters before two words count as one stem (plastoquinone, plastoquinol)


def toks(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.casefold())


def _plain(t: str) -> bool:
    return t.isdigit() or bool(re.fullmatch(r"[ivx]+|[a-e]", t))  # locants, roman numerals: no word


def same_stem(a: str, b: str) -> bool:
    if a == b:
        return True
    n = min(len(a), len(b))
    k = next((i for i in range(n) if a[i] != b[i]), n)
    return k >= MIN_STEM and k >= 0.85 * n


def _has(words: list[str], t: str) -> bool:
    return any(same_stem(w, t) for w in words)


def named_like(cand: str, run: str) -> bool:
    """Does the database pathway name ``cand`` say the run's pathway ``run`` ("X biosynthesis")?"""
    want = [t for t in toks(run) if not _plain(t)]
    body = [t for t in toks(GLOSS.sub(" ", cand)) if not _plain(t)]
    gloss = [t for g in GLOSS.findall(cand) if toks(g)[:1] not in (["from"], ["via"]) for t in toks(g)]  # "(from X)" is a source, not the target
    things = [t for t in want if t not in MAKE]
    if not things or not any(t in MAKE for t in want) or not any(t in MAKE for t in body) or DONE.search(cand.casefold()):
        return False
    if all(_has(body, t) for t in things):
        rest = [t for t in body if t not in MAKE and not _has(things, t)]
        return not rest or rest[0] in SOURCE
    return all(_has(gloss, t) for t in things)


def find_like(tree: list, run: str, walk: Callable) -> Optional[dict]:
    """The one Pathway in ``tree`` named like the run, else None (two or none)."""
    found = {n["stId"]: n for n in walk(tree) if n.get("type") == "Pathway" and named_like(n["name"], run)}
    return next(iter(found.values())) if len(found) == 1 else None


def made(node: dict, holds: Callable[[dict], bool], make: re.Pattern) -> list[dict]:
    """The deepest pathways under ``node`` that ``holds`` the target, whose name says making and that have no pathway below them.
    ``holds`` reads what the database lists for one pathway. A pathway that only has the target somewhere below is not one."""
    if node.get("type") not in ("Pathway", "TopLevelPathway") or not holds(node):
        return []
    kids = [c for c in node.get("children") or [] if c.get("type") == "Pathway"]
    if kids:
        return [x for c in kids for x in made(c, holds, make)]
    return [node] if make.search(node["name"].casefold()) and not DONE.search(node["name"].casefold()) else []


def by_content(tree: list, holds: Callable[[dict], bool], make: re.Pattern, run: str) -> Optional[dict]:
    """The one pathway in the whole tree that makes what ``holds`` looks for, else None. Where several hold it (a cofactor is in many),
    the one whose name says the run's molecule."""
    found = {n["stId"]: n for t in tree for n in made(t, holds, make)}
    if len(found) > 1:
        things = [t for t in toks(run) if t not in MAKE and not _plain(t)]
        found = {k: n for k, n in found.items() if all(_has(toks(GLOSS.sub(" ", n["name"])), t) for t in things)}
    return next(iter(found.values())) if len(found) == 1 else None


def _subtree(n: dict) -> set:
    return {n["stId"]}.union(*[_subtree(c) for c in n.get("children") or []])


def _safe(get: Callable, empty: Any) -> Any:
    """One lookup that fails costs that one item."""
    try:
        return get()
    except FetchError:
        return empty


def holder(f: Any, base: str, run: str, taxon: int, human: bool) -> Optional[Callable[[dict], bool]]:
    """``holds`` for ``by_content``, or None when the run has no target. Human: the pathways Reactome maps the target's ChEBI ids to
    (one call each). Plants: the molecule names the pathway lists (Plant Reactome has no mapping, so one call per pathway read)."""
    from ..inputs.target import target_of
    from . import sources as S
    target = target_of(run)
    things = [t for t in toks(target) if not _plain(t)]
    if not things:
        return None
    if human:
        mapped = {p["stId"] for h in _safe(lambda: S.chebi_by_name(f, target)[:3], [])
                  for p in _safe(lambda: f.get_json(base + f"data/mapping/ChEBI/{h['id']}/pathways", {"species": taxon}), None) or []}
        return lambda n: bool(mapped & _subtree(n))
    seen: dict[str, bool] = {}

    def holds(n: dict) -> bool:
        if n["stId"] not in seen:
            rows = _safe(lambda: f.get_json(base + f"data/participants/{n['stId']}/referenceEntities"), None) or []
            seen[n["stId"]] = any(all(_has(toks(x), t) for t in things) for r in rows if isinstance(r, dict)
                                  if r.get("databaseName") == "ChEBI" for x in r.get("name") or [])
        return seen[n["stId"]]
    return holds
