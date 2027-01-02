"""Job 440: find a database pathway that holds the run's pathway under another name. Two routes, both general.
``named_like``: the database name says the run's words and a making verb, and adds nothing but a source ("from methionine") or a
bracketed gloss that holds the target in another form ("(tocopherols)" for tocopherol). ``by_content``: the pathway that makes the
target, read from what the database says it holds. Where two pathways fit, none is taken."""
from __future__ import annotations

import re
from typing import Any, Callable, Optional

from ..build.rejoin import _place_ok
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


def identity(f: Any) -> Callable[[Any], frozenset]:
    """Compound -> the ids (ChEBI, KEGG) and name key that say which molecule it is. A compound with no id is read by its name from ChEBI
    (one lookup per name, kept); a failed lookup leaves the name only."""
    from ..build.merge import name_key
    from . import sources as S
    seen: dict[str, frozenset] = {}

    def ident(c: Any) -> frozenset:
        key = name_key(c.name)
        if key not in seen:
            ids = {x for x in (c.chebi, c.kegg) if x}
            for h in [] if ids else _safe(lambda: S.chebi_by_name(f, c.name)[:2], []):
                ids |= {"CHEBI:" + h["id"], *_safe(lambda: (S.chebi_compound(f, h["id"]) or {}).get("xrefs", {}).get("kegg_compound", []), [])}
            seen[key] = frozenset(ids | {key})
        return seen[key]
    return ident


def twins(pw: Any, r: Any, ident: Callable[[Any], frozenset]) -> list:
    """Job 440: the steps already in the pathway that ``r`` (just added) repeats: every main molecule of each side matches one of the old
    step's by id (currency is not main) with nothing left over, except one class compound on each side of the old step (an enzyme-bound
    partner in brackets, "[Reduced ...]"). A side with no main molecule matches only another such side. The place is not looked at."""
    main = lambda ps: [c for p in ps if (c := pw.compound(p.ref)) is not None and not c.side]  # noqa: E731
    has = lambda a, b: any(ident(a) & ident(y) for y in b)  # noqa: E731
    ni, no = main(r.inputs), main(r.outputs)
    if not ni and not no:
        return []

    def left(new: list, old: list) -> Optional[int]:
        """The old molecules the new side does not name, or None when a new one is not in the old or one left over is no class."""
        rest = [y for y in old if not has(y, new)]
        if not new and old:
            return None
        return len(rest) if all(has(x, old) for x in new) and all(y.name.startswith("[") for y in rest) and len(rest) <= 1 else None

    out = []
    for old in pw.reactions:
        li, lo = left(ni, main(old.inputs)), left(no, main(old.outputs))
        if old is not r and li is not None and li == lo:
            out.append(old)
    return out


def twin(pw: Any, r: Any, ident: Callable[[Any], frozenset]) -> Optional[Any]:
    """The first of ``twins`` whose place is the same or missing on one side, else None."""
    return next((o for o in twins(pw, r, ident) if r.place is None or o.place in (None, r.place)), None)


def settle(pw: Any, r: Any, ident: Callable[[Any], frozenset], tag: str) -> str:
    """Job 440: what a database frame's new step ``r`` becomes. "joined": one existing step has its molecules and its place (or one place
    holds the other, or one is missing; build/rejoin.py), or the one of several with its place. "dropped": several have them and none has
    its place. Else the step is added: "new" (solid) only when every main molecule has a ChEBI or KEGG id and no existing step has the
    same main ids in any place (extra partners allowed) and none has its full EC with a main molecule; "dashed" (possible) otherwise, so a step that cannot be shown not to repeat adds no solid repeat."""
    every = twins(pw, r, ident)
    hits = [o for o in every if _place_ok(r.place, o.place) or _place_ok(o.place, r.place)]
    if len(hits) == 1:
        fold(pw, r, hits[0], tag)
        return "joined"
    if hits:
        if same := [o for o in hits if r.place in (None, o.place)]:
            fold(pw, r, same[0], tag)
            return "joined"
        pw.reactions.remove(r)
        pw.note("pathway", "info", f"{tag}: not added; it fits {len(hits)} steps of the pathway in other places than {r.place}.")
        return "dropped"
    mains = [c for p in r.inputs + r.outputs if (c := pw.compound(p.ref)) is not None and not c.side]
    ids = lambda x: [ident(c) for q in x.inputs + x.outputs if (c := pw.compound(q.ref)) is not None and not c.side]  # noqa: E731
    shared = r.ec and any(set(r.ec) & set(o.ec) and any(a & b for a in ids(r) for b in ids(o)) for o in pw.reactions if o is not r)
    side = lambda o, ps: [ident(c) for q in ps if (c := pw.compound(q.ref)) is not None and not c.side]  # noqa: E731
    within = lambda a, b: bool(a) and all(any(x & y for y in b) for x in a)  # noqa: E731
    like = any(within(side(r, r.inputs), side(o, o.inputs)) and within(side(r, r.outputs), side(o, o.outputs)) for o in pw.reactions if o is not r)
    if shared or every or like or any(not any(re.fullmatch(r"CHEBI:\d+|C\d{5}", x) for x in ident(c)) for c in mains):
        return "dashed"
    return "new"


def fold(pw: Any, r: Any, old: Any, tag: str) -> None:
    """``r`` joins ``old``: its evidence, enzymes and EC are added, and the place when ``old`` has none."""
    old.evidence += [e for e in r.evidence if e not in old.evidence]
    old.enzymes += [e for e in r.enzymes if e not in old.enzymes]
    old.ec += [e for e in r.ec if e not in old.ec]
    if old.place is None and r.place:
        old.place, old.place_inferred, old.place_from = r.place, True, tag
    pw.reactions.remove(r)
