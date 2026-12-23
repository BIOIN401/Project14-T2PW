"""Which Rhea and KEGG reactions a MetaCyc pathway of this name lists (job 101, ERRORS.md A82).

The ModelSEED biochemistry dump joins reaction ids to MetaCyc pathway names. Only its MetaCyc rows are read (the KEGG
rows are under KEGG's terms). It is read at run time from a fixed commit and never stored in this repository (MetaCyc's
terms). It only ever adds a reason (build/scope.py); a reaction that is not here says nothing.
"""
from __future__ import annotations

import html
import re
from typing import Any, Callable

from ..model import Pathway
from .cache import request_key
from .http import FetchError
from .kegg_solid import own_map
from .plantcyc import pathway_key

URL = ("https://raw.githubusercontent.com/ModelSEED/ModelSEEDDatabase/76aa70f9c370b2f016221c6e00bbbfc960c5dc2f/"
       "Biochemistry/Aliases/Unique_ModelSEED_Reaction_")
HEAD = "ModelSEED ID\tExternal ID\tSource"
MAX_CHARS = 30_000_000  # each file is about 9 MB
Listed = dict[str, tuple[str, str]]  # {Rhea or KEGG reaction id: (MetaCyc pathway id, name)}


def parse(pathways: str, aliases: str, wanted: Callable[[str], bool]) -> Listed:
    """The reaction ids of the MetaCyc pathways ``wanted`` accepts by name. The dump holds a reaction's Rhea master id and
    its three directional ids, so the id a step cites is looked up as it is."""
    said: dict[str, tuple[str, str] | None] = {}  # "ID (name)" -> (ID, name), or None when not wanted
    of_reaction: dict[str, tuple[str, str]] = {}
    for line in pathways.splitlines():
        c = line.split("\t")
        if len(c) != 3 or c[2] != "MetaCyc":
            continue
        if c[1] not in said:
            pid, _, name = c[1].partition(" (")
            name = re.sub(r"<[^>]+>", "", html.unescape(name[:-1]))
            said[c[1]] = (pid, name) if wanted(name) else None
        if hit := said[c[1]]:
            of_reaction.setdefault(c[0], hit)
    out: Listed = {}
    for line in aliases.splitlines():
        c = line.split("\t")
        if len(c) == 3 and c[0] in of_reaction and c[2] in ("Rhea", "KEGG"):
            out.setdefault(f"RHEA:{c[1]}" if c[2] == "Rhea" else c[1], of_reaction[c[0]])
    return out


def _text(f: Any, url: str) -> str:
    text = f.get_text(url) or ""
    if text.startswith(HEAD) and len(text) <= MAX_CHARS:
        return text
    if getattr(f, "cache", None) is not None:
        f.cache.drop(request_key("text", url, None))  # an empty answer or a changed file is not the dump: not kept
    raise FetchError("the answer was empty, too large or not the ModelSEED file")


def members(pw: Pathway, f: Any) -> Listed:
    """``parse`` for the pathways that are this run's own, by the test a KEGG map title passes (``own_map``), on the title
    and on the title without its variant number. Read once per fetcher; a dump that cannot be read is one warn note."""
    if f is None:  # no fetcher, no list
        return {}
    memo = getattr(f, "metacyc", None)
    if memo is None or memo[0] != pw.name:
        try:
            got = parse(_text(f, URL + "Pathways.txt"), _text(f, URL + "Aliases.txt"),
                        lambda t: own_map(pw, t) or own_map(pw, pathway_key(t)))
            memo = f.metacyc = (pw.name, got, "")
        except FetchError as e:
            memo = f.metacyc = (pw.name, {}, f"MetaCyc pathway list unavailable ({e}), so it gave no step a reason.")
    if memo[2] and all(n.text != memo[2] for n in pw.notes):
        pw.note("pathway", "warn", memo[2])
    return memo[1]
