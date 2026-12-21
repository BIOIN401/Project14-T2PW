"""The KEGG map that holds the target compound (job 49, ERRORS.md A31): a fallback for a pathway whose name gives no KEGG module or map.

It never runs when the name already gave a module or a map (that run has its frame; this would only copy its steps). It runs when the
name search found nothing and, for a run that has steps, the skipped-step check (``kegg_cpd.between``) added nothing.

1. The target is resolved to one KEGG compound by an exact name or synonym (KEGG answers 400 to a comma in a query, so commas are sent as
   spaces and the exact-name test stays). None or several: a note, and stop.
2. The candidate maps are the metabolism maps (``metabolic``) that hold the compound and exist for the organism. One is taken: the one
   with the most reactions that have the compound on a side, then the lowest number.
3. ``kegg._frame`` takes only the map's reactions that have the target on their product side as KEGG writes them, with a gene in
   the organism (``on_route``, one step back; NEVER_SOLID and reversal rules). Solid only then, and not when the reaction is a hydrolysis
   (``hydrolysis``: water on the substrate side and an EC 3.- enzyme: the target is cut out of a larger molecule), which stays possible.
   A step already in the pathway joins; none is made twice. Nothing further back, nothing else of the map.
run["kegg_target_map"] records the compound, the maps considered, the map taken and the reason.
"""
from __future__ import annotations

import re
from typing import Any

from ..model import Pathway
from .http import FetchError
from .kegg_parse import _get, _q

MAP_ID = re.compile(r"path:map(\d{5})")


def metabolic(n: int) -> bool:
    """A KEGG map number that can name a pathway of this kind: 00010-00996 and 01000-01059. Not the overviews (00997-00999, 01060-01399)
    and not the 02xxx-05xxx maps (transport, signalling, disease), where a compound is a signal and not a step."""
    return n < 997 or 1000 <= n < 1060


def query(name: str) -> str:
    """The find/compound query for a name: KEGG answers HTTP 400 to a comma, so a comma is sent as a space."""
    return _q(re.sub(r"\s+", " ", name.replace(",", " ")).strip())


def exact_ids(find_text: str, name: str) -> list[str]:
    """The compound ids (C numbers) whose name list holds ``name`` exactly (case ignored)."""
    want = name.casefold().strip()
    out = []
    for ln in find_text.splitlines():
        cid, _, names = ln.partition("\t")
        if want in {x.strip().casefold() for x in names.split(";")} and cid.removeprefix("cpd:") not in out:
            out.append(cid.removeprefix("cpd:"))
    return out


def metabolic_maps(link_text: str) -> list[str]:
    """The map numbers (as strings) of a ``link/pathway/cpd:C...`` answer that are metabolism maps."""
    return sorted({m[1] for ln in link_text.splitlines() if (m := MAP_ID.search(ln.partition("\t")[2])) and metabolic(int(m[1]))})


def hydrolysis(left: list[str], ecs: list[str]) -> bool:
    """Water among the substrates (left: KEGG compound ids) and a hydrolase EC (3.-): the product is cut out of a larger molecule."""
    return "C00001" in left and any(x.startswith("3.") for x in ecs)


def best_map(held: dict[str, int]) -> str | None:
    """{map number: reactions of the map with the compound on a side} -> the map with the most, then the lowest number."""
    return min(held, key=lambda n: (-held[n], n)) if held else None


def by_target(pw: Pathway, f: Any, target: str) -> dict:
    """Take the one map for the target (see the module doc). Returns the ``_frame`` result ({} when nothing was taken)."""
    from .kegg import _frame, organism_code
    rec: dict[str, Any] = {"target": target}
    pw.run["kegg_target_map"] = rec  # set at once: the skipped-step check calls this again, and a run asks KEGG only once
    if not target or " and " in target:
        return {}
    if not pw.organism or not (code := organism_code(f, pw.organism)):
        pw.note("pathway", "info", f'KEGG map by target: no KEGG organism code for "{pw.organism}", so no map was taken.')
        return {}
    ids = exact_ids(_get(f, "find/compound/" + query(target)), target)
    if len(ids) != 1:
        rec["reason"] = f"{len(ids)} KEGG compounds have the exact name"
        pw.note("pathway", "info", f'KEGG map by target: {len(ids)} KEGG compounds have the name or synonym "{target}"; one was needed, so no map was taken.')
        return {}
    cid = rec["compound"] = ids[0]
    mine = {n for n in re.findall(r"(?m)^(?:path:)?" + code + r"(\d{5})", _get(f, "list/pathway/" + code))}
    nums = [n for n in metabolic_maps(_get(f, f"link/pathway/cpd:{cid}")) if n in mine]
    rec["maps"] = nums
    if not nums:
        pw.note("pathway", "info", f'KEGG map by target: {cid} ("{target}") is on no metabolism map that exists for {code}, so no map was taken.')
        return {}
    cpd_rn = set(re.findall(r"R\d{5}", _get(f, f"link/rn/cpd:{cid}")))
    held = {n: len(cpd_rn & set(re.findall(r"R\d{5}", _get(f, f"link/rn/path:map{n}")))) for n in nums}
    n = best_map(held)
    title = next((ln.partition("\t")[2] for ln in _get(f, "list/pathway").splitlines() if ln.removeprefix("path:").startswith(f"map{n}\t")), "")
    rec.update(map="map" + n, title=title, held=held)
    why = (f'The pathway name gave no KEGG module or map; map{n} was taken because it holds the target compound {cid} ("{target}") '
           f"and exists for {code}" + (f" (of {len(nums)} maps that hold it, it has the most reactions with it)" if len(nums) > 1 else ""))
    rec["reason"] = why
    out = _frame(pw, f, target, bycpd=("path:map" + n, title or "map" + n, cid, why)) or {}
    rec["added"] = out.get("added", 0)
    return out
