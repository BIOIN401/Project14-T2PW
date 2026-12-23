"""One ChEBI id when a name matches several ChEBI entries exactly (plant report fix 3).

A pick is made only when every hit is the same molecule in another form: the same InChIKey skeleton (its first
14 characters, shared by stereo and charge forms) or a conjugate acid, base or tautomer link in the records.
Hits that are different molecules ("glucose": open chain and pyranose) stay suggestions with no id.
Order, each step narrowing only while something is left: PathBank's own ChEBI id for one hit, the L-form for an
amino acid, the neutral form (not a zwitterion), the one stereo-specific form, the hit whose label is the name.
Two different stereo-specific forms left after the amino acid step (diastereomers, enantiomers) mean no pick.
The ChEBI record has no "major species at pH 7.3" field and roles are not fetched, so neither is used.
# New code: the old pipeline left several exact hits unresolved (src/t2pw/pwml/writer.py:740 took the first
#   candidate only when compound_confirm agreed by name, PathBank synonym or InChIKey). Family links follow OQ-40.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Optional

from ..model import Evidence, Pathway
from ..vendor.currency import family, is_currency
from . import abbrev, pathbank_local
from . import sources as S

MAX_HITS = 8
IK = re.compile(r"[A-Z]{14}-[A-Z]{10}-[A-Z]")
NO_STEREO = "UHFFFAOYSA"
CHARGE = re.compile(r"\s*\(\d*[+-]\)$")
AMINO = {"alanine", "arginine", "asparagine", "aspartate", "cysteine", "glutamine", "glutamate", "histidine",
         "isoleucine", "leucine", "lysine", "methionine", "phenylalanine", "proline", "serine", "threonine",
         "tryptophan", "tyrosine", "valine", "ornithine", "citrulline", "homoserine", "homocysteine"}


def _base(label: str) -> tuple[str, str]:
    return pathbank_local.name_parts(CHARGE.sub("", label or ""))


def _stereo(info: dict[str, Any]) -> str:
    """The InChIKey stereo block, or "" when the record states no stereo or has no key."""
    ik = info.get("inchikey") or ""
    return ik[15:25] if IK.fullmatch(ik) and ik[15:25] != NO_STEREO else ""


def _symbol(name: str) -> bool:
    return abbrev.looks_abbrev(name) or len(name) <= 3 and is_currency(name)  # "pi" has no capital


def unguessed(name: str, hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The hits `name` may take without proof that they are one molecule. A short symbol is not a full name: a currency
    symbol ("Pi", "CDP") takes only its own molecule, another one ("T4") only a single hit. A longer name: all hits."""
    if not _symbol(name):
        return hits
    fam = family(name)
    if fam:
        return [h for h in hits if family(None, h["id"]) == fam]
    return hits if len(hits) == 1 else []


def stranger(name: str, suggestions: list[str], chebis: list[str]) -> bool:
    """PubChem's answer for a short symbol whose ChEBI entries were refused: never for a currency symbol ("CL" is not
    dichlorine), else only when it is one of those entries."""
    mine = {s for s in suggestions if s.startswith("CHEBI:")}
    return bool(mine) and _symbol(name) and (is_currency(name) or not mine & set(chebis))


def one_molecule(infos: dict[str, dict[str, Any]]) -> bool:
    """True when the records form one group linked by InChIKey skeleton or a family relation."""
    ids = list(infos)
    if len(ids) < 2:
        return bool(ids)
    seen, todo = {ids[0]}, [ids[0]]
    while todo:
        a = todo.pop()
        ia = infos[a]
        ska = (ia.get("inchikey") or "")[:14] if IK.fullmatch(ia.get("inchikey") or "") else None
        fam_a = {r["id"] for r in ia.get("relations") or [] if r.get("type") in S.CHEBI_FAMILY_RELATIONS}
        for b in ids:
            if b in seen:
                continue
            ib = infos[b]
            skb = (ib.get("inchikey") or "")[:14] if IK.fullmatch(ib.get("inchikey") or "") else None
            fam_b = {r["id"] for r in ib.get("relations") or [] if r.get("type") in S.CHEBI_FAMILY_RELATIONS}
            if (ska and ska == skb) or b in fam_a or a in fam_b:
                seen.add(b)
                todo.append(b)
    return len(seen) == len(ids)


def _narrow(cands: list[dict], keep: list[dict], why: str, reasons: list[str]) -> list[dict]:
    if keep and len(keep) < len(cands):
        reasons.append(why)
        return keep
    return cands


def pick(hits: list[dict[str, Any]], infos: dict[str, dict[str, Any]],
         pathbank_chebi: set[str]) -> Optional[tuple[str, str]]:
    """(chosen ChEBI number, why) or None. ``hits`` are chebi_by_name rows, ``infos`` their ChEBI records by number."""
    if not 1 < len(hits) <= MAX_HITS or any(h["id"] not in infos for h in hits) or not one_molecule(infos):
        return None
    cands, reasons = list(hits), []
    cands = _narrow(cands, [h for h in cands if h["id"] in pathbank_chebi], "the id PathBank uses", reasons)
    if any(_base(infos[h["id"]].get("name") or h["label"])[1] in AMINO for h in cands):
        cands = _narrow(cands, [h for h in cands if _base(infos[h["id"]].get("name") or h["label"])[0] == "l"],
                        "the L-form of an amino acid", reasons)
    # glucose and galactose, fumarate and maleate share a skeleton: two stereo-specific forms left is no pick
    if len({_stereo(infos[h["id"]]) for h in cands} - {""}) > 1:
        return None
    neutral = [h for h in cands if str(infos[h["id"]].get("charge")) == "0"
               and "zwitterion" not in (infos[h["id"]].get("name") or h["label"]).lower()]
    cands = _narrow(cands, neutral, "the neutral form", reasons)
    stereo = [h for h in cands if _stereo(infos[h["id"]])]
    if len(stereo) == 1:
        cands = _narrow(cands, stereo, "the one stereo-specific form", reasons)
    cands = _narrow(cands, [h for h in cands if h["match_type"] == "exact_label"], "the exact label", reasons)
    if len(cands) != 1:
        return None
    return cands[0]["id"], ", ".join(reasons)


def pathbank_ids() -> set[str]:
    """ChEBI numbers that PathBank's own compounds carry (data/pathwhiz_id_db.json)."""
    return {re.sub(r"\D", "", k) for k in (pathbank_local.id_db().get("compounds") or {}).get("chebi") or {}}


def family_kegg(pw: Pathway, records: Callable[[str], Optional[dict[str, Any]]]) -> None:
    """Job 77: a compound with no KEGG id takes the one its ChEBI entry, conjugate acids, bases and tautomers hold, two
    links out (the radius compounds.family_near joins at). Two ids in that family (sulfite reaches KEGG's sulfurous acid),
    an id another compound has, or one that two compounds would take: none. ``records``: ChEBI number -> its record."""
    rec = lambda n: records(n) or {}  # noqa: E731
    near = lambda n: {r["id"] for r in rec(n).get("relations") or [] if r.get("type") in S.CHEBI_FAMILY_RELATIONS}  # noqa: E731
    want: dict[str, list] = {}
    for c in pw.compounds:
        n = re.sub(r"\D", "", c.chebi or "")
        if not n or c.kegg:
            continue
        one = near(n)
        kin = sorted((one | {y for x in one for y in near(x)}) | {n})
        ids = {k: x for x in kin for k in (rec(x).get("xrefs") or {}).get("kegg_compound") or []}
        if len(ids) == 1:
            k, x = ids.popitem()
            want.setdefault(k, []).append((c, x))
    taken = {c.kegg for c in pw.compounds}
    for k, got in want.items():
        if k not in taken and len(got) == 1:
            c, x = got[0]
            c.kegg = k
            c.evidence.append(Evidence(kind="db", db="ChEBI", accession="CHEBI:" + x,  # the ending: pwml/rules_ids.py
                                       note=f"kegg {k} of this conjugate acid, base or tautomer, from ChEBI cross-reference"))
