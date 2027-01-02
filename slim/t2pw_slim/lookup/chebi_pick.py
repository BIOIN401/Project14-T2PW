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
from .http import FetchError

MAX_HITS = 8
IK = re.compile(r"[A-Z]{14}-[A-Z]{10}-[A-Z]")
NO_STEREO = "UHFFFAOYSA"
CHARGE = re.compile(r"\s*\(\d*[+-]\)$")
STEREO_NAME = re.compile(r"(?:^|[\s(,-])(?:\(\d*[RSEZ](?:,\d*[RSEZ])*\)|[DL]|cis|trans|ent|meso|rac)-")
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
    """The hits `name` may take unproven: a currency symbol its own molecule or exact label, another short one a single hit."""
    if not _symbol(name):
        return hits
    fam = family(name)
    if fam:
        return [h for h in hits if family(None, h["id"]) == fam] or [h for h in hits if h.get("match_type") == "exact_label"]
    return hits if len(hits) == 1 else []


def stranger(name: str, suggestions: list[str], chebis: list[str]) -> bool:
    """A refused short symbol: no PubChem id for a currency ("CL" is not dichlorine), else only one of ChEBI's entries."""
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


def kegg_chebi(f: Any, kegg: Optional[str], record: Callable[[str], dict[str, Any]]) -> frozenset[str]:
    """ChEBI numbers the KEGG compound record links (its DBLINKS line), cut to those whose formula is the record's FORMULA
    when some are (C00007 links dioxygen and the oxygen atom). Empty with no id or when KEGG does not answer."""
    if not re.fullmatch(r"C\d{5}", kegg or ""):
        return frozenset()
    try:
        text = f.get_text(f"https://rest.kegg.jp/get/cpd:{kegg}") or ""
    except FetchError:
        return frozenset()  # one lookup lost costs only this compound's link
    ids = set(m[1].split() if (m := re.search(r"ChEBI: ((?:\d+ ?)+)", text)) else [])
    skeleton = lambda s: re.sub(r"H(?![a-z])\d*", "", s or "?")  # noqa: E731  # protonation differs between KEGG and ChEBI
    formula = skeleton((re.search(r"(?m)^FORMULA +(\S+)", text) or [None, None])[1])
    return frozenset({n for n in ids if skeleton(record(n).get("formula")) == formula} or ids)


def fallback(name: str, real: list[dict[str, Any]], record: Callable[[str], dict[str, Any]],
             linked: frozenset[str] = frozenset()) -> tuple[dict[str, Any], str]:
    """(hit, why) among structured exact hits that are not provably one molecule (PO rule). The one hit whose own label is
    the name; else the one the compound's KEGG record links (job 443); else one whose label carries no charge, else the
    first. ``record``: ChEBI number -> its record. ``linked``: the ChEBI numbers of that KEGG record (``kegg_chebi``)."""
    own = [x for x in real if x["match_type"] == "exact_label"]
    if len(own) == 1:  # job 137: "coproporphyrin III" is that entry, not the entry that only lists it as a synonym
        return own[0], "the name is this entry's own label"
    kin = [x for x in real if x["id"] in linked]
    if len(kin) == 1:  # "oxygen" is three entries; KEGG's C00007 links two, of which only dioxygen has its atoms; two linked: no pick by the link
        return kin[0], "the compound's KEGG record links this entry"
    plain = [x for x in real if not x["charged"] and "zwitterion" not in x["label"].lower()]
    # job 27: a name that states no stereo ("lactic acid") does not get a stereo-specific form while an entry without one
    # exists: ChEBI "(R)-lactic acid" is not "lactic acid"
    flat = [x for x in (plain or real) if not _stereo(record(x["id"]))]
    if flat and not STEREO_NAME.search(name) and len(flat) < len(plain or real):  # a mark anywhere in the name
        return flat[0], "no stereo is stated and this entry has none"
    return (plain or real)[0], ("label carries no charge" if plain else "the only hit with a structure" if len(real) == 1
                                else f"first of {len(real)} with a structure")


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
