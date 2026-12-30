"""Job 300: a molecule with no ChEBI id takes the id of the Rhea record the fill put on its step, when the two are
the only ones left unpaired. Kept until every step is matched, so no id changes how a later step is matched; then the
join by id runs once more. Its own file because lookup/rhea.py is at the line limit."""
from __future__ import annotations

import re
from typing import Any

from ..build.rejoin_names import _clash
from ..checks.identity import CLASS_WORDS
from ..model import Compound, Evidence, Pathway
from ..vendor.currency import family, is_currency
from . import sources as S
from .compounds import _details, chebi_num, family_near, remerge_same_ids
from .http import FetchError

# one name for two molecules: "GSA/P5C", "(de)guanosine", "GM1,GA1", "Fuc-GM1, Fuc-GA1", "NAD(P)H". Locants ("2,3-", "N,N-") pass
LUMPED = re.compile(r"/|\s\+\s|,\s|[A-Z]{2}[\w-]*,[\w-]*[A-Z]{2}|\((?i:de|d|p)\)|\b(?:and|or)\b")


def left_over(pw: Pathway, rhea_id: str, own: list[tuple], rest: list[tuple], picked: bool = False) -> None:
    """``own``: the step's unpaired (side, participant, compound); ``rest``: the record's unpaired (side, part, ChEBI number).
    ``picked``: the model chose the record between equal ones."""
    mine = [(side, c) for side, _, c in own if family(c.name, c.chebi) not in ("h2o", "h+")]
    if len(mine) != 1:
        return
    side, c = mine[0]
    if chebi_num(c.chebi) or c.is_class or is_currency(c.name) or LUMPED.search(c.name) or CLASS_WORDS.search(c.name):
        return
    there = [n for s, x, n in rest if s is side and not is_currency(x.get("name") or "")]
    if len(there) == 1 and there[0]:
        pw.run.setdefault("rhea_left", {}).setdefault(c.id, {}).setdefault(there[0], []).append((rhea_id, picked))


def may_take(pw: Pathway, c: Compound, n: str, info: dict | None, families: dict[str, set[str]],
             picked: bool = False) -> bool:
    """``info`` is ChEBI's record of ``n``, None when there was no answer. It must be one compound (not a class such as
    "halide"), not the other D/L form, and no step may hold both ``c`` and a holder of the id: that step converts them.
    ``picked``: the id or a charge form of it must be one ChEBI suggested for the molecule's own name."""
    if not S.structured(info) or _clash(c, Compound(id="", name=info.get("name") or "", synonyms=info.get("synonyms") or [])):
        return False
    forms = {n} | {x["id"] for x in info.get("relations") or [] if x.get("type") in S.CHEBI_FAMILY_RELATIONS}
    if picked and not forms & {chebi_num(s) for s in c.suggestions if s.startswith("CHEBI:")}:
        return False
    held = {x.id for x in pw.compounds if x.id != c.id and chebi_num(x.chebi) in forms | family_near(families, n)}
    return not any(c.id in (refs := {p.ref for p in r.inputs + r.outputs}) and refs & held for r in pw.reactions)


def write_left(pw: Pathway, f: Any) -> None:
    families = {k: set(v) for k, v in (pw.run.get("chebi_families") or {}).items()}
    wrote = False
    for cid, ids in (pw.run.pop("rhea_left", None) or {}).items():
        c = pw.compound(cid)
        n, by = next(iter(ids.items()))  # by: (record, was it a pick between ties) for each step that gave the id
        rhea_id = by[0][0]
        try:
            info = S.chebi_compound(f, n) if len(ids) == 1 else None  # two records that give two ids: neither
        except FetchError:
            info = None
        if not may_take(pw, c, n, info, families, picked=all(p for _, p in by)):
            continue
        steps = {r.id for r in pw.reactions if any(p.ref == cid for p in r.inputs + r.outputs)}
        pw.notes[:] = [x for x in pw.notes if not (x.about in steps and x.text.endswith("so it may be the same one.")
                                                   and x.text.split(" ")[0] in {rid for rid, _ in by})]
        c.chebi, wrote = "CHEBI:" + n, True
        c.evidence.append(Evidence(kind="db", db="Rhea", accession=c.chebi,
                                   note=f"ChEBI id from {rhea_id}: its one molecule left for this one"))
        _details(pw, c, info, families)
    if wrote:
        remerge_same_ids(pw, families)
        pw.run["chebi_families"] = {k: sorted(v) for k, v in families.items() if v}
