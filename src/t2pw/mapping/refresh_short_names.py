"""Maintainer command (VIS-13): rebuild ``data/pathbank_short_names.json``, what the PWML writer needs to judge a compound
that matched a PathBank row on the row's SHORT name only:

- ``not_synonym``: rows whose short name is neither their name nor one of their synonyms. A row NOT in this list keeps
  its id (``GTP``, ``PRPP``, ``Neu5Ac``). Being in it proves nothing on its own: PathBank's synonyms often leave out a
  real abbreviation (``Gln`` for L-glutamine, ``S1P``, ``Man``, ``aKG``).
- ``owned``: rows of ``not_synonym`` whose short name is the name or a synonym of a DIFFERENT compound (``UMP`` ->
  uridine 5'-monophosphate, ``SAM`` -> S-adenosylmethionine, ``PI`` -> phosphate, ``MG2`` -> Mg2+). A short name with a
  charge sign is compared with its sign (``H+`` is not histidine's ``H``); one without is compared without (``Mg2``
  = ``Mg2+``).
- ``shared``: rows of ``not_synonym`` whose short name is also the short name of a DIFFERENT row (``MK``: Melleolide K,
  Momordicoside K, Melongoside K, Moracin K). The writer refuses these only when the record itself holds such a tie.
- "Different" needs evidence: an HMDB / KEGG / ChEBI id or InChIKey both rows carry and that differs, or only one of
  the two carrying any of them; and no name / synonym in common (duplicate rows such as "CoenzymeA", "ORNITHINE",
  "Cyclic Adenosine Monophosphate" are the same compound).
- ``curated``: compound ids drawn in PathBank's curated pathways (super pathway visualization rank <= 3).

Read-only SELECTs on the resolution DB. Fails closed like ``t2pw.pwml.refresh_pwc_id_skip``: refuses to write on a
query error, on no rows, or when a list shrinks below ``MIN_KEEP`` of the current file (``--allow-shrink``).
Nothing here runs during generation or in tests.

Usage::

    python -m t2pw.mapping.refresh_short_names
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List

from t2pw.paths import PROJECT_ROOT

DEFAULT_PATH = PROJECT_ROOT / "data" / "pathbank_short_names.json"
SQL = "SELECT id, name, short_name, synonyms, hmdb_id, kegg_id, chebi_id, moldb_inchikey FROM compounds"
CURATED_SQL = ("SELECT DISTINCT cl.compound_id AS id FROM compound_locations cl "
               "JOIN pathway_visualizations pv ON pv.id = cl.pathway_visualization_id "
               "JOIN pathways p ON p.id = pv.pathway_id "
               "JOIN super_pathway_visualizations s ON s.id = p.primary_spv WHERE s.rank <= 3")
MIN_KEEP = 0.9
_IDS = ("hmdb_id", "kegg_id", "chebi_id", "moldb_inchikey")


def _key(value: Any, charged: bool = False) -> str:
    return re.sub(r"[^\w+-]+" if charged else r"[\W_]+", "", str(value or "").casefold()).replace("_", "")


def _own_keys(row: Dict[str, Any], charged: bool = False) -> set:
    return {k for k in [_key(row.get("name"), charged)] + [_key(x, charged) for x in str(row.get("synonyms") or "").split(";")] if k}


def _names(row: Dict[str, Any]) -> set:
    """Name and synonyms, each also without a leading L- / D- ("Arginine" and "L-Arginine" are one compound)."""
    raw = [str(row.get("name") or "")] + str(row.get("synonyms") or "").split(";")
    return {k for r in raw for k in (_key(r), _key(re.sub(r"^\s*[LD]-", "", r))) if k}


def _ids(row: Dict[str, Any]) -> Dict[str, str]:
    return {f: str(row[f]).strip().upper().replace("CHEBI:", "") for f in _IDS if str(row.get(f) or "").strip()}


def _different(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    if _names(a) & _names(b):
        return False
    ia, ib = _ids(a), _ids(b)
    common = set(ia) & set(ib)
    if common:
        return any(ia[f] != ib[f] for f in common)
    return bool(ia) != bool(ib)


def build(rows: List[Dict[str, Any]], curated: Iterable[int]) -> Dict[str, Any]:
    curated = {int(i) for i in curated}
    index = {True: (defaultdict(list), defaultdict(list)), False: (defaultdict(list), defaultdict(list))}
    for row in rows:
        for charged in (True, False):
            by_name, by_short = index[charged]
            for k in _own_keys(row, charged):
                by_name[k].append(row)
            if _key(row.get("short_name"), charged):
                by_short[_key(row.get("short_name"), charged)].append(row)
    not_synonym, owned, shared = [], [], []
    for row in rows:
        short = _key(row.get("short_name"))
        if not short or short in _own_keys(row):
            continue
        rid = int(row["id"])
        not_synonym.append(rid)
        charged = bool(re.search(r"[+-]\s*$", str(row.get("short_name"))))
        by_name, by_short = index[charged]
        k = _key(row.get("short_name"), charged)
        if any(int(o["id"]) != rid and _different(row, o) for o in by_name.get(k, [])):
            owned.append(rid)
        if any(int(o["id"]) != rid and _different(row, o) for o in by_short.get(k, [])):
            shared.append(rid)
    return {"not_synonym": sorted(not_synonym), "owned": sorted(owned), "shared": sorted(shared), "curated": sorted(curated)}


def _query(db: Any, sql: str) -> List[Dict[str, Any]]:
    rows = [dict(r) for r in db._query(sql, tuple())]
    if getattr(db, "last_error", ""):  # _query returns [] or a partial answer on error; never print the message (DB host)
        raise RuntimeError("query failed: " + str(db.last_error).split(":", 1)[0])
    if not rows:
        raise RuntimeError("no rows: refusing to write an empty list")
    return rows


def refresh(out: Path, db: Any = None, allow_shrink: bool = False) -> Dict[str, Any]:
    if db is None:
        from t2pw.mapping.map_ids import PathBankDbResolver

        db = PathBankDbResolver.from_env()
        if db is None or not db.available():
            raise RuntimeError("resolution DB not available")
    data = build(_query(db, SQL), [int(r["id"]) for r in _query(db, CURATED_SQL)])
    try:
        current = json.loads(Path(out).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - no usable current file
        current = {}
    for name in ("not_synonym", "owned", "shared", "curated"):
        if not data[name]:
            raise RuntimeError(f"empty {name} list: refusing to write")
        if not allow_shrink and len(data[name]) < MIN_KEEP * len(current.get(name) or []):
            raise RuntimeError(f"{name} shrank from {len(current[name])} to {len(data[name])}: refusing to write (--allow-shrink)")
    data = {"built": datetime.date.today().isoformat(), "query": SQL, "curated_query": CURATED_SQL, **data}
    Path(out).write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DEFAULT_PATH))
    ap.add_argument("--allow-shrink", action="store_true")
    args = ap.parse_args()
    data = refresh(Path(args.out), allow_shrink=args.allow_shrink)
    print(f"wrote {args.out}: " + ", ".join(f"{n} {len(data[n])}" for n in ("not_synonym", "owned", "shared", "curated")))


if __name__ == "__main__":
    main()
