"""Maintainer command (VIS-18 review round 1): rebuild ``data/pathbank_compound_names.json.gz``, PathBank's own names
for every compound row (its name and its synonyms) in the comparison form ``compound_confirm`` uses, so the export-time
confirmation of an ambiguous mapping's top candidate can use PathBank's synonyms without the mapping storing them on
the candidate (``mapping_meta`` reaches LLM prompts and the recorded fixtures).

Each row's entry is the sorted list of its names' ``prefix|key`` forms (``compound_confirm.name_forms``: one leading
stereo descriptor split off, Greek letters spelled out, punctuation dropped, "-ic acid" read as "-ate"). Synonyms are
split on ";" and "|"; a row that separates synonyms with ", " instead is split there only when every part is a whole
name (``compound_confirm.split_synonyms``). Names longer than ``MAX_NAME`` characters are left out (systematic names
no paper uses as a label).

One read-only SELECT on the resolution DB. Fails closed like ``refresh_short_names``: refuses to write on a query error,
on no rows, or when the list shrinks below ``MIN_KEEP`` of the current file (``--allow-shrink``). A missing or
unreadable file at export time: no PathBank synonym is used (fewer ids confirmed, never a wrong one).
Nothing here runs during generation or in tests.

Usage::

    python -m t2pw.mapping.refresh_pathbank_names
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import json
from pathlib import Path
from typing import Any, Dict, List

from t2pw.mapping.compound_confirm import name_forms, split_synonyms
from t2pw.mapping.refresh_short_names import _query
from t2pw.paths import PROJECT_ROOT

DEFAULT_PATH = PROJECT_ROOT / "data" / "pathbank_compound_names.json.gz"
SQL = "SELECT id, name, synonyms FROM compounds"
MIN_KEEP = 0.9
MAX_NAME = 80


def build(rows: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for row in rows:
        names = [str(row.get("name") or "")] + split_synonyms(str(row.get("synonyms") or ""))
        forms = sorted({f for n in names if 0 < len(n.strip()) <= MAX_NAME for f in name_forms(n)})
        if forms:
            out[str(int(row["id"]))] = forms
    return out


def write(out: Path, names: Dict[str, List[str]], query: str = SQL) -> None:
    data = {"built": datetime.date.today().isoformat(), "query": query, "max_name": MAX_NAME, "names": names}
    with gzip.open(out, "wt", encoding="utf-8") as f:
        f.write(json.dumps(data, separators=(",", ":"), sort_keys=True, ensure_ascii=False))


def refresh(out: Path, db: Any = None, allow_shrink: bool = False) -> Dict[str, List[str]]:
    if db is None:
        from t2pw.mapping.map_ids import PathBankDbResolver

        db = PathBankDbResolver.from_env()
        if db is None or not db.available():
            raise RuntimeError("resolution DB not available")
    names = build(_query(db, SQL))
    try:
        with gzip.open(out, "rt", encoding="utf-8") as f:
            current = json.load(f)["names"]
    except Exception:  # noqa: BLE001 - no usable current file
        current = {}
    if not names:
        raise RuntimeError("empty name list: refusing to write")
    if not allow_shrink and len(names) < MIN_KEEP * len(current):
        raise RuntimeError(f"name list shrank from {len(current)} to {len(names)} rows: refusing to write (--allow-shrink)")
    write(Path(out), names)
    return names


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DEFAULT_PATH))
    ap.add_argument("--allow-shrink", action="store_true")
    args = ap.parse_args()
    names = refresh(Path(args.out), allow_shrink=args.allow_shrink)
    print(f"wrote {args.out}: {len(names)} rows")


if __name__ == "__main__":
    main()
