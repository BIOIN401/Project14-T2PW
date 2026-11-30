"""Maintainer command (VIS-13): rebuild ``data/pathbank_short_names.json``, the PathBank compound ids whose short name is
NOT one of the compound's own names (neither its name nor one of its synonyms).

PathBank gives most rows a short name; for about a third it is a generated label (``MK`` for Melleolide K, ``SAM`` for
(S)-2-methylbutanoic acid, ``PI`` for pentacarboxylporphyrin I) rather than an abbreviation anyone uses. A compound
that matched such a row on the short name alone is a different compound, so the PWML writer does not write that id.
Rows whose short name IS one of their synonyms (``GTP``, ``PRPP``, ``Neu5Ac``) keep it.

Read-only SELECT on the resolution DB. Fails closed like ``t2pw.pwml.refresh_pwc_id_skip``: refuses to write on a
query error, on no rows, or when the list shrinks below ``MIN_KEEP`` of the current file (``--allow-shrink``).
Nothing here runs during generation or in tests.

Usage::

    python -m t2pw.mapping.refresh_short_names
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
from pathlib import Path
from typing import Any, Dict, List

from t2pw.paths import PROJECT_ROOT

DEFAULT_PATH = PROJECT_ROOT / "data" / "pathbank_short_names.json"
SQL = "SELECT id, name, short_name, synonyms FROM compounds WHERE short_name IS NOT NULL AND short_name <> ''"
MIN_KEEP = 0.9


def _key(value: Any) -> str:
    return re.sub(r"[\W_]+", "", str(value or "").casefold())


def not_synonym_ids(rows: List[Dict[str, Any]]) -> List[int]:
    out = []
    for row in rows:
        short = _key(row.get("short_name"))
        own = {_key(row.get("name"))} | {_key(s) for s in str(row.get("synonyms") or "").split(";")}
        if short and short not in own:
            out.append(int(row["id"]))
    return sorted(out)


def refresh(out: Path, db: Any = None, allow_shrink: bool = False) -> Dict[str, Any]:
    if db is None:
        from t2pw.mapping.map_ids import PathBankDbResolver

        db = PathBankDbResolver.from_env()
        if db is None or not db.available():
            raise RuntimeError("resolution DB not available")
    rows = [dict(r) for r in db._query(SQL, tuple())]
    if getattr(db, "last_error", ""):  # _query returns [] or a partial answer on error; never print the message (DB host)
        raise RuntimeError("query failed: " + str(db.last_error).split(":", 1)[0])
    ids = not_synonym_ids(rows)
    if not ids:
        raise RuntimeError("no rows: refusing to write an empty list")
    try:
        current = len(json.loads(Path(out).read_text(encoding="utf-8"))["not_synonym"])
    except Exception:  # noqa: BLE001 - no usable current file
        current = 0
    if not allow_shrink and len(ids) < MIN_KEEP * current:
        raise RuntimeError(f"list shrank from {current} to {len(ids)}: refusing to write (--allow-shrink to override)")
    data = {"built": datetime.date.today().isoformat(), "query": SQL, "rows_with_short_name": len(rows), "not_synonym": ids}
    Path(out).write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DEFAULT_PATH))
    ap.add_argument("--allow-shrink", action="store_true")
    args = ap.parse_args()
    data = refresh(Path(args.out), allow_shrink=args.allow_shrink)
    print(f"wrote {args.out}: {len(data['not_synonym'])} of {data['rows_with_short_name']} short names are not a synonym")


if __name__ == "__main__":
    main()
