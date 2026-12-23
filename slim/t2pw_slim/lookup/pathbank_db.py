"""Optional PathBank MySQL lookup, used only when a login is set in .env (PATHBANK_DB_*).

Read-only: SELECT statements only, exact name, short name or synonym (no fuzzy LIKE match is ever used to set
an id). pymysql is imported only here. The password never leaves this file: it is not logged, not noted and
not written to pathway.json.
# from src/t2pw/pwml/db_resolver.py at 7d6d9dce: COMPOUND_ROW_COLUMNS 8-10, _exact_name_rows 194-205,
#   _exact_short_or_synonym_rows 207-222 (the fuzzy rows 224-240 are not ported).
"""
from __future__ import annotations

import re
from typing import Any, Callable, Optional

from ..model import Evidence, Pathway
from .pathbank_local import name_parts, pwc

COLUMNS = "id, name, short_name, hmdb_id, kegg_id, chebi_id, pubchem_cid, drugbank_id, moldb_inchikey"
SQL_NAME = f"SELECT {COLUMNS}, synonyms FROM compounds WHERE LOWER(name)=LOWER(%s) LIMIT 40"
SQL_SHORT_OR_SYN = (f"SELECT {COLUMNS}, synonyms FROM compounds WHERE LOWER(short_name)=LOWER(%s) "
                    "OR LOWER(synonyms) LIKE LOWER(%s) LIMIT 120")
Query = Callable[[str, tuple], list[dict]]


def connect(settings: Any) -> Optional[Query]:
    """A query function, or None when no login is set. Raises on a failed connection (caller writes unknown)."""
    if not (settings.pathbank_db_host and settings.pathbank_db_user and settings.pathbank_db_schema):
        return None
    import pymysql  # optional dependency
    conn = pymysql.connect(host=settings.pathbank_db_host, port=int(settings.pathbank_db_port or 3306),
                           user=settings.pathbank_db_user, password=settings.pathbank_db_password,
                           database=settings.pathbank_db_schema, connect_timeout=10, read_timeout=30,
                           cursorclass=pymysql.cursors.DictCursor, autocommit=True)

    def q(sql: str, params: tuple) -> list[dict]:
        if not sql.lstrip().upper().startswith("SELECT"):
            raise ValueError("pathbank_db runs SELECT statements only")
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]
    return q


def _synonyms(v: Any) -> list[str]:
    return [s.strip() for s in re.split(r"[;\n|]", str(v or "")) if s.strip()]


def rows_for(q: Query, name: str) -> list[dict]:
    key = name_parts(name)[1]
    if not key:
        return []
    rows = [r for r in q(SQL_NAME, (name,)) if name_parts(r.get("name"))[1] == key]
    if rows:
        return rows
    return [r for r in q(SQL_SHORT_OR_SYN, (name, f"%{name}%"))
            if name_parts(r.get("short_name"))[1] == key or any(name_parts(s)[1] == key for s in _synonyms(r.get("synonyms")))]


def _unreached(pw: Pathway, e: Exception) -> dict[str, str]:
    """Never show the login: the error's type only."""
    reason = type(e).__name__
    for c in pw.compounds:
        if not c.pathbank:
            pw.add_check("pathbank_db", c.id, "unknown", "pathbank_db", f"PathBank database not reached ({reason})")
    return {"pathbank_db": f"not reached: {reason}"}


def fill(pw: Pathway, settings: Any, query: Optional[Query] = None) -> dict[str, str]:
    """Look up compounds the local files left without a PathBank id."""
    try:
        q = query or connect(settings)
    except Exception as e:  # noqa: BLE001
        return _unreached(pw, e)
    if q is None:
        return {"pathbank_db": "no login set"}
    for c in pw.compounds:
        if c.pathbank:
            continue
        rows: list[dict] = []
        try:
            for n in [c.name] + c.synonyms[:5]:
                rows = rows_for(q, n)
                if rows:
                    break
        except Exception as e:  # noqa: BLE001 - a connection dropped after connect; ids already set stay
            return _unreached(pw, e)
        ids = list(dict.fromkeys(int(r["id"]) for r in rows))
        if len(ids) == 1:
            r = rows[0]
            c.pathbank = pwc(ids[0])
            c.evidence.append(Evidence(kind="db", db="PathBank database", accession=c.pathbank, note="exact name"))
            short_only = name_parts(r.get("short_name"))[1] == name_parts(c.name)[1] and \
                name_parts(r.get("name"))[1] != name_parts(c.name)[1]
            pw.add_check("pathbank_confirmed", c.id, "flag" if short_only else "pass", "pathbank_db",
                         "matched only by the PathBank short name" if short_only else "exact PathBank name or synonym",
                         field="pathbank")
        elif len(ids) > 1:
            c.suggestions = list(dict.fromkeys(c.suggestions + [pwc(x) for x in ids[:5]]))
    return {"pathbank_db": "answered"}
