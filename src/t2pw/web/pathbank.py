"""PathBank pathway lookup for the smart search (W10).

Runtime reads a local SQLite index only; it never touches the PathBank database or
pathbank.org. The index is built once by ``scripts/webserver/export_pathbank_index.py``
from the PathBank MySQL database (read-only SELECT) into
``data/webserver/pathbank_index.sqlite`` (not committed: 520k public pathways).

Public accessions: ``PWxxxxxx`` is ``super_pathway_visualizations.pw_id`` (never
``pathways.id``, which returns other pathways) and ``SMPxxxxxxx`` its ``smpdb_id``.

Diagrams and PWML come from an optional local mirror of PathBank's attachment store
(``T2PW_PATHBANK_FILES``), laid out as PathBank keeps it:
``<root>/simple_vector_images/<PW>.svg`` and ``<root>/pwml_markups/<PW>.pwml``.
pathbank.org itself sits behind a Cloudflare browser challenge, so the server cannot
fetch from it (W10 RESULT, evidence).
"""

from __future__ import annotations

import difflib
import logging
import os
import re
import sqlite3
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from t2pw.paths import PROJECT_ROOT

log = logging.getLogger("t2pw.web.pathbank")
DEFAULT_INDEX = PROJECT_ROOT / "data" / "webserver" / "pathbank_index.sqlite"
PW_RE = re.compile(r"PW\d{6,7}")
VIEW_URL = "https://pathbank.org/view/{smp}"  # PathBank's own page for one pathway

STRONG = 0.99  # an exact name match (1.0), or an exact match through a synonym (0.99)
WEAK_ALIAS = 0.9  # a description alias that is ambiguous or not clearly a pathway name: a choice, never a direct hit
MIN_SCORE = 0.5  # below this a token match is noise

#: PathBank has no synonym table. Alternate names are read from the curated pathways' own
#: descriptions ("... also known as the Krebs cycle") when the index is built; ``SYNONYMS`` only
#: adds the common names those descriptions do not state.
SYNONYMS: Tuple[Tuple[str, ...], ...] = (
    ("glycolysis", "glycolytic pathway", "embden meyerhof pathway", "embden meyerhof parnas pathway"),
    ("pentose phosphate pathway", "pentose phosphate shunt", "hexose monophosphate shunt"),
    ("urea cycle", "ornithine cycle"),
)
_ALIASES: Dict[str, Tuple[str, ...]] = {n: g for g in SYNONYMS for n in g}

#: Curator practice, test and replica copies are exported with ``export=1`` but are not pathways
#: to show ("TCA cycle with mistakes" PW696612, "TCA Cycle - Practice"). Matched on whole words.
JUNK_RE = re.compile(r"\b(mistakes?|practice|replicas?|sandbox|tutorial|exercise|homework|test|demo|draft|copy)\b")
#: a description alias is strong only if it ends in one of these (it names a pathway, not a drug or a fragment)
PATHWAY_WORD_RE = re.compile(r"\b(cycle|pathway|shunt|biosynthesis|degradation|metabolism|oxidation|signall?ing)$")
#: words that make an "alias" a sentence fragment ("epinephrine can activate beta")
_FRAGMENT_WORDS = frozenset("can is are was were be been has have contains contain may will used use that which as by "
                            "to from with for".split())
_AKA_RE = re.compile(r"\balso (?:known as|named|called)\s+(?:the\s+)?([^.;]{3,160})", re.I)

SCHEMA = """
CREATE TABLE names (id INTEGER PRIMARY KEY, name TEXT NOT NULL, norm TEXT NOT NULL UNIQUE);
CREATE TABLE pathways (pw_id TEXT PRIMARY KEY, smp_id TEXT, name_id INTEGER NOT NULL,
                       species_id INTEGER, subject TEXT, rank INTEGER, has_pwml INTEGER NOT NULL DEFAULT 0,
                       has_svg INTEGER NOT NULL DEFAULT 0, complete INTEGER NOT NULL DEFAULT 0, updated TEXT);
CREATE INDEX pathways_name ON pathways (name_id, species_id);
CREATE TABLE aliases (norm TEXT NOT NULL, name_id INTEGER NOT NULL, strong INTEGER NOT NULL DEFAULT 0);
CREATE INDEX aliases_norm ON aliases (norm);
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
"""


def normalize(text: str) -> str:
    """Case-folded words: ``"TCA cycle - E. coli"`` -> ``"tca cycle e coli"``."""
    return " ".join(re.sub(r"[^0-9a-z]+", " ", str(text).casefold()).split())


def is_junk(name: str) -> bool:
    """A practice / test / replica copy by its name."""
    return bool(JUNK_RE.search(normalize(name)))


def aliases_from(description: str) -> List[str]:
    """Normalised alternate names stated in a description: "also known as the tricarboxylic acid
    cycle (TCA cycle) or the Krebs cycle" -> tricarboxylic acid cycle, tca cycle, krebs cycle."""
    out: List[str] = []
    for m in _AKA_RE.finditer((description or "")[:600]):
        seg = re.split(r"\b(?:is|are|was|which|that|refers)\b", m.group(1))[0]
        for part in re.split(r",|\bor\b|\band\b", seg):
            for t in [re.sub(r"\([^()]*\)", " ", part)] + re.findall(r"\(([^()]*)\)", part):
                n = normalize(re.sub(r"^\s*the\s+", "", t.strip(), flags=re.I))
                words = n.split()
                if len(n) >= 4 and len(words) <= 5 and not _FRAGMENT_WORDS.intersection(words) and n not in out:
                    out.append(n)
    return out


def best_key(r: Mapping, by_date: bool = False):
    """Sort key, best first, for several PathBank copies of the same pathway name.

    1. a copy with files to show (PWML or SVG) beats one with none;
    2. curation rank 1, 2, 3 (SMPDB originals and their curated variants), 4, then unranked bulk copies;
    3. a record whose PathBank status is not Error/Processing;
    4. only when comparing copies for ONE species: the most recently updated (day);
    5. the lowest PW id (the original)."""
    rank = r["rank"] if r["rank"] is not None else 9
    return (not (r["has_pwml"] or r["has_svg"]), rank, not r["complete"],
            _neg_day(r["updated"]) if by_date else 0, _pw_number(r["pw_id"]))


def _neg_day(day: Optional[str]) -> int:
    d = re.sub(r"\D", "", (day or "")[:10])
    return -int(d) if d else 0


def build_index(rows: Iterable[Mapping], path: Path | str, meta: Optional[Mapping[str, str]] = None) -> int:
    """Write a fresh index from rows with ``pw_id, smp_id, name, species_id, subject`` and optionally
    ``rank, has_pwml, has_svg, status, updated_at, description``. Returns the pathway count. Rows
    without a PW id or a name, and practice/test copies (``is_junk``), are skipped."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(str(tmp))
    try:
        db.executescript(SCHEMA)
        name_ids: Dict[str, int] = {}
        n = junk = 0
        seen_alias: set = set()
        for r in rows:
            pw, name = (r.get("pw_id") or "").strip(), (r.get("name") or "").strip()
            norm = normalize(name)
            if not PW_RE.fullmatch(pw) or not norm:
                continue
            if JUNK_RE.search(norm):
                junk += 1
                continue
            if norm not in name_ids:  # first spelling wins (rows arrive in PW order)
                name_ids[norm] = db.execute("INSERT INTO names (name, norm) VALUES (?, ?)",
                                            (name, norm)).lastrowid
            upd = r.get("updated_at")
            db.execute("INSERT OR IGNORE INTO pathways VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                       (pw, (r.get("smp_id") or "").strip() or None, name_ids[norm],
                        r.get("species_id"), (r.get("subject") or "").strip() or None,
                        r.get("rank"), int(bool(r.get("has_pwml"))), int(bool(r.get("has_svg"))),
                        int(r.get("status") not in ("Error", "Processing")), str(upd)[:10] if upd else None))
            for al in aliases_from(r.get("description") or ""):
                if al != norm and (al, name_ids[norm]) not in seen_alias:
                    seen_alias.add((al, name_ids[norm]))
                    db.execute("INSERT INTO aliases (norm, name_id) VALUES (?, ?)", (al, name_ids[norm]))
            n += 1
        # An alias is strong for a pathway only if it ends in a pathway word AND either names that one pathway
        # or the pathway's own name ends in the same word ("krebs cycle" -> Citric Acid Cycle, TCA Cycle, but
        # not Succinate Signalling). Everything else is a choice (WEAK_ALIAS), never a direct hit.
        per_alias: Dict[str, int] = {}
        for (al,) in db.execute("SELECT norm FROM aliases").fetchall():
            per_alias[al] = per_alias.get(al, 0) + 1
        for al, name_id, nm in db.execute("SELECT a.norm, a.name_id, n.norm FROM aliases a "
                                          "JOIN names n ON n.id = a.name_id").fetchall():
            end = PATHWAY_WORD_RE.search(al)
            if end and (per_alias[al] == 1 or nm.endswith(end.group(1))):
                db.execute("UPDATE aliases SET strong = 1 WHERE norm = ? AND name_id = ?", (al, name_id))
        db.execute("INSERT INTO meta VALUES ('skipped_junk', ?)", (str(junk),))
        db.executemany("INSERT INTO meta VALUES (?, ?)", sorted((meta or {}).items()))
        db.commit()
    finally:
        db.close()
    os.replace(tmp, path)
    return n


@dataclass(frozen=True)
class Hit:
    pw_id: str
    smp_id: Optional[str]
    name: str
    species_id: Optional[int]
    subject: Optional[str]
    score: float
    organisms: int  # how many species PathBank has this pathway name for
    rank: Optional[int] = None  # PathBank curation rank (1 = SMPDB original); None = bulk copy
    updated: Optional[str] = None  # day PathBank last updated the record
    has_pwml: bool = False
    has_svg: bool = False

    @property
    def url(self) -> Optional[str]:
        return VIEW_URL.format(smp=self.smp_id) if self.smp_id else None


def _pw_number(pw: str) -> int:
    return int(pw[2:])


def _hit(r, name: str, score: float, organisms: int) -> Hit:
    return Hit(r["pw_id"], r["smp_id"], name, r["species_id"], r["subject"], score, organisms,
               r["rank"], r["updated"], bool(r["has_pwml"]), bool(r["has_svg"]))


_AVAILABLE: Dict[Tuple[str, int, int], bool] = {}


class PathBankIndex:
    """Read-only lookups. One short-lived connection per call (sync handlers run in a pool)."""

    def __init__(self, path: Path | str = DEFAULT_INDEX) -> None:
        self.path = Path(path)

    @property
    def available(self) -> bool:
        """The file exists and answers a query (a corrupt or half-copied index is "not available").
        Cached per (path, mtime, size): a rebuilt or replaced file is checked again."""
        try:
            st = self.path.stat()
        except OSError:
            return False
        key = (str(self.path), st.st_mtime_ns, st.st_size)
        if key not in _AVAILABLE:
            _AVAILABLE.clear()  # one entry per live index file
            _AVAILABLE[key] = self._probe()
        return _AVAILABLE[key]

    def _probe(self) -> bool:
        try:
            db = self._db()
            try:
                db.execute("SELECT 1 FROM names LIMIT 1").fetchall()
            finally:
                db.close()
        except sqlite3.DatabaseError as exc:
            log.warning("PathBank index unusable (%s)", type(exc).__name__)
            return False
        return True

    def _db(self) -> sqlite3.Connection:
        db = sqlite3.connect(f"file:{self.path.as_posix()}?mode=ro", uri=True)
        db.row_factory = sqlite3.Row
        return db

    def get(self, pw_id: str) -> Optional[Hit]:
        try:
            return self._get(pw_id)
        except sqlite3.DatabaseError as exc:  # corrupt index: a missing pathway, never a 500
            log.warning("PathBank index unusable (%s)", type(exc).__name__)
            return None

    def search(self, query: str, species_ids: Optional[Sequence[int]] = None, limit: int = 3) -> List[Hit]:
        """Best pathways for ``query``, best first, at most one per distinct name; ``[]`` if the
        index is missing or unusable. See ``_search``."""
        try:
            return self._search(query, species_ids, limit)
        except sqlite3.DatabaseError as exc:
            log.warning("PathBank index unusable (%s)", type(exc).__name__)
            return []

    def _get(self, pw_id: str) -> Optional[Hit]:
        if not PW_RE.fullmatch(pw_id or "") or not self.path.is_file():
            return None
        db = self._db()
        try:
            r = db.execute("SELECT p.*, n.name, (SELECT COUNT(*) FROM pathways q WHERE q.name_id = p.name_id) c "
                           "FROM pathways p JOIN names n ON n.id = p.name_id WHERE p.pw_id = ?",
                           (pw_id,)).fetchone()
        finally:
            db.close()
        return _hit(r, r["name"], 1.0, r["c"]) if r else None

    def _search(self, query: str, species_ids: Optional[Sequence[int]] = None, limit: int = 3) -> List[Hit]:
        """Best pathways for ``query``, best first, at most one per distinct name.

        Exact name (1.0), then an exact synonym (0.99), then names containing every query
        word, then close spellings (``difflib``); scored by ``SequenceMatcher`` ratio. With
        ``species_ids`` only pathways drawn for those species count. Among copies of one name the
        best is chosen by ``best_key``; ties between names: lower PW id first."""
        q = normalize(query)
        if not q or not self.path.is_file():
            return []
        db = self._db()
        try:
            # Practice/test words are not indexed, so "TCA cycle with mistakes" means TCA cycle. Strip them (and
            # "with") only when a junk word is really there and no pathway has the whole text as its name.
            words_in = q.split()
            if any(JUNK_RE.fullmatch(w) for w in words_in) and not db.execute(
                    "SELECT 1 FROM names WHERE norm = ?", (q,)).fetchone():
                q = " ".join(w for w in words_in if not JUNK_RE.fullmatch(w) and w != "with") or q
            found: Dict[int, Tuple[float, str]] = {}  # name id -> (score, name)

            def take(rows, score_fn):
                for r in rows:
                    s = score_fn(r["norm"])
                    if s >= MIN_SCORE and s > found.get(r["id"], (-1.0, ""))[0]:
                        found[r["id"]] = (s, r["name"])

            take(db.execute("SELECT id, name, norm FROM names WHERE norm = ?", (q,)), lambda _: 1.0)
            for r in db.execute("SELECT n.id, n.name, n.norm, a.strong FROM aliases a JOIN names n ON n.id = a.name_id "
                                "WHERE a.norm = ?", (q,)).fetchall():
                take([r], lambda _, st=r["strong"]: STRONG if st else WEAK_ALIAS)
            for alias in _ALIASES.get(q, ()):
                if alias != q:
                    take(db.execute("SELECT id, name, norm FROM names WHERE norm = ?", (alias,)), lambda _: STRONG)
            words = [w for w in q.split() if w not in {"pathway", "the", "of", "and"}] or q.split()
            sql = "SELECT id, name, norm FROM names WHERE " + " AND ".join(["norm LIKE ?"] * len(words)) + " LIMIT 2000"
            ratio = lambda norm: round(difflib.SequenceMatcher(None, q, norm).ratio() * 0.98, 4)  # noqa: E731
            take(db.execute(sql, [f"%{w}%" for w in words]), ratio)
            if not found:  # a typo: close spellings over every distinct name
                close = difflib.get_close_matches(q, _all_norms(str(self.path)), n=10, cutoff=0.8)
                for norm in close:
                    take(db.execute("SELECT id, name, norm FROM names WHERE norm = ?", (norm,)), ratio)
            hits: List[Hit] = []
            for name_id, (score, name) in found.items():
                rows = db.execute("SELECT * FROM pathways WHERE name_id = ?", (name_id,)).fetchall()
                pick = [r for r in rows if species_ids is None or r["species_id"] in set(species_ids)]
                if not pick:
                    continue
                r = min(pick, key=lambda r: best_key(r, by_date=species_ids is not None))
                hits.append(_hit(r, name, score, len(rows)))
        finally:
            db.close()
        hits.sort(key=lambda h: (-h.score, _pw_number(h.pw_id)))
        return hits[:limit]


@lru_cache(maxsize=2)
def _all_norms(path: str) -> Tuple[str, ...]:
    db = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True)
    try:
        return tuple(r[0] for r in db.execute("SELECT norm FROM names"))
    finally:
        db.close()


def is_strong(hits: Sequence[Hit]) -> bool:
    """One clear answer: the best hit is an exact (or synonym) name match."""
    return bool(hits) and hits[0].score >= STRONG


# -- local PathBank files --------------------------------------------------------------


def files_root() -> Optional[Path]:
    root = os.environ.get("T2PW_PATHBANK_FILES", "").strip()
    return Path(root) if root else None


def local_file(root: Optional[Path], kind: str, pw_id: str) -> Optional[Path]:
    """PathBank's own SVG (``kind="svg"``: the full-colour drawing PathBank shows by default, else
    the simple one) or PWML (``"pwml"``) for ``pw_id``, if mirrored."""
    if root is None or not PW_RE.fullmatch(pw_id or ""):
        return None
    subs = {"svg": ("full_vector_images", "simple_vector_images"), "pwml": ("pwml_markups",)}[kind]
    ext = ".svg" if kind == "svg" else ".pwml"
    return next((p for p in (root / s / (pw_id + ext) for s in subs) if p.is_file()), None)
