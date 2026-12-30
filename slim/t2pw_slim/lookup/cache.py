# from src/t2pw/clean_model/fill/cache.py:1-77 at 7d6d9dce. The folder now comes from the SLIM_CACHE_DIR setting.
"""On-disk JSON cache keyed by request (url + params). Every entry stores its retrieval date. A negative result is cached
too, but only for NOT_FOUND_DAYS."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlsplit

from .http import FetchError, Meanwhile, safe_params
from .kegg_parse import BASE, batch, by_id

DEFAULT_DIR: Optional[str] = None  # callers pass Settings.cache_dir / "http"
INDEX = "kegg_entries.tsv"  # job 138: "op <tab> id <tab> cache key" for every id of every cached KEGG batch
FIRST_URL = re.compile(rb'\{"url": "([^"]+)"')
# job 304: a stored "not found" is asked again after this. ChEBI answered 404 for records it holds, in short spells (at
# most a few minutes), so a day is enough.
NOT_FOUND_DAYS = 1


def request_key(kind: str, url: str, params: Optional[Dict[str, Any]]) -> str:
    raw = json.dumps([kind, url, sorted((params or {}).items())], sort_keys=True, default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def expired(entry: Dict[str, Any], today: str) -> bool:
    """A "not found" old enough to be asked again. An answer never is."""
    if entry["value"] is not None:
        return False
    try:
        return (_dt.date.fromisoformat(today) - _dt.date.fromisoformat(entry["retrieved"])).days >= NOT_FOUND_DAYS
    except (KeyError, TypeError, ValueError):
        return False


class Cache:
    """``folder=None`` keeps entries in memory only (tests). Never touches data/*_cache.json."""

    def __init__(self, folder: Optional[str] = DEFAULT_DIR) -> None:
        self.folder = folder
        self._mem: Dict[str, Dict[str, Any]] = {}
        self._ids: Dict[Tuple[str, str], str] = {}  # (op, id) -> the key of an answer that was asked about it
        self._read = 0  # bytes of the index file already read

    def _path(self, key: str) -> Optional[str]:
        return os.path.join(self.folder, key[:2], key + ".json") if self.folder else None

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        if key in self._mem:
            return self._mem[key]
        p = self._path(key)
        if p and os.path.exists(p):
            try:
                with open(p, encoding="utf-8") as fh:
                    self._mem[key] = json.load(fh)
                    return self._mem[key]
            except (OSError, ValueError):
                return None
        return None

    def reread(self, key: str) -> Optional[Dict[str, Any]]:
        """The entry as the file has it now: another process may have replaced it."""
        if self.folder:
            self._mem.pop(key, None)
        return self.get(key)

    def drop(self, key: str) -> None:
        """Forget one entry (a response that turned out not to be the answer must not stay cached)."""
        self._mem.pop(key, None)
        p = self._path(key)
        if p and os.path.exists(p):
            os.remove(p)

    def put(self, key: str, url: str, params: Optional[Dict[str, Any]], value: Any, retrieved: str) -> None:
        entry = {"url": url, "params": safe_params(params), "retrieved": retrieved, "value": value}  # value None = negative
        self._mem[key] = entry
        p = self._path(key)
        if p:
            os.makedirs(os.path.dirname(p), exist_ok=True)
            tmp = f"{p}.{os.getpid()}.tmp"  # replaced whole, so another process never reads half an entry
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(entry, fh, ensure_ascii=False)
            try:
                os.replace(tmp, p)
            except OSError:  # Windows: a reader holds the old file, which stays until this is asked again
                os.remove(tmp)
        if not params and (asked := batch(url)):
            self._ids.update({(asked[0], x): key for x in asked[1]})
            if self.folder and os.path.exists(os.path.join(self.folder, INDEX)):  # no index yet: the build finds this file
                with open(os.path.join(self.folder, INDEX), "a", encoding="utf-8") as fh:
                    fh.write("".join(f"{asked[0]}\t{x}\t{key}\n" for x in asked[1]))

    def part(self, op: str, ident: str) -> Optional[Tuple[str, str]]:
        """(what KEGG answered for one id of a batch, when it was asked), from any cached batch that held it."""
        if (op, ident) not in self._ids and self.folder:
            self._load()
        hit = self.get(self._ids[op, ident]) if (op, ident) in self._ids else None
        asked = hit and batch(hit["url"])  # the index is only a pointer: the entry itself says what was asked
        if not asked or asked[0] != op or ident not in asked[1]:
            return None
        parts = by_id(op, asked[1], hit["value"])
        return None if parts is None else (parts[ident], hit.get("retrieved") or "")

    def _load(self) -> None:
        path = os.path.join(self.folder, INDEX)
        if not os.path.exists(path):
            build_index(self.folder)
        if not os.path.exists(path):
            return
        with open(path, "rb") as fh:
            fh.seek(self._read)
            new = fh.read()
        new = new[:new.rfind(b"\n") + 1]  # a line another process is still writing is read next time
        self._read += len(new)
        for line in new.decode("utf-8", "replace").splitlines():
            if len(cols := line.split("\t")) == 3:
                self._ids[cols[0], cols[1]] = cols[2]


def build_index(folder: str) -> None:
    """Once per cache folder: read the first bytes of every entry, where its url is, and list the KEGG batches' ids."""
    if not os.path.isdir(folder):
        return
    lines, start = [], b'{"url": "' + BASE.encode()
    for sub in os.scandir(folder):
        for f in os.scandir(sub.path) if sub.is_dir() else ():
            if not f.name.endswith(".json"):
                continue
            try:
                with open(f.path, "rb") as fh:
                    head = fh.read(1000)
            except OSError:
                continue
            if head.startswith(start) and (m := FIRST_URL.match(head)) and (asked := batch(m[1].decode())):
                lines += [f"{asked[0]}\t{x}\t{f.name[:-5]}\n" for x in asked[1]]
    tmp = os.path.join(folder, f"{INDEX}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write("".join(lines))
        os.replace(tmp, os.path.join(folder, INDEX))
    except OSError:  # no index: an old batch is asked again, nothing else changes
        pass


class CachedFetcher:
    """Wraps a Fetcher with the cache and counts live requests vs cache hits (a FetchError is not cached)."""

    def __init__(self, inner: Any, cache: Cache, today: str) -> None:
        self.inner, self.cache, self.today = inner, cache, today
        self.requests = 0
        self.hits = 0
        self.dates: list = []  # retrieval date of every response served since the caller last cleared it
        self._silent: set = set()  # hosts that failed a second request: their old "not found" answers stand for this run

    def _go(self, kind: str, url: str, params: Optional[Dict[str, Any]], headers: Optional[Dict[str, str]] = None) -> Any:
        key, host = request_key(kind, url, params), urlsplit(url).netloc
        hit, old = self.cache.get(key), None
        if hit is not None and host not in self._silent and expired(hit, self.today):
            hit, old = None, hit  # meanwhile (below) reads the file again, in case another process has asked
        if hit is not None:
            self.hits += 1
            self.dates.append(hit.get("retrieved") or self.today)  # the entry's own date, not today's
            return hit["value"]
        if old is None and kind == "text" and not params and (asked := batch(url)) and (value := self._from_parts(url, *asked)) is not None:
            return value
        self.requests += 1
        self.inner.meanwhile = lambda: e if (e := self.cache.reread(key)) and not expired(e, self.today) else None
        try:  # headers (a key) are neither part of the cache key nor stored; only a call that has some passes them on
            value = getattr(self.inner, "get_" + kind)(url, params, **({"headers": headers} if headers else {}))
        except Meanwhile as m:  # another process fetched it while this one waited
            self.requests, self.hits = self.requests - 1, self.hits + 1
            self.dates.append(m.hit.get("retrieved") or self.today)
            return m.hit["value"]
        except FetchError:
            if old is None:
                raise
            self._silent.add(host)  # the old answer stays, on disk too
            self.dates.append(old["retrieved"])
            return old["value"]
        finally:
            self.inner.meanwhile = None
        self.cache.put(key, url, params, value, self.today)
        self.dates.append(self.today)
        return value

    def _from_parts(self, url: str, op: str, ids: list) -> Optional[str]:
        """A new combination of KEGG ids: the cached answers of each, and one request for the ids not held. None when
        nothing is held, so the url is asked as it stands."""
        have = {x: got for x in ids if (got := self.cache.part(op, x))}
        if not have:
            return None
        parts = {x: got[0] for x, got in have.items()}
        if rest := [x for x in ids if x not in have]:
            fresh = by_id(op, rest, self._go("text", f"{BASE}{op}/" + "+".join(rest), None))
            if fresh is None:
                return None
            parts.update(fresh)
        else:
            self.hits += 1
        self.dates.append(min(got[1] for got in have.values()) or self.today)
        return "".join(parts[x] for x in ids)

    def get_json(self, url: str, params: Optional[Dict[str, Any]] = None, headers: Optional[Dict[str, str]] = None) -> Any:
        return self._go("json", url, params, headers)

    def get_text(self, url: str, params: Optional[Dict[str, Any]] = None) -> Optional[str]:
        return self._go("text", url, params)

    def get_bytes(self, url: str, params: Optional[Dict[str, Any]] = None) -> Optional[bytes]:
        """Not cached here: JSON cannot hold PDF bytes. The caller keeps the file on disk (inputs/oa_pdf.py)."""
        self.requests += 1
        return self.inner.get_bytes(url, params)
