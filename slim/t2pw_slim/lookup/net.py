"""One place that builds the cached fetcher every lookup uses."""
from __future__ import annotations

import datetime as _dt
from typing import Any, Optional
from urllib.parse import urlsplit

from .cache import Cache, CachedFetcher
from .http import MIN_INTERVAL, Throttle, UrllibFetcher


class LoggedFetcher(CachedFetcher):
    """CachedFetcher that keeps one (host, path, searched, outcome) row per call, for out/received.py. The query string is
    never kept (it may hold a key or an email); the calls a cached batch makes inside one call are not counted again."""

    def __init__(self, *a: Any) -> None:
        super().__init__(*a)
        self.log: list = []
        self._depth = 0

    def _logged(self, url: str, params: Any, call: Any) -> Any:
        self._depth, out = self._depth + 1, "down"  # a FetchError leaves "down"
        try:
            value = call()
            out = "none" if value is None else "answered"
            return value
        finally:
            self._depth -= 1
            if not self._depth:
                u = urlsplit(url)
                self.log.append((u.netloc, u.path, bool(params or u.query), out))

    def _go(self, kind: str, url: str, params: Any, headers: Any = None) -> Any:
        return self._logged(url, params, lambda: super(LoggedFetcher, self)._go(kind, url, params, headers))

    def get_bytes(self, url: str, params: Any = None) -> Any:
        return self._logged(url, params, lambda: super(LoggedFetcher, self).get_bytes(url, params))


def fetcher(cache_dir: Optional[str], inner: Any = None, interval: float = MIN_INTERVAL) -> CachedFetcher:
    """Disk-cached fetcher under ``<cache_dir>/http``. ``inner`` lets tests pass a fake fetcher (no network)."""
    folder = None if cache_dir is None else str(cache_dir).rstrip("/\\") + "/http"
    return LoggedFetcher(inner or UrllibFetcher(Throttle(interval)), Cache(folder), _dt.date.today().isoformat())
