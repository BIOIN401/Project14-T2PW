"""One place that builds the cached fetcher every lookup uses."""
from __future__ import annotations

import datetime as _dt
from typing import Any, Optional

from .cache import Cache, CachedFetcher
from .http import MIN_INTERVAL, Throttle, UrllibFetcher


def fetcher(cache_dir: Optional[str], inner: Any = None, interval: float = MIN_INTERVAL) -> CachedFetcher:
    """Disk-cached fetcher under ``<cache_dir>/http``. ``inner`` lets tests pass a fake fetcher (no network)."""
    folder = None if cache_dir is None else str(cache_dir).rstrip("/\\") + "/http"
    return CachedFetcher(inner or UrllibFetcher(Throttle(interval)), Cache(folder), _dt.date.today().isoformat())
