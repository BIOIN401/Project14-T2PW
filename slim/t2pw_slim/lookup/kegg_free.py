"""The KOs of KEGG reactions (link/ko)."""
from __future__ import annotations

from typing import Any

from .kegg_parse import BATCH, _get


def kos(f: Any, rids: list[str]) -> dict[str, list[str]]:
    """{reaction: its KOs} (link/ko in batches)."""
    out: dict[str, list[str]] = {}
    for i in range(0, len(rids), BATCH):
        for ln in _get(f, "link/ko/" + "+".join("rn:" + x for x in rids[i:i + BATCH])).splitlines():
            a, _, b = ln.partition("\t")
            if b:
                out.setdefault(a.removeprefix("rn:"), []).append(b.removeprefix("ko:"))
    return out
