"""NCBI request parameters.

# from src/t2pw/mapping/map_ids.py:3401-3421 at 7d6d9dce (tool, email, api_key params). The throttle there
# (0.11 s with a key, 0.35 s without) is covered by lookup/http.Throttle (0.34 s per host), which stays under
# NCBI's 3 requests per second without a key. Values come from Settings, not scattered env lookups.
"""
from __future__ import annotations

from typing import Any, Dict

TOOL = "t2pw-slim"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"


def params(settings: Any, extra: Dict[str, Any]) -> Dict[str, Any]:
    """``extra`` plus tool, and email and api_key when they are set."""
    out = dict(extra)
    out["tool"] = TOOL
    email = getattr(settings, "ncbi_email", "") if settings is not None else ""
    key = getattr(settings, "ncbi_api_key", "") if settings is not None else ""
    if email:
        out["email"] = email
    if key:
        out["api_key"] = key
    return out
