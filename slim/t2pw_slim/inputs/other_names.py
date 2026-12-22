"""Other names for a pathway whose own name reads no KEGG module or map (job 71, ERRORS.md A52). A name only finds a module."""
from __future__ import annotations

import re
from typing import Any

from ..llm.client import LLMError
from ..llm.schema import fill, load_prompt

ID = re.compile(r"(?i)^[a-z]{1,4}\d{3,}$")  # a KEGG id (M00010, eco00010) the model typed where a name was asked


def usable(names: Any, name: str) -> list[str]:
    """The model's reply as names to search: at most 4, plain text (no markup, no id), not the name itself."""
    out = [" ".join(n.split()) for n in names if isinstance(n, str)] if isinstance(names, list) else []
    return list(dict.fromkeys(n for n in out if re.fullmatch(r"[A-Za-z0-9(][\w ,\-()'+/]{3,}", n) and not ID.match(n)
                              and n.casefold() != name.casefold()))[:4]


def model_names(llm: Any, name: str, organism: str) -> list[str]:
    """One model call: what else the pathway is called. [] when it knows none or the call fails."""
    version, template = load_prompt("names")
    try:
        data = llm.ask_json(fill(template, pathway=name, organism=organism), name, version, require="names").data
    except LLMError:
        return []
    return usable((data or {}).get("names"), name)
