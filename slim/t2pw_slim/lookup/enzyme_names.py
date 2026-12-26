"""An enzyme known only as "EC x.x.x.x" gets its accepted name from ENZYME (Expasy, SIB, CC BY 4.0), job 214. The last lookup of a
run: nothing that looks up, matches, joins or dashes sees the new name. One request per number, cached, because the server of the
one-file table (ftp.expasy.org) does not answer."""
from __future__ import annotations

import re
from typing import Any

from ..model import Evidence, Pathway, Protein
from .http import FetchError

URL = "https://enzyme.expasy.org/EC/{}.txt"
COMPLETE = r"\d+\.\d+\.\d+\.n?\d+"


def read_entry(text: str) -> tuple[str, str]:
    """(accepted name, the number it moved to) from one entry's text. Both "" for a deleted entry, a split one and a page that is no entry."""
    said = ""
    for x in (x[5:].strip() for x in text.splitlines() if x.startswith("DE   ")):
        said += x if not said or said.endswith("-") else " " + x
    moved = re.fullmatch(rf"Transferred entry: ({COMPLETE})\.", said)
    if moved:
        return "", moved[1]
    return "" if said.startswith(("Transferred entry", "Deleted entry")) else said.removesuffix("."), ""


def accepted(f: Any, ec: str) -> tuple[str, str]:
    """(accepted name or "", the number it is filed under)."""
    number = ec
    for _ in range(3):  # a transferred entry may have moved twice
        name, moved = read_entry(f.get_text(URL.format(number)) or "")
        if not moved:
            return name, number
        number = moved
    return "", number


def wanted(p: Protein) -> tuple[str, bool]:
    """(the number to name p by, whether p is only that number), ("", False) for a protein that keeps its name: a paper's name,
    a partial number, or a title ("donor:acceptor oxidoreductase") that is not from KEGG alone or has several numbers."""
    bare = re.fullmatch(f"EC ({COMPLETE})", p.name)
    if bare:
        return bare[1], True
    title = ":" in p.name and len(p.ec) == 1 and re.fullmatch(COMPLETE, p.ec[0]) and all(e.db == "KEGG" for e in p.evidence)
    return (p.ec[0] if title else ""), False


def fill(pw: Pathway, f: Any) -> None:
    silent = 0
    for p in pw.proteins:
        ec, bare = wanted(p)
        if not ec:
            continue
        try:
            name, number = accepted(f, ec)
            silent = 0
        except FetchError:
            pw.note("pathway", "warn", "Enzyme names: enzyme.expasy.org did not answer, so some enzymes keep their EC number.")
            silent += 1
            if silent == 3:  # it is down, not one bad entry
                return
            continue
        if not name:
            continue
        moved = f"EC {ec} was transferred to EC {number}, whose name this is" if number != ec else f"accepted name of EC {ec}"
        p.evidence.append(Evidence(kind="db", db="ENZYME", accession=ec, note=moved + ("" if bare else f'; was named "{p.name}"')))
        p.name = name
