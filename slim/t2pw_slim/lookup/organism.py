"""The organism a person typed (job 118): read once through NCBI Taxonomy, before anything else asks a database about it."""
from __future__ import annotations

import re
from typing import Any, Optional

from ..model import Pathway
from . import sources, sources_more
from .kegg import organism_code


def the_one(infos: dict[str, dict]) -> Optional[str]:
    """Of the taxa one name points to ({id: efetch record}): the only one, else the only species ("mouse" is also the genus
    Mus), else None: two species under one name are not guessed between."""
    fit = list(infos) if len(infos) == 1 else [i for i, x in infos.items() if x.get("rank") == "species"]
    return fit[0] if len(fit) == 1 else None


def resolve(pw: Pathway, f: Any) -> None:
    """Sets pw.taxon and pw.lineage. When KEGG lists no organism under the typed name, pw.organism becomes NCBI's scientific name,
    a strain's becomes its species (name and taxon), and the typed one is kept in run["organism_typed"] for the outputs."""
    db, typed = pw.run.setdefault("databases", {}), pw.organism
    try:
        ids = sources.ncbi_taxids(f, typed)
        if not ids:  # a common name, a synonym, another spelling NCBI lists
            every = sources.ncbi_taxids(f, typed, "All Names")
            infos = {i: (sources_more.ncbi_taxon_lineage(f, i) or {}) if len(every) > 1 else {} for i in every[:10]}
            ids = [x for x in [the_one(infos)] if x]
            if every and not ids:
                pw.note("pathway", "warn", f'"{typed}" is the name of more than one organism ({", ".join(x.get("name") or i for i, x in infos.items())}), '
                        "so none was chosen; give the scientific name.")
                return
        db["ncbi_taxonomy"] = "answered"
    except Exception as e:  # noqa: BLE001
        db["ncbi_taxonomy"] = f"not reached: {e}"
        pw.note("pathway", "warn", "NCBI Taxonomy could not be reached, so the organism has no taxon id.")
        return
    if not ids:
        meant = re.search(r"<CorrectedQuery>([^<]+)<", f.get_text(sources.EUTILS + "espell.fcgi", {"db": "taxonomy", "term": typed}) or "")
        pw.note("pathway", "warn", f'NCBI Taxonomy has no exact match for "{typed}".' + (f' Did you mean "{meant[1]}"?' if meant else ""))
        return
    pw.taxon = int(ids[0])
    if len(ids) > 1:
        pw.note("pathway", "info", f"NCBI Taxonomy gave {len(ids)} ids for the organism; the first ({ids[0]}) is used.")
    lin = sources_more.ncbi_taxon_lineage(f, pw.taxon)
    if not lin:
        return
    pw.lineage = lin.get("lineage")
    if organism_code(f, typed) is None:  # KEGG reads the typed name itself: nothing to translate
        taxon, name = lin.get("species") or (pw.taxon, lin["name"])
        if name and name.casefold() != typed.casefold():
            pw.taxon, pw.organism, pw.run["organism_typed"] = int(taxon), name, typed
            pw.note("pathway", "info", f'The organism "{typed}" was read as {name} (NCBI taxon {taxon}).')
