"""The organism a person typed (job 118): read once through NCBI Taxonomy, before anything else asks a database about it."""
from __future__ import annotations

from typing import Any, Optional

from ..model import Pathway
from . import sources, sources_more
from .http import FetchError
from .kegg import organism_code


def the_one(infos: dict[str, dict]) -> Optional[str]:
    """Of the taxa one name points to ({id: efetch record}): the only one, else the only species ("mouse" is also the genus
    Mus), else None: two species under one name are not guessed between."""
    fit = list(infos) if len(infos) == 1 else [i for i, x in infos.items() if x.get("rank") == "species"]
    return fit[0] if len(fit) == 1 else None


def first_listed(chain: list, listed: Any) -> Any:
    """``chain``: [(taxon, NCBI name)] from the taxon itself up to its species. The first whose name KEGG lists, else the taxon."""
    return next((x for x in chain if listed(x[1])), chain[0])


def resolve(pw: Pathway, f: Any) -> None:
    """Sets pw.taxon and pw.lineage, and pw.organism to the name the databases know: NCBI's own, or for a strain KEGG does not
    list the nearest ancestor up to the species that it does. The typed name is kept in run["organism_typed"] and a note."""
    db, typed = pw.run.setdefault("databases", {}), pw.organism
    try:
        ids = sources.ncbi_taxids(f, typed) or sources.ncbi_taxids(f, typed, "All Names")  # the second: a common name, a synonym
        db["ncbi_taxonomy"] = "answered"
    except Exception as e:  # noqa: BLE001
        db["ncbi_taxonomy"] = f"not reached: {e}"
        pw.note("pathway", "warn", "NCBI Taxonomy could not be reached, so the organism has no taxon id.")
        return
    if not ids:
        pw.note("pathway", "warn", f'NCBI Taxonomy has no exact match for "{typed}".')
        return
    if len(ids) == 1:
        pw.taxon = int(ids[0])  # kept even if the record below cannot be read
    found = {i: sources_more.ncbi_taxon_lineage(f, i) or {} for i in ids[:10]}
    one = the_one(found)
    if not one:
        pw.note("pathway", "warn", f'"{typed}" is the name of more than one organism ({", ".join(x.get("name") or i for i, x in found.items())}), '
                "so none was chosen; give the scientific name.")
        return
    pw.taxon, lin = int(one), found[one]
    if not lin:
        return
    pw.lineage = lin["lineage"]
    chain = [(one, lin["name"]), *lin["up"]]
    try:
        taxon, name = first_listed(chain, lambda n: organism_code(f, n))
    except FetchError:  # KEGG is down: the stages that need it say so
        taxon, name = chain[0]
    if name and name.casefold() != typed.casefold():
        pw.taxon, pw.organism, pw.run["organism_typed"] = int(taxon), name, typed
        pw.note("pathway", "info", f'The organism "{typed}" was read as {name} (NCBI taxon {taxon}).')
