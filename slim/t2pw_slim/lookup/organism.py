"""The organism a person typed (job 118): read once through NCBI Taxonomy, before anything else asks a database about it."""
from __future__ import annotations

from typing import Any, Optional
from urllib.parse import quote

from ..model import Pathway
from . import sources, sources_more
from .http import FetchError
from .kegg import organism_code
from .quote_org import not_checked


DATASETS = "https://api.ncbi.nlm.nih.gov/datasets/v2/taxonomy/taxon/"


def the_one(infos: dict[str, dict]) -> Optional[str]:
    """Of the taxa one name points to ({id: efetch record}): the only species ("mouse" is also the genus Mus), else the only one
    below a species ("up"); never a genus or a kingdom, and never a choice between two."""
    fit = [i for i, x in infos.items() if x.get("rank") == "species"] or [i for i, x in infos.items() if x.get("up")]
    return fit[0] if len(fit) == 1 else None


def renamed(d: Any) -> list[str]:
    """The one taxon of an NCBI Datasets taxonomy answer. Datasets knows an old binomial that E-utilities lists only with its
    authority ("Genus species Author 2007"); a name NCBI does not know comes back as an error entry with no taxonomy."""
    nodes = (d or {}).get("taxonomy_nodes") or []
    tax = (nodes[0].get("taxonomy") or {}).get("tax_id") if len(nodes) == 1 else None
    return [str(tax)] if tax else []


def resolve(pw: Pathway, f: Any) -> None:
    """Sets pw.taxon and pw.lineage, and pw.organism to the name the databases know: NCBI's own, or for a strain KEGG does not
    list the nearest ancestor up to the species that it does. The typed name is kept in run["organism_typed"] and a note."""
    db, typed = pw.run.setdefault("databases", {}), pw.organism
    try:
        sci = sources.ncbi_taxids(f, typed)
        ids = sci or sources.ncbi_taxids(f, typed, "All Names")  # a common name, a synonym
        if not ids and len(typed.split()) > 1:  # an old name; Datasets reads one bare number (a strain's) as a taxon id
            ids = renamed(f.get_json(DATASETS + quote(typed, safe="")))
        db["ncbi_taxonomy"] = "answered"
    except Exception as e:  # noqa: BLE001
        db["ncbi_taxonomy"] = f"not reached: {e}"
        pw.note("pathway", "warn", "NCBI Taxonomy could not be reached, so the organism has no taxon id.")
        return
    if not ids:
        pw.note("pathway", "warn", f'NCBI Taxonomy has no exact match for "{typed}".')
        return
    try:
        found = {i: sources_more.ncbi_taxon_lineage(f, i) for i in ids[:10]}
    except FetchError as e:
        found, db["ncbi_taxonomy"] = {}, f"not reached: {e}"
    if not found or not all(found.values()):  # a record missing: no choosing among the rest
        if len(sci) == 1:  # the typed name is NCBI's own name of one taxon, so the id stands without the record
            pw.taxon = int(sci[0])
        pw.note("pathway", "warn", f'NCBI\'s record of "{typed}" could not be read, ' +
                ("so only its taxon id is known." if pw.taxon else "so the organism has no taxon id."))
        return
    one = the_one(found)
    if not one:
        many = ", ".join(x.get("name") or i for i, x in found.items() if x.get("rank") == "species" or x.get("up"))
        ranks = " or ".join(dict.fromkeys(x.get("rank") or "unranked name" for x in found.values()))
        pw.note("pathway", "warn", f'"{typed}" is the name of more than one organism ({many}), so none was chosen; give the scientific name.'
                if many else f'NCBI ranks "{typed}" as a {ranks}, not a species, so no organism was chosen; give a species.')
        return
    pw.taxon, lin = int(one), found[one]
    pw.lineage = lin["lineage"]
    chain = [(one, lin["name"]), *lin["up"]]
    try:
        taxon, name = next((x for x in chain if organism_code(f, x[1])), chain[0])  # the taxon itself first, then up to its species
    except FetchError as e:  # KEGG is down, so no walk up to a parent it lists
        taxon, name = chain[0]
        not_checked(pw, "KEGG", f"Whether KEGG lists {name} or a species above it", e)
    if name.casefold() != typed.casefold():
        pw.taxon, pw.organism, pw.run["organism_typed"] = int(taxon), name, typed
        pw.note("pathway", "info", f'The organism "{typed}" was read as {name} (NCBI taxon {taxon}).')
