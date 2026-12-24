"""Stage 6: every database lookup, in order, on the merged Pathway.

Places (OLS4, Cellosaurus) -> compounds (ChEBI, PubChem, HMDB, NCBI Gene, RNAcentral) -> proteins (UniProt)
-> PathBank files -> PathBank database (only with a login)
-> the KEGG id a compound lacks, from its ChEBI relatives. A database that cannot be reached gives one warn
note and Check records with verdict unknown; the run goes on. Nothing is removed or renamed.
pw.run["databases"] records which databases answered.
"""
from __future__ import annotations

from typing import Any, Callable, Iterable, Optional

from ..model import Pathway
from . import abbrev, chebi_pick, compounds, ontology, pathbank_db, pathbank_local, proteins
from . import sources as S
from .http import FetchError


def annotate(pw: Pathway, f: Any, settings: Any, texts: Optional[Iterable[str]] = None) -> None:
    """``texts`` are the papers' full texts; their "long name (ABBR)" pairs guide short-name lookups."""
    db = pw.run.setdefault("databases", {})
    table = pw.run["short_names"] = abbrev.expansions(texts or [])
    steps: list[tuple[str, Callable[[], dict]]] = [
        ("places", lambda: ontology.fill_places(pw, f)),
        ("compounds", lambda: compounds.fill_compounds(pw, f, table)),
        ("proteins", lambda: proteins.fill_proteins(pw, f, table)),
        ("pathbank_files", lambda: pathbank_local.fill(pw)),
        ("pathbank_db", lambda: pathbank_db.fill(pw, settings)),
        ("kegg_by_family", lambda: chebi_pick.family_kegg(pw, lambda n: S.chebi_compound(f, n))),  # job 77
    ]
    for name, fn in steps:
        try:
            db.update(fn() or {})
        except FetchError as e:
            db[name] = f"not reached: {e}"
            pw.note("pathway", "warn", f"ID lookup unavailable for {name}: {e}")
    skipped = sorted(k for k, v in db.items() if str(v).startswith("skipped"))
    if skipped:
        pw.note("pathway", "warn", "These lookups were skipped because the organism has no taxon id: " + ", ".join(skipped))
    down = sorted(k for k, v in db.items() if str(v).startswith("not reached"))
    if down:
        pw.note("pathway", "warn", "These databases could not be reached, so their checks say unknown: " + ", ".join(down))
