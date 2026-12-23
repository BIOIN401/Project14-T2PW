"""The database backbone (job 29): the whole pathway for the organism from every database that has one, before the papers'
second look and gap search. KEGG (module, then map), Reactome (human) or Plant Reactome (plants), AraCyc (Arabidopsis), then UniProt's
pathway lines (uniprot_path.py).
A step the paper already gave is joined, never duplicated, and keeps its status (`stated`, now with both sources); a database
step the paper contradicts or that has no organism gene stays `possible`. Nothing is deleted. run["backbone"] counts per source."""
from __future__ import annotations

from typing import Any, Callable

from ..inputs.other_names import model_names
from ..inputs.target import target_of
from ..model import Pathway
from . import plantcyc, reactome, uniprot_path

SOURCES = ("KEGG", "Reactome", "Plant Reactome", "PlantCyc")


def counts(pw: Pathway) -> dict:
    """{source: {steps, filled, possible, stated}}: every step that cites the source, by its status (stated: the paper has it too)."""
    out: dict[str, dict[str, int]] = {}
    for r in pw.reactions + pw.transports:
        for db in {e.db for e in r.evidence if e.db in SOURCES}:
            c = out.setdefault(db, {"steps": 0, "stated": 0, "filled": 0, "possible": 0})
            c["steps"] += 1
            c[r.status] += 1
    return out


def by_model_names(pw: Pathway, f: Any, llm: Any) -> None:
    """Job 71: KEGG answered and has nothing under the name: a module under a model's other names. Only for a name that says
    making or breaking (a module must say the same) and an organism with a KEGG code (a step needs a gene). Job 79: as job
    72, the further modules under those names that the organism has whole are read too (another route: rut for uracil), and
    one it has in part is not the first when a whole one shares its end (``rivals``)."""
    from .kegg import _frame, _get, modules, organism_code, search
    from .kegg_cpd import also_named, rivals
    from .kegg_solid import _way, same_way
    if pw.run.get("kegg") or pw.run.get("kegg_error") or not (llm and pw.organism and target_of(pw.name)):
        return
    if _way(pw.name) and organism_code(f, pw.organism):
        other = [(n, t) for n in model_names(llm, pw.name, pw.organism) if (t := target_of(n))]
        if other:
            t, way = target_of(pw.name), _way(pw.name)
            whole = [m for m in also_named(pw, f, t, {"id": "", "search": other}) if same_way(pw.name, m[1])]
            texts = {m: _get(f, "get/" + m) for n, x in other for m, _ in modules(search(f, "module", x), n)}
            _frame(pw, f, t, other=other, loose=True, skip=rivals(way, {m[0] for m in whole}, texts))
            if first := pw.run.get("kegg"):
                for mid, mname, _ in whole:
                    if mid != first["id"]:
                        _frame(pw, f, t, other=other, loose=True, given=(mid, mname, []))
                pw.run["kegg"] = first  # the module the run is named after stays the first one


def backbone(pw: Pathway, f: Any, soft: Callable[..., Any], llm: Any = None) -> dict:
    """``soft`` is run.py _soft: a source that fails leaves one warn note and the others still run."""
    from .kegg import frame as kegg
    soft(pw, "KEGG frame", lambda: kegg(pw, f))
    soft(pw, "KEGG module under other names", lambda: by_model_names(pw, f, llm))
    if reactome.site_for(pw) is not None:
        soft(pw, "Reactome frame", lambda: reactome.frame(pw, f))
    if plantcyc.site_for(pw):
        soft(pw, "PlantCyc frame", lambda: plantcyc.frame(pw, f))
    soft(pw, "UniProt pathway lines", lambda: uniprot_path.frame(pw, f))
    pw.run["backbone"] = counts(pw)
    return pw.run["backbone"]
