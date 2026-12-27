"""The paper search of a name-only run, with the databases' steps as a frame (ERRORS.md A9).

The KEGG and Reactome steps for the name (lookup/reactome.py scout) give enzyme and compound names; the search uses
them (inputs/search.py find_papers, frame=). A run with no paper that passed but with database steps goes on, and
says so: the steps are added to the real pathway in run.py stage_extract, after the papers, marked by source.
Only a run with no paper and no database step stops.
"""
from __future__ import annotations

from typing import Any

from ..lookup.reactome import scout
from ..model import Pathway
from .search import find_papers, frame_names


def search_by_name(pw: Pathway, f: Any, llm: Any, settings: Any, name: str, run_dir: Any) -> list[str]:
    """The PMIDs to read. Sets pw.run["frame"] (steps per source, search names, papers kept) when the databases have steps."""
    from ..run import Stop, _soft
    frame = scout(pw, f, _soft)
    names = frame_names(frame) if frame else None
    res = find_papers(f, llm, settings, name, pw.organism_names(), run_dir, names)
    import json  # job 239, TEST ONLY, never merge: the given papers replace what the search returned
    from pathlib import Path
    res.pmids = json.loads((Path(run_dir).parent / "given.json").read_text(encoding="utf-8"))[name]
    if not frame:
        if not res.pmids and settings.agent_calls <= 0:
            raise Stop("The paper search found no paper that describes this pathway. " + "; ".join(res.reasons[:5]))
        if not res.pmids:  # B5: the search loop gets its chance (llm/agent.py)
            pw.note("pathway", "warn", "No paper was found for this pathway (" + "; ".join(res.reasons[:3]) + "), and the "
                    "databases have no steps for it; the search loop looks for papers and reactions itself.")
        return res.pmids
    pw.run["frame"] = {**frame.run["frame"], "search_names": names, "kept": res.pmids}
    if not res.pmids:
        pw.note("pathway", "warn", "No paper was found for this pathway (" + "; ".join(res.reasons[:3]) + "); "
                "its steps come from " + " and ".join(frame.run["frame"]["steps"]) + ".")
    return res.pmids
