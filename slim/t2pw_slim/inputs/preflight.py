"""Pre-flight for a batch: fetch every PMID, say where the text came from, list the PDFs to download, and warn when
the text never names the target molecule (ERRORS.md A5). No LLM call. Returns plain data; cli.py prints it."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..lookup.http import FetchError
from . import pubmed
from .target import names_in, target_names

REASON_WORDS = {"publisher_blocks": "the publisher blocks programs from downloading it",
                "no_free_copy": "no free copy exists",
                "server_down": "a server did not answer (run again before downloading)"}


@dataclass
class Row:
    n: str
    pmid: str
    pathway: str
    organism: str
    text_source: str = ""          # as in pubmed.Fetched; "" = nothing could be fetched
    fetch_reason: str = ""
    words: int = 0
    doi: str = ""
    pmcid: str = ""
    target: str = ""
    names_checked: list[str] = field(default_factory=list)
    target_named: list[str] = field(default_factory=list)
    warn: str = ""                 # set when the text never names the target or a synonym
    problems: list[str] = field(default_factory=list)

    @property
    def full_text(self) -> bool:
        return bool(self.text_source) and self.text_source != "abstract_only"


def read_batch(path: Path) -> list[tuple[str, str, str, str]]:
    """Lines n|pmid|pathway name|organism; blank lines and # lines are skipped."""
    rows = []
    for raw in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if raw.strip() and not raw.lstrip().startswith("#"):
            p = [x.strip() for x in raw.split("|")] + ["", "", "", ""]
            rows.append((p[0], p[1], p[2], p[3]))
    return rows


def check_row(f: Any, settings: Any, n: str, pmid: str, pathway: str, organism: str) -> Row:
    row = Row(n=n, pmid=pmid, pathway=pathway, organism=organism)
    clean = pubmed.clean_pmid(pmid)
    if not clean:
        row.problems.append(f'"{pmid}" is not a PubMed id')
        return row
    got = pubmed.fetch(f, settings, clean)
    row.text_source, row.fetch_reason, row.words = got.text_source, got.fetch_reason, len(got.text.split())
    row.doi, row.pmcid, row.problems = got.doi, got.pmcid, list(got.problems)
    if not got.text:
        row.fetch_reason = row.fetch_reason or "server_down"
        return row
    row.target, row.names_checked = target_names(f, pathway)
    row.target_named = names_in(got.text, row.names_checked)
    if row.names_checked and not row.target_named:
        what = "full text" if row.full_text else "abstract"
        weak = "" if row.full_text else " (only the abstract was read, so this is a weak sign)"
        row.warn = (f'the {what} never names "{row.target}" or any of {len(row.names_checked)} known names; '
                    f"wrong paper?{weak}")
    return row


def preflight(f: Any, settings: Any, batch: list[tuple[str, str, str, str]]) -> dict:
    rows = []
    for n, pmid, pathway, organism in batch:
        try:
            rows.append(check_row(f, settings, n, pmid, pathway, organism))
        except FetchError as e:  # the fetcher itself failed outside pubmed.fetch's own handling
            r = Row(n=n, pmid=pmid, pathway=pathway, organism=organism, fetch_reason="server_down")
            r.problems.append(str(e))
            rows.append(r)
    need = {r.pmid: r for r in rows if not r.full_text and pubmed.clean_pmid(r.pmid)}  # one PDF per PMID, even for two rows
    pdfs = [{"n": ", ".join(x.n for x in rows if x.pmid == r.pmid), "pmid": r.pmid,
             "doi_link": f"https://doi.org/{r.doi}" if r.doi else "",
             "pmc_link": f"https://pmc.ncbi.nlm.nih.gov/articles/{r.pmcid}/" if r.pmcid else "",
             "pubmed_link": f"https://pubmed.ncbi.nlm.nih.gov/{r.pmid}/", "save_as": f"{r.pmid}.pdf",
             "reason": r.fetch_reason} for r in need.values()]
    return {"rows": [asdict(r) | {"full_text": r.full_text} for r in rows], "pdfs": pdfs}
