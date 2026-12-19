"""The fixed tools of the search loop (llm/agent.py): thin wrappers over what the run already uses.

pubmed_search  inputs/search.py (Europe PMC and PubMed, a ready query)       -> PMID, year, title, abstract start
read_paper     inputs/pubmed.py fetch (PMC, Europe PMC, free PDFs, CORE)     -> the passages that match a focus
kegg           lookup/kegg.py (find/reaction, link/rn, get/rn)                -> one line per reaction, with its R number
rhea           lookup/sources.py rhea_reactions                               -> one line per record, with its Rhea id
reactome       lookup/reactome.py (human only: Plant Reactome's search is down) -> one line per reaction, with its stId
Every result is trimmed to a few thousand characters. ``Tools`` remembers what each call returned: ``shown`` (PMID -> text
the model saw) and ``lines`` (id -> the result line that held it), which llm/agent_ground.py checks a step against.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ..inputs import pubmed, search as S
from ..lookup import kegg as K, reactome as R, sources
from ..lookup.http import FetchError
from ..model import Pathway
from ..rag.chunk import windows

CAP = 3500        # characters of a list result
PAPER_CAP = 6500  # characters of the passages of one paper
HITS = 8          # papers or reactions listed
PASSAGES = 4      # windows of a paper shown
EC = re.compile(r"\d+\.[\d\-]+\.[\d\-]+\.[\dn\-]+")


class ToolError(Exception):
    """An expected failure with a message the model can read."""


@dataclass
class Out:
    text: str
    ids: list[str] = field(default_factory=list)


def _words(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9\-]{4,}", s.casefold()))


class Tools:
    def __init__(self, pw: Pathway, f: Any, settings: Any):
        self.pw, self.f, self.settings = pw, f, settings
        self.fetched: dict[str, Any] = {}   # PMID -> inputs.pubmed.Fetched with a full text
        self.shown: dict[str, str] = {}     # PMID -> the passages the model saw
        self.lines: dict[str, str] = {}     # id -> the result line

    def call(self, name: str, args: dict) -> Out:
        fn = {"pubmed_search": self.pubmed_search, "read_paper": self.read_paper, "kegg": self.kegg, "rhea": self.rhea,
              "reactome": self.reactome}.get(name)
        if fn is None:
            raise ToolError(f"{name!r} is not a tool; use pubmed_search, read_paper, kegg, rhea or reactome")
        out = fn(args if isinstance(args, dict) else {})
        out.text = out.text[:PAPER_CAP if name == "read_paper" else CAP]
        return out

    def _list(self, rows: list[tuple[str, str]]) -> Out:
        """(id, line) pairs -> a result; the lines are remembered for the grounding check."""
        self.lines.update({i: ln for i, ln in rows})
        return Out("\n".join(ln for _, ln in rows) or "(no result)", [i for i, _ in rows])

    # ---- papers
    def pubmed_search(self, a: dict) -> Out:
        q = str(a.get("query") or "").strip()
        if not q:
            raise ToolError('args.query is empty; give {"query": "words"}')
        groups, errs = [], []
        for label, fn in (("Europe PMC", lambda: S.europepmc(self.f, "", "", q)),
                          ("PubMed", lambda: S.pubmed(self.f, self.settings, "", "", q))):
            try:
                groups.append(fn())
            except FetchError as e:
                errs.append(f"{label}: {e}")
        if errs and not groups:
            raise ToolError("; ".join(errs))
        cands = sorted(S.dedupe(groups), key=lambda c: (-c.full_text, -len(c.sources)))[:HITS]
        ft = {3: "open full text", 2: "in PMC", 1: "PDF", 0: "full text unknown"}
        return Out("\n".join(f"PMID {c.pmid} | {c.year} | {c.title[:150]} | {ft[c.full_text]} | {c.abstract[:220]}" for c in cands)
                   or "(no paper)", [c.pmid for c in cands])

    def read_paper(self, a: dict) -> Out:
        pmid = pubmed.clean_pmid(a.get("pmid"))
        if not pmid:
            raise ToolError('args.pmid is not a PubMed id; give {"pmid": "12345678", "focus": "words"}')
        got = self.fetched.get(pmid) or pubmed.fetch(self.f, self.settings, pmid)
        if not got.text or got.text_source == "abstract_only":
            raise ToolError(f"PMID {pmid} ({got.title[:100]}): only its abstract could be read "
                            f"({got.fetch_reason or 'no full text'}), so no passage can be shown or quoted")
        self.fetched[pmid] = got
        wins = windows(got.text, 300)
        want = _words(str(a.get("focus") or "") or self.pw.name)
        best = sorted(sorted(range(len(wins)), key=lambda i: (-len(want & _words(wins[i])), i))[:PASSAGES])
        shown = "\n\n".join(wins[i] for i in best)[:PAPER_CAP - 300]
        self.shown[pmid] = self.shown.get(pmid, "") + "\n\n" + shown
        return Out(f"PMID {pmid} | {got.title[:150]} | {got.text_source} | passages {', '.join(str(i + 1) for i in best)} of "
                   f"{len(wins)}\n\n{shown}", [pmid])

    # ---- databases
    def kegg(self, a: dict) -> Out:
        q = str(a.get("q") or a.get("query") or "").strip()
        if not q:
            raise ToolError('args.q is empty; give {"q": "name, EC, C or R number"}')
        try:
            if re.fullmatch(r"R\d{5}", q.upper()):
                ids = [q.upper()]
            elif EC.fullmatch(q.removeprefix("EC ").removeprefix("ec:").strip()):
                ids = re.findall(r"R\d{5}", K._get(self.f, "link/rn/ec:" + q.removeprefix("EC ").removeprefix("ec:").strip()))
            elif re.fullmatch(r"[CG]\d{5}", q.upper()):
                ids = re.findall(r"R\d{5}", K._get(self.f, "link/rn/cpd:" + q.upper()))
            else:
                ids = [ln.split("\t")[0] for ln in K._get(self.f, "find/reaction/" + K._q(q)).splitlines() if "\t" in ln]
            ids = list(dict.fromkeys(ids))[:HITS]
            text = K._get(self.f, "get/" + "+".join("rn:" + x for x in ids)) if ids else ""
        except FetchError as e:
            raise ToolError(f"KEGG could not be reached ({e})") from e
        rows = []
        for blob in text.split("\n///"):
            d: dict[str, str] = {}
            for ln in blob.splitlines():
                k, _, v = ln.partition(" ")
                if ln[:1].isalpha() and k in ("ENTRY", "NAME", "DEFINITION", "ENZYME") and k not in d:
                    d[k] = " ".join(v.split())
            if d.get("ENTRY"):
                rid = d["ENTRY"].split()[0]
                rows.append((rid, f"{rid} | {d.get('NAME', '')} | {d.get('DEFINITION', '')} | EC {d.get('ENZYME', '-')}"))
        return self._list(rows)

    def rhea(self, a: dict) -> Out:
        q = str(a.get("q") or a.get("query") or "").strip()
        if not q:
            raise ToolError('args.q is empty; give {"q": "compound name or ec:1.2.3.4"}')
        try:
            hits = sources.rhea_reactions(self.f, q, limit=HITS)
        except FetchError as e:
            raise ToolError(f"Rhea could not be reached ({e})") from e
        if hits is None:
            raise ToolError("Rhea gave no usable answer to this query")
        return self._list([(h["rhea_id"], f"{h['rhea_id']} | {h['equation']} | {h.get('status') or ''}") for h in hits])

    def reactome(self, a: dict) -> Out:
        q = str(a.get("q") or a.get("query") or "").strip()
        if not q:
            raise ToolError('args.q is empty; give {"q": "compound or reaction name"}')
        if R.site_for(self.pw) != "Reactome":
            raise ToolError("Reactome search is available for human pathways only; Plant Reactome's search is down")
        base = R.SITES["Reactome"]
        try:
            d = self.f.get_json(base + "search/query", {"query": q, "types": "Reaction", "species": "Homo sapiens", "cluster": "true"}) or {}
            found = [e for g in d.get("results") or [] for e in g.get("entries") or []][:HITS // 2]
            rows = []
            for e in found:
                r = self.f.get_json(base + "data/query/enhanced/" + e["stId"]) or {}
                ents = [R._entity(self.f, base, x) for k in ("input", "output") for x in r.get(k) or []]
                if not all(x["simple"] for x in ents):  # a protein or complex is bound or modified: no metabolic step (as the frame)
                    continue
                side = lambda k: " + ".join(R._entity(self.f, base, x)["name"] for x in r.get(k) or [])  # noqa: E731
                rows.append((e["stId"], f"{e['stId']} | {side('input')} => {side('output')} | {re.sub('<[^>]+>', '', e.get('name') or '')[:120]}"))
        except FetchError as e:
            raise ToolError(f"Reactome could not be reached ({e})") from e
        return self._list(rows)
