"""The fixed tools of the search loop (llm/agent.py): thin wrappers over what the run already uses.

pubmed_search  inputs/search.py (Europe PMC and PubMed, a ready query)       -> PMID, year, title, abstract start
read_paper     inputs/pubmed.py fetch (PMC, Europe PMC, free PDFs, CORE)     -> the passages that match a focus
kegg           lookup/kegg.py (find/reaction, link/rn, get/rn)                -> one line per reaction, with its R number
               (a pathway id such as hsa00232 or map00232 lists that map's reactions, job 40)
kegg_map       lookup/kegg.py (list/pathway, find/pathway)                    -> the KEGG pathway ids whose name matches (job 40)
rhea           lookup/sources.py rhea_reactions                               -> one line per record, with its Rhea id
reactome       lookup/reactome.py (human only: Plant Reactome's search is down) -> one line per reaction, with its stId
Every result is trimmed to a few thousand characters. ``Tools.seen`` remembers only what the model was shown after the trim:
``shown`` (PMID -> passages), ``lines`` (id -> the result line) and ``parts`` (id -> the reaction's compound names), which
llm/agent_ground.py checks a step against, and ``organism`` (a KEGG or Rhea id passes when the run's organism has a gene for the
reaction's EC, the KEGG frame's check in lookup/kegg.py; Reactome answers for humans only).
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
from .agent_ground import Seen, term_ids
from .agent_map import find_maps

CAP = 3500        # characters of a list result
PAPER_CAP = 6500  # characters of the passages of one paper
HITS = 8          # papers or reactions listed
PASSAGES = 4      # windows of a paper shown
EC = re.compile(r"\d+\.[\d\-]+\.[\d\-]+\.[\dn\-]+")
EC_PREFIX = re.compile(r"(?i)^\s*(?:ec[\s:]*)?")
PATHWAY_ID = re.compile(r"(?:map|ko|ec|rn|[a-z]{3,4})\d{5}")
MAP_HITS = 20     # reactions listed for one map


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
        self.seen = Seen(organism=self.organism_reason)
        self._org: dict[str, str] = {}
        self._code: list = []               # [KEGG organism code or None], once

    def call(self, name: str, args: dict) -> Out:
        fn = {"pubmed_search": self.pubmed_search, "read_paper": self.read_paper, "kegg": self.kegg, "kegg_map": self.kegg_map,
              "rhea": self.rhea, "reactome": self.reactome}.get(name)
        if fn is None:
            raise ToolError(f"{name!r} is not a tool; use pubmed_search, read_paper, kegg, kegg_map, rhea or reactome")
        out = fn(args if isinstance(args, dict) else {})
        out.text = out.text[:PAPER_CAP if name == "read_paper" else CAP]
        return out

    def _list(self, rows: list[tuple]) -> Out:
        """(id, line, compound names[, (left names, right names)]) -> a result. Only the rows that fit CAP are shown, and only those are remembered."""
        kept, size = [], 0
        for r in rows:
            size += len(r[1]) + 1
            if size > CAP and kept:
                break
            kept.append(r)
        for i, ln, names, *sides in kept:
            self.seen.lines[i], self.seen.parts[i] = ln, names
            if sides:
                self.seen.sides[i] = sides[0]
        return Out("\n".join(r[1] for r in kept) or "(no result)", [r[0] for r in kept])

    def organism_reason(self, ident: str) -> str:
        """'' when the run's organism can have this reaction, else why not (the step stays possible). As the KEGG frame
        (lookup/kegg.py): the organism's KEGG code, and a gene for one of the reaction's EC numbers (link/<code>/ec:...)."""
        if ident in self._org:
            return self._org[ident]
        why = ""
        try:
            if ident.startswith("R-"):  # Reactome: the tool answers for humans only
                pass
            elif not self.pw.organism:
                why = "the run has no organism to check"
            else:
                if not self._code:
                    self._code.append(K.organism_code(self.f, self.pw.organism))
                if self._code[0] is None:
                    why = f"KEGG has no organism code for {self.pw.organism}, so it cannot be checked"
                else:
                    ecs = self._ecs(ident)
                    if not ecs:
                        why = "no EC number is known for it, so the organism's genes cannot be checked"
                    elif not any(K.genes(self.f, self._code[0], ecs).values()):
                        why = f"{self._code[0]} has no gene for EC {' '.join(ecs)}"
        except FetchError as e:
            why = f"the organism check could not be made ({e})"
        self._org[ident] = why
        return why

    def _ecs(self, ident: str) -> list[str]:
        if ident.startswith("RHEA:"):  # the Rhea record's own EC column
            t = self.f.get_text(sources.RHEA, {"query": "rhea:" + ident[5:], "columns": "rhea-id,ec", "format": "tsv"}) or ""
            return list(dict.fromkeys(EC.findall(t)))
        return list(dict.fromkeys(EC.findall(re.sub(r"^.*\| EC ", "", self.seen.lines.get(ident, "")))))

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
        kept, size = [], 0
        for i in best:  # whole passages only: the quote check is per passage, and only what is shown counts
            if kept and size + len(wins[i]) > PAPER_CAP - 300:
                break
            kept.append(wins[i])
            size += len(wins[i])
        best = best[:len(kept)]
        shown = "\n\n".join(kept)
        self.seen.shown.setdefault(pmid, []).extend(kept)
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
            elif EC.fullmatch(EC_PREFIX.sub("", q).strip()):
                ids = re.findall(r"R\d{5}", K._get(self.f, "link/rn/ec:" + EC_PREFIX.sub("", q).strip()))
            elif re.fullmatch(r"[CG]\d{5}", q.upper()):
                ids = re.findall(r"R\d{5}", K._get(self.f, "link/rn/cpd:" + q.upper()))
            elif PATHWAY_ID.fullmatch(q.lower()):  # job 40: a pathway id lists the map's reactions (an organism's map is its reference map)
                ids = re.findall(r"R\d{5}", K._get(self.f, "link/rn/map" + q[-5:]))
            else:
                ids = [ln.split("\t")[0] for ln in K._get(self.f, "find/reaction/" + K._q(q)).splitlines() if "\t" in ln]
            ids = list(dict.fromkeys(ids))[:MAP_HITS if PATHWAY_ID.fullmatch(q.lower()) else HITS]
            text = "\n".join(K._get(self.f, "get/" + "+".join("rn:" + x for x in ids[i:i + K.BATCH])) for i in range(0, len(ids), K.BATCH))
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
                self.seen.cids.update(term_ids(blob.strip()))
                sides = [[re.sub(r"^\d+\s+", "", x.strip()) for x in re.split(r"\s\+\s", h) if x.strip()]
                         for h in (d.get("DEFINITION", "").split("<=>") + ["", ""])[:2]]
                rows.append((rid, f"{rid} | {d.get('NAME', '')} | {d.get('DEFINITION', '')} | EC {d.get('ENZYME', '-')}",
                             [x for h in sides for x in h], (sides[0], sides[1])))
        return self._list(rows)

    def kegg_map(self, a: dict) -> Out:
        """The KEGG pathway ids whose name matches a name, for the run's organism (or args.organism), so the model need not guess ids."""
        q = str(a.get("name") or a.get("q") or a.get("query") or "").strip()
        if not q:
            raise ToolError('args.name is empty; give {"name": "pathway or map name", "organism": "optional species"}')
        org = str(a.get("organism") or "").strip() or self.pw.organism
        try:
            if re.fullmatch(r"[a-z]{3,4}", org):  # the model wrote a KEGG organism code (hsa, ath)
                code = org
            elif org != self.pw.organism:
                code = K.organism_code(self.f, org)
            else:
                if not self._code:
                    self._code.append(K.organism_code(self.f, org) if org else None)
                code = self._code[0]
            rows = find_maps(self.f, code, q)
        except FetchError as e:
            raise ToolError(f"KEGG could not be reached ({e})") from e
        return Out("\n".join(rows) or f"(no KEGG pathway is named like {q!r}. KEGG names a map by its main compound or class and files a cycle inside a larger map, "
                                     "for example the urea cycle is in Arginine biosynthesis; search the compound name)", [r.split(" | ")[0] for r in rows])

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
        return self._list([(h["rhea_id"], f"{h['rhea_id']} | {h['equation']} | {h.get('status') or ''}",
                            [p["name"] for p in (h.get("left") or []) + (h.get("right") or [])] or [h["equation"]],
                            ([p["name"] for p in h.get("left") or []], [p["name"] for p in h.get("right") or []])) for h in hits])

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
                sides = [[R._entity(self.f, base, x) for x in r.get(k) or []] for k in ("input", "output")]
                if not all(x["simple"] for s in sides for x in s):  # a protein or complex is bound or modified: no metabolic step (as the frame)
                    continue
                names = [x["name"] for s in sides for x in s]
                rows.append((e["stId"], f"{e['stId']} | {' + '.join(x['name'] for x in sides[0])} => "
                                        f"{' + '.join(x['name'] for x in sides[1])} | {re.sub('<[^>]+>', '', e.get('name') or '')[:120]}", names,
                             ([x["name"] for x in sides[0]], [x["name"] for x in sides[1]])))
        except FetchError as e:
            raise ToolError(f"Reactome could not be reached ({e})") from e
        return self._list(rows)
