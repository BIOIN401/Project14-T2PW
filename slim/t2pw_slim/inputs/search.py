"""Find papers by pathway name: Europe PMC and PubMed, then one LLM relevance call per title and abstract.

There is no keyword screen. A paper is kept only when the model says its title or abstract names steps of the
pathway; mention-only papers (the demo12b failure) are left out. A search where no paper passes stops the run
with the reasons, instead of extracting from a weak paper.
# Query shape from src/t2pw/rag/acquire.py at 7d6d9dce: build_query 394-410 (TITLE_ABS name AND organism),
#   _ncbi_term 413-425 ([tiab] name AND [Organism]), _fetch_europepmc 462-505, _ncbi_esearch_pmids 508-528,
#   _parse_pubmed_article 531-570, _fetch_ncbi 573-607, _dedupe 790-806.
# Organism scoring from src/t2pw/rag/select.py at 7d6d9dce: _organism_matches 205-213, _organism_score 352-363.
#   The rest of score_candidate (352-432: entity overlap, review penalty) is replaced by the relevance call.
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from ..llm.schema import fill, load_prompt
from ..llm.second_look import _norm
from ..lookup.http import FetchError
from ..vendor.currency import is_currency
from . import ncbi
from .target import search_names, target_names

EUROPEPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
OPENALEX_WORKS = "https://api.openalex.org/works"
PER_SOURCE = 25      # candidates asked of each source
MAX_JUDGED = 30      # relevance calls per search
OPEN_ACCESS_BONUS = 2  # steps: an open-access-subset paper outranks a non-open one that shows up to this many more steps
MAX_SEARCH_NAMES = 6  # the target and its first synonyms, searched in one extra query per source
REVIEW_BONUS = 1     # steps: a review wins a tie, no more (name-only runs)
FRAME_NAMES = 8      # enzyme and compound names of the database frame searched together
REVIEWS_JUDGED = 8   # reviews judged ahead of the other candidates


@dataclass
class Candidate:
    pmid: str
    title: str = ""
    abstract: str = ""
    year: str = ""
    sources: list[str] = field(default_factory=list)
    states_steps: Optional[bool] = None
    steps_seen: int = 0
    organism: Optional[str] = None
    organism_score: float = 0.5
    why: str = ""
    full_text: int = 0   # Europe PMC flags: 3 open access, 2 in PMC, 1 has a PDF, 0 none or unknown
    review: bool = False  # Europe PMC or PubMed lists it as a review
    via_target: bool = False  # found only by the target search, which runs last and fills the keep slots the other papers leave


@dataclass
class SearchResult:
    pmids: list[str]
    reasons: list[str]
    candidates: list[Candidate]
    queries: dict[str, str]


def epmc_query(name: str, organism: str) -> str:
    q = f'TITLE_ABS:"{name}"'
    return f'{q} AND "{organism}"' if organism else q


def ncbi_term(name: str, organism: str) -> str:
    q = f'"{name}"[tiab]'
    return f"{q} AND {organism}[Organism]" if organism else q


def epmc_query_any(names: list[str], organism: str) -> str:
    q = "(" + " OR ".join(f'TITLE_ABS:"{n}"' for n in names) + ")"
    return f'{q} AND "{organism}"' if organism else q


def ncbi_term_any(names: list[str], organism: str) -> str:
    q = "(" + " OR ".join(f'"{n}"[tiab]' for n in names) + ")"
    return f"{q} AND {organism}[Organism]" if organism else q


def organism_score(want: str, got: Optional[str]) -> float:
    """1.0 same or contained, 0.5 unknown, 0.0 known mismatch (select.py _organism_score)."""
    a, b = (want or "").strip().lower(), (got or "").strip().lower()
    if not a or not b:
        return 0.5
    if a == b or a in b or b in a or set(a.split()) & set(b.split()):
        return 1.0
    return 0.0


def europepmc(f: Any, name: str, organism: str, query: Optional[str] = None) -> list[Candidate]:
    d = f.get_json(EUROPEPMC, {"query": query or epmc_query(name, organism), "format": "json",
                               "pageSize": PER_SOURCE, "resultType": "core"})
    out = []
    for it in ((d or {}).get("resultList") or {}).get("result") or []:
        pmid = str(it.get("pmid") or "").strip()
        if pmid.isdigit():
            out.append(Candidate(pmid=pmid, title=str(it.get("title") or "").strip(),
                                 abstract=str(it.get("abstractText") or "").strip(),
                                 year=str(it.get("pubYear") or ""), sources=["europepmc"],
                                 full_text=3 if it.get("isOpenAccess") == "Y" else 2 if it.get("inPMC") == "Y"
                                 else 1 if it.get("hasPDF") == "Y" else 0,
                                 review="Review" in ((it.get("pubTypeList") or {}).get("pubType") or [])))
    return out


def openalex(f: Any, names: list[str], organism: str) -> list[Candidate]:
    """Open-access works with a PMID whose title or abstract has one of ``names`` (ERRORS A6): papers we can read.
    The organism is a plain search term, so it narrows the same way the Europe PMC query does."""
    terms = " OR ".join('"%s"' % n.replace('"', "").replace(",", " ") for n in names if n.strip())
    if not terms:
        return []
    params = {"filter": f"title_and_abstract.search:({terms}),open_access.is_oa:true,has_pmid:true",
              "per-page": PER_SOURCE, "select": "ids,title,publication_year,abstract_inverted_index,type"}
    if organism:
        params["search"] = organism
    return openalex_candidates((f.get_json(OPENALEX_WORKS, params) or {}).get("results") or [])


def openalex_candidates(results: list) -> list[Candidate]:
    """OpenAlex work dicts to candidates. full_text stays 0: an open copy there may be blocked here, so it earns no ranking bonus."""
    out = []
    for w in results:
        pmid = str((w.get("ids") or {}).get("pmid") or "").rstrip("/").rsplit("/", 1)[-1]
        if pmid.isdigit():
            words = {i: t for t, ix in (w.get("abstract_inverted_index") or {}).items() for i in ix}
            out.append(Candidate(pmid=pmid, title=str(w.get("title") or "").strip(), year=str(w.get("publication_year") or ""),
                                 abstract=" ".join(words[i] for i in sorted(words)), sources=["openalex"], full_text=0,
                                 review=w.get("type") == "review"))
    return out


def pubmed(f: Any, settings: Any, name: str, organism: str, term: Optional[str] = None) -> list[Candidate]:
    d = f.get_json(ncbi.EUTILS + "esearch.fcgi",
                   ncbi.params(settings, {"db": "pubmed", "term": term or ncbi_term(name, organism), "retmode": "json",
                                          "retmax": PER_SOURCE}))
    ids = [i for i in ((d or {}).get("esearchresult") or {}).get("idlist") or [] if str(i).isdigit()]
    if not ids:
        return []
    xml = f.get_text(ncbi.EUTILS + "efetch.fcgi", ncbi.params(settings, {"db": "pubmed", "id": ",".join(ids),
                                                                        "retmode": "xml"}))
    try:
        root = ET.fromstring(xml or "<x/>")
    except ET.ParseError:
        return []
    out = []
    for node in root.findall(".//PubmedArticle"):
        pmid = (node.findtext(".//MedlineCitation/PMID") or "").strip()
        if not pmid.isdigit():
            continue
        title = " ".join("".join(e.itertext()).strip() for e in node.findall(".//Article/ArticleTitle")).strip()
        abstract = " ".join("".join(e.itertext()).strip() for e in node.findall(".//Article/Abstract/AbstractText"))
        year = (node.findtext(".//Article/Journal/JournalIssue/PubDate/Year") or "").strip()
        out.append(Candidate(pmid=pmid, title=title, abstract=abstract.strip(), year=year, sources=["pubmed"],
                             review="Review" in [e.text for e in node.findall(".//PublicationType")]))
    return out


def dedupe(groups: list[list[Candidate]]) -> list[Candidate]:
    by: dict[str, Candidate] = {}
    for g in groups:
        for c in g:
            if c.pmid in by:
                old = by[c.pmid]
                old.sources = sorted(set(old.sources + c.sources))
                old.abstract = old.abstract or c.abstract
                old.full_text = max(old.full_text, c.full_text)
                old.review = old.review or c.review
            else:
                by[c.pmid] = c
    return list(by.values())


def judge(llm: Any, cands: list[Candidate], name: str, organism: str) -> list[str]:
    version, template = load_prompt("relevance")
    system = fill(template, pathway=name, organism=organism or "any organism")
    problems = []
    for c in cands[:MAX_JUDGED]:
        if not c.abstract:
            c.why = "no abstract to judge"
            c.states_steps = False
            continue
        rep = llm.ask_json(system, f"Title: {c.title}\n\nAbstract: {c.abstract[:6000]}", f"{version}:{c.pmid}",
                           require="states_steps")
        data = rep.data if isinstance(rep.data, dict) else None
        if data is None:
            problems.append(f"PMID {c.pmid}: the relevance reply could not be read")
            c.states_steps, c.why = None, "no readable reply"
            continue
        c.states_steps = data.get("states_steps") is True
        try:
            c.steps_seen = int(data.get("steps_seen") or 0)
        except (TypeError, ValueError):
            c.steps_seen = 0
        c.organism = data.get("organism") or None
        c.organism_score = organism_score(organism, c.organism)
        c.why = str(data.get("why") or "")[:300]
    return problems


def rank_key(c: Candidate, review_bonus: int = 0) -> tuple:
    """Organism first; then steps seen plus a bonus for the open-access subset (the readable one; "in PMC" is not
    enough, the publisher can block it) and one for a review when asked; then the flags, sources and PMID."""
    return (-c.organism_score, -(c.steps_seen + OPEN_ACCESS_BONUS * (c.full_text == 3) + review_bonus * c.review),
            -c.full_text, -len(c.sources), c.pmid)


def frame_names(pw: Any) -> list[str]:
    """Names for the search from a database frame. A map or module lists hub molecules (pyruvate, glutamate) that name
    no pathway, so the compounds that share a word with the pathway name come first ("taurine" in "hypotaurine"), then
    the enzymes (EC numbers and names with digits are no use in a title); other compounds only when none of those exist
    (a query of hubs finds every metabolism paper). No water or ATP."""
    ok = lambda n: n and not re.search(r"\d|\"|^EC ", n) and not is_currency(n)  # noqa: E731
    words = [w for w in re.findall(r"[a-z]{5,}", pw.name.casefold()) if w not in ("metabolism", "pathway", "biosynthesis", "degradation")]
    comps = [c.name for c in pw.compounds if not c.side and ok(c.name)]
    near = {c.id for c in pw.compounds if any(w in c.name.casefold() for w in words)}  # enzymes of steps that touch them first
    rxs = sorted(pw.reactions, key=lambda r: not near & {p.ref for p in r.inputs + r.outputs})
    enz = list(dict.fromkeys(p.name for r in rxs for e in r.enzymes if (p := pw.protein(e)) and ok(p.name)))
    names = list(dict.fromkeys([n for n in comps if any(w in n.casefold() for w in words)] + enz))
    return (names or comps)[:FRAME_NAMES]


def find_papers(f: Any, llm: Any, settings: Any, name: str, organism: str, run_dir: Optional[Path] = None,
                frame: Optional[list[str]] = None) -> SearchResult:
    """``frame``: names from a database frame (frame_names). They add one query per source, one of them reviews only;
    up to 8 reviews are judged first and a review wins a tie."""
    reasons: list[str] = []
    groups = []
    for label, fn in (("Europe PMC", lambda: europepmc(f, name, organism)),
                      ("PubMed", lambda: pubmed(f, settings, name, organism)),
                      ("OpenAlex", lambda: openalex(f, [name], organism))):  # adds readable papers; the two above stay first
        try:
            got = fn()
            groups.append(got)
            if not got:
                reasons.append(f"{label} returned no paper with the name in its title or abstract")
        except FetchError as e:
            reasons.append(f"{label} could not be reached ({e})")
    queries = {"europepmc": epmc_query(name, organism), "pubmed": ncbi_term(name, organism)}
    if frame:
        mine: list = []
        queries["europepmc_frame"], queries["pubmed_frame"] = epmc_query_any(frame, organism), ncbi_term_any(frame, organism)
        for label, fn in (("Europe PMC", lambda: europepmc(f, name, organism, queries["europepmc_frame"] + ' AND PUB_TYPE:"Review"')),
                          ("PubMed", lambda: pubmed(f, settings, name, organism, queries["pubmed_frame"] + " AND review[pt]")),
                          ("Europe PMC", lambda: europepmc(f, name, organism, queries["europepmc_frame"])),
                          ("PubMed", lambda: pubmed(f, settings, name, organism, queries["pubmed_frame"]))):
            try:
                mine.append(fn())
            except FetchError as e:
                reasons.append(f"{label} could not be reached for the frame search ({e})")
        groups += mine  # after the name searches: their papers are judged first
    # a fallback search by the target molecule: the bare name (the phrase "X biosynthesis" misses papers that say "X") and its
    # ChEBI names (A6). Its papers come last, so they never push a name or frame paper out of the judged 30, and they fill
    # keep slots only when no other paper passed
    try:
        target, names = target_names(f, name)
    except FetchError:
        target, names = "", []
    names = search_names(target, names, MAX_SEARCH_NAMES) or ([target] if target else [])
    tgroups: list = []
    if names and not (names == [target] and _norm(target) == _norm(name)):  # the name alone, as a phrase, is the name search again
        queries["europepmc_target"], queries["pubmed_target"] = epmc_query_any(names, organism), ncbi_term_any(names, organism)
        for label, fn in (("Europe PMC", lambda: europepmc(f, name, organism, queries["europepmc_target"])),
                          ("PubMed", lambda: pubmed(f, settings, name, organism, queries["pubmed_target"])),
                          ("OpenAlex", lambda: openalex(f, names, organism))):
            try:
                tgroups.append(fn())
            except FetchError as e:
                reasons.append(f"{label} could not be reached for the target search ({e})")
    cands = dedupe(groups)
    if frame:  # the judged 30 start with up to REVIEWS_JUDGED reviews; the rest keep their order, so papers are not crowded out
        first = [c for c in cands if c.review][:REVIEWS_JUDGED]
        cands = first + [c for c in cands if c not in first]
    problems = judge(llm, cands, name, organism) if cands else []
    slots = max(1, int(getattr(settings, "search_papers", 3)))
    passed = [c for c in cands if c.states_steps and c.organism_score > 0.0]
    passed.sort(key=lambda c: rank_key(c, REVIEW_BONUS if frame else 0))
    if len(passed) < slots:  # name and frame papers fill the keep slots first; the target search's papers get the ones left
        seen = {c.pmid for c in cands}
        extra = [c for c in dedupe(tgroups) if c.pmid not in seen]
        for c in extra:
            c.via_target = True
        problems += judge(llm, extra, name, organism) if extra else []
        cands += extra
        passed += sorted((c for c in extra if c.states_steps and c.organism_score > 0.0), key=rank_key)
    reasons = list(dict.fromkeys(reasons + problems))  # a reason repeated by every failed call is said once
    keep = [c.pmid for c in passed[:slots]]
    if cands and not passed:
        judged = [c for c in cands if c.states_steps is not None]
        wrong_org = [c for c in cands if c.states_steps and c.organism_score == 0.0]
        reasons.append(f"{len(judged)} papers were checked and none names steps of this pathway in its abstract")
        if wrong_org:
            reasons.append(f"{len(wrong_org)} name steps but study another organism")
        reasons.append("give PubMed ids of papers that describe the steps")
    res = SearchResult(pmids=keep, reasons=reasons, candidates=cands,
                       queries=queries)
    if run_dir is not None:
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        text = json.dumps({"name": name, "organism": organism, "queries": res.queries, "kept": keep,
                           "kept_reviews": [c.pmid for c in passed if c.pmid in keep and c.review],
                           "reasons": reasons, "candidates": [asdict(c) for c in cands]}, indent=2)
        scrub = getattr(settings, "scrub", None)  # written before the run's last guard, so it is cleaned here
        (Path(run_dir) / "search.json").write_text(scrub(text) if scrub else text, encoding="utf-8")
    return res


def search_free(f: Any, llm: Any, settings: Any, label: str, organism: str, epmc_q: str, ncbi_t: str,
                skip: set[str], judge_cap: int) -> tuple[list[Candidate], list[str]]:
    """A search by a ready-made query (the gap search, llm/gap_papers.py) instead of a pathway name. Papers in ``skip``
    are dropped, the best ``judge_cap`` (full text first) get the relevance call, and the ones that pass come back
    best first with the reasons for anything that failed. ``organism`` "" accepts any species."""
    reasons: list[str] = []
    groups = []
    for what, fn in (("Europe PMC", lambda: europepmc(f, "", organism, epmc_q)),
                     ("PubMed", lambda: pubmed(f, settings, "", organism, ncbi_t))):
        try:
            groups.append(fn())
        except FetchError as e:
            reasons.append(f"{what} could not be reached ({e})")
    cands = [c for c in dedupe(groups) if c.pmid not in skip]
    cands.sort(key=lambda c: (-c.full_text, -len(c.sources)))
    cands = cands[:judge_cap]
    reasons += judge(llm, cands, label, organism)
    passed = [c for c in cands if c.states_steps and c.organism_score > 0.0]
    passed.sort(key=lambda c: (c.full_text != 3, rank_key(c)))  # open papers first: the fetch caps go to readable ones
    return passed, reasons
