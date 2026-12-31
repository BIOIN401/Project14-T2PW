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

from ..llm.client import LLMError
from ..llm.schema import fill, load_prompt
from ..lookup.http import FetchError
from ..vendor.currency import is_currency
from . import check, ncbi
from .target import adds_search, search_names, target_names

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
    plain: int = 0       # job 412 (inputs/check.py): different database steps its full text touches
    checked: int = 0     # different database steps the model says its best paragraphs state
    accepted: list = field(default_factory=list)  # {rid, paragraph} of each step the model accepted


@dataclass
class SearchResult:
    pmids: list[str]
    reasons: list[str]
    candidates: list[Candidate]
    queries: dict[str, str]
    check: dict = field(default_factory=dict)  # inputs/check.py: what the step check fetched, scored and left out


def _either(organism: str, form: str) -> str:
    """The organism clause of a query. ``organism`` may hold two names, "A|B" (Pathway.organism_names): a paper under either counts."""
    parts = [form.format(o) for o in organism.split("|")]
    return " AND " + (f"({' OR '.join(parts)})" if len(parts) > 1 else parts[0])


def epmc_query(name: str, organism: str) -> str:
    q = f'TITLE_ABS:"{name}"'
    return q + _either(organism, '"{}"') if organism else q


def ncbi_term(name: str, organism: str) -> str:
    q = f'"{name}"[tiab]'
    return q + _either(organism, "{}[Organism]") if organism else q


def epmc_query_any(names: list[str], organism: str) -> str:
    q = "(" + " OR ".join(f'TITLE_ABS:"{n}"' for n in names) + ")"
    return q + _either(organism, '"{}"') if organism else q


def ncbi_term_any(names: list[str], organism: str) -> str:
    q = "(" + " OR ".join(f'"{n}"[tiab]' for n in names) + ")"
    return q + _either(organism, "{}[Organism]") if organism else q


def organism_score(want: str, got: Optional[str]) -> float:
    """1.0 same or contained, 0.5 unknown, 0.0 known mismatch (select.py _organism_score)."""
    first, *typed = (want or "").strip().lower().split("|")  # "A|B": B is the typed name (Pathway.organism_names)
    b = (got or "").strip().lower()
    if not first or not b:
        return 0.5
    same = first in b or b in first or set(first.split()) & set(b.split())
    return 1.0 if same or any(re.search(rf"(?<![a-z]){re.escape(t)}s?(?![a-z])", b) for t in typed) else 0.0  # typed: whole words only


def europepmc(f: Any, name: str, organism: str, query: Optional[str] = None, size: int = PER_SOURCE) -> list[Candidate]:
    d = f.get_json(EUROPEPMC, {"query": query or epmc_query(name, organism), "format": "json",
                               "pageSize": size, "resultType": "core"})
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
        params["search"] = organism.split("|")[0]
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
    system = fill(template, pathway=name, organism=organism.replace("|", " or ") or "any organism")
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


def by_ids(f: Any, pmids: list[str]) -> list[Candidate]:
    """Europe PMC records for PMIDs, 100 to a call (the form job 410 used)."""
    out: list[Candidate] = []
    for i in range(0, len(pmids), 100):
        out += europepmc(f, "", "", "(" + " OR ".join(f"EXT_ID:{p}" for p in pmids[i:i + 100]) + ") AND SRC:MED", 100)
    return out


def select(f: Any, llm: Any, settings: Any, name: str, organism: str, cands: list[Candidate], steps: Optional[list[dict]],
           review_bonus: int = 0) -> tuple[list[Candidate], list[str], dict, list[str]]:
    """Judge the candidates, and with ``steps`` (check.steps_of) add and judge the papers a full-text search by step finds, then
    choose the papers to read. Returns (passed, pmids kept, record for search.json, reasons). Adds papers to ``cands``."""
    reasons: list[str] = []
    hits: dict = {}
    info: dict = {}
    if steps:  # job 412: papers that a full-text search by step finds join the candidates
        hits, fails = check.body_hits(f, steps)
        info["body_search_failed"] = fails
        try:
            cands += [c for c in by_ids(f, [p for p in hits if p not in {x.pmid for x in cands}]) if c.pmid not in {x.pmid for x in cands}]
        except FetchError as e:
            reasons.append(f"Europe PMC could not give the records of the papers the step search found ({e})")
    try:  # one failed call ends the judging, not the search: the papers already answered are kept
        reasons += judge(llm, cands, name, organism) if cands else []
        if steps:  # the papers the cap left out, the best by steps their full text matched, then open access
            more = sorted((c for c in cands if c.states_steps is None and not c.why),
                          key=lambda c: (-len(hits.get(c.pmid, ())), -c.full_text, -len(c.sources)))[:MAX_JUDGED]
            info["extra_judged"] = len(more)
            reasons += judge(llm, more, name, organism)
    except LLMError as e:
        reasons.append(f"the relevance check stopped ({e}); only the papers answered before that are used")
    passed = [c for c in cands if c.states_steps and c.organism_score > 0.0]
    passed.sort(key=lambda c: rank_key(c, review_bonus))
    limit = max(1, int(getattr(settings, "search_papers", 3)))
    pool = passed + [c for c in cands if steps and c.states_steps is None and c.pmid in hits and c.organism_score > 0.0]  # body hits the cap left unjudged
    if steps and pool:
        chosen, rec = check.pick(f, llm, settings, pool, steps, hits, limit)
        info.update(rec, body_hits={p: sorted(v) for p, v in hits.items() if p in {c.pmid for c in passed}})
        keep = [c.pmid for c in chosen]
    else:
        keep = [c.pmid for c in passed[:limit]]
    return passed, keep, info, reasons


def find_papers(f: Any, llm: Any, settings: Any, name: str, organism: str, run_dir: Optional[Path] = None,
                frame: Optional[list[str]] = None, steps: Optional[list[dict]] = None) -> SearchResult:
    """``frame``: names from a database frame (frame_names). They add one query per source, one of them reviews only;
    up to 8 reviews are judged first and a review wins a tie. ``steps``: the frame's database steps (check.steps_of); they
    add a full-text search by step, up to MAX_JUDGED more papers judged, and the choice of the papers to read by what their
    full text says (check.pick)."""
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
    # also search by the target molecule and its ChEBI names (A6); the name search stays first, so it is judged first
    missed: list = []
    target, names = target_names(f, name, missed=missed)
    if missed:  # first, so a short list of reasons shows it
        reasons.insert(0, f"The target's other names could not be checked, ChEBI was not reached: {missed[0]}")
    names = search_names(target, names, MAX_SEARCH_NAMES)
    queries = {"europepmc": epmc_query(name, organism), "pubmed": ncbi_term(name, organism)}
    if adds_search(name, names, any(groups), frame is not None):
        queries["europepmc_target"], queries["pubmed_target"] = epmc_query_any(names, organism), ncbi_term_any(names, organism)
        for label, fn in (("Europe PMC", lambda: europepmc(f, name, organism, queries["europepmc_target"])),
                          ("PubMed", lambda: pubmed(f, settings, name, organism, queries["pubmed_target"])),
                          ("OpenAlex", lambda: openalex(f, names, organism))):
            try:
                groups.append(fn())
            except FetchError as e:
                reasons.append(f"{label} could not be reached for the target search ({e})")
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
    cands = dedupe(groups)
    if frame:  # the judged 30 start with up to REVIEWS_JUDGED reviews; the rest keep their order, so papers are not crowded out
        first = [c for c in cands if c.review][:REVIEWS_JUDGED]
        cands = first + [c for c in cands if c not in first]
    passed, keep, info, more = select(f, llm, settings, name, organism, cands, steps, REVIEW_BONUS if frame else 0)
    reasons += more
    if cands and not passed:
        judged = [c for c in cands if c.states_steps is not None]
        wrong_org = [c for c in cands if c.states_steps and c.organism_score == 0.0]
        reasons.append(f"{len(judged)} papers were checked and none names steps of this pathway in its abstract")
        if wrong_org:
            reasons.append(f"{len(wrong_org)} name steps but study another organism")
        reasons.append("give PubMed ids of papers that describe the steps")
    res = SearchResult(pmids=keep, reasons=reasons, candidates=cands,
                       queries=queries, check=info)
    if run_dir is not None:
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        text = json.dumps({"name": name, "organism": organism, "queries": res.queries, "kept": keep,
                           "kept_reviews": [c.pmid for c in passed if c.pmid in keep and c.review], "check": info,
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
