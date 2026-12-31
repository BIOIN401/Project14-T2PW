"""One run, start to finish: papers -> LLM steps -> one Pathway -> lookups -> Rhea -> checks -> files.

The run stops early only when it has nothing to work with: no API key, no paper text, every LLM chunk empty,
a name search with no paper that passed, or RAG switched on with its embedding server down.
Lookups, Rhea, checks and the output writers never stop it: a failure there becomes a note, and
summary.json says what failed.
"""
from __future__ import annotations

import datetime as _dt
import re
import time
import traceback
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from .build.merge import merge
from .config import Settings
from .inputs.pdf import tie_pdfs
from .inputs.pubmed import REASON_TEXT
from .model import Paper, Pathway


@dataclass
class Request:
    pmids: list[str] = field(default_factory=list)
    pdf_paths: list[str] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)       # pasted text, one entry per paper
    pathway_name: str = ""
    organism: str = ""


@dataclass
class RunResult:
    status: str             # ok | abstract_only (a paper was read as its abstract only) | incomplete (model refused) | failed
    stage: str
    message: str
    run_dir: Path
    pathway: Optional[Pathway] = None


class Stop(Exception):
    """Raised by a stage that leaves the run nothing to work with."""
NOSTEP = "No step is confirmed: every step is only possible (dashed in the drawing), so the SBML holds no reaction."
MISSING_SPECIES = "The species is missing: give the organism of the pathway (for example its scientific name). No default is used."


def species_error(organism: str) -> str:  # "" when given; blank and spaces are missing
    return "" if (organism or "").strip() else MISSING_SPECIES


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.casefold()).strip("-")[:40] or "run"


def new_run_dir(settings: Settings, req: Request) -> Path:
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    label = req.pathway_name or (req.pmids[0] if req.pmids else "paper")
    d = Path(settings.out_dir) / f"{stamp}-{slug(label)}"
    d.mkdir(parents=True, exist_ok=True)
    return d


class _Timer:
    def __init__(self) -> None:
        self.times: dict[str, float] = {}
        self.stage = "start"

    def run(self, name: str, fn: Callable[[], Any]) -> Any:
        self.stage = name
        t0 = time.monotonic()
        try:
            return fn()
        finally:
            self.times[name] = self.times.get(name, 0.0) + time.monotonic() - t0


def _soft(pw: Pathway, name: str, fn: Callable[[], Any]) -> Any:
    """A stage that must not stop the run: an error becomes one warn note."""
    try:
        return fn()
    except Stop:
        raise
    except Exception as e:  # noqa: BLE001
        pw.note("pathway", "warn", f"The {name} stage failed and was skipped: {type(e).__name__}: {e}")
        pw.run.setdefault("stage_errors", {})[name] = traceback.format_exc(limit=4)
        return None


def _scrub(pw: Pathway, settings: Settings, message: str) -> str:
    """Last guard before files are written: no key, password, email or database login in notes, checks, error
    traces or the message. Errors from libraries can carry them (a URL with the NCBI email, a MySQL host)."""
    def walk(v: Any) -> Any:
        if isinstance(v, str):
            return settings.scrub(v)
        if isinstance(v, dict):
            return {k: walk(x) for k, x in v.items()}
        if isinstance(v, list):
            return [walk(x) for x in v]
        return v
    for n in pw.notes:
        n.text = settings.scrub(n.text)
    for c in pw.checks:
        c.detail = settings.scrub(c.detail)
    pw.run = walk(pw.run)
    return settings.scrub(message)


# ---------------------------------------------------------------- stages

def stage_papers(pw: Pathway, req: Request, settings: Settings, f: Any, llm: Any, run_dir: Path,
                 ) -> list[tuple[str, str, str]]:
    """Returns (paper_id, title, text) for every paper with text. Saves papers/<id>.txt."""
    from .inputs import pubmed
    from .inputs.pdf import read_pdf
    out: list[tuple[str, str, str]] = []
    pmids = [p for p in (pubmed.clean_pmid(x) for x in req.pmids) if p]
    for bad in [x for x in req.pmids if not pubmed.clean_pmid(x)]:
        pw.note("pathway", "warn", f'"{bad}" is not a PubMed id and was skipped.')
    tied, loose, dups = tie_pdfs(req.pdf_paths, pmids)
    for d in dups:
        pw.note("pathway", "warn", d)
    pmids += [k for k in tied if k not in pmids]
    found_by = "user"
    if not pmids and not loose and not req.texts:
        if not req.pathway_name:
            raise Stop("Give PubMed ids, a PDF, pasted text, or a pathway name to search for.")
        from .inputs.name_search import search_by_name  # A9: database frame first; stops only with no paper and no frame
        pmids, found_by = search_by_name(pw, f, llm, settings, req.pathway_name, run_dir), "search"  # B5: no paper and no frame goes to the search loop
    if pmids and not settings.core_api_key:  # once per run, not per paper
        pw.note("pathway", "info", "CORE was skipped: CORE_API_KEY is not set.")
    for pmid in pmids:
        got = pubmed.fetch(f, settings, pmid)
        for p in got.problems:
            pw.note("pathway", "info", f"PMID {pmid}: {p}")
        paper = Paper(id=f"PMID:{pmid}", title=got.title, year=got.year, journal=got.journal or None,
                      authors=got.authors, pmcid=got.pmcid or None, doi=got.doi or None,
                      text_source=got.text_source, chars=len(got.text), found_by=found_by)
        pw.papers.append(paper)
        if pmid in tied:  # the user's PDF replaces the abstract (or any fetched text); metadata stays from PubMed
            pdf = read_pdf(tied[pmid])
            for p in pdf.problems:
                pw.note("pathway", "warn", f"{paper.id} PDF {Path(tied[pmid]).name}: {p}")
            if pdf.text.strip():
                got.text, paper.text_source, paper.chars = pdf.text, "pdf_user", len(pdf.text)
                paper.title = paper.title or pdf.title
            else:
                pw.note("pathway", "warn", f"The PDF given for PMID {pmid} gave no text, so the "
                        f"{'abstract' if got.text else 'paper'} is kept.")
        if paper.text_source == "abstract_only":
            pw.note(paper.id, "warn", "Only the abstract was available, so steps may be missing.")
            if got.text:
                pw.run.setdefault("needs_pdf", {})[pmid] = got.fetch_reason or "no_free_copy"
        if got.text:
            out.append((paper.id, got.title, got.text))
    for path in loose:
        got = read_pdf(path)
        pid = f"PDF:{Path(path).name}"
        for p in got.problems:
            pw.note("pathway", "warn", f"{pid}: {p}")
        pw.papers.append(Paper(id=pid, title=got.title, text_source=got.source, chars=len(got.text), found_by="user"))
        if got.text:
            out.append((pid, got.title, got.text))
    for i, text in enumerate(req.texts, 1):
        pid = f"TEXT:{i}"
        pw.papers.append(Paper(id=pid, title="pasted text", text_source="pasted", chars=len(text), found_by="user"))
        if text.strip():
            out.append((pid, "", text))
    if not out and not pw.run.get("frame") and not (settings.agent_calls and req.pathway_name):  # B5: the search loop may still find papers
        raise Stop("No paper text could be read: " + "; ".join(n.text for n in pw.notes if n.level == "warn")[:400])
    pdir = run_dir / "papers"
    pdir.mkdir(exist_ok=True)
    for pid, title, text in out:
        (pdir / f"{slug(pid)}.txt").write_text((f"# {title}\n\n" if title else "") + text, encoding="utf-8")
    return out


def stage_rag(pw: Pathway, papers: list[tuple[str, str, str]], settings: Settings) -> list[tuple[str, str, str]]:
    from .rag.retrieve import RagError, narrow
    given = {p.id for p in pw.papers if p.found_by == "user"}
    try:
        return narrow(papers, settings, pw.name, whole=given)
    except RagError as e:
        raise Stop(str(e)) from e


def needs_between(pw: Pathway) -> bool:
    """The KEGG skipped-step check is left out only when a whole KEGG frame was used: an abstract-only paper says nothing (job 170)."""
    return not pw.run.get("kegg")


def stage_extract(pw: Pathway, papers, settings: Settings, llm: Any, run_dir: Path, fresh: bool,
                  f: Any = None) -> None:
    from .llm.extract import extract_papers
    res = extract_papers(llm, papers, pw.name, pw.organism, settings.chunk_words, run_dir / "llm", fresh)
    pw.run["chunks"], pw.run["empty_chunks"] = res.chunks, res.empty_chunks
    pw.run["providers"] = sorted(set(res.providers))
    for p in res.problems:
        pw.note("pathway", "warn", p)
    stop = ""
    if res.chunks and res.empty_chunks == res.chunks:
        stop = f"The model returned no steps for any of the {res.chunks} text chunks."
    elif not res.extraction.steps:
        stop = "The model found no pathway steps in the paper text." if papers else "No paper was found, so the model had no text to read."
    blocked = any(p.text_source == "abstract_only" for p in pw.papers) or bool(pw.run.get("frame"))  # A8: one blocked paper is enough; A9: a name-only run with database steps
    rescue = f is not None and settings.agent_calls > 0  # B5: a run with no steps goes to the search loop before it stops
    framed = f is not None  # job 29: every run takes the database backbone (KEGG, Reactome, PlantCyc); the papers confirm or trim it
    open_ev = blocked or (rescue and bool(stop))  # B5: a run with no steps also gets the open-paper evidence step and the search loop
    if stop and not (framed and f is not None):  # a blocked paper gets the KEGG frame first (A7)
        raise Stop(stop)
    for d in res.extraction.dropped:
        pw.note("pathway", "info", f"An LLM step could not be read and was not used: {d}")
    merge(pw, res.extraction)
    if stop and rescue:
        pw.note("pathway", "warn", stop + " The search loop was asked to find steps.")
    if framed and f is not None:
        from .lookup.backbone import backbone
        backbone(pw, f, _soft, llm)
        if stop and not (pw.reactions or pw.transports or rescue):
            raise Stop(stop)
        if stop and (pw.reactions or pw.transports):  # a database rescued an empty extraction: say so, so a full-text paper that gave nothing is not hidden
            dbs = sorted({e.db for r in pw.reactions + pw.transports for e in r.evidence if e.db})
            pw.note("pathway", "warn", ("No paper was read. " if not papers else stop + " ") + f"Every step below comes from {' and '.join(dbs)}.")
    from .llm.second_look import second_look
    _soft(pw, "second look", lambda: second_look(pw, papers, llm, settings.chunk_words, run_dir / "llm", fresh))
    if f is not None:  # the gap search reads other papers; new ones are appended to ``papers``, so the checks see them
        from .llm.gap_papers import fill_gaps
        _soft(pw, "gap search", lambda: fill_gaps(pw, f, llm, settings, run_dir, papers, fresh))
        if open_ev and pw.run.get("kegg"):  # open papers as extra evidence for the KEGG steps
            from .llm.kegg_papers import add_open_evidence
            _soft(pw, "KEGG open papers", lambda: add_open_evidence(pw, f, llm, settings, run_dir, papers))
        if rescue:  # B5: the model asks for searches itself, at most SLIM_AGENT_CALLS tool calls (never run at 0)
            from .llm.agent import run_agent
            _soft(pw, "search loop", lambda: run_agent(pw, f, llm, settings, run_dir, papers, fresh))
        dead = any("LLM call failed" in n.text for n in pw.notes) and not (pw.run.get("agent") or {}).get("steps_proposed")  # the model gave no step and a call failed
        if rescue and stop and not getattr(llm, "refused", "") and (not (pw.reactions or pw.transports) or (dead and not blocked and all(x.status == "possible" for x in pw.reactions + pw.transports))):
            raise Stop("The LLM failed (its calls returned errors) and gave no step" + ("; what is left is only database copies." if pw.reactions or pw.transports else ".") if dead else stop)  # job 49: only possible steps from the model are kept


def write_outputs(pw: Pathway, run_dir: Path) -> list[str]:
    """pathway.json, SBML and drawing; each one alone, so one failure leaves the others."""
    from .out.describe import write_description
    from .out.drawing import draw
    from .out.sbml import write_sbml
    failed = []
    try:
        pw.save(run_dir / "pathway.json")
    except Exception as e:  # noqa: BLE001
        failed.append(f"pathway.json: {e}")
    try:
        for p in write_sbml(pw, run_dir / "pathway.sbml"):
            failed.append(p)
    except Exception as e:  # noqa: BLE001
        failed.append(f"SBML: {type(e).__name__}: {e}")
    try:
        for p in draw(pw, run_dir):
            pw.note("pathway", "warn", f"Drawing: {p}")
    except Exception as e:  # noqa: BLE001
        failed.append(f"drawing: {type(e).__name__}: {e}")
    try:
        write_description(pw, run_dir)  # after draw: its words go around the pictures on pathway.html
    except Exception as e:  # noqa: BLE001
        pw.note("pathway", "warn", f"Description not written: {type(e).__name__}: {e}")  # reading help only: the run still stands
    return failed


# ---------------------------------------------------------------- the run

def run(req: Request, settings: Settings, out_dir: Optional[Path] = None, fresh: bool = False,
        fetcher: Any = None, llm: Any = None) -> RunResult:
    """``fetcher`` and ``llm`` let tests run the whole thing with no network."""
    from .lookup.net import fetcher as make_fetcher
    from .out.report import MISSED, cause, llm_notes, summary, write_all
    from .llm.client import LLM

    run_dir = Path(out_dir) if out_dir else new_run_dir(settings, req)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").unlink(missing_ok=True)  # an old one would make a killed run look finished
    timer = _Timer()
    pw = Pathway(name=req.pathway_name or "", organism=req.organism)
    pw.run.update({"started": _dt.datetime.now().isoformat(timespec="seconds"), "model": settings.model,
                   "settings": settings.public(), "request": {"pmids": req.pmids, "pdfs": [Path(p).name for p in
                   req.pdf_paths], "texts": len(req.texts), "pathway": req.pathway_name}})
    status, message, f = "ok", "finished", fetcher
    try:
        if err := species_error(req.organism):
            raise Stop(err)
        if not settings.openrouter_api_key and llm is None:
            raise Stop("OPENROUTER_API_KEY is not set. Put it in slim/.env (see .env.example).")
        f = fetcher or make_fetcher(str(settings.cache_dir), interval=settings.http_interval)
        llm = llm or LLM(settings)
        from .lookup.organism import resolve  # job 118: from here on pw.organism is the name the databases know
        timer.run("organism", lambda: _soft(pw, "organism", lambda: resolve(pw, f)))
        papers = timer.run("papers", lambda: stage_papers(pw, req, settings, f, llm, run_dir))
        pw.name = pw.name or papers[0][1][:80] or "unnamed pathway"
        if settings.rag and papers:  # A9: a frame-only run has no paper text to narrow
            papers = timer.run("rag", lambda: stage_rag(pw, papers, settings))
        timer.run("extract", lambda: stage_extract(pw, papers, settings, llm, run_dir, fresh, f))
        texts = {pid: text for pid, _t, text in papers}

        def lookups() -> None:
            from .lookup.annotate import annotate
            annotate(pw, f, settings, texts.values())
        timer.run("lookups", lambda: _soft(pw, "lookups", lookups))

        def kegg_check() -> None:  # every run is compared to KEGG, after the compound ids (job 17)
            from .lookup.kegg import connect, frame, look_up_added, say_down
            from .lookup.kegg_split import split
            from .lookup.kegg_promote import promote
            if needs_between(pw):
                old_c, old_p = {c.id for c in pw.compounds}, {p.id for p in pw.proteins}
                if (frame(pw, f, between=True) or {}).get("added"):
                    timer.run("lookups of KEGG steps", lambda: _soft(pw, "lookups of the elements the KEGG check added",
                                                                     lambda: look_up_added(pw, f, texts.values(), old_c, old_p)))
            connect(pw, f, texts.values())  # job 21
            split(pw, f, texts.values())  # job 31: a lumped step A -> C that KEGG writes as A -> B -> C
            promote(pw, f)  # job 33: the gene record of the possible steps, and the spontaneous rule
            say_down(pw, f)  # job 154g: a UniProt outage that came with connect, split or promote is noted once
        timer.run("kegg check", lambda: _soft(pw, "KEGG skipped-step check", kegg_check))
        from .lookup.kegg_hold import hold  # job 36: R00220 never solid, R02287 biosynthetic, whatever put them there
        timer.run("kegg hold", lambda: _soft(pw, "KEGG held reactions", lambda: hold(pw, f)))

        def summaries() -> None:
            from .build.place_infer import infer
            from .build.rejoin import rejoin_and_mark as mark  # job 27: the joins that need ids (C4, C3, C1), then the summaries
            mark(pw)
            infer(pw, guess=False)  # after mark: a summary step neither gets nor gives a place; guesses wait for UniProt
        timer.run("summary", lambda: _soft(pw, "summary steps", summaries))

        def uniprot_place() -> None:  # last of the three place sources: paper, neighbours, then UniProt (F2)
            from .lookup.db_place import fill as place_from_uniprot
            place_from_uniprot(pw, f)
        timer.run("uniprot place", lambda: _soft(pw, "place from UniProt", uniprot_place))
        from .build.place_infer import infer  # its own stage: route-end guesses, spread and transport sides run when UniProt fails too
        from .lookup.reactome import place_from_enzyme

        def place_guess() -> None:  # job 191: the cited record's enzyme last
            infer(pw, guess=True)
            place_from_enzyme(pw, f)
        timer.run("uniprot place", lambda: _soft(pw, "place guess", place_guess))

        def rhea() -> None:
            from .lookup.rhea import fill
            fill(pw, f, llm)
        timer.run("rhea", lambda: _soft(pw, "Rhea", rhea))
        def rhea_enzymes() -> None:  # after the step fill, so a step that already uses a record is seen (job 17)
            from .lookup.rhea_ec import fill_enzymes
            fill_enzymes(pw, f)
        timer.run("rhea enzymes", lambda: _soft(pw, "Rhea enzyme fill", rhea_enzymes))
        from .lookup.quote_org import quote_organism; from .build.orient import one_way  # noqa: E702  job 35: organism of a quote; job 78: mirrors
        timer.run("quote organism", lambda: (_soft(pw, "quote organism", lambda: quote_organism(pw, f, texts)), _soft(pw, "mirrored steps", lambda: one_way(pw))))

        from .build.rejoin import rejoin_late; timer.run("late joins", lambda: _soft(pw, "late joins", lambda: rejoin_late(pw)))  # noqa: E702  job 124
        def checks() -> None:
            from .checks.run import run_checks
            run_checks(pw, f, texts)
        timer.run("checks", lambda: _soft(pw, "checks", checks))
        from .build.scope import dash_unconfirmed, mark; timer.run("scope", lambda: _soft(pw, "scope rule", lambda: mark(pw)))  # noqa: E702  job 88: after every stage that adds or raises a step
        timer.run("scope", lambda: _soft(pw, "database confirmation rule", lambda: dash_unconfirmed(pw)))  # job 126
        from .build.scope import join_neighbours; timer.run("scope", lambda: _soft(pw, "connected steps", lambda: join_neighbours(pw, f) and (uniprot_place(), place_guess())))  # noqa: E702  job 148: last, so the search loop never sees a raised step; the raised ones get a place
        from .build.rejoin import join_repeats; timer.run("late joins", lambda: _soft(pw, "repeated steps", lambda: join_repeats(pw))); from .out.route import choose; timer.run("main route", lambda: _soft(pw, "main route", lambda: choose(pw, llm)))  # noqa: E702  job 187: after the last rule that dashes or raises; job 215: then, on those steps, the main route
        from .lookup.db_place import record; timer.run("uniprot place", lambda: _soft(pw, "recorded places", lambda: record(pw, f)))  # noqa: E702  job 190: last, on the steps as they stay
        from .lookup.enzyme_names import fill as enzyme_names; timer.run("enzyme names", lambda: _soft(pw, "enzyme names", lambda: enzyme_names(pw, f)))  # noqa: E702  job 214: last, nothing matches on these names
        for p in pw.check(): pw.note("pathway", "warn", f"Model problem: {p}")  # noqa: E701
        if (pw.reactions or pw.transports) and all(x.status == "possible" for x in pw.reactions + pw.transports): pw.note("pathway", "warn", NOSTEP)
    except Stop as e:
        status, message = "failed", str(e) + cause(llm)
    except Exception as e:  # noqa: BLE001 - last resort, so summary.json always exists
        status, message = "failed", f"{type(e).__name__}: {e}"
        pw.run["crash"] = traceback.format_exc(limit=8)
    refused, stopped_at = llm_notes(pw, llm), timer.stage
    from .build.scope import dash_unconfirmed; _soft(pw, "database confirmation rule", lambda: dash_unconfirmed(pw))  # noqa: E702  job 135: a crash skips the call above
    from .lookup.quote_org import unreached; missed = unreached(pw, f); missed and pw.note("pathway", "warn", missed)  # noqa: E702  job 136
    _scrub(pw, settings, "")
    if status == "ok" or refused:  # a refused run writes every output from what it has, whatever else happened
        if failed := timer.run("write", lambda: write_outputs(pw, run_dir)):
            status, message, stopped_at = "failed", "; ".join(failed)[:600], "write"
    elif "crash" not in pw.run:
        with suppress(Exception):
            pw.save(run_dir / "pathway.json")
    if refused:
        status, message = "incomplete", f"incomplete: {refused}" + ("" if message == "finished" else f". {message}")
    need = pw.run.get("needs_pdf") or {}
    if status == "ok" and need:
        status = "abstract_only"
        message = "abstract only, needs PDF: " + "; ".join(
            f"PMID {k} ({REASON_TEXT.get(v, v)})" for k, v in need.items())
    if status != "failed" and NOSTEP in [n.text for n in pw.notes]: message += ". " + NOSTEP  # job 49
    if status != "failed": message = "".join(n.text + "; " for n in pw.notes if n.text.startswith(MISSED)) + message  # noqa: E701  job 96
    if missed: message = message.rstrip(".") + ". " + missed  # noqa: E701  a failed run says it too
    stage = "done" if status in ("ok", "abstract_only") else stopped_at
    message = _scrub(pw, settings, message)
    from .out.received import write as write_received; got = _soft(pw, "received.json", lambda: write_received(pw, run_dir, f, settings))  # noqa: E702  job 404: one record of what the run received
    summ = summary(pw, status, stage, message, timer.times,
                   {**({"needs_pdf": [{"pmid": k, "reason": v} for k, v in need.items()]} if need else {}), "received": got or {}})
    for p in write_all(pw, run_dir, summ): pw.note("pathway", "warn", p)  # noqa: E701
    return RunResult(status=status, stage=stage, message=message, run_dir=run_dir, pathway=pw)
