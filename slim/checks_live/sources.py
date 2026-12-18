"""Live check of every full-text source and KEGG. Real calls, no AI, no mocks. Plain script, not pytest.

    PYTHONPATH=<wt>/slim python checks_live/sources.py --env-file <main checkout>/slim/.env --baseline FILE [--init]

Rows per paper: "fetch" is pubmed.fetch, the chain the pipeline really runs (prints text_source and fetch_reason);
the others run one source each, as diagnostics. europepmc goes through pubmed.full_text (it tries Europe PMC first, so
it counts only when full_text's source is europepmc_fulltext). full_text cannot isolate NCBI PMC (it is only reached
when Europe PMC fails), so ncbi_pmc keeps its own efetch call. The PDF sources call oa_pdf.find with LOOKUPS narrowed
to one entry for the call; core and crossref call their own find.
Cache bypass: every attempt gets a fresh in-memory fetcher (fetcher(None)) and an empty temp cache_dir, so nothing
saved by an earlier attempt or source hides a live failure.
Right paper: XML text must come from XML whose <article-id pub-id-type="pmid"> is the PMID asked for (the XML is read
off the fetcher with a small recorder, not fetched again). PDF text must contain the paper's DOI (find() already
checks the title, so this is the independent signal). A fetch row served by a PDF source gets the DOI check, one served
by XML the PMID check.
Baseline: --baseline FILE is required. A missing file is refused (exit 3) unless --init is given; --init refuses an
existing file. ok = text and right paper. Later runs only add or upgrade entries. An ok entry that is not ok now,
after one retry 3 s later, is a regression (exit 1); the REGRESSIONS line says "down" when the failure was a 5xx, 429
or network error. Metadata (title, DOI, PMCID) that cannot be had after one retry: "could not check", exit 2, no
row is judged. A source with no key (CORE) is skipped. Nothing prints a key or the email.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
import tempfile
import time
from pathlib import Path

from t2pw_slim import config
from t2pw_slim.inputs import core, crossref, ncbi, oa_pdf, pubmed
from t2pw_slim.lookup import kegg
from t2pw_slim.lookup.http import FetchError
from t2pw_slim.lookup.net import fetcher
from t2pw_slim.model import Pathway

# (pmid, label): an open PDF paper, a publisher-blocked paper, a paper Europe PMC serves in full
PAPERS = [("16415206", "glycerol"), ("22303266", "histidine"), ("38170905", "shikimate")]
KEGG_WANT = ("ath", "M00026")
PAUSE = 3  # seconds before the one retry


def kegg_genes(d: dict) -> int:
    """Distinct genes the KEGG frame listed: every 'genes for EC x: a, b' in the notes of KEGG evidence (pathway.json dict)."""
    found = set()
    for r in d.get("reactions", []):
        for ev in r.get("evidence", []):
            if ev.get("db") == "KEGG":
                for m in re.finditer(r"genes for EC \S+: ([^;]+)", ev.get("note") or ""):
                    found |= {g.strip() for g in m[1].split(",") if g.strip()}
    return len(found)


def is_down(e: Exception) -> bool:
    return isinstance(e, FetchError) and (e.status in (429, -1) or e.status >= 500)


class Tap:
    """The fetcher, plus a list of every text reply (the XML) so the right-paper check can read it."""

    def __init__(self, f):
        self.f, self.texts = f, []

    def get_text(self, url, params=None):
        v = self.f.get_text(url, params)
        self.texts.append(v or "")
        return v

    def __getattr__(self, name):
        return getattr(self.f, name)


def pmid_in(xml_list, pmid) -> bool:
    """True when some XML with a <body> names this PMID in its <article-id pub-id-type="pmid">."""
    return any(re.search(r'<article-id[^>]*pub-id-type="pmid"[^>]*>\s*' + pmid + r"\s*<", x or "") for x in xml_list if "<body" in (x or ""))


def fetch_row(f, st, p):
    got = pubmed.fetch(f, st, p["pmid"])
    full = got.text_source not in ("", "abstract_only")
    return {"text": got.text if full else "", "pdf": got.text_source.startswith("pdf_"), "down": got.fetch_reason == "server_down",
            "info": f"src={got.text_source or '-'} reason={got.fetch_reason or '-'}", "note": "; ".join(got.problems[-1:])}


def epmc_row(f, st, p):
    text, source, probs, why = pubmed.full_text(f, st, p["pmcid"])
    ok = source == "europepmc_fulltext"
    return {"text": text if ok else "", "pdf": False, "down": bool(probs) and not ok and "failed for" in probs[0],
            "note": probs[0] if probs else ""}


def ncbi_row(f, st, p):  # diagnostic copy of full_text's NCBI half, because full_text cannot isolate it
    xml = f.get_text(ncbi.EUTILS + "efetch.fcgi", ncbi.params(st, {"db": "pmc", "id": p["pmcid"][3:]})) or ""
    return {"text": pubmed.section_text(xml) if "<body" in xml else "", "pdf": False, "down": False,
            "note": "publisher blocks XML" if pubmed.PUBLISHER_BLOCK in xml else ""}


def pdf_row(name):
    def run(f, st, p):
        keep = oa_pdf.LOOKUPS[:]
        oa_pdf.LOOKUPS[:] = [x for x in keep if x[0] == name]
        try:
            r = oa_pdf.find(f, st, p["doi"], p["title"])
        finally:
            oa_pdf.LOOKUPS[:] = keep
        return {"text": r.text, "pdf": True, "down": r.down, "note": ("blocked: " if r.blocked else "") + "; ".join(r.problems[-1:])}
    return run


def core_row(f, st, p):
    r = core.find(f, st, p["doi"], p["title"], p["year"], p["abstract"])
    return {"text": r.text, "pdf": True, "down": r.down, "note": "; ".join(r.problems[-1:])}


def crossref_row(f, st, p):
    r = crossref.find(f, st, p["doi"], p["title"])
    return {"text": r.text, "pdf": True, "down": r.down, "note": ("blocked: " if r.blocked else "") + "; ".join(r.problems[-1:])}


SOURCES = [("fetch", fetch_row), ("europepmc", epmc_row), ("ncbi_pmc", ncbi_row), ("unpaywall", pdf_row("pdf_unpaywall")),
           ("openalex", pdf_row("pdf_openalex")), ("semanticscholar", pdf_row("pdf_semanticscholar")),
           ("core", core_row), ("crossref", crossref_row)]


def once(settings, fn, p) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        st, tap = dataclasses.replace(settings, cache_dir=Path(tmp)), Tap(fetcher(None))
        try:
            r = fn(tap, st, p)
        except Exception as e:  # noqa: BLE001 - a package crash is a failed row with its error type, not a lost run
            r = {"text": "", "pdf": False, "down": is_down(e), "note": f"{type(e).__name__}: {e}"}
    right = None
    if r["text"]:
        right = p["doi"].casefold() in r["text"].casefold() if r["pdf"] else pmid_in(tap.texts, p["pmid"])
    return {**r, "chars": len(r["text"]), "right": right, "how": "doi" if r["pdf"] else "pmid", "info": r.get("info", ""),
            "ok": bool(r["text"]) and right is True}


def kegg_once(settings) -> dict:
    pw = Pathway(name="Histidine metabolism", organism="Arabidopsis thaliana")
    try:
        out = kegg.frame(pw, fetcher(None))
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "down": is_down(e), "line": f"KEGG error: {type(e).__name__}: {e}"}
    n, g = out.get("added", 0) + out.get("joined", 0), kegg_genes(pw.to_dict())
    got = (out.get("organism_code"), out.get("id"))
    return {"ok": got == KEGG_WANT and n > 0 and g > 0, "down": not out,
            "line": f"organism={got[0]} module={got[1]} steps={n} genes={g}"}


def metadata(settings, pmid):
    """Title, DOI and PMCID of a paper, or None. One retry after a pause. All three papers have a PMC copy, so a
    missing PMCID means a failed lookup, not a fact."""
    for i in range(2):
        try:
            f = fetcher(None)
            rec = pubmed.pubmed_record(f, settings, pmid)
            pmcid = rec.get("pmcid") or pubmed.idconv(f, settings, [pmid]).get(pmid, "")
            if rec.get("title") and rec.get("doi") and pmcid:
                return {**rec, "pmcid": pmcid, "pmid": pmid}
        except Exception:  # noqa: BLE001
            pass
        if i == 0:
            time.sleep(PAUSE)
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--env-file", default="", help="settings file (the main checkout's slim/.env)")
    ap.add_argument("--baseline", required=True, help="baseline JSON, outside the checkout")
    ap.add_argument("--init", action="store_true", help="create the baseline (refused if it exists)")
    a = ap.parse_args()
    settings = config.load(Path(a.env_file) if a.env_file else None)
    path = Path(a.baseline)
    if a.init == path.is_file():
        print(f"baseline {'already exists' if a.init else 'is missing (use --init once)'}: {path}", file=sys.stderr)
        return 3
    base = {} if a.init else json.loads(path.read_text(encoding="utf-8"))
    meta = {}
    for pmid, label in PAPERS:
        meta[pmid] = metadata(settings, pmid)
        print(f"paper {pmid} {label}: " + ("could not check" if not meta[pmid] else
              f"pmcid={meta[pmid]['pmcid']} doi={meta[pmid]['doi']}"))
    if not all(meta.values()):
        print("could not check: " + ", ".join(k for k, v in meta.items() if not v) + " (metadata failed twice); nothing judged")
        return 2
    new, bad = dict(base), []

    def judge(key, fn):
        res = fn()
        if not res["ok"] and base.get(key, True):  # was ok before, or never seen: one retry for a blip
            time.sleep(PAUSE)
            res = fn()
        if res["ok"]:
            new[key] = True
        else:
            new.setdefault(key, False)
            if base.get(key):
                bad.append(key + (" (down)" if res.get("down") else ""))
        return res

    for name, fn in SOURCES:
        for pmid, _ in PAPERS:
            if name == "core" and not settings.core_api_key:
                print(f"{name:<16} {pmid}  skipped (CORE_API_KEY not set)")
                continue
            key = f"{name}:{pmid}"
            r = judge(key, lambda: once(settings, fn, meta[pmid]))
            right = "n/a" if r["right"] is None else f"{'yes' if r['right'] else 'no'}({r['how']})"
            was = "" if key not in base else ("was ok" if base[key] else "was no")
            tail = r["info"] + ("" if r["ok"] else (" DOWN " if r["down"] else " ") + r["note"][:90])
            print(settings.scrub(f"{name:<16} {pmid}  text={'yes' if r['text'] else 'no':<3} chars={r['chars']:<7} "
                                 f"right={right:<10} {was:<7} {tail}"))
    k = judge("kegg:ath:M00026", lambda: kegg_once(settings))
    print(settings.scrub(f"kegg             histidine/Arabidopsis thaliana  {k['line']}  ok={k['ok']}"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(new, indent=1, sort_keys=True), encoding="utf-8")
    print(f"baseline {'written' if a.init else 'updated'}: {path} ({sum(new.values())} ok of {len(new)})")
    print("REGRESSIONS: " + (", ".join(bad) if bad else "none"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
