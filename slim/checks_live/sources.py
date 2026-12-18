"""Live check of every full-text source and KEGG. Real calls, no AI, no mocks. Plain script, not pytest.

    PYTHONPATH=<wt>/slim python checks_live/sources.py --env-file <main checkout>/slim/.env [--baseline FILE]

Each source runs on its own, through the package's own functions. The cache is bypassed: every attempt gets a
fresh in-memory fetcher (fetcher(None), nothing read from or written to disk) and an empty temp cache_dir, so a
PDF saved by an earlier attempt or source cannot hide a live failure.
One line per source and paper: text yes/no, chars, right paper. Right paper: PDF text must pass
crossref.title_in_text(PubMed title, text, DOI); XML (Europe PMC, NCBI PMC) is fetched by the paper's own PMCID,
and its text must name the pathway's target molecule (target.names_in). KEGG runs lookup.kegg.frame on a blank
Pathway and prints organism code, module, steps (added + joined) and genes (see kegg_genes).
Baseline (default <settings.cache_dir>/checks_live_baseline.json): ok = text and right paper. The first run writes
it; later runs only ever add or upgrade entries. A source/paper that was ok and is not ok now, after one retry, is a
regression: exit 1. A source with no key (CORE) is skipped, never a failure. Nothing prints a key or the email.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
import tempfile
from pathlib import Path

from t2pw_slim import config
from t2pw_slim.inputs import core, crossref, ncbi, oa_pdf, pubmed
from t2pw_slim.inputs.target import names_in, target_of
from t2pw_slim.lookup import kegg
from t2pw_slim.lookup.http import FetchError
from t2pw_slim.lookup.net import fetcher
from t2pw_slim.model import Pathway

# (pmid, pathway name, what we expect): open PDF, publisher-blocked, Europe PMC full text
PAPERS = [("16415206", "Glycerol metabolism"), ("22303266", "Histidine metabolism"), ("38170905", "Shikimate pathway")]
KEGG_WANT = ("ath", "M00026")


def kegg_genes(d: dict) -> int:
    """Distinct genes the KEGG frame listed: every 'genes for EC x: a, b' in the notes of KEGG evidence (pathway.json dict)."""
    found = set()
    for r in d.get("reactions", []):
        for ev in r.get("evidence", []):
            if ev.get("db") == "KEGG":
                for m in re.finditer(r"genes for EC \S+: ([^;]+)", ev.get("note") or ""):
                    found |= {g.strip() for g in m[1].split(",") if g.strip()}
    return len(found)


def epmc(f, st, p):
    xml = f.get_text(f"{pubmed.EPMC_REST}{p['pmcid']}/fullTextXML") if p["pmcid"] else None
    return pubmed.section_text(xml or ""), "" if p["pmcid"] else "no PMC id", False


def ncbi_pmc(f, st, p):
    xml = f.get_text(ncbi.EUTILS + "efetch.fcgi", ncbi.params(st, {"db": "pmc", "id": p["pmcid"][3:]})) if p["pmcid"] else None
    text = pubmed.section_text(xml) if xml and "<body" in xml else ""
    return text, "publisher blocks XML" if xml and pubmed.PUBLISHER_BLOCK in xml else ("" if p["pmcid"] else "no PMC id"), False


def pdf_source(name):
    def run(f, st, p):  # the package's own find(), narrowed to one lookup by swapping the LOOKUPS list for the call
        keep = oa_pdf.LOOKUPS[:]
        oa_pdf.LOOKUPS[:] = [x for x in keep if x[0] == name]
        try:
            r = oa_pdf.find(f, st, p["doi"])
        finally:
            oa_pdf.LOOKUPS[:] = keep
        return r.text, ("blocked: " if r.blocked else "down: " if r.down else "") + (r.problems[-1] if r.problems else ""), True
    return run


def core_src(f, st, p):
    r = core.find(f, st, p["doi"], p["title"], p["year"], p["abstract"])
    return r.text, "; ".join(r.problems[-1:]), True


def crossref_src(f, st, p):
    r = crossref.find(f, st, p["doi"], p["title"])
    return r.text, ("blocked: " if r.blocked else "") + "; ".join(r.problems[-1:]), True


SOURCES = [("europepmc", epmc), ("ncbi_pmc", ncbi_pmc), ("unpaywall", pdf_source("pdf_unpaywall")),
           ("openalex", pdf_source("pdf_openalex")), ("semanticscholar", pdf_source("pdf_semanticscholar")),
           ("core", core_src), ("crossref", crossref_src)]


def once(settings, fn, p) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        st = dataclasses.replace(settings, cache_dir=Path(tmp))
        try:
            text, note, is_pdf = fn(fetcher(None), st, p)
        except (FetchError, LookupError) as e:
            text, note, is_pdf = "", f"error: {e}", True
    right = None
    if text:
        right = crossref.title_in_text(p["title"], text, p["doi"]) if is_pdf else bool(names_in(text, [target_of(p["pathway"])]))
    return {"text": bool(text), "chars": len(text), "right": right, "ok": bool(text) and right is not False,
            "how": "title" if is_pdf else "target", "note": note}


def kegg_once(settings) -> dict:
    pw = Pathway(name="Histidine metabolism", organism="Arabidopsis thaliana")
    try:
        out = kegg.frame(pw, fetcher(None))
    except FetchError as e:
        return {"ok": False, "line": f"KEGG error: {e}"}
    n, g = out.get("added", 0) + out.get("joined", 0), kegg_genes(pw.to_dict())
    got = (out.get("organism_code"), out.get("id"))
    return {"ok": got == KEGG_WANT and n > 0 and g > 0,
            "line": f"organism={got[0]} module={got[1]} steps={n} genes={g}"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--env-file", default="", help="settings file (the main checkout's slim/.env)")
    ap.add_argument("--baseline", default="", help="baseline JSON (default: <cache_dir>/checks_live_baseline.json)")
    a = ap.parse_args()
    settings = config.load(Path(a.env_file) if a.env_file else None)
    base_path = Path(a.baseline) if a.baseline else Path(settings.cache_dir) / "checks_live_baseline.json"
    base = json.loads(base_path.read_text(encoding="utf-8")) if base_path.is_file() else {}
    new, bad = dict(base), []

    def judge(key, fn):
        res = fn()
        if not res["ok"] and base.get(key, True):  # was ok before, or never seen: one retry for a network blip
            res = fn()
        if res["ok"]:
            new[key] = True
        else:
            new.setdefault(key, False)
            if base.get(key):
                bad.append(key)
        return res

    with tempfile.TemporaryDirectory() as tmp:  # metadata for each paper, live
        meta = {}
        for pmid, pathway in PAPERS:
            f, st = fetcher(None), dataclasses.replace(settings, cache_dir=Path(tmp))
            rec = pubmed.pubmed_record(f, st, pmid)
            pmcid = rec.get("pmcid") or pubmed.idconv(f, st, [pmid]).get(pmid, "")
            meta[pmid] = {**rec, "pmcid": pmcid, "pathway": pathway, "year": rec.get("year")}
            print(f"paper {pmid} {pathway}: pmcid={pmcid or '-'} doi={rec.get('doi') or '-'}")
    for name, fn in SOURCES:
        for pmid, _ in PAPERS:
            if name == "core" and not settings.core_api_key:
                print(f"{name:<16} {pmid}  skipped (CORE_API_KEY not set)")
                continue
            r = judge(f"{name}:{pmid}", lambda: once(settings, fn, meta[pmid]))
            right = "n/a" if r["right"] is None else f"{'yes' if r['right'] else 'no'}({r['how']})"
            was = "" if f"{name}:{pmid}" not in base else ("  was ok" if base[f"{name}:{pmid}"] else "  was no")
            print(settings.scrub(f"{name:<16} {pmid}  text={'yes' if r['text'] else 'no':<3} chars={r['chars']:<7} "
                                 f"right={right:<12}{was}  {"" if r["ok"] else r["note"][:90]}"))
    k = judge("kegg:ath:M00026", lambda: kegg_once(settings))
    print(settings.scrub(f"kegg             histidine/Arabidopsis thaliana  {k['line']}  ok={k['ok']}"))
    base_path.parent.mkdir(parents=True, exist_ok=True)
    base_path.write_text(json.dumps(new, indent=1, sort_keys=True), encoding="utf-8")
    print(f"baseline {'updated' if base else 'written'}: {base_path.name} in {base_path.parent.name}/ "
          f"({sum(new.values())} ok of {len(new)})")
    print("REGRESSIONS: " + (", ".join(bad) if bad else "none"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
