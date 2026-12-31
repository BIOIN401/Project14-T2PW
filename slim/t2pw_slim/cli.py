"""Command line: config, run, preflight, serve, pwml.

    python -m t2pw_slim config
    python -m t2pw_slim run --pmid 38170905 --pathway "Shikimate" --organism "Arabidopsis thaliana"
    python -m t2pw_slim run --name "Carnitine synthesis" --organism "Homo sapiens"
    python -m t2pw_slim preflight batch.txt   # per row: where the text came from, PDFs to download, wrong-paper warnings
    python -m t2pw_slim serve            # local page on 127.0.0.1:8820
    python -m t2pw_slim pwml runs/<run>  # PWML profile + writer on a finished run
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__, config


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="t2pw_slim", description="Text to pathway, slim version.")
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("--env-file", default="", help="read settings from this file instead of slim/.env")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("config", help="print every setting and where it came from")

    r = sub.add_parser("run", help="run one pathway")
    r.add_argument("--pmid", action="append", default=[], help="PubMed id; repeat or comma-separate")
    r.add_argument("--pdf", action="append", default=[], help="path to a PDF or .txt file. PMID=path (or a file named <pmid>.pdf) ties a PDF to that PMID")
    r.add_argument("--text", action="append", default=[], help="path to a text file to read as pasted text")
    r.add_argument("--name", "--pathway", dest="pathway", default="", help="pathway name")
    r.add_argument("--organism", required=True, help='e.g. "Homo sapiens"')
    r.add_argument("--out", default="", help="run folder (default: SLIM_OUT_DIR/<name>-<time>)")
    r.add_argument("--fresh", action="store_true", help="skip the LLM reply cache")

    q = sub.add_parser("preflight", help="fetch every PMID of a batch file (n|pmid|pathway|organism), no LLM")
    q.add_argument("batch")
    q.add_argument("--out", default="", help="JSON report (default: <batch file>.preflight.json)")

    s = sub.add_parser("serve", help="local web page")
    s.add_argument("--port", type=int, default=8820)

    w = sub.add_parser("pwml", help="apply the PWML profile to a finished run and write pathway.pwml")
    w.add_argument("run_dir")
    return p


def _preflight(settings, batch: Path, out: Path | None) -> int:
    import json

    from .inputs import preflight as P
    from .lookup.net import fetcher
    rows = P.read_batch(batch)
    from .run import species_error
    if bad := [n for n, _p, _w, org in rows if species_error(org)]:  # before any request
        print(f"{species_error('')} Rows without a species: {', '.join(bad)}", file=sys.stderr)
        return 2
    print("CORE: " + ("on" if settings.core_api_key else "skipped (CORE_API_KEY is not set)"))
    rep = P.preflight(fetcher(str(settings.cache_dir), interval=settings.http_interval), settings, rows)
    for r in rep["rows"]:
        if r["full_text"]:
            how = f"full text ({r['text_source']}, {r['words']} words)"
        else:
            how = "abstract only: " + P.REASON_WORDS.get(r["fetch_reason"], "no text") if r["text_source"] else \
                "nothing fetched: " + (r["problems"] or ["no record"])[0]
        print(f"{r['n']:>3} {r['pmid']:>9}  {r['pathway'][:34]:<34} {how}")
        if r["warn"]:
            print(f"      WARNING: {r['warn']}")
    full = sum(r["full_text"] for r in rep["rows"])
    warned = [r["n"] for r in rep["rows"] if r["warn"]]
    print(f"\n{len(rep['rows'])} rows / {len({r['pmid'] for r in rep['rows']})} PMIDs: {full} rows with full text, "
          f"{len(rep['pdfs'])} PMIDs without; "
          f"target warnings on rows {', '.join(warned) or 'none'}")
    if rep["pdfs"]:
        print("\nPDFs to download (save each as the file name shown, then run with --pdf <pmid>=<path>):")
        for p in rep["pdfs"]:
            print(f"  row(s) {p['n']}  PMID {p['pmid']}  save as {p['save_as']}\n    {p['doi_link'] or p['pubmed_link']}"
                  + (f"\n    PMC: {p['pmc_link']}" if p["pmc_link"] else ""))
    path = out or batch.with_name(batch.name + ".preflight.json")
    path.write_text(settings.scrub(json.dumps(rep, indent=2)), encoding="utf-8")
    print(f"\nreport: {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.env_file and not Path(args.env_file).is_file():
        print(f"settings file not found: {args.env_file}", file=sys.stderr)
        return 2
    settings = config.load(Path(args.env_file) if args.env_file else None)
    if args.cmd == "config":
        print(f"t2pw_slim {__version__}  (settings file: {config.SLIM_DIR / '.env'})")
        for line in config.describe(settings):
            print(line)
        return 0
    if args.cmd == "run":
        from .run import Request, run, species_error
        if err := species_error(args.organism):
            print(err, file=sys.stderr)
            return 2
        pmids = [x.strip() for arg in args.pmid for x in arg.split(",") if x.strip()]
        texts = [Path(t).read_text(encoding="utf-8", errors="replace") for t in args.text]
        req = Request(pmids=pmids, pdf_paths=list(args.pdf), texts=texts,
                      pathway_name=args.pathway, organism=args.organism)
        res = run(req, settings, out_dir=Path(args.out) if args.out else None, fresh=args.fresh)
        print(f"{res.status}: {res.message}")
        print(f"run folder: {res.run_dir}")
        return 0 if res.status in ("ok", "abstract_only") else 1  # abstract_only: finished, read an abstract
    if args.cmd == "preflight":
        return _preflight(settings, Path(args.batch), Path(args.out) if args.out else None)
    if args.cmd == "serve":
        from .web.app import serve
        serve(settings, port=args.port)
        return 0
    if args.cmd == "pwml":
        from .pwml.profile import run_profile
        msg = run_profile(Path(args.run_dir))
        print(msg)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
