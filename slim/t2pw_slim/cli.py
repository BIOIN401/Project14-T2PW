"""Command line: config, run, serve, pwml.

    python -m t2pw_slim config
    python -m t2pw_slim run --pmid 38170905 --pathway "Shikimate" --organism "Arabidopsis thaliana"
    python -m t2pw_slim run --name "Carnitine synthesis" --organism "Homo sapiens"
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
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("config", help="print every setting and where it came from")

    r = sub.add_parser("run", help="run one pathway")
    r.add_argument("--pmid", action="append", default=[], help="PubMed id; repeat or comma-separate")
    r.add_argument("--pdf", action="append", default=[], help="path to a PDF or .txt file")
    r.add_argument("--text", action="append", default=[], help="path to a text file to read as pasted text")
    r.add_argument("--name", "--pathway", dest="pathway", default="", help="pathway name")
    r.add_argument("--organism", required=True, help='e.g. "Homo sapiens"')
    r.add_argument("--out", default="", help="run folder (default: SLIM_OUT_DIR/<name>-<time>)")
    r.add_argument("--fresh", action="store_true", help="skip the LLM reply cache")

    s = sub.add_parser("serve", help="local web page")
    s.add_argument("--port", type=int, default=8820)

    w = sub.add_parser("pwml", help="apply the PWML profile to a finished run and write pathway.pwml")
    w.add_argument("run_dir")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    settings = config.load()
    if args.cmd == "config":
        print(f"t2pw_slim {__version__}  (settings file: {config.SLIM_DIR / '.env'})")
        for line in config.describe(settings):
            print(line)
        return 0
    if args.cmd == "run":
        from .run import Request, run
        pmids = [x.strip() for arg in args.pmid for x in arg.split(",") if x.strip()]
        texts = [Path(t).read_text(encoding="utf-8", errors="replace") for t in args.text]
        req = Request(pmids=pmids, pdf_paths=list(args.pdf), texts=texts,
                      pathway_name=args.pathway, organism=args.organism)
        res = run(req, settings, out_dir=Path(args.out) if args.out else None, fresh=args.fresh)
        print(f"{res.status}: {res.message}")
        print(f"run folder: {res.run_dir}")
        return 0 if res.status == "ok" else 1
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
