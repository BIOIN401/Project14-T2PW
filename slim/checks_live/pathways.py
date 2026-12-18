"""Full-pipeline live check: papers -> LLM -> pathway.json. Makes real OpenRouter calls (credit). Plain script.

    PYTHONPATH=<wt>/slim python checks_live/pathways.py --env-file <main checkout>/slim/.env [--csv FILE] [--keys a,b]

Entry point: t2pw_slim.run.run(Request(...), settings), the same call `python -m t2pw_slim run` makes. No pipeline
logic is copied here. Rows come from a CSV with the columns of tests/set/set.csv (key,name,organism,pmid,pathbank);
a key with no pmid (or not in the file) stops the script before any run, exit 2. Default rows (tests/set/set.csv): shikimate, caffeine, spermidine, aba. Why: each has
a PMID and a PathBank gold id (so score() can use them later), they split human and Arabidopsis, and shikimate's
paper is the one Europe PMC serves in full. Catecholamine and heme have no gold id; carotenoid is left for a later set.

One line per row, every count read from the run's pathway.json (not from the run result):
  steps    = reactions with status "stated" (the paper states them; transports are not counted). This includes
             summary steps (summary_of set) and neighbour steps (scope "neighbour"): it is not the core-step count
  filled   = reactions with status "filled" (a database filled the gap: Rhea, KEGG frame, gap papers)
  possible = reactions with status "possible" (drawn dashed, left out of SBML)
  status   = RunResult.status: ok | abstract_only | failed
  kegg_genes = distinct genes the KEGG frame listed (sources.kegg_genes); shown only when run["kegg"] is set
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from sources import kegg_genes
from t2pw_slim import config
from t2pw_slim.run import Request, run

DEFAULT_CSV = config.SLIM_DIR / "tests" / "set" / "set.csv"
DEFAULT_KEYS = ["shikimate", "caffeine", "spermidine", "aba"]


def score(run_dir: Path, pathbank_id: str):
    """Score pathway.json against PathBank gold. Returns None for now."""
    return None  # TODO: call tests/set/score.py on run_dir and the gold file for pathbank_id


def counts(run_dir: Path) -> dict:
    d = json.loads((run_dir / "pathway.json").read_text(encoding="utf-8"))
    n = lambda s: sum(r.get("status") == s for r in d.get("reactions", []))  # noqa: E731
    out = {"steps": n("stated"), "filled": n("filled"), "possible": n("possible")}
    if (d.get("run") or {}).get("kegg"):
        out["kegg_genes"] = kegg_genes(d)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--env-file", default="", help="settings file (the main checkout's slim/.env)")
    ap.add_argument("--csv", default=str(DEFAULT_CSV))
    ap.add_argument("--keys", default=",".join(DEFAULT_KEYS), help="comma-separated keys from the csv")
    a = ap.parse_args()
    settings = config.load(Path(a.env_file) if a.env_file else None)
    with open(a.csv, encoding="utf-8-sig", newline="") as fh:
        rows = {r["key"]: r for r in csv.DictReader(fh)}
    keys = [k.strip() for k in a.keys.split(",") if k.strip()]
    missing = [k for k in keys if k not in rows or not rows[k].get("pmid")]
    if missing:
        print(f"no row with a pmid in {a.csv} for: {', '.join(missing)}", file=sys.stderr)
        return 2
    bad = 0
    for k in keys:
        r = rows[k]
        res = run(Request(pmids=[r["pmid"]], pathway_name=r["name"], organism=r["organism"]), settings)
        try:
            c = counts(res.run_dir)
        except (OSError, ValueError) as e:
            c = {"steps": "?", "filled": "?", "possible": "?"}
            print(settings.scrub(f"{k}: pathway.json unreadable: {e}"))
        gene = f" kegg_genes={c['kegg_genes']}" if "kegg_genes" in c else ""
        sc = score(res.run_dir, r.get("pathbank", ""))
        print(settings.scrub(f"{k:<12} steps={c['steps']} filled={c['filled']} possible={c['possible']} status={res.status}"
                             f"{gene}{'' if sc is None else f' score={sc}'} run={res.run_dir}"))
        if res.status == "failed":
            print(settings.scrub(f"{k}: {res.message}"))
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
