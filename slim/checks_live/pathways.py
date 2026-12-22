"""Full-pipeline live check: papers -> LLM -> pathway.json. Makes real OpenRouter calls (credit). Plain script.

    PYTHONPATH=<wt>/slim python checks_live/pathways.py --env-file <main checkout>/slim/.env [--csv FILE] [--keys a,b]

Entry point: t2pw_slim.run.run(Request(...), settings), the same call `python -m t2pw_slim run` makes. No pipeline
logic is copied here. Rows come from a CSV with the columns of tests/set/set.csv (key,name,organism,pmid,pathbank);
a key not in the file stops the script before any run, exit 2. Default rows: all 12 of tests/set/set.csv.
Rows run the way tests/set/run_set.py runs them: the row's name is always sent, with the PMID when the row has
one (a row without one runs by name alone). Each run goes to runs/set-<key>-<time>/, where run_set finds it. After the runs this calls
`tests/set/run_set.py --score-only <keys>` and prints its table. That is the only scorer; nothing is copied.

One line per row, every count read from the run's pathway.json (not from the run result):
  steps    = reactions with status "stated" (the paper states them; transports are not counted). This includes
             summary steps (summary_of set) and neighbour steps (scope "neighbour"): it is not the core-step count
  filled   = reactions with status "filled" (a database filled the gap: Rhea, KEGG frame, gap papers)
  possible = reactions with status "possible" (drawn dashed, left out of SBML)
  status   = RunResult.status: ok | abstract_only | failed
  kegg_genes = distinct genes the KEGG frame listed (sources.kegg_genes); shown only when run["kegg"] is set
  agent_calls = tool calls the search loop made (run.agent.calls in pathway.json), - when the run has no such record
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

from sources import kegg_genes
from t2pw_slim import config
from t2pw_slim.run import Request, run

DEFAULT_CSV = config.SLIM_DIR / "tests" / "set" / "set.csv"
RUN_SET = config.SLIM_DIR / "tests" / "set" / "run_set.py"


def counts(run_dir: Path) -> dict:
    d = json.loads((run_dir / "pathway.json").read_text(encoding="utf-8"))
    n = lambda s: sum(r.get("status") == s for r in d.get("reactions", []))  # noqa: E731
    out = {"steps": n("stated"), "filled": n("filled"), "possible": n("possible")}
    out["agent_calls"] = ((d.get("run") or {}).get("agent") or {}).get("calls", "-")
    out["backbone"] = ",".join(f"{k}:{v['steps']}" for k, v in ((d.get("run") or {}).get("backbone") or {}).items()) or "-"  # job 29
    if (d.get("run") or {}).get("kegg"):
        out["kegg_genes"] = kegg_genes(d)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--env-file", default="", help="settings file (the main checkout's slim/.env)")
    ap.add_argument("--csv", default=str(DEFAULT_CSV))
    ap.add_argument("--keys", default="", help="comma-separated keys from the csv (default: every row)")
    a = ap.parse_args()
    settings = config.load(Path(a.env_file) if a.env_file else None)
    with open(a.csv, encoding="utf-8-sig", newline="") as fh:
        rows = {r["key"]: r for r in csv.DictReader(fh)}
    keys = [k.strip() for k in a.keys.split(",") if k.strip()] or list(rows)
    missing = [k for k in keys if k not in rows]
    if missing:
        print(f"no row in {a.csv} for: {', '.join(missing)}", file=sys.stderr)
        return 2
    bad = 0
    for k in keys:
        r = rows[k]
        req = Request(pmids=[r["pmid"]] if r["pmid"] else [], pathway_name=r["name"], organism=r["organism"])
        out = config.SLIM_DIR / "runs" / f"set-{k}-{time.strftime('%Y%m%d-%H%M%S')}"
        res = run(req, settings, out_dir=out)
        try:
            c = counts(res.run_dir)
        except (OSError, ValueError) as e:
            c = {"steps": "?", "filled": "?", "possible": "?", "agent_calls": "?"}
            print(settings.scrub(f"{k}: pathway.json unreadable: {e}"))
        gene = f" kegg_genes={c['kegg_genes']}" if "kegg_genes" in c else ""
        print(settings.scrub(f"{k:<12} steps={c['steps']} filled={c['filled']} possible={c['possible']} status={res.status}"
                             f" agent_calls={c['agent_calls']}{gene} backbone={c.get('backbone', '-')} run={res.run_dir}"))
        if res.status in ("failed", "incomplete"):
            print(settings.scrub(f"{k}: {res.message}"))
            bad += 1
    subprocess.run([sys.executable, str(RUN_SET), "--score-only", *keys], cwd=config.SLIM_DIR, check=False)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
