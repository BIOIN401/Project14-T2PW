"""Run the 32-run fixed test set one after another, then score each run that has a gold file.

    python tests/set/run_set.py                 # all 32
    python tests/set/run_set.py shikimate aba   # some
    python tests/set/run_set.py --score-only    # score the newest run of each, no new runs

This calls the live services (OpenRouter, NCBI, the databases), so it costs OpenRouter credit.
Runs are serial on purpose. Each run goes to runs/set-<key>-<time>; results go to runs/set-RESULTS.md.
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SLIM = HERE.parents[1]
sys.path[:0] = [str(HERE), str(SLIM)]
from score import score  # noqa: E402
from t2pw_slim.out.report import unfinished  # noqa: E402


def rows() -> list[dict]:
    with open(HERE / "set.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def newest(runs: Path, key: str) -> Path | None:
    found = sorted(runs.glob(f"set-{key}-*/pathway.json"))
    return found[-1].parent if found else None


def main(argv: list[str]) -> int:
    score_only = "--score-only" in argv
    want = [a for a in argv if not a.startswith("--")]
    runs = SLIM / "runs"
    lines = ["# Test set results", "", "| key | input | steps found | % found | extra steps | pass | run folder |",
             "|---|---|---|---|---|---|---|"]
    for row in rows():
        key = row["key"]
        if want and key not in want:
            continue
        if not score_only:
            out = runs / f"set-{key}-{time.strftime('%Y%m%d-%H%M%S')}"
            cmd = [sys.executable, "-m", "t2pw_slim", "run", "--organism", row["organism"], "--out", str(out)]
            cmd += ["--name", row["name"]] + (["--pmid", row["pmid"]] if row["pmid"] else [])
            print(">", " ".join(cmd), flush=True)
            subprocess.run(cmd, cwd=SLIM, check=False)
        run = newest(runs, key)
        gold_file = SLIM / "tests" / "gold" / f"{row['pathbank']}.json" if row["pathbank"] else None
        why = unfinished(run) if run else ""  # a killed or refused run is named, never scored
        found = "no run" if run is None else why or "no gold file"
        ok = pct = extra = ""
        if run is not None and not why and gold_file is not None and gold_file.exists():
            res = score(json.loads((run / "pathway.json").read_text(encoding="utf-8")),
                        json.loads(gold_file.read_text(encoding="utf-8")))
            found, ok = f"{res['found']}/{res['of']}", "yes" if res["passed"] else "no"
            pct, extra = f"{res['percent_found']}%", str(res["extra_steps"])
        src = f"PMID {row['pmid']}" if row["pmid"] else "by name"
        lines.append(f"| {key} | {src} | {found} | {pct} | {extra} | {ok} | {run.name if run else ''} |")
    (runs).mkdir(exist_ok=True)
    (runs / "set-RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
