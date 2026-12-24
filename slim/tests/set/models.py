"""Models against each other on one fixed list of pathways: run, check, compare, report. No model reads any step.

    everything, on a machine that reaches OpenRouter (costs its credit):
        python tests/set/models.py rows.csv BATCH --run qwen4=qwen/qwen4-35b-a3b --run gemma=google/gemma-4-31b-it --rounds 3 --gold DIR
    check and report only, on finished runs (KEGG and UniProt are enough):
        python tests/set/models.py rows.csv BATCH --gold DIR

rows.csv has the columns key,name,organism,pw; DIR holds the known steps as <pw>.json. Runs sit in
BATCH/<model>/<round>/runs/<key>/. A finished run is never run again; one that was cut off or that a service refused is,
so a stopped batch goes on where it was. Every run asks the model anew (--fresh); database answers come from the shared cache,
so all models see the same ones.
Writes BATCH/steps.csv (every solid step with its result, tests/set/dbcheck.py) and BATCH/REPORT.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from backed import covered, unscored  # noqa: E402
from dbcheck import FAILS, GAP, HOLDS, RESULTS, SLIM, Checker, tally, write  # noqa: E402
from t2pw_slim.lookup.http import FetchError  # noqa: E402

CALLS = 20  # searches of the loop per pathway, as in MODEL_COMPARISON.md
DRAWS, SEED = 10000, 20261224
FEW = 5  # pathways below which a range says nothing


def finished(run: Path) -> bool:
    """The run came to its own end. A run the pipeline calls failed did too, and found nothing."""
    return (run / "summary.json").exists() and not unscored(run)


def run_all(batch: Path, rows: list[dict], models: list[str], rounds: int) -> None:
    for n in range(1, rounds + 1):  # a round of every model before the next, so a stop leaves whole rounds
        for name, model in (m.split("=", 1) for m in models):
            for r in rows:
                out = batch / name / str(n) / "runs" / r["key"]
                if finished(out):
                    continue
                print("run", out, flush=True)
                subprocess.run([sys.executable, "-m", "t2pw_slim", "run", "--fresh", "--name", r["name"], "--organism", r["organism"], "--out", str(out)],
                               cwd=SLIM, env={**os.environ, "SLIM_MODEL": model, "SLIM_AGENT_CALLS": str(CALLS), "SLIM_HTTP_INTERVAL": str(GAP)}, check=False)


def score(batch: Path, rows: list[dict], gold_dir: Path) -> tuple[list[dict], list[dict]]:
    """(one record per run, every step). A run cut off, refused or without KEGG has a ``why`` and is in no number."""
    checker, runs, steps = Checker(), [], []
    for folder in sorted(batch.glob("*/*/runs")):
        model, n = folder.parts[-3:-1]
        for r in rows:
            if not (run := folder / r["key"]).exists():
                continue
            gold = json.loads((gold_dir / f"{r['pw']}.json").read_text(encoding="utf-8"))
            one = {"model": model, "round": n, "key": r["key"], "of": len(gold["steps"]), "found": 0, "n": Counter(), "failed": False,
                   "why": "" if finished(run) else unscored(run) or "no finished run"}
            runs.append(one)
            if not one["why"]:
                one["failed"] = json.loads((run / "summary.json").read_text(encoding="utf-8")).get("status") == "failed"
            if not one["why"] and not one["failed"]:
                got = checker.run(run, gold)
                one["n"], one["found"] = tally(got), covered(json.loads((run / "pathway.json").read_text(encoding="utf-8")), gold)[0]
                steps += [{"model": model, "round": n, "pathway": r["key"], **s} for s in got]
            print(model, n, r["key"], one["why"] or ("failed" if one["failed"] else f"{one['found']}/{one['of']} known, {dict(one['n'])}"), flush=True)
    return runs, steps


def share(a: float, b: float) -> str:
    return f"{a:g}/{b:g} ({100 * a / b:.0f}%)" if b else "0/0"


def total(runs: list[dict]) -> dict:
    n = Counter()
    for r in runs:
        n.update(r["n"])
    hold = sum(n[k] for k in HOLDS)
    return {"found": sum(r["found"] for r in runs), "of": sum(r["of"] for r in runs), "hold": hold, "judged": hold + sum(n[k] for k in FAILS), "n": n}


def difference(a: list[dict], b: list[dict]) -> tuple[int, dict[str, tuple[float, float, float]]]:
    """(pathways compared, a minus b in percentage points with the 95% range over pathways). Only a pathway and round that
    both models have counts, and a pathway is drawn again with all its rounds."""
    at = lambda rs: {(r["key"], r["round"]): r for r in rs}  # noqa: E731
    a, b = at(a), at(b)
    both = sorted(a.keys() & b.keys())
    keys = sorted({k for k, _ in both})
    sides = [{k: total([x[p] for p in both if p[0] == k]) for k in keys} for x in (a, b)]

    def gap(pick: list[str], x: str, y: str) -> float | None:
        s = [(sum(g[k][x] for k in pick), sum(g[k][y] for k in pick)) for g in sides]
        return None if not all(d for _, d in s) else 100 * (s[0][0] / s[0][1] - s[1][0] / s[1][1])
    rng, out = random.Random(SEED), {}
    draws = [rng.choices(keys, k=len(keys)) for _ in range(DRAWS)] if keys else []
    for what, x, y in (("known steps found", "found", "of"), ("judged steps that hold", "hold", "judged")):
        if got := sorted(g for d in draws if (g := gap(d, x, y)) is not None):
            out[what] = (gap(keys, x, y), got[int(0.025 * len(got))], got[int(0.975 * len(got))])
    return len(keys), out


def report(runs: list[dict]) -> str:
    scored = [r for r in runs if not r["why"]]
    models = sorted({r["model"] for r in scored})
    of = lambda m, n=None: [r for r in scored if r["model"] == m and n in (None, r["round"])]  # noqa: E731
    out = ["# Models compared", "", "Checked by code against UniProt and KEGG (`tests/set/dbcheck.py`, which says what each result means). No model read a step.", "",
           f"- Holds: {', '.join(HOLDS)}, out of those and {', '.join(FAILS)}. Backwards and undecided steps are in neither number.",
           "- By an outside source: the steps that hold by a source they do not cite. The others that hold rest on the source the pipeline took them from.", "",
           "| Model | Round | Runs | Failed | Known steps found | Holds | By an outside source | " + " | ".join(RESULTS) + " |", "|---" * (len(RESULTS) + 7) + "|"]
    for m in models:
        for n in [*sorted({r["round"] for r in of(m)}), None]:
            t, rs = total(of(m, n)), of(m, n)
            out.append(f"| {m} | {n or 'all'} | {len(rs)} | {sum(r['failed'] for r in rs)} | {share(t['found'], t['of'])} | {share(t['hold'], t['judged'])} | "
                       f"{t['n']['outside']} | " + " | ".join(str(t["n"][k]) for k in RESULTS) + " |")
    out += ["", "## Difference", "", "Percentage points, over the pathways and rounds both models have. The range draws whole pathways again.", ""]
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            n, gaps = difference(of(a), of(b))
            for what, (d, lo, hi) in gaps.items():
                rng = f"95% range {lo:+.0f} to {hi:+.0f}" + ("" if lo > 0 or hi < 0 else ", no clear difference") if n >= FEW else "too few pathways for a range"
                out.append(f"- {a} minus {b}, {what}: {d:+.0f} points on {n} pathways ({rng})")
    out += ["", "## Known steps found, per pathway and round", "", "| Pathway | of | " + " | ".join(models) + " |", "|---" * (len(models) + 2) + "|"]
    for k in dict.fromkeys(r["key"] for r in scored):
        cell = [", ".join(str(r["found"]) + ("x" if r["failed"] else "") for r in sorted(of(m), key=lambda r: r["round"]) if r["key"] == k) for m in models]
        out.append(f"| {k} | {next(r['of'] for r in scored if r['key'] == k)} | " + " | ".join(cell) + " |")
    out += ["", "x: the run failed and counts as nothing found."]
    if left := [f"{r['model']}/{r['round']}/{r['key']} ({r['why']})" for r in runs if r["why"]]:
        out += ["", "In no number: " + ", ".join(left)]
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("rows", type=Path)
    ap.add_argument("batch", type=Path)
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--run", action="append", default=[], metavar="NAME=MODEL", help="run this model first (costs OpenRouter credit)")
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    rows, batch = list(csv.DictReader(a.rows.open(encoding="utf-8-sig"))), a.batch.resolve()
    run_all(batch, rows, a.run, a.rounds)
    runs, steps = score(batch, rows, a.gold)
    write(batch / "steps.csv", steps, "model", "round", "pathway")
    (batch / "REPORT.md").write_text(report(runs), encoding="utf-8")
    print(f"\n{batch / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except FetchError as err:
        sys.exit(f"stopped, no report: {err}. Finished runs and answers are kept; run it again.")
