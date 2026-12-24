"""Models against each other on one fixed list of pathways: run, check, compare, report. No model reads any step.

    everything, on a machine that reaches OpenRouter (costs its credit):
        python tests/set/models.py rows.csv BATCH --run qwen4=qwen/qwen4-35b-a3b --run gemma=google/gemma-4-31b-it --rounds 3 --gold DIR
    check and report only, on finished runs (KEGG and UniProt are enough):
        python tests/set/models.py rows.csv BATCH --gold DIR

rows.csv has the columns key,name,organism,pw; DIR holds the known steps as <pw>.json. Runs sit in
BATCH/<model>/<round>/runs/<key>/. A finished run is never run again, so a stopped batch goes on where it was. Every run asks
the model anew (--fresh); database answers come from the shared cache, so all models see the same ones.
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
from backed import SHUT, covered, unscored  # noqa: E402
from dbcheck import REAL, RESULTS, SLIM, check_run, open_records, write  # noqa: E402

CALLS = 20  # searches of the loop per pathway, as in MODEL_COMPARISON.md
DRAWS, SEED = 10000, 20261224


def run_all(batch: Path, rows: list[dict], models: list[str], rounds: int) -> None:
    for n in range(1, rounds + 1):  # a round of every model before the next, so a stop leaves whole rounds
        for name, model in (m.split("=", 1) for m in models):
            for r in rows:
                out = batch / name / str(n) / "runs" / r["key"]
                if (out / "summary.json").exists():
                    continue
                print("run", out, flush=True)
                subprocess.run([sys.executable, "-m", "t2pw_slim", "run", "--fresh", "--name", r["name"], "--organism", r["organism"], "--out", str(out)],
                               cwd=SLIM, env={**os.environ, "SLIM_MODEL": model, "SLIM_AGENT_CALLS": str(CALLS)}, check=False)


def score(batch: Path, rows: list[dict], gold_dir: Path) -> tuple[list[dict], list[dict]]:
    """(one record per run, every step). A run that failed found nothing; one KEGG did not answer is left out."""
    rec, memo, runs, steps = open_records(), {}, [], []
    for folder in sorted(batch.glob("*/*/runs")):
        model, n = folder.parts[-3:-1]
        for r in rows:
            gold = json.loads((gold_dir / f"{r['pw']}.json").read_text(encoding="utf-8"))
            run, one = folder / r["key"], {"model": model, "round": n, "key": r["key"], "of": len(gold["steps"]), "found": 0, "n": Counter()}
            if not run.exists():
                continue
            one["why"] = unscored(run) or ("" if (run / "pathway.json").exists() else "no pathway")
            if not one["why"]:
                got = check_run(run, rec, memo, gold)
                one["n"] = Counter(s["result"] for s in got) + Counter(outside=sum(s["outside"] == "yes" for s in got))
                one["found"] = covered(json.loads((run / "pathway.json").read_text(encoding="utf-8")), gold)[0]
                steps += [{"model": model, "round": n, "pathway": r["key"], **s} for s in got]
            runs.append(one)
            print(model, n, r["key"], one["why"] or f"{one['found']}/{one['of']} known, {dict(one['n'])}", flush=True)
    return runs, steps


def right(n: Counter) -> tuple[int, int]:
    """(steps that hold, steps that could be judged)."""
    ok = sum(n[k] for k in REAL)
    return ok, ok + n["unrelated"] + n["no gene"] + n["contradicted"]


def share(a: float, b: float) -> str:
    return f"{a:g}/{b:g} ({100 * a / b:.0f}%)" if b else "0/0"


def total(runs: list[dict]) -> dict:
    n = sum((r["n"] for r in runs), Counter())
    ok, judged = right(n)
    return {"found": sum(r["found"] for r in runs), "of": sum(r["of"] for r in runs), "ok": ok, "judged": judged, "n": n}


def difference(a: list[dict], b: list[dict]) -> dict[str, tuple[float, float, float]]:
    """a minus b in percentage points, with the 95% range over the pathways both have (drawn again as whole pathways)."""
    keys = sorted({r["key"] for r in a} & {r["key"] for r in b})
    group = lambda rs: {k: total([r for r in rs if r["key"] == k]) for k in keys}  # noqa: E731
    sides = group(a), group(b)

    def gap(pick: list[str], x: str, y: str) -> float | None:
        s = [(sum(g[k][x] for k in pick), sum(g[k][y] for k in pick)) for g in sides]
        return None if not all(d for _, d in s) else 100 * (s[0][0] / s[0][1] - s[1][0] / s[1][1])
    rng, out = random.Random(SEED), {}
    draws = [rng.choices(keys, k=len(keys)) for _ in range(DRAWS)] if keys else []
    for what, x, y in (("known steps found", "found", "of"), ("judged steps that hold", "ok", "judged")):
        got = sorted(g for d in draws if (g := gap(d, x, y)) is not None)
        if got:
            out[what] = (gap(keys, x, y), got[int(0.025 * len(got))], got[int(0.975 * len(got))])
    return out


def report(runs: list[dict]) -> str:
    scored = [r for r in runs if r["why"] != SHUT]
    models = sorted({r["model"] for r in scored})
    of = lambda m, n=None: [r for r in scored if r["model"] == m and n in (None, r["round"])]  # noqa: E731
    out = ["# Models compared", "", "Checked by code against UniProt and KEGG (`tests/set/dbcheck.py`). No model read a step.",
           "Holds: supported, neighbour or not placed, out of the steps that could be judged. Undecided steps are in neither number.", "",
           "| Model | Round | Runs | Failed | Known steps found | Holds | " + " | ".join(RESULTS) + " | Outside source |", "|---" * (len(RESULTS) + 7) + "|"]
    for m in models:
        for n in [*sorted({r["round"] for r in of(m)}), None]:
            t, rs = total(of(m, n)), of(m, n)
            out.append(f"| {m} | {n or 'all'} | {len(rs)} | {sum(bool(r['why']) for r in rs)} | {share(t['found'], t['of'])} | {share(t['ok'], t['judged'])} | "
                       + " | ".join(str(t["n"][k]) for k in RESULTS) + f" | {t['n']['outside']} |")
    out += ["", "## Difference", "", "Percentage points. The range draws whole pathways again, all rounds of a pathway together.", ""]
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            for what, (d, lo, hi) in difference(of(a), of(b)).items():
                out.append(f"- {a} minus {b}, {what}: {d:+.0f} (95% range {lo:+.0f} to {hi:+.0f})" + ("" if lo > 0 or hi < 0 else ", no clear difference"))
    out += ["", "## Known steps found, per pathway and round", "", "| Pathway | of | " + " | ".join(models) + " |", "|---" * (len(models) + 2) + "|"]
    for k in dict.fromkeys(r["key"] for r in scored):
        cell = [", ".join(str(r["found"]) + ("x" if r["why"] else "") for r in sorted(of(m), key=lambda r: r["round"]) if r["key"] == k) for m in models]
        out.append(f"| {k} | {next(r['of'] for r in scored if r['key'] == k)} | " + " | ".join(cell) + " |")
    out += ["", "x: the run failed and counts as nothing found."]
    if left := [f"{r['model']}/{r['round']}/{r['key']}" for r in runs if r["why"] == SHUT]:
        out += ["", "Left out, KEGG was not reached during the run: " + ", ".join(left)]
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
    rows, batch = list(csv.DictReader(a.rows.open(encoding="utf-8"))), a.batch.resolve()
    run_all(batch, rows, a.run, a.rounds)
    runs, steps = score(batch, rows, a.gold)
    write(batch / "steps.csv", steps, "model", "round", "pathway")
    (batch / "REPORT.md").write_text(report(runs), encoding="utf-8")
    print(f"\n{batch / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
