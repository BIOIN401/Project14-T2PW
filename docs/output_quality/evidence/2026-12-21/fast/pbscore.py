"""Score finished pb36 runs against PathBank's own steps (read-only DB; answers cached in C:/t/fast/pbgold, never in
slim/tests/gold and never read by the pipeline). Run only after the runs are finished.
    python C:/t/fast/pbscore.py <runs dir> [map.csv] [--hold]   (held-out rows are scored only with --hold)
"""
import csv
import json
import sys
from pathlib import Path

SLIM = Path("C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/slim")
sys.path.insert(0, str(SLIM / "tests" / "set"))
sys.path.insert(0, str(SLIM))
from gold_from_db import build  # noqa: E402
from score import score  # noqa: E402

GOLD = Path("C:/t/fast/pbgold")


def gold_for(pw: str, q_box: list) -> dict:
    f = GOLD / f"{pw}.json"
    if not f.exists():
        if not q_box:
            from t2pw_slim import config
            from t2pw_slim.lookup import pathbank_db
            q_box.append(pathbank_db.connect(config.load(SLIM / ".env")))
        GOLD.mkdir(exist_ok=True)
        f.write_text(json.dumps(build(q_box[0], pw), indent=1), encoding="utf-8")
    return json.loads(f.read_text(encoding="utf-8"))


def incomplete(run: Path) -> bool:
    """The model refused the key or the credit during this run, so it is not a finished one and is never scored."""
    s = run / "summary.json"
    return s.exists() and json.loads(s.read_text(encoding="utf-8")).get("status") == "incomplete"


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    runs, mp = Path(args[0]), Path(args[1] if len(args) > 1 else "C:/t/fast/pb36_map.csv")
    hold = "--hold" in sys.argv
    q_box: list = []
    tot = {"found": 0, "of": 0, "extra": 0, "passed": 0, "rows": 0}
    apart: list = []
    print("| n | PW | set | found | extra | pass |\n|---|---|---|---|---|---|")
    for row in csv.DictReader(mp.open(encoding="utf-8")):
        if not row["pw"] or (row["set"] == "hold") != hold:
            continue
        pj = runs / row["n"] / "pathway.json"
        died = pj.with_name("agent.jsonl").exists() and not pj.with_name("summary.json").exists()  # the loop wrote pathway.json
        if died or not pj.exists():
            print(f"| {row['n']} | {row['pw']} | {row['set']} | no run | | |")
            continue
        if incomplete(pj.parent):
            apart.append(row["n"])
            print(f"| {row['n']} | {row['pw']} | {row['set']} | incomplete run | | |")
            continue
        try:
            res = score(json.loads(pj.read_text(encoding="utf-8")), gold_for(row["pw"], q_box))
        except Exception as e:  # noqa: BLE001 - type only: a DB error could carry the host
            print(f"| {row['n']} | {row['pw']} | {row['set']} | error {type(e).__name__} | | |")
            continue
        tot["found"] += res["found"]; tot["of"] += res["of"]; tot["extra"] += res["extra_steps"]
        tot["passed"] += bool(res["passed"]); tot["rows"] += 1
        print(f"| {row['n']} | {row['pw']} | {row['set']} | {res['found']}/{res['of']} | {res['extra_steps']} | {'yes' if res['passed'] else 'no'} |")
    print(f"| all | | {'hold' if hold else 'tune'} | {tot['found']}/{tot['of']} | {tot['extra']} | {tot['passed']}/{tot['rows']} |")
    if apart:
        print(f"\nincomplete runs, not in the total: {', '.join(apart)}")


if __name__ == "__main__":
    main()
