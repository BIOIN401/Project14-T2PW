"""Score a fast-set run folder, and optionally list what changed against a baseline folder.
    python C:/t/fast/fastscore.py <W> [<baseline W>]
Row folders: s_<key> (scored set, gold from slim/tests/gold), p_<n> (pb36 tuning rows, PathBank gold cached in
C:/t/fast/pbgold, never read by the pipeline), g_<n> (plants, no gold: solid and possible counts only).
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, "C:/t/fast")
from pbscore import SLIM, gold_for, incomplete  # noqa: E402
from score import score  # noqa: E402  (pbscore puts slim/tests/set on the path)

SET = {r["key"]: r for r in csv.DictReader((SLIM / "tests/set/set.csv").open(encoding="utf-8"))}
PB = {r["n"]: r for r in csv.DictReader(open("C:/t/fast/pb36_map.csv", encoding="utf-8"))}


def steps(pw: dict) -> dict:
    names = {c["id"]: c.get("name", "") for k in ("compounds", "proteins") for c in pw.get(k, [])}
    out = {}
    for r in pw.get("reactions", []):
        side = lambda xs: " + ".join(sorted(names.get(x.get("ref"), "?") for x in xs))  # noqa: E731
        out[f"{side(r.get('inputs', []))} -> {side(r.get('outputs', []))}"] = r.get("status", "")
    return out


def row(d: Path, q_box: list) -> tuple[str, dict]:
    pj = d / "pathway.json"
    if not pj.exists():
        return "no pathway.json", {}
    if (d / "agent.jsonl").exists() and not (d / "summary.json").exists():  # died after the search loop wrote pathway.json
        return "no finished run", {}
    if incomplete(d):
        return "incomplete run, not scored", {}
    pw = json.loads(pj.read_text(encoding="utf-8"))
    st = steps(pw)
    solid = sum(1 for s in st.values() if s != "possible")
    kind, key = d.name.split("_", 1)
    gold = None
    if kind == "s" and SET.get(key, {}).get("pathbank"):
        gold = json.loads((SLIM / "tests/gold" / f"{SET[key]['pathbank']}.json").read_text(encoding="utf-8"))
    elif kind == "p" and PB.get(key, {}).get("pw") and PB[key]["set"] == "tune":
        gold = gold_for(PB[key]["pw"], q_box)
    txt = f"solid {solid}, possible {len(st) - solid}"
    if gold is not None:
        res = score(pw, gold)
        txt = f"found {res['found']}/{res['of']}, extra {res['extra_steps']}, pass {'yes' if res['passed'] else 'no'}; " + txt
    return txt, st


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    w = Path(sys.argv[1])
    base = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    q_box: list = []
    apart = []
    for d in sorted(p for p in (w / "runs").iterdir() if p.is_dir()):
        txt, st = row(d, q_box)
        line = f"{d.name}: {txt}"
        if incomplete(d):
            apart.append(d.name)
        elif base is not None and (base / "runs" / d.name).exists():
            btxt, bst = row(base / "runs" / d.name, q_box)
            ch = [f"    {k}: {bst.get(k, 'absent')} -> {st.get(k, 'absent')}" for k in sorted(set(st) | set(bst))
                  if bst.get(k) != st.get(k) and not incomplete(base / "runs" / d.name)]
            line += f"\n    was: {btxt}" + ("\n" + "\n".join(ch) if ch else "\n    no step changed")
        print(line)
    if apart:
        print(f"incomplete runs, listed apart: {', '.join(apart)}")


if __name__ == "__main__":
    main()
