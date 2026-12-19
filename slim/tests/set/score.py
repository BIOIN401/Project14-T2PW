"""Score one run's pathway.json against a gold file.

    python tests/set/score.py runs/<run>/pathway.json tests/gold/PW012867.json

Gold format: {"pw": "PW012867", "name": "...", "organism": "...",
              "steps": [{"inputs": [names], "outputs": [names], "enzymes": [names]}]}
A gold step is found when one run reaction has a gold input among its inputs and a gold output among its
outputs (names compared after normalising, ChEBI ids too when the gold has them). Currency molecules are
ignored on both sides, unless a side is all currency; then that side is scored on all its molecules. A run step (stated or filled, not "possible") that matches no gold step is an extra step.
A run passes when it finds half or more of the gold steps.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

CURRENCY = {"h2o", "water", "h", "h+", "proton", "hydron", "atp", "adp", "amp", "nad", "nad+", "nadh", "nadp",
            "nadp+", "nadph", "co2", "carbon dioxide", "o2", "oxygen", "dioxygen", "pi", "phosphate", "ppi",
            "diphosphate", "pyrophosphate", "coa", "coenzyme a", "nh3", "ammonia", "ammonium", "nh4+", "hydrogen ion", "electron",
            # the spelled-out names PathBank uses
            "adenosine triphosphate", "adenosine diphosphate", "adenosine monophosphate", "phosphoric acid"}


def norm(name: str) -> str:
    s = (name or "").lower().strip()
    s = re.sub(r"^(l|d|\(s\)|\(r\))-", "", s)
    s = re.sub(r"[\s\-_,'()\[\]]+", "", s)
    return s


def _main(names) -> set[str]:
    """Names of the non-currency molecules; when a side is all currency, all of its names."""
    names = [n for n in names if (n or "").strip()]
    main = [n for n in names if n.lower().strip() not in CURRENCY]
    return {norm(n) for n in (main or names)}


def run_steps(pw: dict) -> list[tuple[set[str], set[str]]]:
    names = {}
    for c in pw.get("compounds", []):
        keys = {norm(c.get("name", ""))}
        for f in ("chebi", "kegg", "pathbank"):  # gold ids: ChEBI, KEGG compound, PathWhiz compound
            if c.get(f):
                keys.add(str(c[f]).upper())
        names[c["id"]] = (c.get("name", ""), keys)
    steps = []
    for r in pw.get("reactions", []):
        if r.get("status") == "possible":
            continue
        side = {}
        for k in ("inputs", "outputs"):
            parts = [names.get(p["ref"], ("", set())) for p in r.get(k, [])]
            main = [keys for nm, keys in parts if nm.lower().strip() not in CURRENCY]
            side[k] = set().union(*(main or [keys for _, keys in parts]))  # all currency: score on all of it
        steps.append((side["inputs"], side["outputs"]))
    return steps


def score(pw: dict, gold: dict) -> dict:
    found, missed = [], []
    steps = run_steps(pw)
    matched = set()  # indexes of run steps that match some gold step
    for g in gold.get("steps", []):
        gin, gout = _main(g.get("inputs", [])), _main(g.get("outputs", []))
        gin |= {str(x).upper() for x in g.get("input_chebi", [])}
        gout |= {str(x).upper() for x in g.get("output_chebi", [])}
        hits = {i for i, (rin, rout) in enumerate(steps) if gin & rin and gout & rout}
        matched |= hits
        (found if hits else missed).append(" + ".join(g.get("inputs", [])) + " -> " + " + ".join(g.get("outputs", [])))
    n = len(gold.get("steps", []))
    return {"pw": gold.get("pw"), "found": len(found), "of": n, "run_steps": len(steps),
            "percent_found": round(100 * len(found) / n) if n else 0, "extra_steps": len(steps) - len(matched),
            "passed": n > 0 and len(found) * 2 >= n, "missed": missed}


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    pw = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    gold = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    res = score(pw, gold)
    print(json.dumps(res, indent=2))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
