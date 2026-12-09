"""oq_summary.py <label>: C:/t/vis-runs/out/oq/<label>/summary.md, one table, one row per pathway, one number per acceptance item of PLAN section 8.

Every cell is a count taken from checks.json / score.json / drawing.json of that pathway; none is a judgement. A number that is not zero
is a defect, except the columns marked (info). Items 9 and 10 need a second run: 9 is the drawing numbers here (compare with oq_compare.sh),
10 is the checks.json hash (equal across two runs of one tree = byte-identical).
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

label = sys.argv[1]
ROOT = Path("C:/t/vis-runs/out/oq") / label


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def n(findings, check, sev="error") -> int:
    return sum(1 for f in findings if f["check"] == check and f["severity"] == sev)


def score_cell(sc) -> str:
    if not sc or not sc.get("available"):
        return "no reference"
    t = sc["totals"]
    c = sc["completion"]["counts"]
    return "recall %s%% / wrong %d / completion equals %d, not anchored %d, partial %d, wrong %d, missing %d / added-wrong %d / must-not %d" % (
        t["stated_recall_pct"], t["stated_wrong"], c["equals"], c["not_anchored"], c["partial"], c["wrong"], c["missing"], t["wrongly_added"], t["must_not_hits"])


COLS = ["pathway", "1 reference score", "2 payload vs drawing", "3 drawing vs SBML", "4 names", "5 duplicates", "6 unbalanced (info)", "7 places", "8 SBML invalid",
        "9 auto drawing: crossings / backward / overlaps / selfcheck", "stoichiometry stated", "no transporter (warn)", "errors", "warnings", "checks.json"]
rows = []
for d in sorted(p for p in ROOT.iterdir() if p.is_dir()):
    ck, sc, dr = load(d / "checks.json"), load(d / "score.json"), load(d / "drawing.json")
    if ck is None:
        rows.append([d.name] + ["FAILED: " + (d / "error.txt").read_text(encoding="utf-8").strip().splitlines()[-1][:80] if (d / "error.txt").is_file() else "no checks.json"] + [""] * (len(COLS) - 2))
        continue
    f = ck["findings"]
    sev = Counter(x["severity"] for x in f)
    meta = ck["meta"]
    a = (dr or {}).get("styles", {}).get("auto", {})
    sc_fail = sum(1 for x in f if x["check"] == "model_vs_drawing" and x["where"] == "svg auto" and x["detail"].startswith("selfcheck"))
    rows.append([
        d.name, score_cell(sc),
        "%d" % sum(1 for x in f if x["check"] == "model_vs_drawing" and x["severity"] == "error"),
        "%d" % sum(1 for x in f if x["check"] == "drawing_vs_sbml"),
        "%d" % n(f, "names"),
        "%d" % (n(f, "invariants:shared_identifier") + n(f, "invariants:duplicate_step") + n(f, "invariants:repeated_row", "error")),
        "%d" % n(f, "invariants:unbalanced_step", "info"),
        "%d" % (n(f, "invariants:transport_same_place") + n(f, "invariants:place_gap") + n(f, "invariants:place_label")),
        "%d" % (n(f, "invariants:sbml_valid") + n(f, "invariants:sbml_layout")),
        "%s / %s / %s / %s (%s)" % (a.get("crossings"), a.get("backward_products"), a.get("node_overlaps"), "ok" if not sc_fail else "%d fail" % sc_fail, a.get("style_drawn")),
        "%s of %s" % (meta["sbml"]["stoichiometry_stated"], meta["sbml"]["participant_references"]),
        "%d" % n(f, "invariants:transport_without_transporter", "warning"),
        "%d" % sev.get("error", 0), "%d" % sev.get("warning", 0),
        hashlib.sha256((d / "checks.json").read_bytes()).hexdigest()[:10],
    ])
head = (ROOT / "HEAD.txt").read_text(encoding="utf-8").splitlines()[:3] if (ROOT / "HEAD.txt").is_file() else []
out = ["# Output Quality check kit: %s" % label, ""] + ["    " + h for h in head] + [
    "", "One row per pathway. Items are PLAN section 8; every cell is a count of findings (0 is the target) unless marked info. Detail: `<slug>/checks.json`, `<slug>/score.json`.",
    "", "| " + " | ".join(COLS) + " |", "|" + "---|" * len(COLS)]
out += ["| " + " | ".join(r) + " |" for r in rows]
tot = Counter()
for d in sorted(p for p in ROOT.iterdir() if p.is_dir()):
    ck = load(d / "checks.json")
    for x in (ck or {"findings": []})["findings"]:
        tot[(x["check"], x["severity"])] += 1
out += ["", "## Findings by check (all pathways)", "", "| check | error | warning | info |", "|---|---|---|---|"]
for c in sorted({c for c, _ in tot}):
    out.append("| %s | %d | %d | %d |" % (c, tot[(c, "error")], tot[(c, "warning")], tot[(c, "info")]))
out += ["", "Item 9 (no regression) and item 10 (stable) are read across two runs: `oq_compare.sh <labelA> <labelB>`; the last column is the first 10 hex digits of the sha256 of `checks.json`.", ""]
(ROOT / "summary.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
print("\n".join(out))
