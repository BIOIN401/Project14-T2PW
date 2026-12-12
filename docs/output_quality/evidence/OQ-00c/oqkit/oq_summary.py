"""oq_summary.py <label>: C:/t/vis-runs/out/oq/<label>/summary.md, one table, one row per pathway, one number per acceptance item of PLAN section 8.

Every cell is a count taken from checks.json / score.json / drawing.json of that pathway; none is a judgement. A number that is not zero
is a defect, except the columns marked (info). A pathway with an error.txt is a FAILED row with no numbers, whatever else is in its folder.
Items 9 and 10 need a second run: 9 is the drawing numbers here (compare with oq_compare.sh), 10 is the checks.json hash (equal across two runs
of one tree = byte-identical).
"""
import hashlib
import json
import re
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
    t, c = sc["totals"], sc["completion"]["counts"]
    return "recall %s%% / wrong %d / completion equals %d, not anchored %d, partial %d, incomplete %d, wrong %d, missing %d / added-wrong %d / must-not %d / reference problems %d" % (
        t["stated_recall_pct"], t["stated_wrong"], c["equals"], c["not_anchored"], c["partial"], c["incomplete"], c["wrong"], c["missing"], t["wrongly_added"], t["must_not_hits"],
        t.get("reference_problems", 0))


def molecules(findings) -> int:
    """How many distinct molecules the drawing-vs-SBML findings are about (one cause is often counted many times)."""
    names = set()
    for f in findings:
        if f["check"] != "drawing_vs_sbml":
            continue
        m = re.match(r"molecule (.+)$", f["where"]) or re.match(r"(?:substrate|product|catalyst|regulator|transporter) '(.+?)'", f["detail"]) \
            or re.match(r"SBML species '(.+?)'", f["detail"])
        if m:
            names.add(m.group(1).casefold())
    return len(names)


COLS = ["pathway", "1 reference score", "2 payload vs drawing", "3 drawing vs SBML", "4 names", "5 duplicates (+ class-record warnings)", "6 unbalanced: anchored errors / not anchored info", "7 places", "8 SBML invalid",
        "9 auto drawing: crossings / backward / overlaps / selfcheck", "stoichiometry stated", "no transporter (warn)", "errors", "warnings", "checks.json"]
run = load(ROOT / "run.json")
slugs = [r["slug"] for r in run["runs"]] if run else sorted(p.name for p in ROOT.iterdir() if p.is_dir())
rows, shown = [], []
for slug in slugs:
    d = ROOT / slug
    if run is None:  # oq_run.py removes run.json first and writes it after the runs-file is read: none means it died, and every folder is an older run's
        rows.append([slug, "**FAILED**: no run.json (the run did not finish; this folder is not this run's)"] + ["-"] * (len(COLS) - 2))
        continue
    if (d / "error.txt").is_file():  # a failure wins over anything else in the folder
        last = [x for x in (d / "error.txt").read_text(encoding="utf-8").strip().splitlines() if x.strip()]
        rows.append([slug, "**FAILED**: " + (last[-1][:120] if last else "no message").replace("|", "/")] + ["-"] * (len(COLS) - 2))
        continue
    ck, sc, dr = load(d / "checks.json"), load(d / "score.json"), load(d / "drawing.json")
    if ck is None:
        rows.append([slug, "**FAILED**: no checks.json, no error.txt"] + ["-"] * (len(COLS) - 2))
        continue
    shown.append(slug)
    f = ck["findings"]
    sev = Counter(x["severity"] for x in f)
    meta = ck["meta"]
    a = (dr or {}).get("styles", {}).get("auto", {})
    sc_fail = sum(1 for x in f if x["check"] == "model_vs_drawing" and x["where"] == "svg auto" and x["detail"].startswith("selfcheck"))
    mv = n(f, "drawing_vs_sbml")
    by_anchor_warnings = sum(1 for x in f if x["check"] == "invariants:duplicate_step" and x["severity"] == "warning" and "Rhea record" in x["detail"])
    not_validated = any(x["check"] == "invariants:sbml_valid" and x["severity"] == "info" for x in f)
    rows.append([
        slug, score_cell(sc),
        "%d" % sum(1 for x in f if x["check"] == "model_vs_drawing" and x["severity"] == "error"),
        "%d (%d molecules)" % (mv, molecules(f)) if mv else "0",
        "%d" % n(f, "names"),
        "%d%s" % (n(f, "invariants:shared_identifier") + n(f, "invariants:duplicate_step") + n(f, "invariants:repeated_row", "error"),
                  (" (+%d)" % by_anchor_warnings) if by_anchor_warnings else ""),  # the errors include the by-anchor ones: one Rhea record, one place, two steps
        "%d / %d" % (n(f, "invariants:unbalanced_step"), n(f, "invariants:unbalanced_step", "info")),
        "%d" % (n(f, "invariants:transport_same_place") + n(f, "invariants:place_gap") + n(f, "invariants:place_label")),
        ("not validated (libsbml missing; second reader %d)" % n(f, "invariants:sbml_structure") + ", layout %d" % n(f, "invariants:sbml_layout")) if not_validated
        else "%d" % (n(f, "invariants:sbml_valid") + n(f, "invariants:sbml_layout") + n(f, "invariants:sbml_structure")),
        "%s / %s / %s / %s (%s)" % (a.get("crossings"), a.get("backward_products"), a.get("node_overlaps"), "ok" if not sc_fail else "%d fail" % sc_fail, a.get("style_drawn")),
        "%s of %s" % (meta["sbml"]["stoichiometry_stated"], meta["sbml"]["participant_references"]),
        "%d" % n(f, "invariants:transport_without_transporter", "warning"),
        "%d" % sev.get("error", 0), "%d" % sev.get("warning", 0),
        hashlib.sha256((d / "checks.json").read_bytes()).hexdigest()[:10],
    ])


def anchoring_lines() -> list:
    """Whether the Rhea anchoring stage ran, on which cache, and what it did per pathway (the anchoring block of each pathway's stages.json)."""
    lines = ["", "Rhea anchoring (stages.json of each pathway):", ""]
    for slug in slugs:
        a = None if (ROOT / slug / "error.txt").is_file() else (load(ROOT / slug / "stages.json") or {}).get("anchoring")
        if not a:
            lines.append("- %s: no anchoring block (no stages.json, or the pathway failed)" % slug)
        elif not a.get("on"):
            lines.append("- %s: anchoring OFF (%s); cache %s, %d files" % (slug, a.get("note"), a["cache_folder"], a["cache_files_after"]))
        elif "reactions" not in a:
            lines.append("- %s: anchoring ON, %s; cache %s, %d files" % (slug, a.get("note"), a["cache_folder"], a["cache_files_after"]))
        else:
            lines.append("- %s: anchoring ON, cache %s, %d files before and %d after; %d reactions, %d anchored specific, %d anchored generic, %d not anchored, %d participants added%s" % (
                slug, a["cache_folder"], a["cache_files_before"], a["cache_files_after"], a["reactions"], a["anchored_specific"], a["anchored_generic"], a["not_anchored"],
                a["participants_added"], ("; " + a["note"]) if a.get("note") else ""))
    return lines


head = (ROOT / "HEAD.txt").read_text(encoding="utf-8").splitlines()[:4] if (ROOT / "HEAD.txt").is_file() else []
out = ["# Output Quality check kit: %s" % label, ""] + ["    " + h for h in head] + anchoring_lines() + [
    "", "One row per pathway. Items are PLAN section 8; every cell is a count of findings (0 is the target) unless marked info. Detail: `<slug>/checks.json`, `<slug>/score.json`.",
    "", "| " + " | ".join(COLS) + " |", "|" + "---|" * len(COLS)]
out += ["| " + " | ".join(r) + " |" for r in rows]
tot = Counter()
for slug in shown:
    for x in load(ROOT / slug / "checks.json")["findings"]:
        tot[(x["check"], x["severity"])] += 1
out += ["", "## Findings by check (pathways that ran)", "", "| check | error | warning | info |", "|---|---|---|---|"]
for c in sorted({c for c, _ in tot}):
    out.append("| %s | %d | %d | %d |" % (c, tot[(c, "error")], tot[(c, "warning")], tot[(c, "info")]))
failed = [s for s in slugs if s not in shown]
if failed:
    out += ["", "**FAILED pathways (no numbers): %s.** See `<slug>/error.txt`." % ", ".join(failed)]
out += ["", "Item 9 (no regression) and item 10 (stable) are read across two runs: `oq_compare.sh <labelA> <labelB>`; the last column is the first 10 hex digits of the sha256 of `checks.json`.", ""]
(ROOT / "summary.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
print("\n".join(out))
