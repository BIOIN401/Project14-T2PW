"""OQ-00b check: load the four reference files and test them against the paper text and the saved Rhea records.

Run:  python -I check_reference.py      (exit 0 = every assertion holds, 1 = at least one failure)

Per file it asserts:
  1. the JSON loads and has the keys the brief asks for;
  2. every step (and secondary step) has a non-empty quote, and every string under any key named "quote" or in any
     list named "quotes_extra" occurs verbatim in that paper's text after whitespace normalisation;
  3. complete.source (and each complete_alt[].source) is "RHEA:<n>" or "RHEA:<n> (generic)" with the raw response
     evidence/OQ-00b/rhea/RHEA_<n>.tsv present, or is "unverified" with a non-empty "notes";
  4. for a RHEA source: complete.equation equals the equation in the saved record character for character, every
     listed ChEBI id appears in the record unless the participant is flagged "from_paper", and for non-generic records
     the stoichiometric coefficients listed per side equal the coefficients of the record's equation (sides swapped
     when "reversed" is true).
It then prints per pathway the step counts: specific / generic / none Rhea record.
"""
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[3]
REF = ROOT / "docs" / "output_quality" / "reference"
RHEA = HERE / "rhea"
LEGS = pathlib.Path("C:/t/vis-runs/new1203-out/legs")
PAPERS = {
    "biotin": LEGS / "biotin/2026-12-04_1652/papers/PMC12642757/01_source_text.txt",
    "irinotecan": LEGS / "irinotecan/2026-12-04_1856/papers/PMC13246723/01_source_text.txt",
    "urea_cycle": LEGS / "urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/01_source_text.txt",
    "artemisinin": LEGS / "artemisinin-r2/2026-12-04_2040/papers/PMC12022088/01_source_text.txt",
}
TOP_KEYS = ["slug", "paper", "organism", "pathway_place", "molecules", "steps", "regulation", "mentioned_not_placed",
            "not_stated", "must_not_appear"]
SRC = re.compile(r"^RHEA:(\d+)( \(generic\))?$")
fails = []


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def fail(slug, where, msg):
    fails.append(f"{slug} {where}: {msg}")


def walk_quotes(node, path=""):
    """Yield (path, text) for every "quote" string and every item of a "quotes_extra" list."""
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "quote" and isinstance(v, str):
                yield f"{path}.{k}", v
            elif k == "quotes_extra" and isinstance(v, list):
                for i, q in enumerate(v):
                    yield f"{path}.{k}[{i}]", q
            else:
                yield from walk_quotes(v, f"{path}.{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from walk_quotes(v, f"{path}[{i}]")


def coeffs(side):
    out = []
    for term in side.split(" + "):
        m = re.match(r"^(\d+) ", term.strip())
        out.append(int(m.group(1)) if m else 1)
    return sorted(out)


def check_complete(slug, sid, comp, notes):
    """Return 'specific' | 'generic' | 'none' for one complete block (and record failures)."""
    src = comp.get("source", "")
    if src == "unverified":
        if not (notes or "").strip():
            fail(slug, sid, "unverified without notes")
        if comp.get("equation") is not None or comp.get("in") or comp.get("out"):
            fail(slug, sid, "unverified but equation/in/out present")
        return "none"
    m = SRC.match(src)
    if not m:
        fail(slug, sid, f"bad source {src!r}")
        return "none"
    kind = "generic" if m.group(2) else "specific"
    f = RHEA / f"RHEA_{m.group(1)}.tsv"
    if not f.exists():
        fail(slug, sid, f"no raw response for {src}")
        return kind
    rows = f.read_text(encoding="utf-8").splitlines()
    if len(rows) < 2 or not rows[1].startswith(f"RHEA:{m.group(1)}\t"):
        fail(slug, sid, f"raw response {f.name} does not hold the record")
        return kind
    cols = rows[1].split("\t")
    equation, ids = cols[1], set(x for x in cols[-1].split(";") if x)
    if comp.get("equation") != equation:
        fail(slug, sid, f"equation differs from the record: {comp.get('equation')!r} vs {equation!r}")
    for side in ("in", "out"):
        for p in comp.get(side, []):
            if not isinstance(p.get("n"), int) or p["n"] < 1:
                fail(slug, sid, f"bad n in {p}")
            if not p.get("from_paper") and p.get("chebi") not in ids:
                fail(slug, sid, f"{p.get('chebi')} ({p.get('name')}) not in record {src}")
    if kind == "specific":
        left, right = equation.split(" = ")
        want_in, want_out = (coeffs(right), coeffs(left)) if comp.get("reversed") else (coeffs(left), coeffs(right))
        got_in = sorted(p["n"] for p in comp.get("in", []))
        got_out = sorted(p["n"] for p in comp.get("out", []))
        if got_in != want_in or got_out != want_out:
            fail(slug, sid, f"coefficients {got_in}/{got_out} differ from record {want_in}/{want_out}")
    return kind


def main():
    summary = []
    for slug, paper in PAPERS.items():
        path = REF / f"{slug}.json"
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except Exception as e:
            fail(slug, "load", repr(e))
            continue
        for k in TOP_KEYS:
            if k not in d:
                fail(slug, "keys", f"missing {k}")
        text = norm(paper.read_text(encoding="utf-8"))
        nq = 0
        for p, q in walk_quotes(d):
            nq += 1
            if not q.strip():
                fail(slug, p, "empty quote")
            elif norm(q) not in text:
                fail(slug, p, f"quote not in paper text: {q[:90]!r}")
        counts = {}
        for group in ("steps", "secondary_steps"):
            c = {"specific": 0, "generic": 0, "none": 0}
            ids = [s.get("id") for s in d.get(group, [])]
            if len(ids) != len(set(ids)):
                fail(slug, group, "duplicate step ids")
            for s in d.get(group, []):
                sid = f"{group}:{s.get('id')}"
                if not (s.get("quote") or "").strip():
                    fail(slug, sid, "step without quote")
                c[check_complete(slug, sid, s.get("complete", {}), s.get("notes"))] += 1
                for i, alt in enumerate(s.get("complete_alt", [])):
                    check_complete(slug, f"{sid}.alt{i}", alt, s.get("notes"))
            counts[group] = (len(d.get(group, [])), c)
        summary.append((slug, nq, counts))
    for slug, nq, counts in summary:
        for group, (n, c) in counts.items():
            if n:
                print(f"{slug:12s} {group:16s} steps={n:2d} specific={c['specific']:2d} generic={c['generic']:2d} "
                      f"none={c['none']:2d}   (quotes checked in file: {nq})")
    if fails:
        print(f"\nFAIL: {len(fails)} problem(s)")
        for x in fails:
            print(" -", x)
        return 1
    print("\nPASS: all quotes occur verbatim in the paper text; every complete.source is a retrieved Rhea record "
          "(equation, ChEBI ids and coefficients match the saved raw response) or 'unverified' with notes")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
