"""OQ-00b check: load the four reference files and test them against the paper text, the saved Rhea records and the brief's format.

Run:  python -I check_reference.py      (exit 0 = every assertion holds, 1 = at least one failure)

Per file it asserts:
 FORMAT
  1. the JSON loads; the top-level keys are the brief's ten plus only the optional keys in OPTIONAL_TOP; every step, stated, complete, molecule,
     regulation and mentioned_not_placed entry has only the keys listed below (the brief's keys plus the optional ones named in the RESULT doc);
  2. name fields (stated in/out/enzymes/transporters/cofactors, organism, pathway_place.value, regulation regulator/target, mentioned_not_placed name)
     hold one plain name: no parentheses, no ';', no ', ', no leading count; regulation names also no ' and ', ' or ', ' via ', ' in ', ' of ',
     ' with ', ' under '; stated.place is null, one plain place or a list of plain places; a transport place is '<place> -> <place>';
  3. regulation: one link per entry, effect from a fixed vocabulary, target_step a list of existing step ids, no duplicate (regulator, target, effect);
  4. every molecule named in a stated in/out/cofactors list, a regulation regulator/target or a mentioned_not_placed name has a `molecules` entry
     (match on name or aka); everything else named there is an enzyme/transporter of a step or is listed in `non_molecules` (and that list holds
     exactly the names that resolve to neither);
  5. `from_rhea_only` is true exactly on the molecules that no `stated` list and no regulation/mentioned_not_placed entry names;
  6. every ChEBI id of every molecule has a saved record chebi/chebi/<n>.json, and every ChEBI id of every complete block is in `molecules`.
 CONTENT
  7. every step has a non-empty quote, and every string under any key named "quote", in any list named "quotes_extra", and every quoted passage
     of 25 or more characters inside a `notes` string occurs verbatim in that paper's text after whitespace normalisation;
  8. complete.source (also in complete_alt and complete_parts) is "RHEA:<n>" or "RHEA:<n> (generic)" with the raw response rhea/RHEA_<n>.tsv
     present, or "unverified" with non-empty notes and no equation; a generic block has `class_match`;
  9. for a RHEA source: complete.equation equals the saved equation character for character; every listed ChEBI id is in the record unless the
     participant is flagged "from_paper"; each id is on the correct side of the record (sides swapped when "reversed") with the record's
     coefficient; for a specific record every record participant is listed.
It then prints per pathway the step counts: specific / generic / none single Rhea record (a step with complete_parts counts as none).
The paper text paths below are hard-coded to the run folders of RULES.md section 4.
"""
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[3]
REF = ROOT / "docs" / "output_quality" / "reference"
RHEA = HERE / "rhea"
CHEBI = HERE / "chebi" / "chebi"
LEGS = pathlib.Path("C:/t/vis-runs/new1203-out/legs")
PAPERS = {
    "biotin": LEGS / "biotin/2026-12-04_1652/papers/PMC12642757/01_source_text.txt",
    "irinotecan": LEGS / "irinotecan/2026-12-04_1856/papers/PMC13246723/01_source_text.txt",
    "urea_cycle": LEGS / "urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/01_source_text.txt",
    "artemisinin": LEGS / "artemisinin-r2/2026-12-04_2040/papers/PMC12022088/01_source_text.txt",
}
TOP_KEYS = ["slug", "paper", "organism", "pathway_place", "molecules", "steps", "regulation", "mentioned_not_placed", "not_stated", "must_not_appear"]
OPTIONAL_TOP = {"text_limit", "notes", "non_molecules"}
PLACE_KEYS = {"value", "basis", "quote", "note"}
BASES = {"stated", "implied by organism", "not stated"}
STEP_KEYS = {"id", "kind", "quote", "quotes_extra", "stated", "implied", "complete", "complete_alt", "complete_parts", "basis", "tier", "notes"}
STEP_REQUIRED = {"id", "kind", "quote", "stated", "complete", "notes"}
STATED_REQUIRED = {"in", "out", "enzymes", "transporters", "place", "reversible", "stoichiometry"}
STATED_KEYS = STATED_REQUIRED | {"cofactors"}
IMPLIED_KEYS = {"in", "out", "enzymes", "transporters", "cofactors"}
COMPLETE_KEYS = {"source", "ec", "equation", "in", "out", "reversed", "class_match", "mechanism_assumed", "for_enzyme"}
PARTICIPANT_KEYS = {"name", "chebi", "n", "from_paper"}
MOL_KEYS = {"name", "aka", "chebi", "note", "from_rhea_only"}
REG_KEYS = {"regulator", "target", "target_step", "effect", "quote", "quotes_extra", "tier", "note"}
REG_REQUIRED = {"regulator", "target", "target_step", "effect", "quote"}
EFFECTS = {"activation", "inhibition", "repression", "control", "modification", "negative correlation"}
MNP_KEYS = {"name", "why", "quote"}
SRC = re.compile(r"^RHEA:(\d+)( \(generic\))?$")
PLAIN_BAD = re.compile(r"[();]|, |^\d+ ")
REG_BAD = re.compile(r" and | or | via | in | of | with | under ")
NOTE_QUOTE = re.compile(r"(?<![\w])'([^'\n]{25,}?)'(?![\w])")
fails = []


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def nname(s):
    s = re.sub(r"\s*\([^)]*\)", "", s.lower().strip())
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


def walk_notes(node, path=""):
    if isinstance(node, dict):
        for k, v in node.items():
            if k in ("notes", "note") and isinstance(v, str):
                yield f"{path}.{k}", v
            else:
                yield from walk_notes(v, f"{path}.{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from walk_notes(v, f"{path}[{i}]")


def coeffs(side):
    out = []
    for term in side.split(" + "):
        m = re.match(r"^(\d+) ", term.strip())
        out.append(int(m.group(1)) if m else 1)
    return sorted(out)


def parse_sides(eq, ids):
    """{'L': {chebi: n}, 'R': {chebi: n}} when the id list has one id per term, else None (transport records)."""
    left, right = eq.split(" = ")
    lt, rt = left.split(" + "), right.split(" + ")
    if len(ids) != len(lt) + len(rt):
        return None
    out = {"L": {}, "R": {}}
    for i, t in enumerate(lt):
        m = re.match(r"^(\d+) ", t)
        out["L"][ids[i]] = int(m.group(1)) if m else 1
    for k, t in enumerate(rt):
        m = re.match(r"^(\d+) ", t)
        out["R"][ids[len(lt) + k]] = int(m.group(1)) if m else 1
    return out


def check_keys(slug, where, obj, allowed, required=()):
    for k in obj:
        if k not in allowed:
            fail(slug, where, f"key {k!r} is not in the format (allowed: {sorted(allowed)})")
    for k in required:
        if k not in obj:
            fail(slug, where, f"missing key {k!r}")


def plain(slug, where, v, extra_bad=None, maxlen=80):
    if not isinstance(v, str) or not v.strip():
        fail(slug, where, f"not a non-empty string: {v!r}")
        return
    if PLAIN_BAD.search(v):
        fail(slug, where, f"not a plain name (parenthesis, ';', ', ' or leading count): {v!r}")
    if extra_bad and extra_bad.search(v):
        fail(slug, where, f"holds more than one name or a qualifier: {v!r}")
    if len(v) > maxlen:
        fail(slug, where, f"name longer than {maxlen} characters: {v!r}")


def check_place(slug, where, p):
    if p is None:
        return
    items = p if isinstance(p, list) else [p]
    if isinstance(p, list) and not p:
        fail(slug, where, "empty place list")
    for x in items:
        if not isinstance(x, str) or not x.strip():
            fail(slug, where, f"bad place {x!r}")
            continue
        parts = [t.strip() for t in x.split("->")]
        if len(parts) > 2:
            fail(slug, where, f"place with more than two ends: {x!r}")
        for t in parts:
            plain(slug, where, t, maxlen=40)


def check_complete(slug, sid, comp, notes):
    """Return 'specific' | 'generic' | 'none' for one complete block (and record failures)."""
    check_keys(slug, f"{sid}.complete", comp, COMPLETE_KEYS, {"source"})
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
    if kind == "generic" and not (comp.get("class_match") or "").strip():
        fail(slug, sid, "generic record without class_match")
    f = RHEA / f"RHEA_{m.group(1)}.tsv"
    if not f.exists():
        fail(slug, sid, f"no raw response for {src}")
        return kind
    rows = f.read_text(encoding="utf-8").splitlines()
    if len(rows) < 2 or not rows[1].startswith(f"RHEA:{m.group(1)}\t"):
        fail(slug, sid, f"raw response {f.name} does not hold the record")
        return kind
    cols = rows[1].split("\t")
    equation, idlist = cols[1], [x for x in cols[-1].split(";") if x]
    ids = set(idlist)
    if comp.get("equation") != equation:
        fail(slug, sid, f"equation differs from the record: {comp.get('equation')!r} vs {equation!r}")
    for side in ("in", "out"):
        for p in comp.get(side, []):
            check_keys(slug, f"{sid}.{side}", p, PARTICIPANT_KEYS, {"name", "chebi", "n"})
            if not isinstance(p.get("n"), int) or p["n"] < 1:
                fail(slug, sid, f"bad n in {p}")
            if not p.get("from_paper") and p.get("chebi") not in ids:
                fail(slug, sid, f"{p.get('chebi')} ({p.get('name')}) not in record {src}")
    # orientation and per-participant coefficients
    sides = parse_sides(equation, idlist)
    rev = bool(comp.get("reversed"))
    if sides is not None:
        inside, outside = ("R", "L") if rev else ("L", "R")
        for side, key in (("in", inside), ("out", outside)):
            listed = {}
            for p in comp.get(side, []):
                if p.get("from_paper") or not p.get("chebi"):
                    continue
                listed[p["chebi"]] = p["n"]
                want = sides[key].get(p["chebi"])
                if want is None:
                    fail(slug, sid, f"{p['name']} {p['chebi']} is on the wrong side of {src} (listed under {side})")
                elif want != p["n"]:
                    fail(slug, sid, f"{p['name']} n={p['n']} but the record has {want} ({src})")
            if kind == "specific":
                for cid in sides[key]:
                    if cid not in listed:
                        fail(slug, sid, f"record participant {cid} of {src} is not listed under {side}")
    elif kind == "specific":
        left, right = equation.split(" = ")
        want_in, want_out = (coeffs(right), coeffs(left)) if rev else (coeffs(left), coeffs(right))
        got_in = sorted(p["n"] for p in comp.get("in", []))
        got_out = sorted(p["n"] for p in comp.get("out", []))
        if got_in != want_in or got_out != want_out:
            fail(slug, sid, f"coefficients {got_in}/{got_out} differ from record {want_in}/{want_out}")
    return kind


def mol_keys(m):
    keys = {nname(m["name"])}
    keys.update(nname(a) for a in m.get("aka", []))
    for ab in re.findall(r"\(([^)]*)\)", m["name"]):
        keys.add(ab.lower().strip())
    return keys


def check_file(slug, paper):
    path = REF / f"{slug}.json"
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        fail(slug, "load", repr(e))
        return None
    check_keys(slug, "top", d, set(TOP_KEYS) | OPTIONAL_TOP, TOP_KEYS)
    text = norm(paper.read_text(encoding="utf-8"))
    nq = 0
    for p, q in walk_quotes(d):
        nq += 1
        if not q.strip():
            fail(slug, p, "empty quote")
        elif norm(q) not in text:
            fail(slug, p, f"quote not in paper text: {q[:90]!r}")
    for p, n in walk_notes(d):
        for q in NOTE_QUOTE.findall(n):
            nq += 1
            if norm(q) not in text:
                fail(slug, p, f"quoted passage in a note is not in the paper text: {q[:90]!r}")

    plain(slug, "organism", d.get("organism"))
    pp = d.get("pathway_place", {})
    check_keys(slug, "pathway_place", pp, PLACE_KEYS, {"value", "basis", "quote"})
    plain(slug, "pathway_place.value", pp.get("value"), maxlen=40)
    if pp.get("basis") not in BASES:
        fail(slug, "pathway_place.basis", f"basis not in {sorted(BASES)}")

    # molecules
    mols = d.get("molecules", [])
    keymap = {}
    for i, m in enumerate(mols):
        check_keys(slug, f"molecules[{i}]", m, MOL_KEYS, {"name", "aka", "chebi"})
        for k in mol_keys(m):
            keymap.setdefault(k, i)
        for c in m.get("chebi", []):
            mm = re.match(r"^CHEBI:(\d+)$", c)
            if not mm:
                fail(slug, f"molecules[{i}]", f"bad ChEBI id {c!r}")
            elif not (CHEBI / f"{mm.group(1)}.json").exists():
                fail(slug, f"molecules[{i}]", f"no saved ChEBI record for {c}")
    all_chebi = {c for m in mols for c in m.get("chebi", [])}

    # steps
    ids = [s.get("id") for s in d.get("steps", [])]
    if len(ids) != len(set(ids)):
        fail(slug, "steps", "duplicate step ids")
    counts = {"specific": 0, "generic": 0, "none": 0}
    stated_names, enzymes = set(), set()
    for s in d.get("steps", []):
        sid = f"steps:{s.get('id')}"
        check_keys(slug, sid, s, STEP_KEYS, STEP_REQUIRED)
        if s.get("kind") not in ("reaction", "transport"):
            fail(slug, sid, f"kind {s.get('kind')!r}")
        if not (s.get("quote") or "").strip():
            fail(slug, sid, "step without quote")
        st = s.get("stated", {})
        check_keys(slug, f"{sid}.stated", st, STATED_KEYS, STATED_REQUIRED)
        for k in ("in", "out", "enzymes", "transporters", "cofactors"):
            for v in st.get(k, []):
                plain(slug, f"{sid}.stated.{k}", v, maxlen=60)
                if k in ("in", "out", "cofactors"):
                    stated_names.add(nname(v))
                    if nname(v) not in keymap:
                        fail(slug, f"{sid}.stated.{k}", f"{v!r} has no molecules entry")
                else:
                    enzymes.add(nname(v))
        check_place(slug, f"{sid}.stated.place", st.get("place"))
        for k in st.get("stoichiometry", {}):
            if nname(k) not in {nname(v) for kk in ("in", "out") for v in st.get(kk, [])}:
                fail(slug, f"{sid}.stated.stoichiometry", f"{k!r} is not a stated in/out name")
        im = s.get("implied")
        if im is not None:
            check_keys(slug, f"{sid}.implied", im, IMPLIED_KEYS)
            for k in ("in", "out", "cofactors"):
                for v in im.get(k, []):
                    plain(slug, f"{sid}.implied.{k}", v, maxlen=60)
                    if nname(v) not in keymap:
                        fail(slug, f"{sid}.implied.{k}", f"{v!r} has no molecules entry")
        comp = s.get("complete", {})
        counts[check_complete(slug, sid, comp, s.get("notes"))] += 1
        for i, alt in enumerate(s.get("complete_alt", [])):
            check_complete(slug, f"{sid}.alt{i}", alt, s.get("notes"))
        for i, part in enumerate(s.get("complete_parts", [])):
            if check_complete(slug, f"{sid}.part{i}", part, s.get("notes")) == "none":
                fail(slug, f"{sid}.part{i}", "a complete_parts block must be a Rhea record")
        if s.get("complete_parts") and comp.get("source") != "unverified":
            fail(slug, sid, "complete_parts only with complete.source 'unverified' (no single record)")
        for blk in [comp] + s.get("complete_alt", []) + s.get("complete_parts", []):
            for side in ("in", "out"):
                for p in blk.get(side, []):
                    if p.get("chebi") and p["chebi"] not in all_chebi:
                        fail(slug, sid, f"{p['name']} {p['chebi']} of a complete block is not in `molecules`")

    # regulation
    seen = set()
    sidset = set(ids)
    for i, r in enumerate(d.get("regulation", [])):
        w = f"regulation[{i}]"
        check_keys(slug, w, r, REG_KEYS, REG_REQUIRED)
        for k in ("regulator", "target"):
            plain(slug, f"{w}.{k}", r.get(k), REG_BAD, maxlen=40)
        if r.get("effect") not in EFFECTS:
            fail(slug, f"{w}.effect", f"effect {r.get('effect')!r} not in {sorted(EFFECTS)}")
        ts = r.get("target_step")
        if not isinstance(ts, list) or not ts or any(x not in sidset for x in ts):
            fail(slug, f"{w}.target_step", f"target_step must be a non-empty list of step ids: {ts!r}")
        key = (r.get("regulator"), r.get("target"), r.get("effect"))
        if key in seen:
            fail(slug, w, f"duplicate link {key}")
        seen.add(key)

    # mentioned_not_placed
    for i, r in enumerate(d.get("mentioned_not_placed", [])):
        w = f"mentioned_not_placed[{i}]"
        check_keys(slug, w, r, MNP_KEYS, MNP_KEYS)
        plain(slug, f"{w}.name", r.get("name"), re.compile(r" and "), maxlen=90)

    # molecule / non-molecule resolution and from_rhea_only
    unresolved, named_elsewhere = set(), set()
    names = [r.get("regulator") for r in d.get("regulation", [])] + [r.get("target") for r in d.get("regulation", [])] \
        + [r.get("name") for r in d.get("mentioned_not_placed", [])]
    for n in names:
        k = nname(n or "")
        if k in keymap:
            named_elsewhere.add(k)
        elif k not in enzymes:
            unresolved.add(n)
    nm = d.get("non_molecules", [])
    if sorted(nm, key=str.lower) != sorted(unresolved, key=str.lower):
        fail(slug, "non_molecules", f"must equal the names that are neither molecules nor step enzymes: extra {sorted(set(nm) - unresolved)}, missing {sorted(unresolved - set(nm))}")
    for n in nm:
        if nname(n) in keymap:
            fail(slug, "non_molecules", f"{n!r} is a molecule")
    for i, m in enumerate(mols):
        ks = mol_keys(m)
        named = any(k in stated_names or k in named_elsewhere for k in ks)
        if bool(m.get("from_rhea_only")) == named:
            fail(slug, f"molecules[{i}] {m['name']}", f"from_rhea_only is {bool(m.get('from_rhea_only'))} but the molecule is {'named' if named else 'not named'} by the paper-side lists")
    return d, nq, counts


def main():
    summary = []
    for slug, paper in PAPERS.items():
        res = check_file(slug, paper)
        if res:
            summary.append((slug, res))
    for slug, (d, nq, c) in summary:
        print(f"{slug:12s} steps={len(d['steps']):2d} specific={c['specific']:2d} generic={c['generic']:2d} none={c['none']:2d}   "
              f"regulation={len(d['regulation']):2d} mentioned={len(d['mentioned_not_placed']):2d} molecules={len(d['molecules']):2d}   (quotes checked in file: {nq})")
    if fails:
        print(f"\nFAIL: {len(fails)} problem(s)")
        for x in fails:
            print(" -", x)
        return 1
    print("\nPASS: format keys, plain names, regulation links, molecule coverage and from_rhea_only hold; every quote occurs verbatim in the paper text; "
          "every complete.source is a retrieved Rhea record (equation, ChEBI ids, sides and coefficients match the saved raw response) or 'unverified' with notes")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
