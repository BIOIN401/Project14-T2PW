"""tipcheck.py <kit-label>: every entity drawing's tooltip "known place: X" against the SBML species notes (same source), all 4 styles, 14 pathways.
A drawn entity whose name has an SBML known-place note and NO drawing (in any one style) carrying that note is listed; so is a tooltip note no SBML species carries."""
import html
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

root = Path("C:/t/vis-runs/out/oq") / sys.argv[1]
T2 = "{urn:t2pw:clean-model:1}"
bad = 0
for sd in sorted(p for p in root.iterdir() if p.is_dir()):
    sb = ET.fromstring((sd / "served.sbml").read_bytes())
    notes = {}
    for s in sb.iter():
        if s.tag.endswith("}species"):
            for k in s.iter(T2 + "knownPlace"):
                notes.setdefault(s.get("name"), set()).add((k.text or "").strip())
    for style in ("auto", "bands", "cell", "spine"):
        svg = (sd / (style + ".svg")).read_text(encoding="utf-8")
        seen, n_pill = {}, 0
        for m in re.finditer(r'<g class="n (?:protein|complex|compound|nucleic)[^"]*" data-ent="([^"]*)"[^>]*>\s*<title>([^<]*)</title>', svg):
            tip = html.unescape(m.group(2))
            name = tip.split("\n")[0].split(" (")[0].strip()
            kp = re.search(r"known place: (.*)", tip)
            seen.setdefault(name, set()).add(re.sub(r"\s*\[[^\]]*\]$", "", kp.group(1).strip()) if kp else None)
        for name, got in sorted(seen.items()):
            want = notes.get(name, set())
            carried = {g for g in got if g}
            if want and not carried:
                bad += 1
                print("MISSING %s %s %s: SBML notes %s, no drawing carries one" % (sd.name, style, name, sorted(want)))
            for g in carried - want:
                bad += 1
                print("EXTRA   %s %s %s: tooltip %r is in no SBML note %s" % (sd.name, style, name, g, sorted(want)))
        print("ok-count %s %s: %d named drawings, %d with a note" % (sd.name, style, len(seen), sum(1 for g in seen.values() if any(g))))
print("PROBLEMS", bad)
