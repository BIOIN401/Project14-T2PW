"""cmp15.py A B: every (pathway, style) SVG of rv1/out/A vs rv1/out/B; lists what differs (badge moves, captions, titles, css, other)."""
import re, sys
from pathlib import Path
R = Path("C:/t/vis-runs/scratch/oq/OQ-76/rv1/out")
A, B = sys.argv[1:3]
BADGE = re.compile(r'<g class="badge"><rect x="([\d.\-]+)" y="([\d.\-]+)"[^>]*/><text[^>]*>([^<]*)</text></g>')
CHIP = re.compile(r'<text class="chip" x="[^"]*" y="[^"]*">([^<]*)</text>')
for d in sorted(p.name for p in (R / A).iterdir()):
    for st in ("auto", "bands", "cell", "spine"):
        a = (R / A / d / (st + ".svg")).read_text(encoding="utf-8"); b = (R / B / d / (st + ".svg")).read_text(encoding="utf-8")
        if a == b:
            continue
        out = []
        ba, bb = BADGE.findall(a), BADGE.findall(b)
        if ba != bb:
            out.append("badges: " + "; ".join("%s (%s,%s)->(%s,%s)" % (x[2], x[0], x[1], y[0], y[1]) for x, y in zip(ba, bb) if x != y))
        ca, cb = CHIP.findall(a), CHIP.findall(b)
        if ca != cb:
            out.append("captions: %s -> %s" % (ca, cb))
        def n(s):
            s = re.sub(r"<style>.*?</style>", "", s, flags=re.S); s = re.sub(r"<title>.*?</title>", "", s, flags=re.S)
            s = BADGE.sub("", s); return CHIP.sub("", s)
        if n(a) != n(b):
            out.append("OTHER")
        elif re.sub(r"<title>.*?</title>", "", a, flags=re.S) != re.sub(r"<title>.*?</title>", "", b, flags=re.S) and not out:
            out.append("titles/css only")
        print(d, st, " | ".join(out) or "titles only")
