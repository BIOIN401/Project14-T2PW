"""cmpcap.py A B: kit labels; per pathway and style, which step captions (badge groups, spine crossing captions) moved, and whether anything else differs"""
import re, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
R = Path("C:/t/vis-runs/out/oq"); A, B = sys.argv[1:3]
BAD = re.compile(r'<g class="badge[^"]*"><rect x="([\d.\-]+)" y="([\d.\-]+)" width="[\d.]+" height="14" rx="7"/><text[^>]*>([^<]*)</text></g>')
XC = re.compile(r'<text class="xcap" x="([\d.\-]+)" y="([\d.\-]+)" text-anchor="middle">([^<]*)</text>')
def strip(s):
    s = re.sub(r"<style>.*?</style>", "", s, flags=re.S); s = BAD.sub("", s); return XC.sub("", s)
tot = 0
for d in sorted(p.name for p in (R / A).iterdir() if (R / A / p.name / "auto.svg").exists()):
    for st in ("auto", "bands", "cell", "spine"):
        a = (R / A / d / (st + ".svg")).read_text(encoding="utf-8"); b = (R / B / d / (st + ".svg")).read_text(encoding="utf-8")
        if a == b: continue
        ma = [(x[2], float(x[0]), float(x[1])) for x in BAD.findall(a)] + [(x[2], float(x[0]), float(x[1])) for x in XC.findall(a)]
        mb = [(x[2], float(x[0]), float(x[1])) for x in BAD.findall(b)] + [(x[2], float(x[0]), float(x[1])) for x in XC.findall(b)]
        moved = [(p, q) for p, q in zip(ma, mb) if p != q] if len(ma) == len(mb) else "COUNT %d->%d" % (len(ma), len(mb))
        other = strip(a) != strip(b)
        tot += 1
        print(d, st, "OTHER-DIFF" if other else "captions only", moved if isinstance(moved, str) else "%d moved: %s" % (len(moved), "; ".join("%s (%.0f,%.0f)->(%.0f,%.0f)" % (p[0][:28], p[1], p[2], q[1], q[2]) for p, q in moved[:6])))
print("files differing:", tot)
