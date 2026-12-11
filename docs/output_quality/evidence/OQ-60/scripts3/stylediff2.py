"""stylediff2.py <labelA> <labelB>: after removing <style> blocks, which showcase svgs (A vs B) are byte-identical, and for the rest the first differing text."""
import re
import sys
from pathlib import Path

root = Path("C:/t/vis-runs/out/draw")
a, b = sys.argv[1:3]
same = 0
rest = []
for d in sorted((root / b).iterdir()):
    if not d.is_dir() or d.name == "png":
        continue
    for st in ("auto", "bands", "cell", "spine"):
        ta = re.sub(r"<style>.*?</style>", "", (root / a / d.name / (st + ".svg")).read_text(encoding="utf-8"), flags=re.S)
        tb = re.sub(r"<style>.*?</style>", "", (root / b / d.name / (st + ".svg")).read_text(encoding="utf-8"), flags=re.S)
        if ta == tb:
            same += 1
        else:
            i = next((k for k, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
            rest.append((d.name, st, ta[i - 60:i + 80].replace("\n", " "), tb[i - 60:i + 80].replace("\n", " ")))
print("identical without <style>:", same, "of 36; different:", len(rest))
for r in rest:
    print(r[0], r[1], "\n   A:", r[2], "\n   B:", r[3])
