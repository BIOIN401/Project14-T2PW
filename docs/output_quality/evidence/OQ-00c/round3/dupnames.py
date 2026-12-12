import re, sys
import xml.etree.ElementTree as ET
from collections import Counter
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "C:/t/oq/OQ-00c/src")
from t2pw.vision.checks import layout_metrics as LM
for f in sys.argv[1:]:
    svg = open(f, encoding="utf-8").read()
    root = ET.fromstring(svg)
    view = next(g for g in root.iter() if LM._local(g) == "g" and "view-core" in LM._classes(g))
    per, per2, coeff = Counter(), Counter(), set()
    for g in view.iter():
        ent = (g.get("data-ent") or "") if LM._local(g) == "g" else ""
        if ent.startswith("compound:"):
            name = LM._norm(" ".join((t.text or "").strip() for t in g if LM._local(t) == "text" and "chip" not in LM._classes(t)))
            if name not in LM.CURRENCY:
                per[ent] += 1
            n2 = re.sub(r"^\d+(?:\.\d+)?\s+", "", name)
            if n2 not in LM.CURRENCY:
                per2[ent] += 1
            if n2 != name:
                coeff.add((name, n2, n2 in LM.CURRENCY))
    print(f.split("/out/oq/")[-1], "metric now:", LM.svg_layout_metrics(svg)["duplicate_names"], "| recount now:", sum(n - 1 for n in per.values() if n > 1),
          "| with the leading coefficient stripped:", sum(n - 1 for n in per2.values() if n > 1))
    print("   names with a leading coefficient:", sorted(coeff)[:12], "n=", len(coeff))
