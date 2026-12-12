"""dupnames.py <svg-base> <svg-head>: the drawn compounds duplicate_names counts, base vs head."""
import sys
import xml.etree.ElementTree as ET
from collections import Counter

sys.path.insert(0, "C:/t/oq/OQ-60/src")
from t2pw.vision.checks import layout_metrics as LM  # noqa: E402

for f in sys.argv[1:]:
    root = ET.fromstring(open(f, encoding="utf-8").read())
    view = next(g for g in root.iter() if LM._local(g) == "g" and "view-core" in LM._classes(g))
    per, names = Counter(), {}
    for g in view.iter():
        ent = (g.get("data-ent") or "") if LM._local(g) == "g" else ""
        if ent.startswith("compound:"):
            name = LM._norm(" ".join((t.text or "").strip() for t in g if LM._local(t) == "text" and "chip" not in LM._classes(t)))
            if name not in LM.CURRENCY:
                per[ent] += 1
                names.setdefault(ent, []).append(name)
    print(f, sum(n - 1 for n in per.values() if n > 1))
    for e, n in per.items():
        if n > 1:
            print("  ", e, n, names[e])
