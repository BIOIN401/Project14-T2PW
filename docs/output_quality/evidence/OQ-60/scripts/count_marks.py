"""count_marks.py <kit-label>: per study pathway, what the auto drawing (first view) says besides its shape."""
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

NS = "{http://www.w3.org/2000/svg}"
lab = sys.argv[1]
for slug in ("biotin", "irinotecan", "urea_cycle", "artemisinin"):
    f = Path(f"C:/t/vis-runs/out/oq/{lab}/{slug}/auto.svg")
    root = ET.fromstring(f.read_text(encoding="utf-8"))
    view = next(g for g in root.iter(NS + "g") if "view-core" in (g.get("class") or "").split())
    cls = lambda e: (e.get("class") or "").split()  # noqa: E731
    jn = [g for g in view.iter(NS + "g") if "jn" in cls(g) and g.get("data-k")]
    nodes = [g for g in view.iter(NS + "g") if "n" in cls(g) and g.get("data-ent")]
    edges = [p for p in view.iter(NS + "path") if p.get("data-p") and p.get("data-ek")]
    legend = " | ".join("".join(g.itertext()).strip() for g in view.iter(NS + "g") if "legend" in cls(g))
    print(slug, f.parent.name)
    print("  steps", sum("reaction" in cls(g) for g in jn), "transports", sum("transport" in cls(g) for g in jn),
          "| molecule drawings", sum("compound" in cls(n) or n.get("data-ent", "").startswith("compound") for n in nodes), "enzyme drawings",
          sum(n.get("data-ent", "").startswith("protein") for n in nodes))
    print("  db-added molecule drawings", sum(n.get("data-add") is not None for n in nodes), "| db-added lines", sum(e.get("data-add") is not None for e in edges),
          "| coefficient lines", sum(e.get("data-coef") is not None for e in edges),
          "| paper-stated coefficients", sum(e.get("data-coef-src") == "paper" for e in edges), "rhea coefficients", sum(e.get("data-coef-src") == "rhea" for e in edges))
    print("  actor-not-stated drawings", sum(n.get("data-prov") is not None for n in nodes), "| inferred transports", sum(g.get("data-prov") is not None and "transport" in cls(g) for g in jn),
          "| not completed steps", sum(g.get("data-nc") == "1" for g in jn), "| reversible", sum(g.get("data-dir") == "<>" for g in jn),
          "backward", sum(g.get("data-dir") == "<" for g in jn), "| alternative lines", sum(e.get("data-alt") == "1" for e in edges),
          "| place-basis marked steps", sum(g.get("data-pb") is not None for g in jn), "| mismatch notes", sum(int(g.get("data-mism") or 0) for g in jn))
    print("  badges 'in data'", len(re.findall(r"in data", "".join(view.itertext()))), "| 'same as'", len(re.findall(r"same as", "".join(view.itertext()))))
    print("  legend:", legend[:700])
