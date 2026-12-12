"""cmp14.py: oq76-k against the OQ-50 baselines (oq50-head13 for 5 pathways, oq50-head9j for 9): what moved per slug and file."""
import difflib
import re
from pathlib import Path

R = Path("C:/t/vis-runs/out/oq")
slugs = ["artemisinin", "biotin", "ceramide-sphingolipid", "chlorophyll", "coenzyme-a", "ent-item6", "enterobactin", "furochromone", "irinotecan",
         "irinotecan_live", "lipid-a", "menaquinone", "sour-taste", "urea_cycle"]
for slug in slugs:
    new = R / ("oq76-kn-" + {"irinotecan": "irino", "urea_cycle": "urea"}.get(slug, slug))
    kb = "oq76-kb-" + {"irinotecan": "irino", "urea_cycle": "urea"}.get(slug, slug)
    base = next((R / b / slug for b in (kb,) if (R / b / slug / "served.sbml").is_file()), None)
    print("==", slug, base.parent.name if base else "NO BASE")
    if base is None:
        continue
    for f in ("served.sbml", "checks.json", "drawing.json", "auto.svg", "bands.svg", "cell.svg", "spine.svg"):
        a, b = (base / f).read_text(encoding="utf-8"), (new / slug / f).read_text(encoding="utf-8")
        if f.endswith(".svg"):
            a, b = [re.sub(r"<style>.*?</style>", "", x, flags=re.S) for x in (a, b)]
        if a == b:
            print("   %-14s identical" % f)
            continue
        d = [l for l in difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm="", n=0) if l[:1] in "+-" and l[:3] not in ("+++", "---")]
        print("   %-14s DIFFERS: %d changed lines" % (f, len(d)))
        for l in d[:6]:
            print("        " + l[:230])
