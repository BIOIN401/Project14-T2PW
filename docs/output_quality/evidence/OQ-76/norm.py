"""After removing every <title>, every badge group and every chip text, is the head SVG byte-identical to the parent's? (what else moved?)"""
import re
from pathlib import Path

R = Path("C:/t/vis-runs/out/oq")
for slug in ["ceramide-sphingolipid", "coenzyme-a", "ent-item6", "enterobactin", "lipid-a", "sour-taste"]:
    kb = "oq76-kb-" + slug
    kn = "oq76-kn-" + slug
    for st in ("auto", "bands", "cell", "spine"):
        def n(p):
            s = Path(p).read_text(encoding="utf-8")
            s = re.sub(r"<style>.*?</style>", "", s, flags=re.S)
            s = re.sub(r"<title>.*?</title>", "", s, flags=re.S)
            s = re.sub(r'<g class="badge"><rect[^>]*/><text[^>]*>same as [^<]*</text></g>', "", s)
            s = re.sub(r'<text class="chip" x="[^"]*" y="[^"]*">[^<]*</text>', "", s)  # the new beside-the-box caption (no text-anchor)
            return s
        same = n(R / kb / slug / (st + ".svg")) == n(R / kn / slug / (st + ".svg"))
        print(slug, st, "IDENTICAL apart from titles, same-as tags, new caption" if same else "OTHER DIFFERENCES")
