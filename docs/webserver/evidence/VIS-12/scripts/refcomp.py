import glob, collections, re, sys
from lxml import etree
REF = "C:/t/vis-ref/super_pathway_visualizations/super_pathway_visualizations/pwml_markups/"
L = lambda e: e.tag.rsplit("}", 1)[-1] if isinstance(e.tag, str) else ""
cnt = collections.Counter(); dims = collections.defaultdict(collections.Counter)
for p in glob.glob(REF + "*.pwml"):
    r = etree.parse(p, etree.XMLParser(recover=True, huge_tree=True)).getroot()
    for e in r.iter():
        if L(e) == "compound-location":
            k = {L(c): (c.text or "").strip() for c in e}
            if k.get("hidden") == "true": continue
            t = k.get("visualization-template-id"); cnt[t] += 1
            dims[t][(k.get("width"), k.get("height"), k.get("scale-x"), k.get("scale-y"))] += 1
for t, n in cnt.most_common(25):
    print(t, n, dims[t].most_common(4))
