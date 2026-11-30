import glob, collections
from lxml import etree
REF = "C:/t/vis-ref/super_pathway_visualizations/super_pathway_visualizations/pwml_markups/"
L = lambda e: e.tag.rsplit("}", 1)[-1] if isinstance(e.tag, str) else ""
tot = collections.Counter(); used_rx = collections.Counter(); used_in_pcv = collections.Counter(); used_int=collections.Counter()
for p in glob.glob(REF + "*.pwml"):
    r = etree.parse(p, etree.XMLParser(recover=True, huge_tree=True)).getroot()
    tpl = {}
    for e in r.iter():
        if L(e) == "compound-location":
            k = {L(c): (c.text or "").strip() for c in e}
            if k.get("hidden") != "true": tpl[k["id"]] = k.get("visualization-template-id")
    for e in r.iter():
        t = L(e)
        if t in ("reaction-visualization","transport-visualization","interaction-visualization","protein-complex-visualization"):
            for c in e.iter():
                if L(c) == "compound-location-id" and c.text in tpl:
                    {"reaction-visualization":used_rx,"transport-visualization":used_rx,"interaction-visualization":used_int,"protein-complex-visualization":used_in_pcv}[t][tpl[c.text]] += 1
print("rx/transport", used_rx.most_common(8)); print("interaction", used_int.most_common(5)); print("pcv", used_in_pcv.most_common(5))
