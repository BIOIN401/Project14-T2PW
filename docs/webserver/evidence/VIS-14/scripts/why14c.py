import json
d = json.load(open("C:/t/vis14/data/enrichment_cache.json", encoding="utf-8"))
print(list(d.keys())[:5]); ec = d["proteins"]; ks = list(ec)[:5]; print(len(ec), ks)
for a in ("A0AA48KRD2", "F2D0F4", "A0A6H2TX00", "P0AEJ2"):
    hits = [k for k in ec if a in k]; print(a, hits[:3], [json.dumps(ec[k])[:300] for k in hits[:1]])
