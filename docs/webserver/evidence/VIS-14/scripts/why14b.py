import json
ec = json.load(open("C:/t/vis14/data/enrichment_cache.json", encoding="utf-8"))["proteins"]
for a in ("A0AA48KRD2", "F2D0F4", "A0A6H2TX00", "P0AEJ2"):
    e = ec.get("uniprot:" + a); print(a, json.dumps((e or {}).get("parsed", e))[:400] if e else None)
