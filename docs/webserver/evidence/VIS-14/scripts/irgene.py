import glob, json, collections
c = collections.Counter(); keys = collections.Counter()
for f in glob.glob("C:/t/vis14-work/replay/c14head/ir/*.json") + glob.glob("C:/t/vis14-work/show/head/*/pwml_ir.json"):
    for p in (json.load(open(f, encoding="utf-8")).get("entities") or {}).get("proteins") or []:
        mi = p.get("mapped_ids") or {}
        u = mi.get("uniprot") or p.get("uniprot")
        keys.update(p.keys())
        if not u: c["no_uniprot"] += 1; continue
        c["uniprot"] += 1
        if mi.get("gene_name") or p.get("gene_name"): c["mapped_gene"] += 1
        elif any(isinstance(x, dict) and x.get("uniprot") == u and x.get("gene_name") for x in (p.get("mapping_meta") or {}).get("candidates") or []): c["cand_gene"] += 1
        else: c["none"] += 1
print(dict(c)); print(dict(keys))
