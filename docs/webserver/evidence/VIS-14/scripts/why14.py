import json
for n, nm in (("124", "HvLAC1"), ("139", "CYP79D71")):
    d = json.load(open(f"C:/t/vis14-work/replay/c14head/ir/{n}.pwml_ir.json", encoding="utf-8"))
    for p in d["entities"]["proteins"]:
        if p["name"] == nm:
            print({k: p[k] for k in p if k in ("name", "uniprot", "gene_name", "uniprot_gene_names", "uniprot_gene_acc", "mapped_ids")})
            mm = p.get("mapping_meta") or {}
            print("cands", [(c.get("uniprot"), c.get("gene_name")) for c in mm.get("candidates") or []])
