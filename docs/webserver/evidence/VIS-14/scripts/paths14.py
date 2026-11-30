"""VIS-14 round 2: by which evidence each UniProt protein of the corpus / showcase IRs qualifies for a gene label (symbol-shaped names only)."""
import collections, glob, json, sys
sys.path.insert(0, "C:/t/vis14/src")
from t2pw.pwml.writer import _is_symbol, _known_gene_symbol
c = collections.Counter()
for grp, pat in (("corpus", "C:/t/vis14-work/replay/c14head/ir/*.pwml_ir.json"), ("show", "C:/t/vis14-work/show/head/*/pwml_ir.json")):
    for f in glob.glob(pat):
        for p in (json.load(open(f, encoding="utf-8")).get("entities") or {}).get("proteins") or []:
            mi = p.get("mapped_ids") or {}; u = mi.get("uniprot") or p.get("uniprot") or p.get("uniprot_id")
            if not u or not _is_symbol(str(p.get("name") or "")): continue
            u = str(u); c[grp + ":symbol_shaped_uniprot"] += 1
            a = bool(p.get("uniprot_gene_names")) and str(p.get("uniprot_gene_acc") or "") == u
            b = _known_gene_symbol({k: v for k, v in p.items() if k not in ("uniprot_gene_names", "uniprot_gene_acc")}, mi, u)
            bare = bool(str(p.get("gene_name") or "").strip())
            c[grp + (":enrichment_and_mapping" if a and b else ":enrichment_only" if a else ":mapping_only" if b else ":bare_gene_name_only" if bare else ":no_evidence")] += 1
for k, v in sorted(c.items()): print(k, v)
