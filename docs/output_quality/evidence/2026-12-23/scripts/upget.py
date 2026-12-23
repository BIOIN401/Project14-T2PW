import json
from fx import F, S
f = F()
for code, tax in (("hsa", 9606), ("eco", 83333), ("sce", 559292), ("ath", 3702)):
    t = f.get_text("https://rest.uniprot.org/uniprotkb/stream", {"query": f"cc_pathway:* AND organism_id:{tax} AND reviewed:true",
        "fields": "accession,gene_names,protein_name,ec,cc_pathway,cc_catalytic_activity", "format": "json"})
    (S / f"up/{code}.json").write_text(t); print(code, len(json.loads(t)["results"]))
