"""F5: independent tally, no F2 code. Which species the SBML marks (t2pw:noDatabaseId) and which nodes the drawing marks (data-noid), by name.
Usage: python list_flagged.py <run folder> <out.json>"""
import json
import re
import sys
from pathlib import Path

folder, out = Path(sys.argv[1]), Path(sys.argv[2])
res = {}
for d in sorted(p for p in folder.iterdir() if p.is_dir() and (p / "served.sbml").is_file()):
    sbml = (d / "served.sbml").read_text(encoding="utf-8")
    sp = re.findall(r'<species [^>]*?name="([^"]*)"[^>]*>(.*?)</species>', sbml, re.S)
    marked = sorted({n for n, body in sp if "t2pw:noDatabaseId" in body})
    has_rdf_id = sorted({n for n, body in sp if re.search(r'identifiers\.org/(chebi|uniprot)/', body)})
    svg = (d / "auto.svg").read_text(encoding="utf-8")
    nodes = re.findall(r'<g class="n [^"]*" data-ent="([a-z_]+:[a-z_0-9]+)"[^>]*?data-noid="1"[^>]*><title>([^<\n]*)', svg)
    drawn_marked = sorted({re.sub(r"\s*\(\d+ rows? in data share this name\)", "", t).replace(" [compound]", "") for _e, t in nodes})
    res[d.name] = {"sbml_marked_names": marked, "sbml_species_with_chebi_or_uniprot_id": has_rdf_id,
                   "marked_and_has_id_in_sbml": sorted(set(marked) & set(has_rdf_id)),
                   "drawing_marked_names": drawn_marked, "drawing_marked_node_count": len(nodes),
                   "legend_has_line": "no database id: the paper names it" in svg}
out.write_text(json.dumps(res, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")
for k, v in res.items():
    print(k, "SBML marked", len(v["sbml_marked_names"]), "| marked AND carries chebi/uniprot id:", v["marked_and_has_id_in_sbml"], "| drawing marked names", len(v["drawing_marked_names"]),
          "nodes", v["drawing_marked_node_count"], "| legend", v["legend_has_line"])
    print("   SBML:", v["sbml_marked_names"])
    print("   draw:", v["drawing_marked_names"])
