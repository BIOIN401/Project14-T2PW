"""VIS-13 audit step 1 (offline): every compound record written in the corpus (97) + showcase (8 + ent-item6) PWMLs,
with every database id it carries, plus the IR mapping context. usage: collect.py OUT.json CORPUS_PWML_DIR CORPUS_IR_DIR SHOW_DIR ITEM6_DIR"""
import glob, json, os, sys
from lxml import etree
out, cp, ci, sd, i6 = sys.argv[1:6]
IDS = ["hmdb-id", "kegg-id", "chebi-id", "pubchem-cid", "cas", "biocyc-id", "chemspider-id", "drugbank-id", "pwc-id"]

def pairs():
    for p in sorted(glob.glob(cp + "/*.pwml"), key=lambda x: int(os.path.basename(x).split(".")[0])):
        idx = os.path.basename(p).split(".")[0]
        yield "corpus/" + idx, p, ci + "/" + idx + ".pwml_ir.json"
    for d in sorted(glob.glob(sd + "/*/")) + sorted(glob.glob(i6 + "/*/")):
        s = os.path.basename(d.rstrip("/\\"))
        yield "show/" + s, d + "pathway.pwml", d + "pwml_ir.json"

rows = []
for label, pw, irp in pairs():
    root = etree.parse(pw, etree.XMLParser(recover=True, huge_tree=True)).getroot()
    comps = [c for c in root.iter("compound") if c.getparent() is not None and c.getparent().tag == "compounds"]
    ir = json.load(open(irp, encoding="utf-8"))
    recs = [r for r in (ir.get("entities") or {}).get("compounds") or [] if isinstance(r, dict)]
    assert len(recs) == len(comps), (label, len(recs), len(comps))
    for i, (c, r) in enumerate(zip(comps, recs)):
        mm = r.get("mapping_meta") or {}
        pid = r.get("pw_compound_id") or r.get("pathbank_compound_id")
        wid = int(c.findtext("id"))
        row = {"file": label, "i": i, "name": (c.findtext("name") or "").strip(), "ir_name": r.get("name"),
               "written_id": wid, "pathbank_id": wid if pid and int(pid) == wid else None,
               "ids": {k: (c.findtext(k) or "").strip() for k in IDS if (c.findtext(k) or "").strip()},
               "synonyms": r.get("synonyms") or [], "short_name": r.get("short_name"),
               "db_status": r.get("db_status"), "rule": mm.get("chosen_rule"), "resolution": mm.get("resolution"),
               "resolved_name": mm.get("resolved_name"), "meta_pid": mm.get("pathbank_compound_id"),
               "mapped_ids": r.get("mapped_ids") or {},
               "candidates": [{k: x.get(k) for k in ("pathbank_compound_id", "name", "short_name", "score", "mapped_ids")} for x in (mm.get("candidates") or [])[:6] if isinstance(x, dict)],
               "db_row_name": (r.get("db_row") or {}).get("name") if isinstance(r.get("db_row"), dict) else None}
        rows.append(row)
json.dump(rows, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("records", len(rows), "with PathBank id", sum(1 for r in rows if r["pathbank_id"]), "files", len({r["file"] for r in rows}))
