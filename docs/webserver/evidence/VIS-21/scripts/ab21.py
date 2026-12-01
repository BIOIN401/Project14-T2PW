"""VIS-20 A/B over the stored corpus + showcases: what the two readers showed before (base ef0c8c65) and after (head).
Reader 1: app.reaction_evidence._mapping (the review view's id line). Reader 2: vision.payload.grounded_ids.
Every id that disappears is checked against the head PWML written for the same run: the PWML must not carry that value for
that compound (the writer already refuses it). Nothing may appear. usage: ab20.py --src HEADSRC --base BASEDIR --out OUT.json"""
import argparse, glob, importlib.util, json, os, re, sys
from lxml import etree

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--base", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
sys.path.insert(0, a.src)
from t2pw.app import reaction_evidence as new_re  # noqa: E402
from t2pw.vision import payload as new_pl  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod); return mod
base_re = load("base_re", a.base + "/base_re.py")
base_pl = load("base_pl", a.base + "/base_payload.py")

W = "C:/t/vis18-work/ab"
runs = [x for x in json.load(open("C:/t/ev-cm/runlist.json", encoding="utf-8")) if x["q"]]
srcs = []
for i, r in enumerate(runs):
    srcs.append((f"corpus/{i}", r["dir"] + "/final_mapped.json", f"{W}/replay/c18head/pwml/{i}.pwml"))
for d in sorted(glob.glob(f"{W}/show/head/*/")):
    s = os.path.basename(os.path.dirname(d))
    srcs.append((f"show/{s}", d + "final_payload.json", d + "pathway.pwml"))

def norm(kind, v):
    v = str(v).strip().replace("CHEBI:", "").casefold()
    if kind == "hmdb_id":
        m = re.search(r"(\d+)$", v); return str(int(m.group(1))) if m else v
    return v
VTAG = {"chebi": "chebi-id", "kegg": "kegg-id", "hmdb": "hmdb-id", "pubchem": "pubchem-cid", "cas": "cas", "biocyc": "biocyc-id", "chemspider": "chemspider-id", "pathbank_compound": "id"}
PWTAG = {"chebi_id": "chebi-id", "kegg_id": "kegg-id", "hmdb_id": "hmdb-id", "pathbank_compound_id": "id"}
def pw_values(root):
    out = {}
    for c in root.iter("compound"):
        if c.getparent() is not None and c.getparent().tag == "compounds":
            out.setdefault((c.findtext("name") or "").strip().casefold(), []).append(c)
    return out
def ids_of(text):
    return {tuple(m.group(0).replace(" ", "").split("=", 1)) for m in re.finditer(
        r"(?:pathbank_compound_id|chebi_id|kegg_id|hmdb_id|uniprot|pathbank_protein_id|pathbank_protein_complex_id)=[^,;]+", text)}

rep = {"sources": 0, "rows": 0, "review_view_lost": [], "review_view_added": [], "vision_lost": [], "vision_added": [],
       "vision_lost_all_grounding": [], "review_view_changed_rows": 0, "vision_changed_rows": 0,
       "not_in_pwml": [], "vision_checked_in_pwml": 0, "vision_pwml_still_carries": [], "pwml_still_carries": [], "no_pwml": [], "errors": []}
for label, ppath, wpath in srcs:
    if not os.path.exists(ppath):
        rep["errors"].append([label, "payload missing"]); continue
    payload = json.load(open(ppath, encoding="utf-8"))
    pw = pw_values(etree.parse(wpath).getroot()) if os.path.exists(wpath) else None
    if pw is None: rep["no_pwml"].append(label)
    rep["sources"] += 1
    for sect, rows in ((payload.get("entities") or {}).items()):
        if not isinstance(rows, list): continue
        for row in rows:
            if not isinstance(row, dict): continue
            rep["rows"] += 1
            name = str(row.get("name") or "")
            ob, nb = base_re._mapping(name, row), new_re._mapping(name, row)
            if ob != nb:
                rep["review_view_changed_rows"] += 1
                lost, added = ids_of(ob) - ids_of(nb), ids_of(nb) - ids_of(ob)
                for k, v in lost:
                    rec = {"src": label, "section": sect, "name": name, "field": k, "value": v}
                    rep["review_view_lost"].append(rec)
                    comps = (pw or {}).get(name.strip().casefold(), []) if pw is not None else None
                    if comps is None: continue
                    if not comps: rep["not_in_pwml"].append(rec); continue
                    if any(norm(k, c.findtext(PWTAG.get(k, k))) == norm(k, v) for c in comps if k in PWTAG):
                        rep["pwml_still_carries"].append(rec)
                for k, v in added: rep["review_view_added"].append({"src": label, "name": name, "field": k, "value": v})
            og, ng = base_pl.grounded_ids(row), new_pl.grounded_ids(row)
            if og != ng:
                rep["vision_changed_rows"] += 1
                for ns, v in sorted(og - ng):
                    rec = {"src": label, "section": sect, "name": name, "ns": ns, "value": v}
                    rep["vision_lost"].append(rec)
                    tag = VTAG.get(ns)
                    comps = (pw or {}).get(name.strip().casefold()) if pw is not None else None
                    if comps and tag:
                        rep["vision_checked_in_pwml"] += 1
                        if any(norm("hmdb_id" if ns == "hmdb" else ns, c.findtext(tag)) == norm("hmdb_id" if ns == "hmdb" else ns, v) for c in comps):
                            rep["vision_pwml_still_carries"].append(rec)
                for ns, v in sorted(ng - og): rep["vision_added"].append({"src": label, "section": sect, "name": name, "ns": ns, "value": v})
                if og and not ng: rep["vision_lost_all_grounding"].append({"src": label, "name": name})
json.dump(rep, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("AB20_DONE", {k: (len(v) if isinstance(v, list) else v) for k, v in rep.items()})
