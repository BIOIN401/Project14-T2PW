"""sbml_v34.py <tree> <slug> <outdir>: served SBML (regen.py way) + validate.py checks, for one pathway. Reads <outdir>/inputs.json.
Writes <outdir>/served.sbml and <outdir>/sbml_report.json; prints one SBML line. an() is copied unchanged from vis31/validate.py."""
import collections
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import libsbml as L

tree, slug, outdir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
sys.path.insert(0, tree + "/src")
SBML = "{http://www.sbml.org/sbml/level3/version2/core}"
T2 = "{urn:t2pw:clean-model:1}"
RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
BQ = "{http://biomodels.net/biology-qualifiers/}"
CONFIRMED = {"matched", "matched_offline_name_index"}
LEGACY = "legacy_pathwhiz_id_unverified"



def rows(payload_path):
    p = json.load(open(payload_path, encoding="utf-8"))
    ents = p["entities"]
    comp = {r["name"]: r for r in ents.get("compounds", []) if isinstance(r, dict) and "name" in r}
    prot = {r["name"]: r for r in ents.get("proteins", []) if isinstance(r, dict) and "name" in r}
    title = ((p.get("final_payload_pathway") or {}).get("title") or {}).get("value")
    return comp, prot, title


def identity(r):
    st = r.get("identity_status")
    if st is None:
        st = (r.get("mapping_meta") or {}).get("identity_status")
    return st


def an(path, comp, prot):
    txt = Path(path).read_text(encoding="utf-8")
    doc = L.readSBMLFromString(txt)
    doc.checkConsistency()
    sev = collections.Counter()
    byid = collections.Counter()
    for i in range(doc.getNumErrors()):
        e = doc.getError(i)
        sev[e.getSeverityAsString()] += 1
        if e.getSeverity() in (L.LIBSBML_SEV_WARNING, L.LIBSBML_SEV_INFO):
            byid[e.getErrorId()] += 1
    errors = sev.get("Error", 0) + sev.get("Fatal", 0)
    m = doc.getModel()
    root = ET.fromstring(txt.encode("utf-8"))
    mod = root.find(SBML + "model")
    used = set()
    for r in mod.iter(SBML + "reaction"):
        for tag in ("speciesReference", "modifierSpeciesReference"):
            for x in r.iter(SBML + tag):
                used.add(x.get("species"))
    sp = list(mod.iter(SBML + "species"))
    is_res = hasPart = unconf = 0
    for q in mod.iter(BQ + "is"):
        is_res += len(list(q.iter(RDF + "li")))
    for q in mod.iter(BQ + "hasPart"):
        hasPart += len(list(q.iter(RDF + "li")))
    # unconfirmed bqbiol:is, judged from the payload row of the species' entity and the id's own match type
    for s in sp:
        ent = s.find(SBML + "annotation/" + T2 + "info/" + T2 + "entity")
        kind = ent.get("kind") if ent is not None else None
        row = (comp if kind == "compound" else prot if kind == "protein" else {}).get(s.get("name")) or {}
        ok_row = (row.get("db_status") in CONFIRMED) if kind == "compound" else (identity(row) == "verified") if kind == "protein" else True
        for i in s.iter(T2 + "id"):
            if i.get("qualifier") == "bqbiol:is" and (i.get("matchType") == LEGACY or not ok_row):
                unconf += 1
    for tag in ("compartment", "reaction"):
        for el in mod.iter(SBML + tag):
            for i in el.iter(T2 + "id"):
                if i.get("qualifier") == "bqbiol:is" and i.get("matchType") == LEGACY:
                    unconf += 1
    uu = mod.find(SBML + "annotation/" + T2 + "info/" + T2 + "unusedEntities")
    listed = [e.get("name") for e in uu.findall(T2 + "entity")] if uu is not None else []
    rx = list(mod.iter(SBML + "reaction"))
    return {
        "errors": errors, "warnings": sum(byid.values()), "warnings_by_id": dict(sorted(byid.items())),
        "warnings_excl_80601": sum(v for k, v in byid.items() if k != 80601),
        "species": len(sp), "compartments": len(list(mod.iter(SBML + "compartment"))), "reactions": len(rx),
        "compartment_names": sorted(c.get("name") for c in mod.iter(SBML + "compartment")),
        "bqbiol_is_resources": is_res, "unconfirmed_under_is": unconf, "hasPart": hasPart,
        "species_no_reaction_use": sum(1 for s in sp if s.get("id") not in used),
        "unused_listed": len(listed), "model_name": mod.get("name"),
        "species_names": sorted(s.get("name") for s in sp), "listed_names": sorted(listed),
        "readerrors": doc.getNumErrors() - sum(sev.values()) if False else None,
        "legacy_under_is": sum(1 for i in mod.iter(T2 + "id") if i.get("qualifier") == "bqbiol:is" and i.get("matchType") == LEGACY),
    }



from t2pw.vision import generate as G  # noqa: E402
from t2pw.vision.payload import build_big_payload, big_from_run  # noqa: E402
from t2pw.vision.view import DEFAULT  # noqa: E402
from t2pw.clean_model.builder import read_run_meta  # noqa: E402

info = json.loads((outdir / "inputs.json").read_text(encoding="utf-8"))
rd = info.get("run_dir")
rd_ok = bool(rd) and Path(rd).is_dir()
payload = info["payload"]
big = build_big_payload(json.load(open(payload, encoding="utf-8")))  # show dir: the replay payload; run dir: final_mapped (= big_from_run)
if info["kind"] == "run":
    big = big_from_run(rd)
meta = read_run_meta(rd) if rd_ok else {}
export = G.export_options_from_run(rd) if rd_ok else None
kw = {"export": export, "meta": meta, "offline": True}
import inspect  # noqa: E402
if rd_ok and "run_dir" in inspect.signature(G.generate).parameters:
    kw["run_dir"] = rd
data = G.generate(big, DEFAULT, "sbml", **kw)
(outdir / "served.sbml").write_bytes(data)
comp, prot, title = rows(payload)
r = an(outdir / "served.sbml", comp, prot)
r["title_in_payload"] = title
r["model_name_is_title"] = (r["model_name"] == title) if title else None
r["bytes"] = len(data)
r["run_dir"] = rd
for k in ("species_names", "listed_names"):
    r[k + "_n"] = len(r.pop(k))
(outdir / "sbml_report.json").write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8")
line = ("SBML errors=%s warnings=%s (80601=%s, excl 80601=%s) by_id=%s unconfirmed_under_is=%s is_res=%s species=%s reactions=%s compartments=%s "
        "unused_listed=%s name_is_title=%s model_name=%r" % (r["errors"], r["warnings"], r["warnings_by_id"].get(80601, 0), r["warnings_excl_80601"],
                                                              r["warnings_by_id"], r["unconfirmed_under_is"], r["bqbiol_is_resources"], r["species"],
                                                              r["reactions"], r["compartments"], r["unused_listed"], r["model_name_is_title"],
                                                              (r["model_name"] or "")[:80]))
(outdir / "summary_sbml.txt").write_text(line + chr(10), encoding="utf-8")
print(line)
