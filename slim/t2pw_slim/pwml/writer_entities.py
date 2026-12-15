"""PWML entity sections: species, places, biological states, compounds, nucleic acids, proteins, complexes.

Field order per element follows src/t2pw/pwml/writer.py at 7d6d9dce (compounds 1580-1600, protein
complexes 1814-1822) and the PathBank export samples. Reads pwml_ready only.
"""
from __future__ import annotations

import re

from .writer_xml import Doc

_SECTION = {"subcellular-location": "subcellular-locations", "cell-type": "cell-types", "tissue": "tissues"}
_STATE_FIELD = {"subcellular-location": "subcellular-location-id", "cell-type": "cell-type-id", "tissue": "tissue-id"}


def _num(v) -> int | None:
    m = re.search(r"(\d+)", str(v or ""))
    return int(m.group(1)) if m else None


def species(doc: Doc) -> None:
    sp = doc.p.get("species") or {}
    doc.sec["species"].append({"id": 1, "name": sp.get("name") or doc.r.get("organism") or "",
                               "taxonomy-id": str(sp.get("taxon") or "") or None,
                               "classification": sp.get("classification"), "common-name": None})
    ph = doc.p.get("placeholder")
    if ph and ph.get("taxon") != sp.get("taxon"):
        # PathBank's Unknown protein is stored under Arabidopsis; its species row lets the importer find it.
        doc.sec["species"].append({"id": 2, "name": ph["species_name"], "taxonomy-id": str(ph["taxon"]),
                                   "classification": "Eukaryote", "common-name": None})
    doc.ids.used.update({1, 2})


def places_and_states(doc: Doc) -> None:
    places = doc.p.get("places") or {}
    place_num: dict[str, tuple[str, int]] = {}
    for st in doc.p.get("states") or []:
        key = st["place"]
        info = places.get(key)
        if info is None:
            continue
        if key not in place_num:
            pid = doc.ids.next()
            doc.sec[_SECTION[info["kind"]]].append({"id": pid, "name": info["name"],
                                                     "ontology-id": info.get("ontology_id")})
            place_num[key] = (info["kind"], pid)
        kind, pid = place_num[key]
        sid = doc.ids.next()
        row = {"id": sid, "tissue-id": None, "subcellular-location-id": None, "species-id": doc.species_id,
               "cell-type-id": None, "pwbs-id": f"PW_BS{sid:06d}", "name": st["name"]}
        row[_STATE_FIELD[kind]] = pid
        doc.sec["biological-states"].append(row)
        doc.state[key] = sid


def compounds(doc: Doc) -> None:
    nucleic = {n["id"]: n["type"] for n in doc.p.get("nucleic_acids") or []}
    for c in doc.r.get("compounds") or []:
        if c["id"] in nucleic:
            nid = doc.ids.next("nucleic")
            doc.num[c["id"]], doc.kind[c["id"]] = nid, "NucleicAcid"
            doc.sec["nucleic-acids"].append({"id": nid, "name": c["name"], "nucleic-acid-type": nucleic[c["id"]],
                                             "description": None, "element-states": []})
            continue
        pb = _num(c.get("pathbank"))
        cid = (doc.ids.take(pb) if pb else None) or doc.ids.next("compound")
        doc.num[c["id"]], doc.kind[c["id"]] = cid, "Compound"
        item = {"id": cid, "name": c["name"], "description": None, "cas": c.get("cas")}
        if pb and pb == cid:
            item["pwc-id"] = f"PW_C{pb:06d}"
        item.update({
            "element-states": [],
            "hmdb-id": c.get("hmdb"), "kegg-id": c.get("kegg"),
            "chebi-id": str(c["chebi"]).replace("CHEBI:", "") if c.get("chebi") else None,
            "pubchem-cid": str(c["pubchem"]).replace("CID:", "") if c.get("pubchem") else None,
            "drugbank-id": c.get("drugbank"),
            "moldb-smiles": c.get("smiles") or "", "moldb-formula": c.get("formula") or "",
            "moldb-inchikey": c.get("inchikey") or "",
            "moldb-formal-charge": c.get("charge"),
            "synonyms": [s for s in c.get("synonyms") or [] if s != c["name"]][:20],
        })
        doc.sec["compounds"].append(item)


def proteins(doc: Doc) -> None:
    ph = doc.p.get("placeholder") or {}
    genes = set(doc.p.get("gene_labels") or [])
    sp_taxon = (doc.p.get("species") or {}).get("taxon")
    singles = [p for p in doc.r.get("proteins") or [] if not p.get("members")]
    cxs = [p for p in doc.r.get("proteins") or [] if p.get("members")]
    for p in singles:
        if ph and p["id"] == ph.get("id"):
            pid = doc.ids.take(ph["pathbank_protein_id"]) or doc.ids.next("protein")
        else:
            pid = doc.ids.next("protein")
        doc.num[p["id"]], doc.kind[p["id"]] = pid, "Protein"
        species_id = 2 if (ph and p["id"] == ph.get("id") and ph.get("taxon") != sp_taxon) else doc.species_id
        doc.sec["proteins"].append({
            "id": pid, "name": p["name"], "uniprot-id": p.get("uniprot"), "description": "", "hmdbp-id": "",
            "gene-name": p.get("gene") or (p["name"] if p["id"] in genes else ""), "locus": "",
            "drugbank-id": p.get("drugbank"), "genbank-id": "", "species-id": species_id,
            "ec-numbers": list(p.get("ec") or []), "synonyms": None, "element-states": []})
    for cx in cxs:
        cid = doc.ids.next("complex")
        doc.num[cx["id"]], doc.kind[cx["id"]] = cid, "ProteinComplex"
    for cx in cxs:
        members = [{"id": doc.ids.next(), "protein-id": doc.num[m], "stoichiometry": 1}
                   for m in cx["members"] if doc.kind.get(m) == "Protein"]
        cid = doc.num[cx["id"]]
        doc.sec["protein-complexes"].append({
            "id": cid, "name": cx["name"], "species-id": doc.species_id, "pwp-id": f"PW_P{cid:06d}",
            "protein_complex-proteins": members, "protein_complex-cofactors": [], "element-states": []})


def entities(doc: Doc) -> None:
    species(doc)
    places_and_states(doc)
    compounds(doc)
    proteins(doc)
