"""Source clients the old clean_model fill did not have, written for slim in the same style as sources.py.

Each takes a Fetcher (lookup/http.py, usually wrapped by lookup/cache.py) and returns plain dicts or lists.
None or [] means not found. Endpoints and query forms come from the old repo:
- UniProt search fields and query plan: src/t2pw/mapping/map_ids.py (protein name ladder) at 7d6d9dce
- NCBI Gene query: src/t2pw/mapping/map_ids.py `"N"[Gene Name] AND txidT[Organism:exp]`
- RNAcentral EBI Search query: src/t2pw/mapping/map_ids.py `gene:"N" AND TAXONOMY:T`
- PubChem PUG REST base: src/t2pw/render (structure images). The name lookup is new.
No KEGG (policy P-17). No HMDB (answers 403). No legacy ChEBI SOAP (retired).
"""
from __future__ import annotations

import re
import urllib.parse
from typing import Any, Dict, List, Optional

from .sources import EUTILS, UNIPROT, _names

PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/"
RNACENTRAL = "https://www.ebi.ac.uk/ebisearch/ws/rest/rnacentral"
UNIPROT_FIELDS = "accession,protein_name,gene_names,organism_name,reviewed,organism_id,ec"


def uniprot_search(f: Any, query: str, size: int = 10) -> List[Dict[str, Any]]:
    """Free UniProt query -> [{accession, protein_name, synonyms, gene_names, organism, taxon_id, reviewed, ec_numbers}]."""
    d = f.get_json(f"{UNIPROT}/search", {"query": query, "fields": UNIPROT_FIELDS, "format": "json", "size": size})
    out = []
    for r in (d or {}).get("results") or []:
        pd = r.get("proteinDescription") or {}
        rec, alts = pd.get("recommendedName") or {}, pd.get("alternativeNames") or []
        sub = pd.get("submissionNames") or []
        names = _names(rec) + [x for a in alts + sub for x in _names(a)]
        shorts = [s["value"] for a in [rec] + alts for s in a.get("shortNames") or []]
        genes, gsyn = [], []
        for g in r.get("genes") or []:
            if isinstance(g.get("geneName"), dict):
                genes.append(g["geneName"]["value"])
            gsyn += [s["value"] for s in g.get("synonyms") or []] + [s["value"] for s in g.get("orderedLocusNames") or []]
        ecs = [e["value"] for n in [rec] + alts for e in n.get("ecNumbers") or []]
        org = r.get("organism") or {}
        out.append({"accession": r.get("primaryAccession"), "protein_name": (names or [None])[0],
                    "synonyms": list(dict.fromkeys(names[1:] + shorts)), "gene_names": genes,
                    "gene_synonyms": list(dict.fromkeys(gsyn)), "organism": org.get("scientificName", ""),
                    "taxon_id": str(org.get("taxonId", "")) or None, "ec_numbers": list(dict.fromkeys(ecs)),
                    "reviewed": str(r.get("entryType", "")).startswith("UniProtKB reviewed")})
    return [x for x in out if x["accession"]]


def pubchem_by_name(f: Any, name: str) -> List[Dict[str, Any]]:
    """PubChem compounds whose name or synonym is ``name`` -> [{cid, formula, inchikey, iupac}]. PubChem's name lookup
    is exact on its synonym list, which is broad, so callers treat more than one CID as ambiguous."""
    n = str(name or "").strip()
    if not n:
        return []
    url = PUBCHEM + "name/" + urllib.parse.quote(n, safe="") + "/property/MolecularFormula,InChIKey,IUPACName/JSON"
    d = f.get_json(url)
    rows = ((d or {}).get("PropertyTable") or {}).get("Properties") or []
    return [{"cid": str(r.get("CID")), "formula": r.get("MolecularFormula"), "inchikey": r.get("InChIKey"),
             "iupac": r.get("IUPACName")} for r in rows if r.get("CID")]


def pubchem_chebi_ids(f: Any, cid: str) -> List[str]:
    """ChEBI ids PubChem lists among the synonyms of one CID ("CHEBI:15422")."""
    if not re.match(r"^\d+$", str(cid)):
        return []
    d = f.get_json(PUBCHEM + f"cid/{cid}/synonyms/JSON")
    info = ((d or {}).get("InformationList") or {}).get("Information") or []
    syn = [s for i in info for s in i.get("Synonym") or []]
    return list(dict.fromkeys(s.upper() for s in syn if re.match(r"^CHEBI:\d+$", s, re.I)))


def ncbi_gene_ids(f: Any, name: str, taxon: Any) -> List[str]:
    """NCBI Gene ids for an exact gene name within a taxon (descendants included)."""
    if not name or not re.match(r"^\d+$", str(taxon or "")):
        return []
    term = f'"{name}"[Gene Name] AND txid{taxon}[Organism:exp]'
    d = f.get_json(EUTILS + "esearch.fcgi", {"db": "gene", "term": term, "retmode": "json", "retmax": 5})
    return [str(x) for x in ((d or {}).get("esearchresult") or {}).get("idlist") or []]


def rnacentral_ids(f: Any, name: str, taxon: Any) -> List[str]:
    """RNAcentral ids for a gene name within a taxon, through EBI Search."""
    if not name or not re.match(r"^\d+$", str(taxon or "")):
        return []
    d = f.get_json(RNACENTRAL, {"query": f'gene:"{name}" AND TAXONOMY:{taxon}', "format": "json", "size": 5})
    return [str(e.get("id")) for e in (d or {}).get("entries") or [] if e.get("id")]


def ncbi_taxon_lineage(f: Any, taxon: Any) -> Optional[Dict[str, Any]]:
    """Scientific name, rank, lineage, a Prokaryote/Eukaryote class and, below species rank, "up": [(id, name)] of the ancestors
    up to the species, nearest first, for one taxon id (efetch taxonomy XML)."""
    if not re.match(r"^\d+$", str(taxon or "")):
        return None
    t = f.get_text(EUTILS + "efetch.fcgi", {"db": "taxonomy", "id": str(taxon), "retmode": "xml"})
    if not t or "<Taxon>" not in t:
        return None

    def first(tag: str) -> str:
        m = re.search(rf"<{tag}>(.*?)</{tag}>", t, re.S)
        return m.group(1).strip() if m else ""

    lineage = first("Lineage")
    cls = "Eukaryote" if "Eukaryota" in lineage else ("Prokaryote" if re.search(r"Bacteria|Archaea", lineage) else "")
    up = re.findall(r"<TaxId>(\d+)</TaxId>\s*<ScientificName>([^<]*)</ScientificName>\s*<Rank>([^<]*)</Rank>", t)  # the ancestors, root first
    at = next((n for n, x in enumerate(up) if x[2] == "species"), len(up))
    return {"name": first("ScientificName"), "rank": first("Rank"), "lineage": lineage, "classification": cls, "up": [x[:2] for x in up[at:][::-1]]}
