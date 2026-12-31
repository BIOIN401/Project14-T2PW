# from src/t2pw/clean_model/fill/sources.py:1-262 at 7d6d9dce. Changed: rhea_reactions is unchanged; rhea_all() added (no 30/100 cut).
"""Thin source clients: each takes a Fetcher and returns plain dicts / lists (None = not found).

No KEGG calls (P-17): KEGG ids only ever arrive as cross-references carried by UniProt or ChEBI.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Optional

UNIPROT = "https://rest.uniprot.org/uniprotkb"
CHEBI = "https://www.ebi.ac.uk/chebi/backend/api/public/compound/"
OLS4 = "https://www.ebi.ac.uk/ols4/api/search"  # the current ChEBI API has no exact label/synonym search; OLS4 does
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
RHEA = "https://www.rhea-db.org/rhea"
HMDB_SEARCH = "https://hmdb.ca/unearth/q"
HMDB_ID = re.compile(r"\bHMDB\d{7}\b")

_SAFE = re.compile(r"^[A-Za-z0-9_.\-]+$")
_CHARGED = re.compile(r"\(\d*[+\-−]\)$")
CHEBI_FAMILY_RELATIONS = ("is conjugate acid of", "is conjugate base of", "is tautomer of")  # one molecule, two forms (OQ-40)


def _cf(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s or "").replace("−", "-")).strip().casefold()


# ---- UniProt ------------------------------------------------------------------------------------------------------

def _names(node: Any) -> List[str]:
    return [node["fullName"]["value"]] if isinstance(node, dict) and isinstance(node.get("fullName"), dict) else []


def uniprot_entry(f: Any, accession: str) -> Optional[Dict[str, Any]]:
    d = f.get_json(f"{UNIPROT}/{accession}.json")
    if not isinstance(d, dict) or "primaryAccession" not in d:
        return None
    pd = d.get("proteinDescription") or {}
    rec, alts = pd.get("recommendedName") or {}, pd.get("alternativeNames") or []
    ecs = [e["value"] for n in [rec] + alts for e in n.get("ecNumbers") or []]
    syn = [x for a in alts for x in _names(a)] + [s["value"] for a in [rec] + alts for s in a.get("shortNames") or []]
    genes, gsyn = [], []
    for g in d.get("genes") or []:
        if isinstance(g.get("geneName"), dict):
            genes.append(g["geneName"]["value"])
        gsyn += [s["value"] for s in g.get("synonyms") or []]
    # The Ensembl xref id is a transcript; the protein id is its ProteinId property. `ensembl` holds protein ids only,
    # `ensembl_gene` the transcript and gene ids (written as isEncodedBy). KEGG ids are gene ids too.
    xr: Dict[str, List[str]] = {"kegg_gene": [], "ensembl": [], "ensembl_gene": [], "go": []}
    for x in d.get("uniProtKBCrossReferences") or []:
        db = x.get("database", "")
        if db == "KEGG":
            xr["kegg_gene"].append(x["id"])
        elif db.startswith("Ensembl"):
            props = {p.get("key"): p.get("value") for p in x.get("properties") or []}
            if props.get("ProteinId"):
                xr["ensembl"].append(props["ProteinId"])
            xr["ensembl_gene"] += [x["id"]] + ([props["GeneId"]] if props.get("GeneId") else [])
        elif db == "GO":
            xr["go"].append(x["id"])
    xr = {k: list(dict.fromkeys(v)) for k, v in xr.items()}
    return {"accession": d["primaryAccession"], "protein_name": (_names(rec) or [None])[0], "gene_names": genes,
            "synonyms": list(dict.fromkeys(syn + gsyn)), "ec_numbers": list(dict.fromkeys(ecs)),
            "taxon_id": str((d.get("organism") or {}).get("taxonId", "")) or None, "xrefs": xr,
            "reviewed": str(d.get("entryType", "")).startswith("UniProtKB reviewed")}


def uniprot_by_gene(f: Any, symbol: str, taxon_id: Any) -> List[Dict[str, Any]]:
    """Exact gene symbol within a taxon (descendants included) -> candidate accessions."""
    if not _SAFE.match(str(symbol)) or not re.match(r"^\d+$", str(taxon_id)):
        return []
    d = f.get_json(f"{UNIPROT}/search", {"query": f"gene_exact:{symbol} AND taxonomy_id:{taxon_id}",
                                          "fields": "accession,gene_names,protein_name,organism_id,reviewed,ec",
                                          "format": "json", "size": 10})
    out = []
    for r in (d or {}).get("results") or []:
        gn = [g["geneName"]["value"] for g in r.get("genes") or [] if isinstance(g.get("geneName"), dict)]
        out.append({"accession": r["primaryAccession"], "gene_names": gn,
                    "protein_name": (_names((r.get("proteinDescription") or {}).get("recommendedName")) or [None])[0],
                    "taxon_id": str((r.get("organism") or {}).get("taxonId", "")) or None,
                    "reviewed": str(r.get("entryType", "")).startswith("UniProtKB reviewed")})
    return out


# ---- ChEBI --------------------------------------------------------------------------------------------------------

def chebi_compound(f: Any, chebi_id: Any) -> Optional[Dict[str, Any]]:
    n = re.sub(r"\D", "", str(chebi_id))
    d = f.get_json(f"{CHEBI}{n}/") if n else None
    if not isinstance(d, dict) or "chebi_accession" not in d:
        return None
    cd, st = d.get("chemical_data") or {}, d.get("default_structure") or {}
    xr: Dict[str, List[str]] = {"kegg_compound": [], "hmdb": [], "cas": [], "pubchem": [], "drugbank": []}
    for typ, rows in (d.get("database_accessions") or {}).items():
        for r in rows:
            src, acc = r.get("source_name", ""), str(r.get("accession_number", ""))
            if typ == "CAS":
                xr["cas"].append(acc)
            elif src == "KEGG COMPOUND":
                xr["kegg_compound"].append(acc)
            elif src == "HMDB":
                xr["hmdb"].append(acc)
            elif src == "PubChem":
                xr["pubchem"].append(acc)
            elif src == "DrugBank":
                xr["drugbank"].append(acc)
    xr = {k: list(dict.fromkeys(v)) for k, v in xr.items()}
    syn = [x["name"] for k, rows in (d.get("names") or {}).items() if k != "IUPAC NAME" for x in rows]
    # OQ-40: the relations that say two ChEBI entries are one molecule in two forms (conjugate acid / base, tautomer), and the
    # direct "is a" parents; both directions, from the one record. ``is_r_group`` marks a class placeholder ("an alcohol", "R-H").
    rel = d.get("ontology_relations") or {}
    relations = [{"type": r.get("relation_type"), "id": str(r["init_id" if side == "incoming_relations" else "final_id"])}
                 for side in ("outgoing_relations", "incoming_relations") for r in rel.get(side) or []
                 if r.get("relation_type") in CHEBI_FAMILY_RELATIONS
                 or (side == "outgoing_relations" and r.get("relation_type") == "is a")]
    relations += [{"type": "has child", "id": str(r["init_id"])} for r in rel.get("incoming_relations") or []
                  if r.get("relation_type") == "is a"]  # job 27: a structureless entry's structured children
    return {"id": str(d["id"]), "name": d.get("name"), "ascii_name": d.get("ascii_name"), "formula": cd.get("formula"),
            "charge": cd.get("charge"), "inchikey": st.get("standard_inchi_key"), "smiles": st.get("smiles"),
            "is_r_group": bool(st.get("is_r_group")), "relations": relations,
            "synonyms": list(dict.fromkeys(syn)), "xrefs": xr}


def structured_child(f: Any, num: str) -> Optional[str]:
    """The ChEBI number of the one structured "is a" child of a record that has no structure of its own, else None
    (1-methylxanthine CHEBI:68443 has none; its child 68444 has the InChIKey and the KEGG id the databases use)."""
    info = chebi_compound(f, num)
    if not info or info.get("inchikey"):
        return None
    kids = [r["id"] for r in info.get("relations") or [] if r.get("type") == "has child"]
    if len(kids) > 5:  # a class entry ("peptide") has thousands of children: not one molecule's parent
        return None
    good = [k for k in kids if structured(chebi_compound(f, k))]
    return good[0] if len(good) == 1 else None


def structured(info: Optional[dict[str, Any]]) -> bool:
    """A ChEBI record of one compound: it has an InChIKey and a formula without a "." (not a salt or a group entry)."""
    return bool(info and info.get("inchikey") and info.get("formula") and "." not in info["formula"])


_PDF_MARKS = {**dict.fromkeys(range(0x2010, 0x2016), "-"), 0x2212: "-", 0x2032: "'"}  # a PDF's dashes and prime


def respelled(name: str) -> str:
    """The name as ChEBI spells it (job 137): subscripts as digits, Greek letters as words, a space before a locant of
    "phosphate", "amino"/"hydroxy" written onto the rest. No letter or number is dropped, so a stereo mark stays."""
    s = unicodedata.normalize("NFKC", name).replace("\u00ad", "").translate(_PDF_MARKS)
    s = re.sub(r"(?<=yl)[ -][Cc]oenzyme A\b", "-CoA", s)  # job 402: an acyl "coenzyme A" is "-CoA" in ChEBI
    s = re.sub(r"(amino|hydroxy)[ -](?=(?!acid)[a-z]{4})", r"\1", s)
    s = re.sub(r"[\u0391-\u03c9]", lambda m: unicodedata.name(m[0]).split()[-1].lower(), s)
    return re.sub(r"-(?=\d+-(?:(?:bis|tris)?phosphate)\b)", " ", s)


LONG_SHORT = re.compile(r"(.{3,}?)\s+\(([^\s()]{2,8})\)")
STEREO = re.compile(r"(?:\d*[RSEZ],?)+|[DL]{1,2}|[\d,]*-?(?:cis|trans)")  # "(2R,3S)", "(15Z)", "(DL)": stereo, not a short name


def long_short(name: str) -> Optional[tuple[str, str]]:
    """("1-methylxanthine", "1X") from "1-methylxanthine (1X)": a long name with one short token in a final bracket.
    A longer bracket ("Mildronate (3-(...) propionate, THP)") and a charge ("ATP (4-)") are not a short form."""
    m = LONG_SHORT.fullmatch(name.strip())
    if not m or STEREO.fullmatch(m.group(2)) or sum(ch.isalnum() for ch in m.group(2)) < 2 or not any(ch.isupper() or ch.isdigit() for ch in m.group(2)):
        return None
    return m.group(1), m.group(2)


def chebi_by_name(f: Any, name: str) -> List[Dict[str, Any]]:
    """Exact label or exact synonym matches only (verified here, not trusted from the index). OLS4 does the lookup."""
    q = _cf(name)
    if not q:
        return []
    d = f.get_json(OLS4, {"q": name, "ontology": "chebi", "exact": "true", "queryFields": "label,synonym",
                          "fieldList": "obo_id,label,synonym", "rows": 50})
    out = {}
    for r in ((d or {}).get("response") or {}).get("docs") or []:
        oid, label = r.get("obo_id", ""), r.get("label") or ""
        if not oid.startswith("CHEBI:"):
            continue
        if _cf(label) == q:
            mt = "exact_label"
        elif q in [_cf(s) for s in r.get("synonym") or []]:
            mt = "exact_synonym"
        else:
            continue
        out[oid[6:]] = {"id": oid[6:], "label": label, "match_type": mt, "charged": bool(_CHARGED.search(label))}
    return list(out.values())


def hmdb_by_inchikey(f: Any, inchikey: str) -> list[str]:
    """HMDB ids on the HMDB search page for one InChIKey (HMDB has no open API; the old code read the page too,
    src/t2pw/mapping/map_ids.py:5605-5692)."""
    if not re.fullmatch(r"[A-Z]{14}-[A-Z]{10}-[A-Z]", inchikey or ""):
        return []
    t = f.get_text(HMDB_SEARCH, {"query": inchikey, "searcher": "metabolites"})
    return list(dict.fromkeys(HMDB_ID.findall(t or "")))


# ---- NCBI ---------------------------------------------------------------------------------------------------------

def ncbi_taxids(f: Any, organism: str, field: str = "Scientific Name") -> List[str]:
    d = f.get_json(EUTILS + "esearch.fcgi", {"db": "taxonomy", "term": f"{organism}[{field}]", "retmode": "json"})
    return [str(x) for x in ((d or {}).get("esearchresult") or {}).get("idlist") or []]


# ---- Rhea ---------------------------------------------------------------------------------------------------------

_RHEA_PART = re.compile(r'<span class="participant"><span class="stoichiometry">(.*?)</span><a data-molid="([^"]*)">(.*?)</a>'
                        r'<span class="location">(.*?)</span></span>', re.S)
_TAG = re.compile(r"<[^>]+>")


def _rhea_side(markup: str) -> Optional[List[Dict[str, Any]]]:
    """One side of ``htmlequation`` as [{coef, name, molid, location}]; None when anything else than participants and " + " is there."""
    import html
    if _RHEA_PART.sub("", markup).replace(" + ", "").strip():
        return None
    out = []
    for stoich, molid, name, loc in _RHEA_PART.findall(markup):
        s = stoich.strip()
        out.append({"coef": 1 if not s else (int(s) if s.isdigit() else None),  # None: "n", "(n+1)", a fraction (a polymer)
                    "name": html.unescape(_TAG.sub("", name)).strip(), "molid": molid.strip(), "location": html.unescape(_TAG.sub("", loc)).strip()})
    return out or None


class RheaHits(list):
    """The hits of one Rhea search; ``returned`` is how many results Rhea sent (some may be unusable and left out of the list), so a
    caller that passed ``limit`` can tell an answer cut at the limit (``returned >= limit``) from a complete one."""
    returned: int = 0


def rhea_reactions(f: Any, query: str, limit: Optional[int] = None) -> Optional[List[Dict[str, Any]]]:
    """Rhea search (JSON). None = no usable answer; [] = answered, nothing found. Rhea answers with its master (undirected)
    records. Each hit: {rhea_id, equation (exactly as Rhea prints it), status, balanced, transport, left, right} where a side is
    a list of {coef, name, molid ("chebi:15378", "rhea-comp:10001" ...), location}; a hit whose equation is not "A + B = C + D"
    in Rhea's participant markup has ``left`` and ``right`` None. Without ``limit`` Rhea sends every record (checked 2026-12-10:
    ``chebi:15377`` gave 6877, the same with limit 20000); with it, at most ``limit``."""
    params: Dict[str, Any] = {"query": query, "format": "json"}
    if limit:
        params["limit"] = limit
    d = f.get_json(RHEA, params)
    if not isinstance(d, dict) or not isinstance(d.get("results"), list):
        return None
    out = RheaHits()
    out.returned = len(d["results"])
    for r in d["results"]:
        if not isinstance(r, dict) or not r.get("id"):
            continue
        halves = str(r.get("htmlequation") or "").split(" = ")
        left, right = (_rhea_side(halves[0]), _rhea_side(halves[1])) if len(halves) == 2 else (None, None)
        out.append({"rhea_id": f"RHEA:{r['id']}", "equation": str(r.get("equation") or ""), "status": r.get("status"),
                    "balanced": r.get("balanced"), "transport": r.get("transport"), "left": left, "right": right})
    return out


def rhea_all(f: Any, query: str, first: int = 100, most: int = 2000) -> Optional[List[Dict[str, Any]]]:
    """Rhea search that is not cut short. Rhea has no offset parameter, so instead of paging this asks for ``first`` records
    and, when the answer filled that limit (``returned >= first``), asks again with ``most``. Added for slim: the old 30-record
    limit cost shikimate its NADPH step."""
    hits = rhea_reactions(f, query, limit=first)
    if isinstance(hits, RheaHits) and hits.returned >= first:
        more = rhea_reactions(f, query, limit=most)
        if more is not None:
            return more
    return hits
