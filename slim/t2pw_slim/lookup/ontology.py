"""Place ids: GO for compartments, CL for cell types, BTO for tissues, Cellosaurus for cell lines.

Exact label or exact synonym only; a fuzzy hit is never used. Several hits become suggestions, not an id.
# from src/t2pw/service/final_payload_ontology.py at 7d6d9dce: exact_synonyms 54-59, ols_exact 62-83,
# cellosaurus_exact 94-118, cellosaurus_for 137-148 (the species match 131-134). The fill flow is a short
# rewrite of fill_ontology_ids 223-350 for slim's Place.
"""
from __future__ import annotations

import re
import urllib.parse
from typing import Any, Dict, List, Optional

from ..build import places as P
from ..lookup.http import FetchError
from ..model import Evidence, Pathway, Place
from .sources import OLS4, _cf

OLS4_TERM = "https://www.ebi.ac.uk/ols4/api/v2/ontologies/{onto}/classes/{iri}"  # iri: double URL-encoded
EXACT_SYNONYM_KEY = "http://www.geneontology.org/formats/oboInOwl#hasExactSynonym"
GO_CC = "http://purl.obolibrary.org/obo/GO_0005575"  # cellular_component branch; GO also holds processes
CELLOSAURUS = "https://api.cellosaurus.org/search/cell-line"

# kind -> (ontology, id prefix, branch, Place field)
SPECS = {"compartment": ("go", "GO:", GO_CC, "go"), "cell_type": ("cl", "CL:", None, "cl"),
         "tissue": ("bto", "BTO:", None, "bto")}
CELL_WORDS = re.compile(r"\b(cells?|neurons?|hepatocytes?|myocytes?|fibroblasts?|macrophages?|lymphocytes?|"
                        r"keratinocytes?|adipocytes?|erythrocytes?|platelets?|cardiomyocytes?|astrocytes?)\b", re.I)
TISSUE_WORDS = re.compile(r"\b(liver|kidney|brain|muscle|heart|lung|skin|blood|root|roots|leaf|leaves|seed|seeds|"
                          r"flower|stem|tissue|intestine|pancreas|adipose|placenta|retina|bone)\b", re.I)
CELL_LINE = re.compile(r"^[A-Z0-9][A-Za-z0-9]*[-/ ]?[A-Z0-9]+$")


def exact_synonyms(f: Any, onto: str, obo_id: str) -> List[str]:
    iri = urllib.parse.quote(urllib.parse.quote("http://purl.obolibrary.org/obo/" + obo_id.replace(":", "_"), safe=""),
                             safe="")
    d = f.get_json(OLS4_TERM.format(onto=onto, iri=iri))
    vals = (d or {}).get(EXACT_SYNONYM_KEY) or []
    return [str(v.get("value") if isinstance(v, dict) else v) for v in (vals if isinstance(vals, list) else [vals])]


def ols_exact(f: Any, name: str, ontology: str, prefix: str, branch: Optional[str]) -> List[Dict[str, str]]:
    """Distinct terms whose label or exact synonym equals ``name``: [{id, label, match_type}]."""
    q = _cf(name)
    if not q:
        return []
    params = {"q": name, "ontology": ontology, "exact": "true", "queryFields": "label,synonym",
              "fieldList": "obo_id,label,synonym", "rows": 50}
    if branch:
        params["allChildrenOf"] = branch
    d = f.get_json(OLS4, params)
    out: Dict[str, Dict[str, str]] = {}
    for r in ((d or {}).get("response") or {}).get("docs") or []:
        oid, label = r.get("obo_id") or "", r.get("label") or ""
        if not oid.startswith(prefix):
            continue
        if _cf(label) == q:
            mt = "exact_label"
        elif q in [_cf(s) for s in r.get("synonym") or []] and q in [_cf(s) for s in exact_synonyms(f, ontology, oid)]:
            mt = "exact_synonym"
        else:
            continue
        if oid not in out or mt == "exact_label":
            out[oid] = {"id": oid, "label": label, "match_type": mt}
    return list(out.values())


def cellosaurus_exact(f: Any, name: str) -> Optional[List[Dict[str, Any]]]:
    """Cell lines whose identifier or synonym equals ``name``. None when the page is full (no exact answer)."""
    q = _cf(name)
    if not q or '"' in name:
        return []
    d = f.get_json(CELLOSAURUS, {"q": f'idsy:"{name}"', "format": "json", "rows": 100, "fields": "id,ac,sy,ox"})
    lines = ((d or {}).get("Cellosaurus") or {}).get("cell-line-list") or []
    if len(lines) >= 100:
        return None
    out: Dict[str, Dict[str, Any]] = {}
    for c in lines:
        names = [n for n in c.get("name-list") or [] if isinstance(n, dict)]
        hit = [n for n in names if _cf(n.get("value")) == q]
        accs = [a.get("value") for a in c.get("accession-list") or [] if isinstance(a, dict) and a.get("value")]
        if not hit or not accs:
            continue
        label = next((n["value"] for n in names if n.get("type") == "identifier"), hit[0]["value"])
        sp = [s for s in c.get("species-list") or [] if isinstance(s, dict)]
        out[accs[0]] = {"id": accs[0], "label": label, "taxa": [str(s.get("accession")) for s in sp if s.get("accession")]}
    return list(out.values())


def guess_kind(name: str) -> str:
    """Which ontology to ask first. The paper's word decides; GO is the default."""
    if P.key_for(name) in P.KNOWN:
        return "compartment"
    if CELL_WORDS.search(name):
        return "cell_type"
    if TISSUE_WORDS.search(name):
        return "tissue"
    if CELL_LINE.match(name.strip()) and any(ch.isdigit() for ch in name):
        return "cell_line"
    return "compartment"


def _set(pw: Pathway, pl: Place, kind: str, field: str, hit: Dict[str, str], source: str) -> None:
    pl.kind = kind  # type: ignore[assignment]
    setattr(pl, field, hit["id"])
    pl.evidence.append(Evidence(kind="db", db=source, accession=hit["id"], note=hit.get("match_type")))
    if hit.get("label") and _cf(hit["label"]) != _cf(pl.name):
        pw.note(pl.key, "info", f'{source} calls "{pl.name}" "{hit["label"]}" ({hit["id"]}).')


def fill_places(pw: Pathway, f: Any) -> dict[str, str]:
    """Set go, cl, bto or cellosaurus on each place. Returns {database: "answered" | "not reached: ..."}."""
    status: dict[str, str] = {}
    for pl in pw.places:
        if pl.go or pl.cl or pl.bto or pl.cellosaurus:
            continue
        kind = guess_kind(pl.name)
        if kind == "cell_line":
            try:
                lines = cellosaurus_exact(f, pl.name)
                status["cellosaurus"] = "answered"
            except FetchError as e:
                status["cellosaurus"] = f"not reached: {e}"
                continue
            ok = [x for x in lines or [] if not pw.taxon or str(pw.taxon) in x["taxa"]]
            if len(ok) == 1:
                pl.kind, pl.cellosaurus = "cell_line", ok[0]["id"]
                pl.evidence.append(Evidence(kind="db", db="Cellosaurus", accession=ok[0]["id"]))
                continue
            kind = "cell_type"
        order = [kind] + [k for k in ("compartment", "cell_type", "tissue") if k != kind]
        for k in order:
            onto, prefix, branch, fld = SPECS[k]
            try:
                hits = ols_exact(f, pl.name, onto, prefix, branch)
                status["ols4"] = "answered"
            except FetchError as e:
                status["ols4"] = f"not reached: {e}"
                break
            if len(hits) == 1:
                _set(pw, pl, k, fld, hits[0], "OLS4")
                break
            if len(hits) > 1:
                pw.note(pl.key, "info", f'"{pl.name}" matches {len(hits)} {onto.upper()} terms exactly: '
                                        + ", ".join(h["id"] for h in hits[:5]) + ". No id was set.")
                break
        if not (pl.go or pl.cl or pl.bto) and P.seed_go(pl.key):
            seed = P.seed_go(pl.key)
            pl.go = seed
            pl.evidence.append(Evidence(kind="common_sense", note=f"common spelling table in build/places.py gives {seed}"))
    return status
