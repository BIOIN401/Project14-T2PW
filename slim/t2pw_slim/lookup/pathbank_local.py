"""PathBank ids from the files already in the repo's data/ folder (no network, no login).

Compounds: by ChEBI, HMDB, KEGG, PubChem or DrugBank id first (pathwhiz_id_db.json), then by name through
PathBank's own names (pathbank_compound_names.json.gz). Reviewed pairs in compound_confirmations.json win:
"same" confirms, "different" refuses. Proteins: by UniProt. Places: by PathBank location name.
A name-only match is kept with a Check so the checks stage can flag a short-name-only match.
# from src/t2pw/mapping/compound_confirm.py at 7d6d9dce: compound_name_parts 39-51, same_compound_name 54-59,
#   confirm_candidate 211-244 (trimmed to name, id and InChIKey; the stereo rule is kept).
# The files are read from <repo>/data, or from t2pw_slim/data when slim is copied out of the repo.
"""
from __future__ import annotations

import gzip
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from ..model import Evidence, Pathway

HERE = Path(__file__).resolve().parent.parent
DATA_DIRS = (HERE / "data", HERE.parent.parent / "data")
GREEK = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "ω": "omega"}
STEREO = re.compile(r"^(l|d|\(r\)|\(s\)|\(e\)|\(z\)|\(\+\)|\(-\))-")
OPPOSITE = {"l": "d", "d": "l", "(r)": "(s)", "(s)": "(r)"}


def data_file(name: str) -> Optional[Path]:
    for d in DATA_DIRS:
        if (d / name).is_file():
            return d / name
    return None


def name_parts(value: Any) -> tuple[str, str]:
    text = str(value or "").casefold().strip()
    for letter, word in GREEK.items():
        text = text.replace(letter, word)
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    m = STEREO.match(text)
    prefix = m.group(1) if m else ""
    text = re.sub(r"ic acid$", "ate", text[m.end():] if m else text)
    return prefix, re.sub(r"[\W_]+", "", text)


@lru_cache(maxsize=1)
def id_db() -> dict:
    p = data_file("pathwhiz_id_db.json")
    return json.loads(p.read_text(encoding="utf-8")) if p else {}


@lru_cache(maxsize=1)
def names_index() -> dict[str, list[tuple[int, str]]]:
    """comparison key -> [(PathBank compound id, stereo prefix)]. Each stored name is "prefix|key"."""
    p = data_file("pathbank_compound_names.json.gz")
    if not p:
        return {}
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        d = json.load(fh)
    out: dict[str, list[tuple[int, str]]] = {}
    for cid, names in (d.get("names") or {}).items():
        for n in names:
            prefix, _, key = n.rpartition("|")
            if key:
                out.setdefault(key, []).append((int(cid), prefix))
    return out


@lru_cache(maxsize=1)
def row_forms() -> dict[int, set[str]]:
    """PathBank compound id -> the stereo prefixes its names carry."""
    out: dict[int, set[str]] = {}
    for rows in names_index().values():
        for cid, prefix in rows:
            out.setdefault(cid, set()).add(prefix)
    return out


def _hits(name: str) -> list[int]:
    """The rows one name fits. Two different stereo descriptors (L- and D-) never match and one side stating none is
    fine, but a stated L- or (R)- also refuses a row whose names carry only the D- or (S)- form."""
    prefix, key = name_parts(name)
    rows = dict.fromkeys(x for x, p in names_index().get(key, []) if not prefix or not p or p == prefix)
    other = OPPOSITE.get(prefix)
    return [x for x in rows if not other or prefix in row_forms()[x] or other not in row_forms()[x]]


@lru_cache(maxsize=1)
def confirmations() -> dict[str, tuple[int, str]]:
    p = data_file("compound_confirmations.json")
    rows = json.loads(p.read_text(encoding="utf-8")).get("rows", []) if p else []
    return {name_parts(r["name"])[1]: (int(r["pathbank_compound_id"]), r["verdict"]) for r in rows}


@lru_cache(maxsize=1)
def skip_ids() -> set[int]:
    p = data_file("pwc_id_skip.json")
    return set(json.loads(p.read_text(encoding="utf-8")).get("derivation_mismatch", [])) if p else set()


def pwc(cid: int) -> str:
    """PathBank compound accession. For the few rows whose PW_C id is not derived from the row id, give the row id."""
    return f"PathBank compound row {cid}" if cid in skip_ids() else f"PW_C{cid:06d}"


def _by_ids(c: Any) -> Optional[tuple[int, str]]:
    comp = id_db().get("compounds") or {}
    for fld, key in (("chebi", "chebi"), ("hmdb", "hmdb"), ("kegg", "kegg"), ("pubchem", "pubchem"),
                     ("drugbank", "drugbank")):
        v = getattr(c, fld, None)
        if v and str(v) in (comp.get(key) or {}):
            return int(comp[key][str(v)]), f"{fld} {v}"
    return None


def _by_name(c: Any) -> tuple[Optional[int], list[int]]:
    """(the one id, all candidates) from c.name and its synonyms; stereo descriptors must not clash. A short symbol ("THF",
    "Cr") decides only when a longer name of the compound fits the same row, or the row holds that very L- or D- form."""
    from .compounds import guarded  # here: compounds imports chebi_pick, which imports this module
    idx = names_index()
    conf = confirmations()
    cands: list[int] = []
    names = [c.name] + list(c.synonyms)
    longer = {x for n in names if len(name_parts(n)[1]) > 3 for x in _hits(n)}
    for n in names:
        prefix, key = name_parts(n)
        if len(key) < 2:  # job 81: one letter is an amino acid code, not a name ("e-" took glutamate's id)
            continue
        if key in conf:
            cid, verdict = conf[key]
            if verdict == "same":
                return cid, [cid]
            cands = [x for x in cands if x != cid]
            continue
        hits = _hits(n)
        cands += [x for x in hits if x not in cands]
        if len(hits) == 1 and (len(key) > 3 or hits[0] in longer or (prefix and (hits[0], prefix) in idx[key])
                               or not guarded(unicodedata.normalize("NFKC", n))):  # NFKC: "N₂" is the formula N2
            return hits[0], cands
    return None, cands


def fill(pw: Pathway) -> dict[str, str]:
    db = id_db()
    if not db:
        for c in pw.compounds:
            pw.add_check("pathbank_local", c.id, "unknown", "pathbank_files", "PathBank files not found in data/")
        return {"pathbank_files": "not found"}
    for c in pw.compounds:
        if c.pathbank:
            continue
        hit = _by_ids(c)
        if hit:
            c.pathbank = pwc(hit[0])
            c.evidence.append(Evidence(kind="db", db="PathBank files", accession=c.pathbank, note=f"by {hit[1]}"))
            continue
        one, cands = _by_name(c)
        if one is not None:
            c.pathbank = pwc(one)
            c.evidence.append(Evidence(kind="db", db="PathBank files", accession=c.pathbank, note="by name"))
            pw.add_check("pathbank_confirmed", c.id, "pass", "pathbank_files", "confirmed by a PathBank name or synonym",
                         field="pathbank")
        elif cands:
            c.suggestions = list(dict.fromkeys(c.suggestions + [pwc(x) for x in cands[:5]]))
    prot = (db.get("proteins") or {}).get("uniprot") or {}
    for p in pw.proteins:
        if p.uniprot and not p.pathbank and p.uniprot in prot:
            p.pathbank = f"PW_P{int(prot[p.uniprot]):06d}"
            p.evidence.append(Evidence(kind="db", db="PathBank files", accession=p.pathbank, note=f"by UniProt {p.uniprot}"))
    locs = (db.get("subcellular_locations") or {}).get("by_name") or {}
    locs_cf = {k.casefold(): v for k, v in locs.items()}
    for pl in pw.places:
        v = locs_cf.get(pl.name.casefold())
        if v and not pl.pathbank:
            pl.pathbank = str(v)
            pl.evidence.append(Evidence(kind="db", db="PathBank files", accession=str(v), note="location name"))
    return {"pathbank_files": "answered"}
