"""VIS-17: the PWML writer's compound id decisions (VIS-13/15/16), for the SBML exporters.

``compound_id_guard(row)`` takes a payload compound row and answers, per id type, whether the PWML writer would refuse a
value: the ids of a PathBank row matched on a short name that means another compound, and a KEGG PubChem SUBSTANCE id
written as a CID. It calls the writer's own decision functions on the same IR record, so the formats cannot drift."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from t2pw.pwml.ir import _entity_record, _to_int
from t2pw.pwml.writer import _plain_key, _short_name_only_pathbank_match, _wrong_row_ids

REFUSED_FLAG = "_vis17_refused_pathbank_id"  # set on a row whose short-name-only PathBank id was refused
_KEYS = ["pathbank_compound_id", "pw_compound_id", "pathwhiz_id"]


def _pathbank_id(rec: Dict[str, Any]) -> Optional[int]:
    """The id the writer reads (``first_int`` over pw_compound_id / pathbank_compound_id, then pathwhiz_id)."""
    meta = rec.get("mapping_meta") if isinstance(rec.get("mapping_meta"), dict) else {}
    mapped = rec.get("mapped_ids") if isinstance(rec.get("mapped_ids"), dict) else {}
    for keys in (["pw_compound_id", "pathbank_compound_id"], ["pathwhiz_id"]):
        for src in (rec, meta, mapped):
            for key in keys:
                value = _to_int(src.get(key)) if src.get(key) not in (None, "") else None
                if value:
                    return value
    return None


class CompoundIdGuard:
    def __init__(self, wrong: Dict[str, set], sids: set, refused: bool) -> None:
        self.wrong, self.sids, self.refused = wrong, sids, refused

    def drops(self, id_key: str, value: Any) -> bool:
        """True when the PWML writer would not write ``value`` as this compound's ``id_key`` (hmdb, kegg, chebi, pubchem,
        cas, biocyc, chemspider, drugbank)."""
        if str(value).strip() in self.sids and id_key == "pubchem":
            return True
        return _plain_key(str(value or "").replace("CHEBI:", "")) in self.wrong.get(id_key, ())


def compound_id_guard(row: Dict[str, Any]) -> CompoundIdGuard:
    rec = _entity_record(row, "cmp_1", _KEYS, "pathbank_compound_id")
    db_row = rec.get("db_row") if isinstance(rec.get("db_row"), dict) else {}
    rows = _short_name_only_pathbank_match(rec, db_row, _pathbank_id(rec))
    return CompoundIdGuard(_wrong_row_ids(rows) if rows is not None else {}, set(rec.get("kegg_pubchem_sids") or []), rows is not None)


def clean_compound_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """A copy of a payload compound row without what the PWML writer refuses: the refused PathBank id (so no local id
    is taken from it) and every id value the guard drops, from the row and from its ``mapped_ids``. Unchanged rows are
    returned as is."""
    g = compound_id_guard(row)
    if not g.refused and not g.sids:
        return row
    fields = {"chebi_id": "chebi", "kegg_id": "kegg", "hmdb_id": "hmdb", "pubchem_cid": "pubchem", "cas": "cas",
              "drugbank_id": "drugbank", "biocyc_id": "biocyc", "chemspider_id": "chemspider"}
    out = dict(row)
    mapped = dict(row.get("mapped_ids") or {}) if isinstance(row.get("mapped_ids"), dict) else {}
    for src in (out, mapped):
        for key, id_key in list(fields.items()) + [(v, v) for v in fields.values()]:
            if key in src and src[key] not in (None, "") and g.drops(id_key, src[key]):
                src[key] = None
    out["mapped_ids"] = mapped
    if g.refused:
        out[REFUSED_FLAG] = True
        for key in _KEYS + ["db_id"]:
            out.pop(key, None)
        meta = dict(out.get("mapping_meta") or {}) if isinstance(out.get("mapping_meta"), dict) else {}
        for key in _KEYS:
            meta.pop(key, None)
        out["mapping_meta"] = meta
    return out
