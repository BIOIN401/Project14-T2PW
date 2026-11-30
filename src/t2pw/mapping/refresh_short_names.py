"""Maintainer command (VIS-13): rebuild ``data/pathbank_short_names.json``, what the PWML writer needs to judge a compound
that matched a PathBank row on the row's SHORT name only:

- ``not_synonym``: rows whose short name is neither their name nor one of their synonyms. A row NOT in this list keeps
  its id (``GTP``, ``PRPP``, ``Neu5Ac``). Being in it proves nothing on its own: PathBank's synonyms often leave out a
  real abbreviation (``Gln`` for L-glutamine, ``S1P``, ``Man``, ``aKG``).
- ``owned``: rows of ``not_synonym`` whose short name is the name or a synonym of a DIFFERENT compound (``UMP`` ->
  uridine 5'-monophosphate, ``SAM`` -> S-adenosylmethionine, ``PI`` -> phosphate, ``MG2`` -> Mg2+). A short name with a
  charge sign is compared with its sign (``H+`` is not histidine's ``H``); one without is compared without (``Mg2``
  = ``Mg2+``).
- ``shared``: rows of ``not_synonym`` whose short name is also the short name of a DIFFERENT row (``MK``: Melleolide K,
  Momordicoside K, Melongoside K, Moracin K). The writer refuses these only when the record itself holds such a tie.
- "Different" needs evidence: an HMDB / KEGG / ChEBI id or InChIKey both rows carry and that differs, or only one of
  the two carrying any of them; and no name / synonym in common (duplicate rows such as "CoenzymeA", "ORNITHINE",
  "Cyclic Adenosine Monophosphate" are the same compound).
- ``curated``: compound ids drawn in PathBank's curated pathways (super pathway visualization rank <= 3).
- ``wrong_short_name`` (VIS-16): rows whose short name, by eye review, conventionally names a DIFFERENT compound
  (``G6P`` on glucosamine 6-phosphate, ``F6P`` on fructoselysine 6-phosphate, ``Glu`` on beta-D-glucose, ``MAG`` on
  mycophenolic acid glucuronide). Not derived from the DB: ``WRONG_SHORT_NAME`` below, copied into the file. The writer
  refuses these even for a curated row. Review evidence: ``docs/webserver/evidence/VIS-16/``.

Read-only SELECTs on the resolution DB. Fails closed like ``t2pw.pwml.refresh_pwc_id_skip``: refuses to write on a
query error, on no rows, or when a list shrinks below ``MIN_KEEP`` of the current file (``--allow-shrink``).
Nothing here runs during generation or in tests.

Usage::

    python -m t2pw.mapping.refresh_short_names
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List

from t2pw.paths import PROJECT_ROOT

DEFAULT_PATH = PROJECT_ROOT / "data" / "pathbank_short_names.json"
SQL = "SELECT id, name, short_name, synonyms, hmdb_id, kegg_id, chebi_id, moldb_inchikey FROM compounds"
CURATED_SQL = ("SELECT DISTINCT cl.compound_id AS id FROM compound_locations cl "
               "JOIN pathway_visualizations pv ON pv.id = cl.pathway_visualization_id "
               "JOIN pathways p ON p.id = pv.pathway_id "
               "JOIN super_pathway_visualizations s ON s.id = p.primary_spv WHERE s.rank <= 3")
MIN_KEEP = 0.9
_IDS = ("hmdb_id", "kegg_id", "chebi_id", "moldb_inchikey")
# VIS-16 eye review: PathBank row id -> "short name -> row name: what the short name names instead".
WRONG_SHORT_NAME = {
    42: "LIN -> Acetoacetic acid: LIN is not acetoacetate (PathBank: a retinol synonym)",
    274: "DMC -> 3-(3-Hydroxyphenyl)propanoic acid: DMC = dimethyl carbonate",
    395: "Glu -> beta-D-Glucose: Glu = glutamate, not glucose (Glc)",
    504: "G1P -> Galactose 1-phosphate: G1P = glucose 1-phosphate (galactose: Gal1P)",
    613: "Q -> Pseudouridine: Q = queuosine / glutamine / CoQ; pseudouridine is psi",
    717: "1Mhis -> 1-Methylhistamine: 1-MHis = 1-methylhistidine, not methylhistamine",
    969: "G6P -> Glucosamine 6-phosphate: G6P = glucose 6-phosphate, not glucosamine 6-phosphate",
    1210: "Xyl -> D-Xylulose: Xyl = xylose, not xylulose (Xul)",
    1758: "PD -> Prephytoene diphosphate: Pd = palladium; prephytoene-PP is PPPP",
    1987: "R5P -> N1-(5-Phospho-a-D-ribosyl)-5,6-dimethylb: R5P = ribose 5-phosphate, not alpha-ribazole 5'-phosphate",
    2023: "G1P -> D-Glucuronic acid 1-phosphate: G1P = glucose 1-phosphate",
    2095: "NA -> N4-Acetylaminobutanal: NA = sodium / nicotinic acid / noradrenaline",
    2699: "CR -> 5-amino-1-(5-phospho-D-ribosyl)imidazole: Cr = chromium / creatine; this is AICAR",
    2733: "DolPP -> Dolichol phosphate: DolPP = dolichyl diphosphate, not dolichyl phosphate",
    2761: "MA -> Methylisocitric acid: MA is not methylisocitrate (2-MIC)",
    2907: "NA -> 11b,21-Dihydroxy-3,20-oxo-5b-pregnan-18-: NA = sodium / nicotinic acid / noradrenaline",
    2987: "AAD -> Acetyl adenylate: AAD = aminoadipate; acetyl adenylate is AcAMP",
    6360: "2PG -> 2-Phenylethanol glucuronide: 2PG = 2-phosphoglycerate, not 2-phenylethanol glucuronide",
    7319: "AP -> Dihydroxyacetone Phosphate Acyl Ester: AP is not acyl-DHAP",
    8175: "COA15:0 -> Pentanoyl-CoA: 15:0 = pentadecanoyl, not pentanoyl-CoA",
    8915: "Nd -> Nisoldipine: Nd = neodymium",
    9756: "Antra -> Antrafenine: Antra = omeprazole (brand)",
    18481: "LAC -> Lucidenic acid C: Lac = lactate / lactose, not lucidenic acid C",
    18857: "Delphin -> Delphinidin 3-glucoside: Delphin = delphinidin 3,5-diglucoside",
    20466: "AA -> Abscisic alcohol: AA = arachidonic / ascorbic acid",
    40060: "HC -> hexadecanoyl-CoA: HC = hydrocortisone",
    40483: "GD -> Gemcitabine diphosphate: Gd = gadolinium",
    40622: "MAG -> Mycophenolic acid glucuronide: MAG = monoacylglycerol, not mycophenolic acid glucuronide (MPAG)",
    40684: "NAG -> N-acetylneuraminyl-Galactosylceramide: NAG = N-acetylglucosamine",
    40703: "PQ -> Phenytoin quinone: PQ = plastoquinone / paraquat",
    40758: "A5P -> adenosylcobalamin 5'-phosphate: A5P = arabinose 5-phosphate",
    40827: "DGLU -> D-glutamine: D-Glu = D-glutamate, not D-glutamine (D-Gln)",
    40997: "LAC -> lipid A-core: Lac = lactate / lactose",
    41007: "D-Tag -> D-tagaturonate: D-Tag = D-tagatose",
    41105: "TCA -> tetrahydrogeranylgeranyl-chlorophyll a: TCA = trichloroacetic acid / the TCA cycle",
    41345: "LI -> Lipid IVb: Li = lithium",
    41456: "F6P -> Fructoselysine-6-phosphate: F6P = fructose 6-phosphate, not fructoselysine 6-phosphate",
    42670: "F6P -> Fructoselysine 6-phosphate: F6P = fructose 6-phosphate, not fructoselysine 6-phosphate",
    43029: "G6P -> D-Galactosamine 6-phosphate: G6P = glucose 6-phosphate, not galactosamine 6-phosphate",
    43030: "G6P -> gluconate 6-phosphate: G6P = glucose 6-phosphate, not 6-phosphogluconate",
    43844: "DR1P -> D-Ribulose-1-phosphate: dR1P = deoxyribose 1-phosphate, not ribulose 1-phosphate",
    44522: "M6P -> N-Acetylmuramate 6-phosphate: M6P = mannose 6-phosphate",
    44594: "Lyso-PA -> Lyso-PAF C-16: Lyso-PA = lysophosphatidic acid, not lyso-PAF",
    96936: "PA -> Polyneuridine aldehyde: PA = phosphatidic acid / phenylacetic acid",
    104811: "EC -> 24-epi-Campesterol: EC = epicatechin",
    104814: "NAG -> N-Acetylneuraminyl-galactosylceramide (d: NAG = N-acetylglucosamine",
}


def _key(value: Any, charged: bool = False) -> str:
    return re.sub(r"[^\w+-]+" if charged else r"[\W_]+", "", str(value or "").casefold()).replace("_", "")


def _own_keys(row: Dict[str, Any], charged: bool = False) -> set:
    return {k for k in [_key(row.get("name"), charged)] + [_key(x, charged) for x in str(row.get("synonyms") or "").split(";")] if k}


def _names(row: Dict[str, Any]) -> set:
    """Name and synonyms, each also without a leading L- / D- ("Arginine" and "L-Arginine" are one compound)."""
    raw = [str(row.get("name") or "")] + str(row.get("synonyms") or "").split(";")
    return {k for r in raw for k in (_key(r), _key(re.sub(r"^\s*[LD]-", "", r))) if k}


def _ids(row: Dict[str, Any]) -> Dict[str, str]:
    return {f: str(row[f]).strip().upper().replace("CHEBI:", "") for f in _IDS if str(row.get(f) or "").strip()}


def _different(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    if _names(a) & _names(b):
        return False
    ia, ib = _ids(a), _ids(b)
    common = set(ia) & set(ib)
    if common:
        return any(ia[f] != ib[f] for f in common)
    return bool(ia) != bool(ib)


def build(rows: List[Dict[str, Any]], curated: Iterable[int]) -> Dict[str, Any]:
    curated = {int(i) for i in curated}
    index = {True: (defaultdict(list), defaultdict(list)), False: (defaultdict(list), defaultdict(list))}
    for row in rows:
        for charged in (True, False):
            by_name, by_short = index[charged]
            for k in _own_keys(row, charged):
                by_name[k].append(row)
            if _key(row.get("short_name"), charged):
                by_short[_key(row.get("short_name"), charged)].append(row)
    not_synonym, owned, shared = [], [], []
    for row in rows:
        short = _key(row.get("short_name"))
        if not short or short in _own_keys(row):
            continue
        rid = int(row["id"])
        not_synonym.append(rid)
        charged = bool(re.search(r"[+-]\s*$", str(row.get("short_name"))))
        by_name, by_short = index[charged]
        k = _key(row.get("short_name"), charged)
        if any(int(o["id"]) != rid and _different(row, o) for o in by_name.get(k, [])):
            owned.append(rid)
        if any(int(o["id"]) != rid and _different(row, o) for o in by_short.get(k, [])):
            shared.append(rid)
    return {"not_synonym": sorted(not_synonym), "owned": sorted(owned), "shared": sorted(shared), "curated": sorted(curated)}


def _query(db: Any, sql: str) -> List[Dict[str, Any]]:
    rows = [dict(r) for r in db._query(sql, tuple())]
    if getattr(db, "last_error", ""):  # _query returns [] or a partial answer on error; never print the message (DB host)
        raise RuntimeError("query failed: " + str(db.last_error).split(":", 1)[0])
    if not rows:
        raise RuntimeError("no rows: refusing to write an empty list")
    return rows


def refresh(out: Path, db: Any = None, allow_shrink: bool = False) -> Dict[str, Any]:
    if db is None:
        from t2pw.mapping.map_ids import PathBankDbResolver

        db = PathBankDbResolver.from_env()
        if db is None or not db.available():
            raise RuntimeError("resolution DB not available")
    data = build(_query(db, SQL), [int(r["id"]) for r in _query(db, CURATED_SQL)])
    try:
        current = json.loads(Path(out).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - no usable current file
        current = {}
    for name in ("not_synonym", "owned", "shared", "curated"):
        if not data[name]:
            raise RuntimeError(f"empty {name} list: refusing to write")
        if not allow_shrink and len(data[name]) < MIN_KEEP * len(current.get(name) or []):
            raise RuntimeError(f"{name} shrank from {len(current[name])} to {len(data[name])}: refusing to write (--allow-shrink)")
    data = {"built": datetime.date.today().isoformat(), "query": SQL, "curated_query": CURATED_SQL, **data,
            "wrong_short_name": sorted(WRONG_SHORT_NAME)}
    Path(out).write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DEFAULT_PATH))
    ap.add_argument("--allow-shrink", action="store_true")
    args = ap.parse_args()
    data = refresh(Path(args.out), allow_shrink=args.allow_shrink)
    print(f"wrote {args.out}: " + ", ".join(f"{n} {len(data[n])}" for n in ("not_synonym", "owned", "shared", "curated")))


if __name__ == "__main__":
    main()
