"""Make a gold file from the PathBank MySQL database (the SBML downloads are blocked for scripts).

    python tests/set/gold_from_db.py PW000016 --env-file ../.env --out tests/gold/PW000016.json

Writes the same JSON as make_gold.py: reactions of the pathway (transports skipped), their inputs, outputs and
enzymes, and the ChEBI, KEGG and PathWhiz ids of each compound. Read-only; login from the .env file
(PATHBANK_DB_*), never printed. The public PW accession is super_pathway_visualizations.pw_id; its named_for_id is
pathways.id.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from make_gold import _ids  # noqa: E402
from score import CURRENCY  # noqa: E402,F401  (the rules _ids applies)

from t2pw_slim import config  # noqa: E402
from t2pw_slim.lookup import pathbank_db  # noqa: E402

# element_type -> (table, name expression); only compounds carry ids, the rest are named without ids
# (a Bound has no name column, only a signature)
NAMED = {"ProteinComplex": ("protein_complexes", "name"), "Bound": ("bounds", "signature"),
         "ElementCollection": ("element_collections", "name"), "NucleicAcid": ("nucleic_acids", "name")}


def _in(vals) -> tuple[str, tuple]:
    vals = tuple(vals)
    return ",".join(["%s"] * len(vals)), vals


def build(q, pw: str) -> dict:
    head = q("SELECT named_for_id, named_for_type, cached_name, private_pathway FROM super_pathway_visualizations "
             "WHERE pw_id=%s", (pw,))
    if len(head) != 1 or head[0]["named_for_type"] != "Pathway":
        raise SystemExit(f"{pw}: not a single Pathway accession")
    if head[0]["private_pathway"]:
        raise SystemExit(f"{pw}: private pathway")
    pid = head[0]["named_for_id"]
    rids = [int(r["process_id"]) for r in q("SELECT process_id FROM pathway_elements WHERE pathway_id=%s AND "
                                            "process_type='Reaction' GROUP BY process_id ORDER BY MIN(id)", (pid,))]
    if not rids:
        return {"name": head[0]["cached_name"], "steps": []}
    ph, p = _in(rids)
    els = q(f"SELECT reaction_id, element_id, element_type, type FROM reaction_elements WHERE reaction_id IN ({ph}) "
            "ORDER BY currency, id", p)
    enz = q(f"SELECT re.reaction_id, pc.name FROM reaction_enzymes re JOIN protein_complexes pc "
            f"ON pc.id=re.protein_complex_id WHERE re.reaction_id IN ({ph}) ORDER BY re.id", p)
    species: dict[tuple, tuple] = {}  # (element_type, id) -> (name, ids)
    for et in {e["element_type"] for e in els}:
        ids = sorted({e["element_id"] for e in els if e["element_type"] == et})
        ph2, p2 = _in(ids)
        if et == "Compound":
            for c in q(f"SELECT id, name, chebi_id, kegg_id, pwc_id FROM compounds WHERE id IN ({ph2})", p2):
                chebi = str(c["chebi_id"] or "").upper().replace("CHEBI:", "").strip()
                got = [f"CHEBI:{chebi}"] if chebi else []
                got += [str(c["kegg_id"]).strip()] if c["kegg_id"] else []
                got += [c["pwc_id"]] if c["pwc_id"] else []
                species[(et, c["id"])] = (c["name"].strip(), got)
        else:
            table, col = NAMED[et]
            for r in q(f"SELECT id, {col} AS name FROM {table} WHERE id IN ({ph2})", p2):
                species[(et, r["id"])] = ((r["name"] or "").strip(), [])
    steps, seen = [], {}
    for rid in rids:
        side = {"ReactionLeftElement": [], "ReactionRightElement": []}
        for e in els:
            if e["reaction_id"] == rid:
                side[e["type"]].append(species.get((e["element_type"], e["element_id"]), (f"{e['element_type']}{e['element_id']}", [])))
        ins = [n for n, _ in side["ReactionLeftElement"]]
        outs = [n for n, _ in side["ReactionRightElement"]]
        if not ins or not outs or {n.lower() for n in ins} == {n.lower() for n in outs}:
            continue  # a transport (same molecules both sides) or an unfinished reaction
        enzymes = list(dict.fromkeys(e["name"].strip() for e in enz if e["reaction_id"] == rid))
        key = (frozenset(n.lower() for n in ins), frozenset(n.lower() for n in outs))
        if key in seen:  # the same reaction again (another enzyme or compartment): keep one step, merge enzymes
            steps[seen[key]]["enzymes"] = list(dict.fromkeys(steps[seen[key]]["enzymes"] + enzymes))
            continue
        seen[key] = len(steps)
        # _ids wants refs and a species map; here each side is already a list of (name, ids)
        steps.append({"inputs": ins, "outputs": outs, "enzymes": enzymes,
                      "input_chebi": _ids(range(len(ins)), dict(enumerate(side["ReactionLeftElement"]))),
                      "output_chebi": _ids(range(len(outs)), dict(enumerate(side["ReactionRightElement"])))})
    return {"name": head[0]["cached_name"].strip(), "steps": steps}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pw")
    ap.add_argument("--env-file", required=True)
    ap.add_argument("--organism", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    try:  # a failed connect must not print a traceback: it carries the host and the user
        q = pathbank_db.connect(config.load(Path(a.env_file)))
        if q is None:
            raise SystemExit("no PATHBANK_DB_* login in the env file")
        g = build(q, a.pw)
    except Exception as e:  # noqa: BLE001 - the type name only, as pathbank_db.fill does
        raise SystemExit(f"{a.pw}: database error ({type(e).__name__})")
    gold = {"pw": a.pw, "name": g["name"], "organism": a.organism, "steps": g["steps"]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(gold, indent=2), encoding="utf-8")
    print(f"{a.out}: {len(gold['steps'])} reactions")


if __name__ == "__main__":
    main()
