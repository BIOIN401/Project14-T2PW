"""Make a gold file from a PathBank SBML export.

    python tests/set/make_gold.py "PW012867.sbml" --pw PW012867 --out tests/gold/PW012867.json

Download the SBML from the pathway's PathBank page yourself. This reads only the file: species names
(and ChEBI, KEGG and PathWhiz ids from their annotations; they all go in input_chebi / output_chebi, because
PathBank uses the charged ChEBI form where a run often has the neutral one), reactions with their reactants, products and modifiers.
Transports (same species name on both sides) are skipped, because the score counts reactions.
Edit the gold file by hand afterwards if PathBank has steps the paper does not cover.
"""
from __future__ import annotations

import argparse
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from score import CURRENCY


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _ids(refs, species) -> list:
    """Ids of the non-currency species of one side; a side that is all currency keeps all its ids.
    (A currency id next to a main molecule would match every step.)"""
    sp = [species.get(s, ("", [])) for s in refs]
    main = [x for x in sp if x[0].lower().strip() not in CURRENCY]
    return [c for _, ids in (main or sp) for c in ids]


def read_sbml(path: Path) -> dict:
    root = ET.parse(path).getroot()
    model = next(el for el in root.iter() if _local(el.tag) == "model")
    species = {}
    for sp in model.iter():
        if _local(sp.tag) != "species" or not sp.get("id"):
            continue
        text = ET.tostring(sp, encoding="unicode")
        # one id per database, the first listed: ChEBI, KEGG compound and PathWhiz compound (PathBank's own id)
        ids = [f"CHEBI:{c}" for c in re.findall(r"CHEBI(?::|%3A)(\d+)", text)[:1]]
        ids += re.findall(r"kegg\.compound:(C\d{5})", text)[:1] + re.findall(r"pathwhiz\.compound:(PW_C\d+)", text)[:1]
        name = sp.get("name") or sp.get("id")
        species[sp.get("id")] = (name, ids)
    steps = []
    for rx in model.iter():
        if _local(rx.tag) != "reaction":
            continue
        parts = {"listOfReactants": [], "listOfProducts": [], "listOfModifiers": []}
        for lst in rx:
            if _local(lst.tag) in parts:
                parts[_local(lst.tag)] = [ref.get("species") for ref in lst]
        ins = [species.get(s, (s, []))[0] for s in parts["listOfReactants"]]
        outs = [species.get(s, (s, []))[0] for s in parts["listOfProducts"]]
        if not ins or not outs or {n.lower() for n in ins} == {n.lower() for n in outs}:
            continue
        steps.append({"inputs": ins, "outputs": outs,
                      "enzymes": [species.get(s, (s, []))[0] for s in parts["listOfModifiers"]],
                      "input_chebi": _ids(parts["listOfReactants"], species),
                      "output_chebi": _ids(parts["listOfProducts"], species)})
    return {"name": model.get("name") or "", "steps": steps}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sbml")
    ap.add_argument("--pw", required=True)
    ap.add_argument("--organism", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    gold = read_sbml(Path(a.sbml))
    gold = {"pw": a.pw, "name": gold["name"], "organism": a.organism, "steps": gold["steps"]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(gold, indent=2), encoding="utf-8")
    print(f"{a.out}: {len(gold['steps'])} reactions")


if __name__ == "__main__":
    main()
