"""Score one run's pathway.json against a gold file.

    python tests/set/score.py runs/<run>/pathway.json tests/gold/PW012867.json

Gold format: {"pw": "PW012867", "name": "...", "organism": "...",
              "steps": [{"inputs": [names], "outputs": [names], "enzymes": [names]}]}
A gold step is found when one run reaction has a gold input among its inputs and a gold output among its
outputs (names and synonyms of the run compound compared after normalising, Greek letters spelled out, ChEBI ids too when the gold has them). Currency molecules are
ignored on both sides, unless a side is all currency; then that side is scored on all its molecules. Group
carriers (SAM/SAH, PAPS/PAP, UDP, FAD/FADH2, CTP/CMP, plastoquinone/-ol, quinone/hydroquinone, ubiquinone/-ol) count as
currency too, by name or by id (CURRENCY_IDS), because one carrier pair is shared by many steps. A run step (stated or filled, not "possible") that matches no gold step is an extra step.
A run passes when it finds half or more of the gold steps.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

CURRENCY = {"h2o", "water", "h", "h+", "proton", "hydron", "atp", "adp", "amp", "nad", "nad+", "nadh", "nadp",
            "nadp+", "nadph", "co2", "carbon dioxide", "o2", "oxygen", "dioxygen", "pi", "phosphate", "ppi",
            "diphosphate", "pyrophosphate", "coa", "coenzyme a", "nh3", "ammonia", "ammonium", "nh4+", "hydrogen ion", "electron",
            # the spelled-out names PathBank uses
            "adenosine triphosphate", "adenosine diphosphate", "adenosine monophosphate", "phosphoric acid",
            # group carriers: the same pair sits in many steps (sulfotransferases, methylations, desaturations)
            "s-adenosylmethionine", "s-adenosyl-l-methionine", "s-adenosyl methionine", "sam", "adomet",
            "s-adenosylhomocysteine", "s-adenosyl-l-homocysteine", "s-adenosyl homocysteine", "sah", "adohcy",
            "paps", "3'-phosphoadenosine 5'-phosphosulfate", "3'-phosphoadenosine-5'-phosphosulfate",
            "phosphoadenosine phosphosulfate", "pap", "adenosine 3',5'-diphosphate", "adenosine 3',5'-bisphosphate",
            "3'-phosphoadenosine 5'-phosphate", "udp", "uridine diphosphate", "uridine 5'-diphosphate",
            "fad", "fadh2", "fadh", "flavin adenine dinucleotide", "ctp", "cmp", "cytidine triphosphate",
            "cytidine monophosphate", "cytidine 5'-triphosphate", "cytidine 5'-monophosphate",
            "plastoquinone", "plastoquinone-9", "plastoquinone 9", "plastoquinol", "plastoquinol-9",
            "plastoquinol 9", "quinone", "hydroquinone", "ubiquinone", "ubiquinol", "ubiquinone-10", "ubiquinol-10",
            # carotenoid desaturation and hydroxylation steps share these pairs (found by the duplicate check, job 22)
            "fmn", "fmnh2", "flavin mononucleotide", "reduced ferredoxin", "oxidized ferredoxin", "ferredoxin"}
# The same carriers by id: ChEBI (neutral and charged form), KEGG compound, PathWhiz compound.
CURRENCY_IDS = {"CHEBI:15414", "CHEBI:59789", "C00019", "PW_C000921",            # S-adenosylmethionine
                "CHEBI:16680", "CHEBI:57856", "C00021", "PW_C000749",            # S-adenosylhomocysteine
                "CHEBI:17980", "CHEBI:58339", "C00053", "PW_C000886",            # PAPS
                "CHEBI:17985", "CHEBI:58343", "C00054", "PW_C000043",            # PAP
                "CHEBI:17659", "CHEBI:58223", "C00015", "PW_C000201",            # UDP
                "CHEBI:16238", "CHEBI:57692", "C00016",                          # FAD
                "CHEBI:17877", "CHEBI:58307", "C01352",                          # FADH2
                "CHEBI:17677", "CHEBI:37563", "C00063", "PW_C000057",            # CTP
                "CHEBI:17361", "CHEBI:60377", "C00055", "PW_C000064",            # CMP
                "C10385", "PW_C011346",                                          # plastoquinone-9
                "CHEBI:28026", "C16695", "PW_C057910",                           # plastoquinol-9
                "CHEBI:16509", "C00472", "PW_C001860",                           # quinone
                "CHEBI:17594", "C00530", "PW_C001632",                           # hydroquinone
                "CHEBI:16389", "C00399",                                         # ubiquinone
                "CHEBI:17976", "C00390",                                        # ubiquinol
                "CHEBI:58210", "C00061", "PW_C104784",                           # FMN
                "CHEBI:16048", "C01847", "PW_C000891",                           # FMNH2
                "CHEBI:17513", "C00138", "PW_C041102",                           # reduced ferredoxin
                "CHEBI:17908", "C00139", "PW_C041101"}                           # oxidized ferredoxin


GREEK = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "ζ": "zeta", "η": "eta", "θ": "theta",
         "κ": "kappa", "λ": "lambda", "μ": "mu", "ω": "omega", "ψ": "psi", "σ": "sigma"}


CIS = re.compile(r"((?:\d+'?,)*\d+'?)(?=-?(?:di|tri|tetra|penta|hexa)?-?(?:cis|trans)\b)")
LOC = re.compile(r"(\d+)")


def norm(name: str) -> str:
    """Names compared as one key: lower case, Greek letters spelled out both ways (ζ-carotene is zeta-carotene), no
    spaces or punctuation, no leading L-/D-. Job 31, each the same compound by the ids in the commit message: ChEBI's
    <em>/<i> markup is dropped; the locants in front of cis/trans are sorted (9,15,9'-tricis = 9,9',15-tri-cis); a name
    ending in "ic acid" ends in "ate" (abscisic acid = abscisate); "N-stemene" is "stem-N-ene" for diterpene stems (ent-16-kaurene = ent-kaur-16-ene)."""
    s = re.sub(r"</?[a-z]+>", "", (name or "").lower().strip())
    for g, w in GREEK.items():
        s = s.replace(g, w)
    s = re.sub(r"^(l|d|\(s\)|\(r\))-", "", s)
    s = CIS.sub(lambda m: ",".join(sorted((x.replace("'", "p") for x in m[1].split(",")), key=lambda x: (int(LOC.match(x)[1]), x))), s)
    s = re.sub(r"ic acid$", "ate", s)
    s = re.sub(r"^(ent-)?(\d+)-(kaur|pimar|abiet|labd|cembr|beyer|atis)ene$", r"\1\3-\2-ene", s)
    s = re.sub(r"[\s\-_,'()\[\]]+", "", s)
    return s


def gold_side(names, ids) -> set[str]:
    """Match keys of one gold side: names of the non-currency molecules plus ids. When the side has a non-currency
    molecule, carrier ids are dropped (they would match every step that shares the carrier); when it is all
    currency, all its names and ids are kept."""
    names = [n for n in names if (n or "").strip()]
    main = [n for n in names if n.lower().strip() not in CURRENCY]
    keys = {str(x).upper() for x in ids}
    if main:
        keys -= CURRENCY_IDS
    return {norm(n) for n in (main or names)} | keys


def run_steps(pw: dict) -> list[tuple[set[str], set[str]]]:
    names = {}
    for c in pw.get("compounds", []):
        keys = {norm(c.get("name", ""))} | {norm(x) for x in ([] if c.get("is_class") else c.get("synonyms", []))}  # job 27: a synonym matches too
        for f in ("chebi", "kegg", "pathbank"):  # gold ids: ChEBI, KEGG compound, PathWhiz compound
            if c.get(f):
                keys.add(str(c[f]).upper())
        names[c["id"]] = (c.get("name", ""), keys)
    steps = []
    for r in pw.get("reactions", []):
        if r.get("status") == "possible":
            continue
        side = {}
        for k in ("inputs", "outputs"):
            parts = [names.get(p["ref"], ("", set())) for p in r.get(k, [])]
            main = [keys for nm, keys in parts if nm.lower().strip() not in CURRENCY and not keys & CURRENCY_IDS]
            side[k] = set().union(*(main or [keys for _, keys in parts]))  # all currency: score on all of it
        steps.append((side["inputs"], side["outputs"]))
    return steps


def score(pw: dict, gold: dict) -> dict:
    found, missed = [], []
    steps = run_steps(pw)
    matched = set()  # indexes of run steps that match some gold step
    for g in gold.get("steps", []):
        gin = gold_side(g.get("inputs", []), g.get("input_chebi", []))
        gout = gold_side(g.get("outputs", []), g.get("output_chebi", []))
        hits = {i for i, (rin, rout) in enumerate(steps) if gin & rin and gout & rout}
        matched |= hits
        (found if hits else missed).append(" + ".join(g.get("inputs", [])) + " -> " + " + ".join(g.get("outputs", [])))
    n = len(gold.get("steps", []))
    return {"pw": gold.get("pw"), "found": len(found), "of": n, "run_steps": len(steps),
            "percent_found": round(100 * len(found) / n) if n else 0, "extra_steps": len(steps) - len(matched),
            "passed": n > 0 and len(found) * 2 >= n, "missed": missed}


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    pw = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    gold = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    res = score(pw, gold)
    print(json.dumps(res, indent=2))
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
