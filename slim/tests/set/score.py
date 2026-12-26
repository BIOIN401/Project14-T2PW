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

Job 42 (each rule below is tried on a gold step only when the one before it found nothing):
  1. exact keys, as above;
  2. loose names (S1): the same keys with a trailing "(...)", an anomer mark (alpha-D-) and an isomer mark
     (7,9,9'-tricis-, cis-8,11,14,17-) removed, and ALIAS names (dcAdoMet is S-adenosylmethioninamine);
  3. chain (S4): two run steps joined by an intermediate that no gold step uses stand for one gold step.
GDP and GTP are currency (S2). A gold key that is a co-product of its step is not a main compound and cannot match
alone (gold_steps): CO_PRODUCT is formaldehyde, H2O2 and IPP, by name and id. Not applied, measured in tests/gold/FIXES.md: S3 (a reverse step with mirrored
cofactors) and S5 (one run step for 2 or 3 gold steps), because both change what counts as found.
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
            "fmn", "fmnh2", "flavin mononucleotide", "reduced ferredoxin", "oxidized ferredoxin", "ferredoxin",
            # job 42: GDP/GTP cycle through many steps (pantothenate gold 7 is found through them)
            "gdp", "gtp", "guanosine diphosphate", "guanosine triphosphate", "guanosine 5'-diphosphate",
            "guanosine 5'-triphosphate"}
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
                "CHEBI:17908", "C00139", "PW_C041101",                           # oxidized ferredoxin
                "CHEBI:17552", "CHEBI:58189", "C00035",                          # GDP
                "CHEBI:15996", "CHEBI:37565", "C00044", "PW_C000986"}            # GTP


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


TRAIL = re.compile(r"\s*\([^()]*\)\s*$")  # "(24:6 n-3)", "(ETA)"
LEAD = re.compile(r"^\((?:[\d']+-?)?(?:cis|trans|[ezrs])(?:[,\s]*(?:[\d']+-?)?(?:cis|trans|[ezrs]))*\)-?")  # "(9-cis,9'-cis)-", "(2E,6E)-"
ANOMER = re.compile(r"(?<![a-z])(?:alpha|beta)-[dl]-")
ISOMER = re.compile(r"(?<![a-z])(?:[\d']+(?:,[\d']+)*-)?(?:all-|di|tri|tetra|penta|hexa)?-?(?:cis|trans)-")
# one name is another's in KEGG: C01137 S-adenosylmethioninamine = dcSAM = decarboxylated S-adenosylmethionine
ALIAS = {"dcadomet": "sadenosylmethioninamine", "dcsam": "sadenosylmethioninamine",
         "decarboxylatedsadenosylmethionine": "sadenosylmethioninamine"}
CUR_KEYS = {norm(n) for n in CURRENCY} | CURRENCY_IDS
# Co-products: never the main compound of a gold step, so a shared one cannot match alone (job 42; caffeine's formaldehyde,
# the oxidases' H2O2, and IPP, the chain extender of every prenyl-diphosphate elongation: GPP + IPP -> FPP). By name and id.
CO_PRODUCT = {"formaldehyde", "hydrogenperoxide", "h2o2", "isopentenylpyrophosphate", "isopentenyldiphosphate", "ipp",
              "CHEBI:16842", "C00067", "PW_C001102", "CHEBI:16240", "C00027", "PW_C001783", "C00129", "CHEBI:16584", "CHEBI:128769", "PW_C001039"}
# Co-substrates: they come along in many steps and say little about which reaction it is. By name and id. Glutamine and the
# generic acceptor are not here: the first took a true find away, the second changed nothing (job 196).
CO_SUBSTRATE = {"2oxoglutarate", "oxoglutarate", "alphaketoglutarate", "glutamate", "reducedflavoprotein", "oxidizedflavoprotein",
                "CHEBI:30915", "CHEBI:16810", "C00026", "PW_C000134", "PW_C108873", "CHEBI:16015", "CHEBI:29985", "C00025",
                "PW_C000095", "PW_C108875", "PW_C002919", "PW_C002016"}
# water and H+ alone never make a step the reverse of another
WATER = {"water", "h2o", "h", "h+", "proton", "hydrogenion", "CHEBI:15377", "C00001", "PW_C001420", "CHEBI:15378", "C00080"}
NTP = {"atp", "adenosine triphosphate", "utp", "uridine triphosphate", "ctp", "cytidine triphosphate"}
LABEL = re.compile(r"\(\s*(?:[^()]*\s)?\d+:\d+[^()]*\)\s*$")  # "(24:5 n-3)": carbon:double bonds and n-3 / n-6 stay
LOCANTS = re.compile(r"^\d+(?:,\d+)+-")  # what is left of "cis-8,11,14,17-" once cis- is gone


def loose_name(name: str, relax: bool = False) -> str:
    """Job 42, S1. norm() of the name without an anomer mark (alpha-D-), an isomer mark (7,9,9'-tricis-, all-trans-, a leading
    (9-cis,9'-cis)-) and a trailing "(...)" that is no label. Double-bond positions after cis- (8,11,14,17) and a
    carbon:bond label (24:5 n-3) are kept, so omega-3 and omega-6 isomers stay apart. relax (gold side only) also drops
    them: the paper's name often has neither. A leading "(6Z,9Z,12Z)-" style prefix is still stripped whole, so GLA-CoA and
    ALA-CoA can share a key; no current gold uses those names. Used only for a gold step the exact keys miss."""
    s = re.sub(r"</?[a-z]+>", "", (name or "").lower().strip())
    for g, w in GREEK.items():
        s = s.replace(g, w)
    s = ISOMER.sub("", ANOMER.sub("", LEAD.sub("", s)))
    for _ in range(2):
        m = TRAIL.search(s)
        if not m or len(s[:m.start()]) < 6 or (LABEL.search(s) and not relax):
            break
        s = s[:m.start()]
    if relax:
        s = LOCANTS.sub("", s)
    k = norm(s)
    return ALIAS.get(k, k)


LOCANT_LIST = re.compile(r"(?<![\w'])\d+'?(?:,\d+'?)+(?=-)")  # "3,5,3'-" is "3,3',5-"


def form(name: str) -> str:
    """One form of a name, for the loose pass: no leading article or chain-length word, locants sorted, "(3R)-" written "3-",
    no "sn-" or "1-O-", glycerol phosphates written glycero-, the carrier protein written "acp", and an acyl group on it
    named as its acid ("Butyryl-[acp]" is butyrate: the same step with the acid on the carrier)."""
    s = re.sub(r"(?i)^an? ", "", (name or "").strip())
    s = re.sub(r"(?i)\b(?:very[- ])?(?:short|medium|long)[- ]chain |\bfatty (?=acyl)", "", s)
    s = re.sub(r"\((\d+)[RSrs]\)-(?!\d)", r"\1-", s)
    s = re.sub(r"(?<![A-Za-z])sn-|(?<=\d-)O-", "", s)
    s = re.sub(r"(?i)glycerol(?=[- ]\d[- ]phosph)", "glycero", s)
    s = re.sub(r"(?i)acyl[- ]carrier[- ]protein", "acp", s)
    s = re.sub(r"(?i)yl-[\[(]?acp[\])]?$", "ate", s)
    return LOCANT_LIST.sub(lambda m: ",".join(sorted(m[0].split(","), key=lambda x: (int(x.rstrip("'")), x))), s)


PRENYL = re.compile(r"(?i)(?:mono|di|tri|tetra|penta|hexa|hepta|octa|nona|deca|undeca)prenyl")
# the class words of the lipid shorthand, "DG(16:0/18:1)", and of a fatty acyl-CoA
LIPID = re.compile(r"(?i)^(cdp-dg|lysop[ace]|mg|dg|tg|pa|pc|pe|ps|pi|pg|cl|sm|ce)\(.*\d:\d")
LIPID_CLASS = {"mg": ("monoacylglycerol", "1-acylglycerol"), "dg": ("diacylglycerol", "1,2-diacyl-sn-glycerol"),
               "tg": ("triacylglycerol",), "pa": ("phosphatidate", "phosphatidic acid"), "pc": ("phosphatidylcholine",),
               "pe": ("phosphatidylethanolamine",), "ps": ("phosphatidylserine",), "pi": ("phosphatidylinositol",),
               "pg": ("phosphatidylglycerol",), "cl": ("cardiolipin",), "cdp-dg": ("cdp-diacylglycerol",),
               "sm": ("sphingomyelin",), "ce": ("cholesterol ester",), "lysopa": ("lysophosphatidate",),
               "lysopc": ("lysophosphatidylcholine",), "lysope": ("lysophosphatidylethanolamine",)}
# a fatty acyl-CoA is a member of acyl-CoA; a chain stem gives way to "acyl" and keeps what stands before it (3-oxo-)
FATTY_COA = re.compile(r"(?i)(?:oyl|(?<!mal)onyl)-coa$")
STEM = re.compile(r"(?i)(?:but|hex|oct|dec|dodec|tetradec|hexadec|octadec|eicos|docos|tetracos|hexacos)anoyl(?=-coa$)")


def classes(name: str) -> list[str]:
    """The names of the classes a molecule is a member of, as far as its name says."""
    out = [PRENYL.sub("polyprenyl", name)] if PRENYL.search(name) else []
    m = LIPID.match(name.strip())
    out += LIPID_CLASS[m[1].lower()] if m else []
    if FATTY_COA.search(name.strip()):
        out += ["acyl-coa"] + ([STEM.sub("acyl", name.strip())] if STEM.search(name) else [])
    return out


def classed(gold: dict) -> dict:
    """The gold with each molecule's classes named beside it: our step on the class then matches its member's step."""
    add = lambda names: names + [c for n in names for c in classes(n)]  # noqa: E731
    return {**gold, "steps": [{**g, "inputs": add(g.get("inputs", [])), "outputs": add(g.get("outputs", []))}
                              for g in gold.get("steps", [])]}


def gold_side(names, ids, loose: bool = False, drop=frozenset()) -> set[str]:
    """Match keys of one gold side: names of the non-currency molecules plus ids. When the side has a non-currency
    molecule, carrier ids are dropped (they would match every step that shares the carrier); when it is all
    currency, all its names and ids are kept. loose adds the loose_name keys; drop is a set of keys left out
    (the side's co-products)."""
    names = [n for n in names if (n or "").strip()]
    main = [n for n in names if n.lower().strip() not in CURRENCY]
    keys = {str(x).upper() for x in ids}
    if main:
        keys -= CURRENCY_IDS
    use = [n for n in (main or names) if norm(n) not in drop]
    out = {norm(n) for n in use} | (keys - drop)
    return out | {loose_name(x, r) for n in use for x in (n, form(n)) for r in (False, True)} if loose else out


def run_steps(pw: dict, loose: bool = False) -> list[tuple[set[str], set[str]]]:
    names = {}
    for c in pw.get("compounds", []):
        syn = [] if c.get("is_class") else c.get("synonyms", [])
        keys = {norm(c.get("name", ""))} | {norm(x) for x in syn}  # job 27: a synonym matches too
        if loose:
            keys |= {loose_name(y) for x in [c.get("name", "")] + syn for y in (x, form(x))}
        for f in ("chebi", "kegg", "pathbank"):  # gold ids: ChEBI, KEGG compound, PathWhiz compound
            if c.get(f):
                keys.add(str(c[f]).upper())
        names[c["id"]] = (c.get("name", ""), keys - {""})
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


def gold_steps(gold: dict, loose: bool = False, keep_all: bool = False, strict: bool = False) -> list[tuple[set[str], set[str]]]:
    """(input keys, output keys) of each gold step. Job 42: a CO_PRODUCT key is left out of its side, unless that would
    empty the side (a step whose only molecule is IPP keeps it). keep_all returns the keys before anything is left out.
    Co-substrates are left out the same way. strict (the other-direction pass) empties a side whose only non-currency
    molecule is one; a side that is all currency is matched on all of it, as everywhere."""
    out = []
    for g in gold.get("steps", []):
        sides = []
        for nk, ik in (("inputs", "input_chebi"), ("outputs", "output_chebi")):
            names = g.get(nk, [])
            full = gold_side(names, g.get(ik, []))
            co = CO_PRODUCT | CO_SUBSTRATE
            # by name: the ids of a side's water or NAD must not count as "another molecule" and empty it
            main = any(n.lower().strip() not in CURRENCY and norm(n) not in co for n in names)
            side = gold_side(names, g.get(ik, []), loose, full & co if main and not keep_all else frozenset())
            if strict and not main and any(norm(n) in co for n in names):  # other direction: a co-substrate alone is nothing
                side = set()
            sides.append(side)
        out.append((sides[0], sides[1]))
    return out


def chain_hit(gi: int, gl: list, steps: list, used: set):
    """S4: one run step stands for gold step gi when two run steps join its input to its output through an intermediate
    no gold step uses (epoxysqualene: FPP to presqualene to squalene is gold's single step). used: every gold key,
    co-products included. Returns the two indexes."""
    gin, gout = gl[gi]
    for i, (a1, b1) in enumerate(steps):
        if not gin & a1:
            continue
        for j, (a2, b2) in enumerate(steps):
            mid = b1 & a2
            if j != i and gout & b2 and mid and not mid & used and not mid & CUR_KEYS and not (gin | gout) & mid:
                return {i, j}
    return None


def match(pw: dict, gold: dict) -> tuple[dict, set, int]:
    """(found: gold step index -> how, matched run step indexes, number of run steps). how is exact, loose or chain."""
    steps, lsteps = run_steps(pw), run_steps(pw, True)
    ge, gl = gold_steps(gold), gold_steps(gold, True)
    used = set().union(*(a | b for a, b in gold_steps(gold, True, True)))
    found, matched = {}, set()
    for gi, (gin, gout) in enumerate(ge):
        hits = {i for i, (rin, rout) in enumerate(steps) if gin & rin and gout & rout}
        how = "exact"
        if not hits:  # names the exact keys miss: second pass on the loose keys
            lin, lout = gl[gi]
            hits = {i for i, (rin, rout) in enumerate(lsteps) if lin & rin and lout & rout}
            how = "loose"
        if not hits:
            hits, how = chain_hit(gi, gl, lsteps, used) or set(), "chain"
        if hits:
            found[gi] = how
            matched |= hits
    return found, matched, len(steps)


def reverse_hits(pw: dict, gold: dict) -> set[int]:
    """Gold steps a solid run step writes the other way round: a main compound of each side, never a co-substrate, and a nucleoside
    triphosphate in both or in neither (a kinase or ligase is not its phosphatase or hydrolase run backwards)."""
    steps = run_steps(pw, True)
    name = {c["id"]: c.get("name", "").lower() for c in pw.get("compounds", [])}
    ntp = [any(name.get(p["ref"]) in NTP for k in ("inputs", "outputs") for p in r.get(k, []))
           for r in pw.get("reactions", []) if r.get("status") != "possible"]
    out = set()
    for gi, (gin, gout) in enumerate(gold_steps(gold, True, strict=True)):
        g = gold["steps"][gi]
        gntp = any(n.lower().strip() in NTP for n in g.get("inputs", []) + g.get("outputs", []))
        if any(gntp == has and gout & rin - WATER and gin & rout - WATER for (rin, rout), has in zip(steps, ntp)):
            out.add(gi)
    return out


def classify(pw: dict, gold: dict) -> list[str]:
    """One class per gold step, the first that holds (job 196). Only "found" counts as found; "as a class" is a solid step
    on a class of molecules for a member of it; "other direction" a solid step written the other way; "dashed" is any of
    these with possible steps counted."""
    found, wide = match(pw, gold)[0], classed(gold)
    asclass = match(pw, wide)[0]
    back = reverse_hits(pw, wide)
    solid = {**pw, "reactions": [{**r, "status": "filled"} if r.get("status") == "possible" else r for r in pw.get("reactions", [])]}
    dashed = set(match(solid, wide)[0]) | reverse_hits(solid, wide)
    return ["found" if i in found else "as a class" if i in asclass else "other direction" if i in back else "dashed" if i in dashed else "missing"
            for i in range(len(gold.get("steps", [])))]


def score(pw: dict, gold: dict) -> dict:
    found, matched, nsteps = match(pw, gold)
    gsteps = gold.get("steps", [])
    label = [" + ".join(g.get("inputs", [])) + " -> " + " + ".join(g.get("outputs", [])) for g in gsteps]
    n = len(gsteps)
    return {"pw": gold.get("pw"), "found": len(found), "of": n, "run_steps": nsteps,
            "percent_found": round(100 * len(found) / n) if n else 0, "extra_steps": nsteps - len(matched),
            "passed": n > 0 and len(found) * 2 >= n, "missed": [s for i, s in enumerate(label) if i not in found],
            "found_how": {str(i): h for i, h in found.items()}, "matched_run": sorted(matched)}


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
