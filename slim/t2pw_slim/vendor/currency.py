"""Currency (side) molecules for drawing and drawing metrics: one list, shared by the diagram renderer (side stubs) and
checks/layout_metrics (reading order, duplicate names). Compounds nearly every metabolic reaction shares: nucleotides,
NAD(P)(H), FAD(H2), water, H+, CO2, O2, NH3, phosphate and pyrophosphate, CoA, SAM/SAH and the common metal ions.
A molecule is recognised by name (any usual spelling) or by its ChEBI or KEGG id. Stdlib only.
(The pipeline's own classification, pipeline/cofactor_policy.py, is a different question and is not used here.)

API kept for older callers: norm, is_currency(name), CURRENCY (lower-case spellings). New: is_currency(name, chebi=, kegg=),
family(...), pair_group(...), is_subject(...)."""
import re

# family -> (spellings, ChEBI numbers, KEGG ids). Spellings are matched after fold(): case, hyphens, underscores, spaces
# and "(2+)" charge brackets do not matter.
_F = {
    "atp": (("atp", "adenosine triphosphate", "adenosine 5'-triphosphate", "adenosine 5'-triphosphoric acid"), ("15422", "30616"), ("C00002",)),
    "adp": (("adp", "adenosine diphosphate", "adenosine 5'-diphosphate"), ("16761", "456216"), ("C00008",)),
    "amp": (("amp", "adenosine monophosphate", "adenosine 5'-monophosphate", "adenylate"), ("16027", "456215"), ("C00020",)),
    "gtp": (("gtp", "guanosine triphosphate", "guanosine 5'-triphosphate"), ("15996", "37565"), ("C00044",)),
    "gdp": (("gdp", "guanosine diphosphate", "guanosine 5'-diphosphate"), ("17552", "58189"), ("C00035",)),
    "gmp": (("gmp", "guanosine monophosphate", "guanosine 5'-monophosphate"), ("17345", "58115"), ("C00144",)),
    "utp": (("utp", "uridine triphosphate", "uridine 5'-triphosphate"), ("15713", "46398"), ("C00075",)),
    "udp": (("udp", "uridine diphosphate", "uridine 5'-diphosphate"), ("17659", "58223"), ("C00015",)),
    "ump": (("ump", "uridine monophosphate", "uridine 5'-monophosphate"), ("16695", "57865"), ("C00105",)),
    "ctp": (("ctp", "cytidine triphosphate", "cytidine 5'-triphosphate"), ("17677", "37563"), ("C00063",)),
    "cdp": (("cdp", "cytidine diphosphate", "cytidine 5'-diphosphate"), ("17239", "58069"), ("C00112",)),
    "cmp": (("cmp", "cytidine monophosphate", "cytidine 5'-monophosphate"), ("17361", "60377"), ("C00055",)),
    "nad+": (("nad+", "nad", "nicotinamide adenine dinucleotide", "beta-nad+", "nad(+)"), ("15846", "57540"), ("C00003",)),
    "nadh": (("nadh", "reduced nicotinamide adenine dinucleotide", "nad(h)"), ("16908", "57945"), ("C00004",)),
    "nadp+": (("nadp+", "nadp", "nicotinamide adenine dinucleotide phosphate", "nadp(+)"), ("18009", "58349"), ("C00006",)),
    "nadph": (("nadph", "reduced nicotinamide adenine dinucleotide phosphate"), ("16474", "57783"), ("C00005",)),
    "nad(p)": (("nad(p)h", "nad(p)+", "nadp(h)", "nad(p)"), (), ()),
    "fad": (("fad", "flavin adenine dinucleotide"), ("16238", "57692"), ("C00016",)),
    "fadh2": (("fadh2", "reduced flavin adenine dinucleotide"), ("17877", "58307"), ("C01352",)),
    "h2o": (("h2o", "water", "dihydrogen oxide"), ("15377",), ("C00001",)),
    "h+": (("h+", "hydrogen ion", "proton", "hydron", "h(+)"), ("15378", "24636"), ("C00080",)),
    "co2": (("co2", "carbon dioxide"), ("16526",), ("C00011",)),
    "o2": (("o2", "oxygen", "dioxygen"), ("15379",), ("C00007",)),
    "nh3": (("nh3", "ammonia", "nh4+", "ammonium", "ammonium ion"), ("16134", "28938"), ("C00014",)),
    "pi": (("pi", "phosphate", "orthophosphate", "inorganic phosphate", "hydrogen phosphate", "hpo4"), ("18367", "26078", "43474"), ("C00009",)),
    "ppi": (("ppi", "pyrophosphate", "diphosphate", "inorganic pyrophosphate", "inorganic diphosphate"), ("18361", "33019"), ("C00013",)),
    "coa": (("coa", "coa-sh", "coash", "coenzyme a", "coenzyme-a", "hs-coa"), ("15346", "57287"), ("C00010",)),
    "sam": (("sam", "adomet", "s-adenosyl-l-methionine", "s-adenosylmethionine", "s-adenosyl l-methionine",
             "s-adenosyl-methionine", "s-adenosyl methionine"), ("15414", "59789"), ("C00019",)),
    "sah": (("sah", "adohcy", "s-adenosylhomocysteine", "s-adenosyl-l-homocysteine", "s-adenosyl l-homocysteine",
             "s-adenosyl homocysteine"), ("16680", "57856"), ("C00021",)),
    "mg2+": (("mg2+", "mg2", "mg++", "mg 2+", "magnesium", "magnesium ion", "magnesium(2+)", "mg(2+)"), ("18420",), ("C00305",)),
    "mgcl2": (("mgcl2", "magnesium chloride"), ("6636",), ("C07755",)),
    "ca2+": (("ca2+", "ca2", "ca++", "calcium", "calcium ion", "calcium(2+)"), ("29108",), ("C00076",)),
    "na+": (("na+", "sodium", "sodium ion", "sodium(1+)"), ("29101",), ("C01330",)),
    "k+": (("k+", "potassium", "potassium ion", "potassium(1+)"), ("29103",), ("C00238",)),
    "fe2+": (("fe2+", "fe2", "fe++", "iron(2+)", "ferrous iron"), ("29033",), ("C14818",)),
    "fe3+": (("fe3+", "fe3", "fe+++", "iron(3+)", "ferric iron"), ("29034",), ("C14819",)),
    "zn2+": (("zn2+", "zn2", "zn++", "zinc", "zinc ion", "zinc(2+)"), ("29105",), ("C00038",)),
    "mn2+": (("mn2+", "mn2", "mn++", "manganese", "manganese(2+)"), ("29035",), ("C00034",)),
    "cu2+": (("cu2+", "cu2", "cu++", "copper(2+)"), ("29036",), ("C00070",)),
    "cl-": (("cl-", "chloride", "chloride ion"), ("17996",), ()),
}
# families whose members are the two ends of one textbook cofactor arrow (in at the tail, out at the head)
_PAIR = {"atp": "adenylate", "adp": "adenylate", "amp": "adenylate", "ppi": "adenylate", "pi": "adenylate", "gtp": "guanylate", "gdp": "guanylate", "gmp": "guanylate",
         "utp": "uridylate", "udp": "uridylate", "ump": "uridylate", "ctp": "cytidylate", "cdp": "cytidylate", "cmp": "cytidylate",
         "nad+": "nad", "nadh": "nad", "nadp+": "nadp", "nadph": "nadp", "nad(p)": "nad(p)", "fad": "fad", "fadh2": "fad",
         "sam": "sam", "sah": "sam"}


def norm(name) -> str:
    return re.sub(r"\s+", " ", (name or "").strip().lower())


def fold(name) -> str:
    """Spelling key: case, whitespace, hyphens, underscores and '(2+)'-style charge brackets do not matter."""
    s = norm(name).replace("’", "'").replace("′", "'")
    s = re.sub(r"\((\d?[+-]+)\)", r"\1", s)
    return re.sub(r"[\s_-]+", " ", s).strip()


_BY_NAME = {fold(s): fam for fam, (names, _, _) in _F.items() for s in names}
_BY_CHEBI = {c: fam for fam, (_, ch, _) in _F.items() for c in ch}
_BY_KEGG = {k: fam for fam, (_, _, kg) in _F.items() for k in kg}
# lower-case spellings (as written above, plus the folded form) for callers that compare norm(name) with CURRENCY
CURRENCY = frozenset({norm(s) for names, _, _ in _F.values() for s in names} | set(_BY_NAME)
                     | {"gtp", "gdp", "udp", "nad(p)h", "nad(p)+", "nadp(h)", "s-adenosyl-l-methionine", "coa-sh"})


def family(name=None, chebi=None, kegg=None):
    """Currency family key ('atp', 'h2o', 'mg2+' ...) of a molecule by id first (ChEBI, KEGG), then by name; None if it is
    not a currency molecule. Ids may carry the 'CHEBI:' prefix."""
    by_name = _BY_NAME.get(fold(name))
    if by_name:
        return by_name
    c = re.sub(r"^chebi:", "", str(chebi or "").strip(), flags=re.I)
    k = str(kegg or "").strip().upper()
    fam = _BY_CHEBI.get(c) or _BY_KEGG.get(k)
    # a wrong id (the data has some) must not turn a real intermediate into a side molecule: an id alone counts only when
    # the name also holds one of the family's spellings as whole words ("ATP(4-)", "Mg(2+)", "NADH2")
    if fam and name:
        toks = re.findall(r"[a-z0-9]+", norm(name))
        grams = {" ".join(toks[i:j]) for i in range(len(toks)) for j in range(i + 1, len(toks) + 1)}
        if any(" ".join(re.findall(r"[a-z0-9]+", fold(s))) in grams for s in _F[fam][0]):
            return fam
        return None
    return fam


def is_currency(name, chebi=None, kegg=None) -> bool:
    return family(name, chebi, kegg) is not None


def pair_group(fam):
    """Which cofactor arrow a family belongs to ('adenylate', 'nad' ...), or None."""
    return _PAIR.get(fam)


# water, H+, phosphate and diphosphate end many longer names ("pyridoxal 5'-phosphate"); never a big molecule beside carbon
INORGANIC = ("h2o", "h+", "pi", "ppi")
CARBONLESS = frozenset(INORGANIC + ("o2", "nh3", "mg2+", "mgcl2", "ca2+", "na+", "k+", "fe2+", "fe3+", "zn2+", "mn2+", "cu2+", "cl-"))


def is_subject(fam, pathway_name) -> bool:
    """True when the pathway is about this molecule (CoA in 'Coenzyme A biosynthesis', NAD in 'NAD salvage'): it is then
    the story, not a side molecule, and stays a main node."""
    if not fam or not pathway_name:
        return False
    hay = " " + fold(pathway_name) + " "
    # an inorganic one counts only where it starts a name of its own: first in the title, or after punctuation, "of" or "and"
    before = r"(?:^|[,;:/(]| of| and) " if fam in INORGANIC else " "
    return any(re.search(before + re.escape(fold(s)) + " ", hay) for s in _F[fam][0] if len(fold(s)) > 2)
