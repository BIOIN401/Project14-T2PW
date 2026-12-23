"""Place names: common spellings to one key. An unknown place keeps its own name as the key.

GO ids here are only a head start; lookup/ontology.py confirms or fills them through OLS4.
"""
from __future__ import annotations

import re
from typing import Optional

# key -> (display name, GO id, spellings)
KNOWN: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "cytosol": ("Cytosol", "GO:0005829", ("cytosol", "cytoplasm", "cytoplasmic", "cytosolic", "sarcoplasm")),
    # one key, the organelle, as the plastid below: a paper's "mitochondria" may mean the matrix or a membrane, so the
    # vague name is kept and the matrix joins it. Making it the matrix would state more than the paper says.
    "mitochondrion": ("Mitochondrion", "GO:0005739",
                      ("mitochondria", "mitochondrion", "mitochondrial", "mitochondrial matrix", "matrix of mitochondria",
                       "matrix", "mitochondrial matrix space", "mitochondrion matrix",
                       "mitochondrion membrane")),
    "mitochondrial_inner_membrane": ("Mitochondrial inner membrane", "GO:0005743",
                                     ("mitochondrial inner membrane", "inner mitochondrial membrane", "mitochondrion inner membrane",
                                      "mitochondrial im", "imm")),
    "mitochondrial_outer_membrane": ("Mitochondrial outer membrane", "GO:0005741",
                                     ("mitochondrial outer membrane", "outer mitochondrial membrane", "mitochondrion outer membrane", "omm")),
    "mitochondrial_intermembrane_space": ("Mitochondrial intermembrane space", "GO:0005758",
                                          ("mitochondrial intermembrane space", "intermembrane space", "intermembrane space of mitochondria",
                                           "mitochondrial ims", "ims", "mitochondrion intermembrane space",
                                           "intermembrane space of the mitochondria")),
    "chloroplast_stroma": ("Chloroplast stroma", "GO:0009570",
                           ("chloroplast stroma", "stroma", "plastid stroma", "stromal")),
    # one key: a paper that says "chloroplast" in one place and "plastid" in another means the same place
    "plastid": ("Plastid", "GO:0009536", ("plastid", "plastids", "plastidial", "plastidic", "chloroplast",
                                          "chloroplasts", "chloroplastic")),
    "chloroplast_outer_membrane": ("Chloroplast outer membrane", "GO:0009707",
                                   ("outer envelope membrane", "oem", "chloroplast outer membrane",
                                    "chloroplast outer envelope membrane", "outer envelope")),
    "chloroplast_inner_membrane": ("Chloroplast inner membrane", "GO:0009706",
                                   ("inner envelope membrane", "iem", "chloroplast inner membrane",
                                    "chloroplast inner envelope membrane", "inner envelope")),
    "plastid_envelope": ("Plastid envelope", "GO:0009526", ("plastid envelope",)),
    "chloroplast_envelope": ("Chloroplast envelope", "GO:0009941", ("chloroplast envelope", "envelope")),
    "thylakoid": ("Thylakoid", "GO:0009579", ("thylakoid", "thylakoids", "thylakoid membrane")),
    "endoplasmic_reticulum": ("Endoplasmic reticulum", "GO:0005783",
                              ("endoplasmic reticulum", "er", "er lumen", "endoplasmic reticulum lumen")),
    "er_membrane": ("Endoplasmic reticulum membrane", "GO:0005789",
                    ("er membrane", "endoplasmic reticulum membrane", "microsome", "microsomes", "microsomal", "microsome membrane")),
    "golgi": ("Golgi apparatus", "GO:0005794", ("golgi", "golgi apparatus", "golgi complex", "golgi apparatus membrane")),
    "peroxisome": ("Peroxisome", "GO:0005777", ("peroxisome", "peroxisomes", "peroxisomal", "glyoxysome", "peroxisome matrix", "peroxisomal matrix",
                                  "peroxisome membrane", "peroxisomal membrane")),
    "nucleus": ("Nucleus", "GO:0005634", ("nucleus", "nuclear", "nuclei")),
    "vacuole": ("Vacuole", "GO:0005773", ("vacuole", "vacuolar", "vacuoles", "vacuole membrane")),
    "lysosome": ("Lysosome", "GO:0005764", ("lysosome", "lysosomal", "lysosomes", "lysosome membrane")),
    "lipid_droplet": ("Lipid droplet", "GO:0005811", ("lipid droplet", "lipid droplets", "lds")),
    "plasma_membrane": ("Plasma membrane", "GO:0005886", ("plasma membrane", "cell membrane", "plasmalemma", "cell inner membrane")),
    "extracellular": ("Extracellular space", "GO:0005615",
                      ("extracellular", "extracellular space", "extracellular region", "outside the cell", "blood",
                       "plasma", "serum", "bloodstream", "circulating blood", "secreted")),
    "cell_wall": ("Cell wall", "GO:0005618", ("cell wall", "apoplast", "apoplastic")),
    "periplasm": ("Periplasmic space", "GO:0042597", ("periplasm", "periplasmic space", "periplasmic")),
    "synaptic_vesicle": ("Synaptic vesicle", "GO:0008021", ("synaptic vesicle", "synaptic vesicles")),
}
_BY_SPELLING = {s: key for key, (_, _, spellings) in KNOWN.items() for s in spellings}


def _drop_short_form(s: str) -> str:
    """"endoplasmic reticulum (er)" -> "endoplasmic reticulum". Only when the bracket is the initials of the words
    before it, or another spelling of the same place; "thylakoid (lumen)" keeps its qualifier."""
    m = re.match(r"^(.*\S)\s*\(\s*([a-z0-9]{2,6})\s*\)$", s)
    if not m:
        return s
    words = [w for w in re.split(r"[\s\-_]+", m[1]) if w]
    if "".join(w[0] for w in words) == m[2] or (_BY_SPELLING.get(m[2]) and _BY_SPELLING.get(m[2]) == _BY_SPELLING.get(m[1])):
        return m[1]
    return s


def norm(name: str) -> str:
    s = name.casefold().strip()
    s = re.sub(r"^(the|in the|in)\s+", "", s)
    s = _drop_short_form(s)
    s = re.sub(r"[_\-]+", " ", s)
    return re.sub(r"\s+", " ", s).strip(" .,;")


def key_for(name: Optional[str], peel: bool = True) -> Optional[str]:
    """Return a place key for a spelling, or None for no place. peel=False reads no tissue or cell word off the front."""
    if not name or not name.strip():
        return None
    n = s = norm(name)
    while peel and s not in _BY_SPELLING and (m := _QUALIFIER.match(s)):  # "brain mitochondria", "liver microsomes"
        s = s[m.end():]
    if s in _BY_SPELLING and (s == n or s not in _PLANT_OR_ORGANELLE):
        return _BY_SPELLING[s]
    return re.sub(r"[^a-z0-9]+", "_", n).strip("_") or None


# A tissue, organ, species or experiment is where or in what the work was done, not a compartment of the cell.
# A name with a compartment word in it ("root plastids", "leaf peroxisome") stays a compartment.
_OLD = (r"leaf|leaves|fruits?|petals?|flowers?|roots?|seeds?|seedlings?|stems?|tissues?|organs?|"
        r"plants?|bacteria|bacterial|yeasts?|cultures?|in vitro|in vivo|tomato|petunia|roses?|melon|"
        r"arabidopsis|tobacco|maize|rice|wheat|soybean|potato|strawberry|grape|apple|e\. coli")
# job 47 (F3): cell types and organs the ontology answers later as CL or BTO terms, not GO compartments
_NEW = (r"hepatocytes?|neurons?|astrocytes?|adipocytes?|enterocytes?|myocytes?|erythrocytes?|rptecs?|"
        r"tubules?|tubular|glands?|liver|kidneys?|brain|gut|intestines?|intestinal")
_CONTEXT_OLD = re.compile(rf"\b({_OLD})\b")
_QUALIFIER = re.compile(rf"(?!(?:bacteria|bacterial|yeasts?)\b)(?:{_OLD}|{_NEW}|neuronal|hepatic|renal|cardiac|thyrocyte|cellular|cell|human|mammalian)\s+")
# words that mean a plant or organelle place only on their own: "cell envelope" and "tissue stroma" are not those
_PLANT_OR_ORGANELLE = {"matrix", "stroma", "envelope", "inner envelope", "outer envelope"}
# the whole body, a ketone body and an organ's wall hold a compartment word but are no compartment
_NOT_ONE = re.compile(r"\b(whole|human) body\b|ketone bod|\b(gastric|stomach|gut|intestinal|bladder|arterial|vascular|vessel) wall\b")
# a word for some membrane or space, none in particular
_VAGUE = re.compile(r"(total |cellular |cell )?(membranes?|lumen|organelles?|compartments?)( fraction)?$")
_COMPARTMENT = re.compile(r"membrane|lumen|matrix|stroma|envelope|space|reticulum|vacuol|plastid|chloroplast|mitochond|"
                          r"cytosol|cytoplasm|nucle|peroxisom|golgi|thylakoid|apoplast|vesicle|organelle|lysosom|wall|periplasm|plast|somes?\b|\bt tubules?|transverse|bod(y|ies)|droplet|tonoplast|granule|cili|flagell|synap|capsule|surface|\ber\b|"
                          r"lemma|crista|caveol|\brafts?\b|microvill|cisterna|plasmodesm|pyrenoid|chromatophor|cytoskelet|\b(imm|omm|ims)\b")


def is_context(name: Optional[str], ends: bool = False) -> bool:
    """True for a name that is no compartment of the cell. A step's place must be a known compartment or hold a
    compartment word: "cells", "intracellular", "urine", "human feces" or a bare "membrane" are not places.
    ends=True: a transport end, where only a tissue, species or experiment is left out; it keeps a cell type or organ
    (job 47; a one-sided transport is drawn worse than a tissue end)."""
    if not name or not name.strip() or key_for(name) in KNOWN:
        return False
    n = norm(name)
    if ends:
        return bool(_CONTEXT_OLD.search(n)) and not _COMPARTMENT.search(n)
    return bool(_VAGUE.match(n) or _NOT_ONE.search(n)) or not _COMPARTMENT.search(n)


def peeled_together(a: Optional[str], b: Optional[str]) -> bool:
    """True when two names are one key only because their cell or tissue words were read off ("astrocyte cytosol",
    "neuronal cytosol"): as the two ends of a transport they are two places."""
    return key_for(a) == key_for(b) and key_for(a, False) != key_for(b, False)


def display(key: str, original: str) -> str:
    if key in KNOWN:
        return KNOWN[key][0]
    o = original.strip()
    return o[:1].upper() + o[1:]


def seed_go(key: str) -> Optional[str]:
    return KNOWN[key][1] if key in KNOWN else None
