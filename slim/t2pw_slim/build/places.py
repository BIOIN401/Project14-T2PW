"""Place names: common spellings to one key. An unknown place keeps its own name as the key.

GO ids here are only a head start; lookup/ontology.py confirms or fills them through OLS4.
"""
from __future__ import annotations

import re
from typing import Optional

# key -> (display name, GO id, spellings)
KNOWN: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "cytosol": ("Cytosol", "GO:0005829", ("cytosol", "cytoplasm", "cytoplasmic", "cytosolic")),
    # one key, the organelle, as the plastid below: a paper's "mitochondria" may mean the matrix or a membrane, so the
    # vague name is kept and the matrix joins it. Making it the matrix would state more than the paper says.
    "mitochondrion": ("Mitochondrion", "GO:0005739",
                      ("mitochondria", "mitochondrion", "mitochondrial", "mitochondrial matrix", "matrix of mitochondria",
                       "matrix", "mitochondrial matrix space")),
    "mitochondrial_inner_membrane": ("Mitochondrial inner membrane", "GO:0005743",
                                     ("mitochondrial inner membrane", "inner mitochondrial membrane")),
    "mitochondrial_intermembrane_space": ("Mitochondrial intermembrane space", "GO:0005758",
                                          ("mitochondrial intermembrane space", "intermembrane space", "intermembrane space of mitochondria",
                                           "mitochondrial ims", "ims")),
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
                    ("er membrane", "endoplasmic reticulum membrane", "microsomes", "microsomal", "microsome membrane")),
    "golgi": ("Golgi apparatus", "GO:0005794", ("golgi", "golgi apparatus", "golgi complex")),
    "peroxisome": ("Peroxisome", "GO:0005777", ("peroxisome", "peroxisomes", "peroxisomal", "glyoxysome")),
    "nucleus": ("Nucleus", "GO:0005634", ("nucleus", "nuclear", "nuclei")),
    "vacuole": ("Vacuole", "GO:0005773", ("vacuole", "vacuolar", "vacuoles")),
    "lysosome": ("Lysosome", "GO:0005764", ("lysosome", "lysosomal", "lysosomes")),
    "plasma_membrane": ("Plasma membrane", "GO:0005886", ("plasma membrane", "cell membrane", "plasmalemma")),
    "extracellular": ("Extracellular space", "GO:0005615",
                      ("extracellular", "extracellular space", "extracellular region", "outside the cell", "blood",
                       "plasma", "serum")),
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


def key_for(name: Optional[str]) -> Optional[str]:
    """Return a place key for a spelling, or None for no place."""
    if not name or not name.strip():
        return None
    n = norm(name)
    if n in _BY_SPELLING:
        return _BY_SPELLING[n]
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
_CONTEXT = re.compile(rf"\b({_OLD}|{_NEW})\b")
_COMPARTMENT = re.compile(r"membrane|lumen|matrix|stroma|envelope|space|reticulum|vacuol|plastid|chloroplast|mitochond|"
                          r"cytosol|cytoplasm|nucle|peroxisom|golgi|thylakoid|apoplast|vesicle|organelle|lysosom|wall|periplasm|plast|somes?\b|\bt tubules?|transverse|bod(y|ies)|droplet|tonoplast|\ber\b")


def is_context(name: Optional[str], ends: bool = False) -> bool:
    """True for a name that is a tissue, organ, species or experiment and no known compartment. ends=True: a transport
    end, which keeps a cell type or organ as its place (job 47; a one-sided transport is drawn worse than a tissue end)."""
    if not name or not name.strip() or key_for(name) in KNOWN:
        return False
    n = norm(name)
    return bool((_CONTEXT_OLD if ends else _CONTEXT).search(n)) and not _COMPARTMENT.search(n)


def display(key: str, original: str) -> str:
    if key in KNOWN:
        return KNOWN[key][0]
    o = original.strip()
    return o[:1].upper() + o[1:]


def seed_go(key: str) -> Optional[str]:
    return KNOWN[key][1] if key in KNOWN else None
