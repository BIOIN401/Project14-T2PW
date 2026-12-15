"""Place names: common spellings to one key. An unknown place keeps its own name as the key.

GO ids here are only a head start; lookup/ontology.py confirms or fills them through OLS4.
"""
from __future__ import annotations

import re
from typing import Optional

# key -> (display name, GO id, spellings)
KNOWN: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "cytosol": ("Cytosol", "GO:0005829", ("cytosol", "cytoplasm", "cytoplasmic", "cytosolic")),
    "mitochondrial_matrix": ("Mitochondrial matrix", "GO:0005759", ("mitochondrial matrix", "matrix of mitochondria")),
    "mitochondrion": ("Mitochondrion", "GO:0005739", ("mitochondria", "mitochondrion", "mitochondrial")),
    "mitochondrial_inner_membrane": ("Mitochondrial inner membrane", "GO:0005743",
                                     ("mitochondrial inner membrane", "inner mitochondrial membrane")),
    "mitochondrial_intermembrane_space": ("Mitochondrial intermembrane space", "GO:0005758",
                                          ("mitochondrial intermembrane space", "intermembrane space")),
    "chloroplast_stroma": ("Chloroplast stroma", "GO:0009570",
                           ("chloroplast stroma", "stroma", "plastid stroma", "stromal")),
    "chloroplast": ("Chloroplast", "GO:0009507", ("chloroplast", "chloroplasts", "chloroplastic")),
    "plastid": ("Plastid", "GO:0009536", ("plastid", "plastids", "plastidial", "plastidic")),
    "thylakoid": ("Thylakoid", "GO:0009579", ("thylakoid", "thylakoids", "thylakoid membrane")),
    "endoplasmic_reticulum": ("Endoplasmic reticulum", "GO:0005783",
                              ("endoplasmic reticulum", "er", "er lumen", "endoplasmic reticulum lumen")),
    "er_membrane": ("Endoplasmic reticulum membrane", "GO:0005789",
                    ("er membrane", "endoplasmic reticulum membrane", "microsomes", "microsomal")),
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


def norm(name: str) -> str:
    s = name.casefold().strip()
    s = re.sub(r"^(the|in the|in)\s+", "", s)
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


def display(key: str, original: str) -> str:
    if key in KNOWN:
        return KNOWN[key][0]
    o = original.strip()
    return o[:1].upper() + o[1:]


def seed_go(key: str) -> Optional[str]:
    return KNOWN[key][1] if key in KNOWN else None
