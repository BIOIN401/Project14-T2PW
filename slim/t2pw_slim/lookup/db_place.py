"""Job 6 (ERRORS.md F2): a step the paper gives no place gets the one compartment its enzymes sit in, per UniProt.

Order of sources for a step's place: the paper, then the stated steps on either side (build/place_infer.py), then this.
Only a step with no place is touched, so a paper place (or a neighbour place) is never overwritten. The enzymes'
UniProt "SUBCELLULAR LOCATION" values go through build/places.py; the place is set only when one_place() reads one known
compartment from them. Two or more places, or a value places.py does not know, give a note and no place.
The step is marked place_inferred (so the drawing shows its "place" badge and the checks flag it as not stated by
the paper), place_from = "UniProt <accession>", and carries a UniProt evidence line.
"""
from __future__ import annotations

from typing import Any

from ..build import places as P
from ..build.rejoin import INSIDE
from ..model import Evidence, Pathway, Place
from . import sources as S


def locations(f: Any, accession: str) -> list[str]:
    d = f.get_json(f"{S.UNIPROT}/{accession}.json", {"fields": "cc_subcellular_location"})
    return [x["location"]["value"] for c in (d or {}).get("comments") or []
            if c.get("commentType") == "SUBCELLULAR LOCATION"
            for x in c.get("subcellularLocations") or []
            if isinstance(x.get("location"), dict) and x["location"].get("value")]


def _key(value: str) -> str:
    """The place key of one UniProt value, which is written broad to exact: "Cytoplasm, cytosol",
    "Plastid, chloroplast membrane". The most exact part places.py knows wins."""
    first, *rest = value.split(", ")
    return next((k for p in (value, *reversed(rest), first) if (k := P.key_for(p)) in P.KNOWN), P.key_for(value) or "")


def one_place(enzymes: list[list[str]]) -> str | None:
    """The one compartment the enzymes' UniProt values (one list each) name, or None. A place inside another listed one
    is that one. An enzyme annotated in cytosol and nucleus counts as cytosol (small molecules pass the nuclear pore);
    one enzyme in the nucleus only and another in the cytosol are two places."""
    keys: set[str] = set()
    for values in enzymes:
        own = {_key(v) for v in values}
        keys |= own - {"nucleus"} if "cytosol" in own else own
    keys = {k for k in keys if INSIDE.get(k) not in keys}
    return next(iter(keys)) if len(keys) == 1 and keys <= set(P.KNOWN) else None


def fill(pw: Pathway, f: Any) -> list[str]:
    """Set place on the placeless steps it can, and return their ids. FetchError goes up to the caller's soft stage."""
    seen: dict[str, list[str]] = {}
    done: list[str] = []
    for r in pw.reactions:
        if r.place or r.summary_of or r.status == "possible":
            continue
        accs = list(dict.fromkeys(p.uniprot for e in r.enzymes if (p := pw.protein(e)) and p.uniprot))
        locs: list[str] = []
        for a in accs:
            if a not in seen:
                seen[a] = locations(f, a)
            locs += seen[a]
        if not locs:
            continue
        key = one_place([seen[a] for a in accs])
        if key is None:
            pw.note(r.id, "info", f"UniProt {', '.join(accs)} gives these places: {', '.join(dict.fromkeys(locs))}. "
                                  "They are not one known compartment, so no place was set.")
            continue
        src = next(a for a in accs if seen[a])
        if pw.place(key) is None:
            pw.places.append(Place(key=key, name=P.display(key, key), go=P.seed_go(key),
                                   evidence=[Evidence(kind="db", db="UniProt", accession=src,
                                                      note=f"place from UniProt {src}")]))
        r.place, r.place_inferred, r.place_from = key, True, f"UniProt {src}"
        r.evidence.append(Evidence(kind="db", db="UniProt", accession=src, note=f"place from UniProt {src}"))
        pw.note(r.id, "info", f"Place from UniProt {src}: the paper gives no place for this step; the enzyme is "
                              f"annotated in {P.display(key, key)}.")
        done.append(r.id)
    return done
