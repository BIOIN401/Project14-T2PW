"""Evidence checks: does the paper text back each element, step and place? Flag only.
# Ported as checks from src/t2pw at 7d6d9dce:
# name_in_text            mapping/identity_admission.py identity_support 586-649
# paper_supports_reaction service/final_payload_evidence.py _check_reaction 281-340, check_evidence 459-507
# paper_supports_place    service/final_payload_evidence.py _check_compartment 343-360
# place_inferred          service/final_payload_locations.py (a place no paper states is inferred)
"""
from __future__ import annotations

import re

from ..model import Pathway

_W = re.compile(r"[^a-z0-9α-ω]+")


def norm(s: str) -> str:
    return " " + _W.sub(" ", s.casefold()).strip() + " "


def _found(names: list[str], text: str) -> bool:
    return any(len(n.strip()) >= 2 and norm(n) in text for n in names if n)


def name_in_text(pw: Pathway, texts: dict[str, str]) -> None:
    all_text = norm(" ".join(texts.values()))
    for el in pw.compounds + pw.proteins:
        if pw.run.get("rhea_added") and any(el.id in v for v in pw.run["rhea_added"].values()) \
                and not any(e.kind == "paper" for e in el.evidence):
            continue  # added from Rhea; the gaps check reports it as filled, not as unsourced
        if any(e.db == "KEGG" for e in el.evidence) and not any(e.kind == "paper" for e in el.evidence):
            continue  # added by the KEGG frame (lookup/kegg.py): not in a blocked paper's abstract, and that is expected
        names = [el.name] + list(getattr(el, "synonyms", []) or []) + ([el.gene] if getattr(el, "gene", None) else [])
        if _found(names, all_text):
            pw.add_check("name_in_text", el.id, "pass", "paper", "the name appears in the paper text")
        else:
            pw.add_check("name_in_text", el.id, "flag", "paper", "neither the name nor a synonym appears in the paper text")


def _names(pw: Pathway, ref: str) -> list[str]:
    el = pw.by_id().get(ref)
    if el is None:
        return [ref]
    return [el.name] + list(getattr(el, "synonyms", []) or []) + ([el.gene] if getattr(el, "gene", None) else [])


def paper_supports(pw: Pathway) -> None:
    for r in pw.reactions:
        if r.status == "possible":
            continue
        quotes = [norm(e.quote) for e in r.evidence if e.kind == "paper" and e.quote]
        if not quotes and any(e.db == "KEGG" for e in r.evidence):
            pw.add_check("paper_supports_reaction", r.id, "unknown", "KEGG",
                         "this step comes from KEGG, and no paper sentence was found for it")
            continue
        if not quotes:
            pw.add_check("paper_supports_reaction", r.id, "flag", "paper", "no paper sentence was kept for this step")
            continue
        mains_in = [p.ref for p in r.inputs if (c := pw.compound(p.ref)) and not c.side] or [p.ref for p in r.inputs]
        mains_out = [p.ref for p in r.outputs if (c := pw.compound(p.ref)) and not c.side] or [p.ref for p in r.outputs]
        ok_in = any(_found(_names(pw, x), q) for x in mains_in for q in quotes)
        ok_out = any(_found(_names(pw, x), q) for x in mains_out for q in quotes)
        ok_enz = not r.enzymes or any(_found(_names(pw, e), q) for e in r.enzymes for q in quotes)
        missing = [w for w, ok in (("input", ok_in), ("output", ok_out), ("enzyme", ok_enz)) if not ok]
        if missing:
            pw.add_check("paper_supports_reaction", r.id, "flag", "paper",
                         "the kept sentence does not name the main " + ", ".join(missing))
        else:
            pw.add_check("paper_supports_reaction", r.id, "pass", "paper", "the kept sentence names input, output and enzyme")
        if r.place and not r.place_inferred:  # an inferred place has no sentence; gaps flags it
            pl = pw.place(r.place)
            names = [pl.name, r.place.replace("_", " ")] if pl else [r.place]
            verdict = "pass" if any(_found(names, q) for q in quotes) else "flag"
            pw.add_check("paper_supports_place", r.id, verdict, "paper",
                         "the kept sentence names the place" if verdict == "pass" else
                         "the place is not named in the kept sentence")


def place_inferred(pw: Pathway) -> None:
    for pl in pw.places:
        if pl.inferred or not any(e.kind == "paper" for e in pl.evidence):
            pw.add_check("place_inferred", pl.key, "flag", "rule", "no paper sentence states this place")


def transport_sides(pw: Pathway) -> None:
    """# from src/t2pw/service/transport_sides.py at 7d6d9dce (it withheld the transport; here it only flags)."""
    for t in pw.transports:
        problems = []
        if not t.cargo:
            problems.append("no cargo")
        if not t.from_place or not t.to_place:
            problems.append("a side is missing")
        elif t.from_place == t.to_place:
            problems.append("both sides are the same place")
        if problems:
            pw.add_check("transport_sides", t.id, "flag", "rule", "; ".join(problems))
        else:
            pw.add_check("transport_sides", t.id, "pass", "rule", f"{t.from_place} to {t.to_place}")
