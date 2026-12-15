"""PWML rules on names and vocabulary: one element per name, PathWhiz place rows, interaction words.

PathWhiz finds an element by name when it has no id, so two elements with one name would become one,
and a place name PathWhiz does not hold needs an ontology id or the import fails.
"""
from __future__ import annotations

import re

from ..model import Evidence, Place
from . import vocab
from .ctx import ID_FIELDS_COMPOUND, ID_FIELDS_PROTEIN, Ctx, is_placeholder
from .interactions import pwml_export_interaction_type

FORBIDDEN_NAMES = {"thyroglobulin:2-aminoacrylic acid"}   # process_normalizer strict gate, kept verbatim
_KIND = {"compartment": "subcellular-location", "cell_type": "cell-type", "tissue": "tissue"}
_ONTOLOGY_FIELD = {"compartment": "go", "cell_type": "cl", "tissue": "bto"}
_SYMBOL = re.compile(r"^[A-Za-z][A-Za-z0-9]{1,9}(?:[-.][A-Za-z0-9]+)?$")


def norm(name: str) -> str:
    return re.sub(r"[^0-9a-z]+", "", (name or "").casefold())


def wrapper_name(name: str) -> str:
    # from src/t2pw/mapping/map_ids.py:69-75 at 7d6d9dce
    base = (name or "").strip()
    return base if base.casefold().endswith(" complex") else f"{base} complex"


def _repoint(ctx: Ctx, old: str, new: str) -> None:
    pw = ctx.pw
    for r in pw.reactions:
        for part in r.inputs + r.outputs:
            if part.ref == old:
                part.ref = new
        r.enzymes = list(dict.fromkeys(new if e == old else e for e in r.enzymes))
    for t in pw.transports:
        t.cargo = list(dict.fromkeys(new if c == old else c for c in t.cargo))
        t.transporters = list(dict.fromkeys(new if e == old else e for e in t.transporters))
    for g in pw.regulations:
        g.regulator = new if g.regulator == old else g.regulator
        g.target = new if g.target == old else g.target
    for p in pw.proteins:
        p.members = list(dict.fromkeys(new if m == old else m for m in p.members))


def forbidden_and_plus(ctx: Ctx) -> None:
    # from src/t2pw/pipeline/process_normalizer.py run_strict_post_normalization_gates at 7d6d9dce
    for el in list(ctx.pw.compounds) + list(ctx.pw.proteins):
        if el.name.casefold() in FORBIDDEN_NAMES:
            ctx.leave_out(el.id, "PathBank refuses this name")
        elif " + " in el.name:
            ctx.leave_out(el.id, 'a name with " + " lumps two things into one element')


def same_entity_names(ctx: Ctx) -> None:
    # spelling_variants and unique_names: pipeline/strict_quarantine.py:2117-2167, pwml/ir.py:693-840 at 7d6d9dce.
    # Same name under one kind: ids agree -> one element (the first, blanks filled); ids conflict -> all left out.
    for kind, fields in (("compounds", ID_FIELDS_COMPOUND), ("proteins", ID_FIELDS_PROTEIN)):
        groups: dict[str, list] = {}
        for el in getattr(ctx.pw, kind):
            if not is_placeholder(el) and not getattr(el, "members", None):
                groups.setdefault(norm(el.name), []).append(el)
        for key, els in groups.items():
            if len(els) < 2 or not key:
                continue
            conflict = any(len({getattr(e, f) for e in els if getattr(e, f)}) > 1 for f in fields)
            if conflict:
                ids = [e.id for e in els]
                for e in els:
                    ctx.leave_out(e.id, "another element has the same name and a different database id; "
                                        "neither can be chosen", also=[i for i in ids if i != e.id])
                continue
            keep = els[0]
            for e in els[1:]:
                for f in fields:
                    if not getattr(keep, f) and getattr(e, f):
                        ctx.set(keep, f, getattr(e, f), "fill", f"taken from {e.name}, the same element")
                keep.evidence.extend(x for x in e.evidence if x not in keep.evidence)
                _repoint(ctx, e.id, keep.id)
                ctx.leave_out(e.id, f"the same element as {keep.name} ({keep.id}); steps now name {keep.id}")


def gene_vs_protein(ctx: Ctx) -> None:
    # from src/t2pw/pipeline/strict_quarantine.py:1920-1976 at 7d6d9dce
    prot = {norm(p.name) for p in ctx.pw.proteins}
    for c in ctx.pw.compounds:
        if c.nucleic == "dna" and norm(c.name) in prot and "trna" not in c.name.casefold():
            ctx.set(c, "name", f"{c.name} gene", "rename", "a gene and its protein share a name")


def one_kind_per_name(ctx: Ctx) -> None:
    # from src/t2pw/pipeline/strict_quarantine.py:1979-2108 at 7d6d9dce; the protein keeps the bare name
    prot = {norm(p.name) for p in ctx.pw.proteins}
    for c in ctx.pw.compounds:
        if norm(c.name) in prot:
            kind = "RNA" if c.nucleic == "rna" else "DNA" if c.nucleic == "dna" else "compound"
            ctx.set(c, "name", f"{c.name} ({kind})", "rename", "a protein has the same name")


def complex_names(ctx: Ctx) -> None:
    # same_name_complex (strict_quarantine.py:708-785) and disjoint protein/complex names (process_normalizer)
    taken = {norm(p.name) for p in ctx.pw.proteins if not p.members}
    for cx in ctx.pw.proteins:
        if not cx.members or norm(cx.name) not in taken:
            continue
        member_names = {norm(ctx.name_of(m)) for m in cx.members}
        if norm(cx.name) in member_names and len(cx.members) > 1:
            continue  # a paper-named complex sharing a part's name stays and is warned about below
        new = wrapper_name(cx.name)
        if norm(new) in taken:
            new = f"{cx.name} ({cx.id})"
        ctx.set(cx, "name", new, "rename", "a protein and a complex cannot share a name")
    for cx in ctx.pw.proteins:
        if cx.members and norm(cx.name) in taken:
            ctx.warn(f"complex {cx.name} still shares a name with a protein")


def default_places(ctx: Ctx) -> None:
    # state_component_missing and create_defaults: pwml/ir.py:1779-1798, 372-384, 473-497 at 7d6d9dce
    pw = ctx.pw
    for pl in pw.places:
        if pl.name.strip().casefold() == "cell" and not pl.go:
            ctx.set(pl, "go", "GO:0005623", "fill", "PathWhiz's create default for the place 'cell'")
    missing = [r for r in pw.reactions if not r.place or pw.place(r.place) is None]
    if not missing:
        return
    kind = vocab.organism_kind(pw.organism, (ctx.pwml["species"] or {}).get("classification"))
    name = "Cytosol" if kind == "eukaryote" else "Cytoplasm"
    pl = next((p for p in pw.places if p.name.casefold() == name.casefold()), None)
    if pl is None:
        key = "cytosol" if name == "Cytosol" else "cytoplasm"
        while pw.place(key) is not None:
            key += "_"
        pl = Place(key=key, name=name, go=vocab.row_id("subcellular-location", name), inferred=True,
                   evidence=[Evidence(kind="common_sense", note="default place for a step with none")])
        pw.places.append(pl)
        ctx.record(key, "add", reason=f"steps with no place are drawn in the {name}")
    for r in missing:
        ctx.set(r, "place", pl.key, "fill", "a PathWhiz step needs a biological state; none was stated")


def place_vocabulary(ctx: Ctx) -> None:
    # from src/t2pw/pwml/vocabulary_map.py:251-335 and pwml/writer.py:1073-1086 at 7d6d9dce;
    # membrane_unresolved and place_wildcard: writer.py:1162-1172, 1088-1178, 1388-1396 (simplified:
    # slim states have one place, so an unknown place is kept by name and warned about).
    sp = ctx.pwml["species"] or {}
    organisms = vocab.organism_kinds([(sp.get("name"), sp.get("classification"))])
    for pl in ctx.pw.places:
        kind = _KIND.get(pl.kind)
        if kind is None:
            ctx.warn(f"PathWhiz has no {pl.kind} rows; {pl.name} is written as a cell type")
            kind = "cell-type"
        field = _ONTOLOGY_FIELD.get(pl.kind, "cl")
        name, oid, outcome = vocab.map_vocabulary_name(kind, pl.name, getattr(pl, field, None), organisms)
        if name != pl.name:
            ctx.set(pl, "name", name, "rename", f"PathWhiz row ({outcome})")
        if outcome in ("mapped", "mapped_by_id") and getattr(pl, field, None):
            ctx.strip(pl, [field], "PathWhiz already holds this row under its name; its id is left out")
        if outcome == "unmapped" and vocab.membrane_row(pl.name):
            ctx.set(pl, "name", f"{pl.name} (unresolved, no ontology id)", "rename",
                    "written as is it would bind to PathWhiz's bacterial membrane row")
        elif outcome == "unmapped":
            ctx.warn(f"place {pl.name} is not a PathWhiz row and has no ontology id; the import may refuse it")
        ctx.pwml["places"][pl.key] = {"kind": kind, "name": pl.name, "ontology_id": oid, "outcome": outcome}


def interaction_type(ctx: Ctx) -> None:
    # from src/t2pw/pwml/ir.py:79-131, 2591-2670 and pwml/interaction_types.py:33-134 at 7d6d9dce
    for g in list(ctx.pw.regulations):
        word = {"activates": "activates", "inhibits": "inhibits"}.get(g.effect)
        if word is None:
            quotes = " ".join(e.quote or "" for e in g.evidence if e.kind == "paper")
            word = next((w for w in re.findall(r"[a-z-]+(?: with| to)?", quotes.casefold())
                         if pwml_export_interaction_type(w)), "" if not quotes else "interaction")
        typ = pwml_export_interaction_type(word)
        if not typ:
            ctx.leave_out(g.id, "the relationship type is not stated, and PathWhiz needs one")
            continue
        ctx.pwml["interactions"][g.id] = typ


def nucleotide_and_labels(ctx: Ctx) -> None:
    # nucleotide_type: pwml/writer.py:982-1002, 1658-1666; gene_label: writer.py:3366-3377 at 7d6d9dce
    ctx.pwml["nucleic_acids"] = [{"id": c.id, "type": c.nucleic.upper()} for c in ctx.pw.compounds if c.nucleic]
    ctx.pwml["gene_labels"] = [p.id for p in ctx.pw.proteins
                               if not p.members and not p.uniprot and _SYMBOL.match(p.name or "")]


def spontaneous(ctx: Ctx) -> None:
    # from src/t2pw/pwml/writer.py:1879-1882 at 7d6d9dce: spontaneous only when the source says so
    for r in ctx.pw.reactions:
        text = " ".join((e.quote or "") + " " + (e.note or "") for e in r.evidence).casefold()
        if not r.enzymes and re.search(r"spontaneous|non-?enzymatic", text):
            ctx.pwml["spontaneous"].append(r.id)
