"""PWML rules on identity: species, database ids, and proteins with no UniProt id.

Each function is one rule from the inventory in the plan (rule table in pwml/rules.py). A rule reads the
checks already in the payload; it never calls a database.
"""
from __future__ import annotations

import json
import re

from . import vocab
from .ctx import ID_FIELDS_COMPOUND, ID_FIELDS_PROTEIN, Ctx, StopProfile, is_placeholder

_PLACEHOLDER_IDS = re.compile(r"^\s*(?:unknown|n/?a|none|null|nil|-+|\?+|0+|tbd|not found)\s*$", re.I)


def _flagged(ctx: Ctx, name: str):
    """(check, element) pairs for one flagged check name, elements still present only."""
    ids = ctx.pw.by_id()
    for ck in list(ctx.pw.checks):
        if ck.name == name and ck.verdict == "flag" and ck.about in ids:
            yield ck, ids[ck.about]


def species_taxonomy(ctx: Ctx) -> None:
    # from src/t2pw/pwml/ir.py:3293-3319 at 7d6d9dce
    pw = ctx.pw
    if pw.taxon is None and not pw.lineage:
        raise StopProfile("the pathway has no taxon id and no lineage, so PathWhiz cannot place its species")
    lineage = pw.lineage or ""
    cls = "Eukaryote" if "Eukaryota" in lineage else ("Prokaryote" if re.search(r"Bacteria|Archaea", lineage) else "")
    if not cls:
        kind = vocab.organism_kind(pw.organism)
        cls = {"eukaryote": "Eukaryote", "bacterium": "Prokaryote", "archaeon": "Prokaryote"}.get(kind or "", "")
    if not cls:
        ctx.warn(f"species classification for {pw.organism} could not be told; written empty")
    ctx.pwml["species"] = {"name": pw.organism, "taxon": pw.taxon, "classification": cls or None}


def placeholder_identity(ctx: Ctx) -> None:
    # from src/t2pw/pipeline/strict_quarantine.py:837-839 at 7d6d9dce
    for c in ctx.pw.compounds:
        ctx.strip(c, [f for f in ID_FIELDS_COMPOUND if _PLACEHOLDER_IDS.match(str(getattr(c, f) or "x"))])
    for p in ctx.pw.proteins:
        if not is_placeholder(p):
            ctx.strip(p, [f for f in ID_FIELDS_PROTEIN if _PLACEHOLDER_IDS.match(str(getattr(p, f) or "x"))])


def class_term(ctx: Ctx) -> None:
    # from src/t2pw/pipeline/compound_resolution.py:420-466 at 7d6d9dce
    flagged = {ck.about for ck, _ in _flagged(ctx, "class_term")}
    for c in ctx.pw.compounds:
        if c.is_class or c.id in flagged:
            ctx.strip(c, ID_FIELDS_COMPOUND + ("formula",),
                      "a class of compounds is not one molecule, so no single-molecule id is written")


def chebi_disagrees(ctx: Ctx) -> None:
    # from src/t2pw/pipeline/final_payload_chebi_check.py:226-242, 300-373 at 7d6d9dce
    for ck, c in _flagged(ctx, "chebi_agrees"):
        # ids that came in through the ChEBI record's cross-references go with it (lookup/compounds.py notes)
        xrefs = [(e.note or "").split()[0] for e in c.evidence
                 if e.db == "ChEBI" and (e.note or "").endswith("from ChEBI cross-reference")]
        fields = ["chebi"] + [f for f in xrefs if f in ID_FIELDS_COMPOUND]
        ctx.strip(c, dict.fromkeys(fields), f"ChEBI disagrees with the name: {ck.detail}")


def refused_ids(ctx: Ctx) -> None:
    # from src/t2pw/pipeline/compound_resolution.py:477-556 at 7d6d9dce
    # The old code did not honour a refusal made only because the name is not in the source text
    # (NOT_IN_SOURCE_RULE), so name_in_text flags strip nothing here either.
    for ck, el in _flagged(ctx, "id_kind"):
        if ck.field:
            ctx.strip(el, [ck.field], f"wrong kind of id: {ck.detail}")


def db_match_rule(ctx: Ctx) -> None:
    # from src/t2pw/pipeline/compound_resolution.py:557-645, 714-771 and mapping/db_resolver.py:433-473 at 7d6d9dce
    for ck, c in _flagged(ctx, "db_match_rule"):
        fields = [ck.field] if ck.field else ["chebi", "pubchem", "pathbank", "kegg", "hmdb"]
        ctx.strip(c, fields, f"the id was matched by a rule PathBank does not accept: {ck.detail}")


def unconfirmed_fallback(ctx: Ctx) -> None:
    # from src/t2pw/pipeline/compound_confirm.py:211-244, 316-338 and pwml/writer.py:1536-1555 at 7d6d9dce
    # Slim sets an id only on a single exact hit; an id that sits beside other suggestions of the same
    # database was a pick among ties, so it is not written.
    prefix = {"chebi": "CHEBI:", "pubchem": "PUBCHEM:", "pathbank": "PW_C"}
    for c in ctx.pw.compounds:
        for f, pre in prefix.items():
            v = getattr(c, f)
            if not v:
                continue
            others = [s for s in c.suggestions if s.startswith(pre) and s.replace(pre, "").lstrip("0") !=
                      str(v).replace(pre, "").lstrip("0")]
            if others:
                ctx.strip(c, [f], f"chosen among {len(others) + 1} equal candidates; nothing confirms it")


def _short_lists(ctx: Ctx):
    path = ctx.data_file("pathbank_short_names.json")
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return {k: {int(i) for i in d[k]} for k in ("not_synonym", "owned", "curated", "wrong_short_name")}
    except Exception:  # noqa: BLE001 - a missing list fails closed (no short-name-only id is written)
        return None


def _num(v) -> int | None:
    m = re.search(r"(\d+)", str(v or ""))
    return int(m.group(1)) if m else None


def short_name_only_pathbank(ctx: Ctx) -> None:
    # from src/t2pw/pwml/writer.py:689-745 (and trusted_short_name 755-759, 815-847) at 7d6d9dce
    lists = _short_lists(ctx)
    if lists is None:
        ctx.warn("data/pathbank_short_names.json not found: every short-name-only PathBank id is left out")
    for ck, c in _flagged(ctx, "pathbank_confirmed"):
        pid = _num(c.pathbank)
        if pid is None:
            continue
        keep = lists is not None and pid not in lists["wrong_short_name"] and \
            (pid not in lists["not_synonym"] or pid in lists["curated"]) and pid not in lists["owned"]
        if not keep:
            ctx.strip(c, ["pathbank"], "matched only by PathBank's short name, which may mean another compound")


def pwc_id(ctx: Ctx) -> None:
    # from src/t2pw/pwml/writer.py:538-577 and data/pwc_id_skip.json at 7d6d9dce
    path = ctx.data_file("pwc_id_skip.json")
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        skip = {int(i) for i in d["derivation_mismatch"]} | {int(i) for i in d.get("structure_errors", [])}
    except Exception:  # noqa: BLE001 - fail closed
        skip = None
        ctx.warn("data/pwc_id_skip.json not found: no PathBank compound id is written")
    for c in ctx.pw.compounds:
        pid = _num(c.pathbank)
        if pid is not None and (skip is None or pid in skip):
            ctx.strip(c, ["pathbank"], "this PathBank row's PW_C id does not follow its row number")


def pubchem_sid(ctx: Ctx) -> None:
    # from src/t2pw/pwml/writer.py:580-594 at 7d6d9dce
    for c in ctx.pw.compounds:
        if c.pubchem and not re.fullmatch(r"(?:CID:?)?\d+", str(c.pubchem).strip(), re.I):
            ctx.strip(c, ["pubchem"], "a PubChem substance id (SID) is not a compound id (CID)")


def shared_id(ctx: Ctx) -> None:
    # from src/t2pw/pipeline/fill.py:190-193 at 7d6d9dce
    # PathWhiz finds a compound by id, so two elements with one id would become one: the first keeps it.
    for kind, fields in (("compounds", ("chebi", "kegg", "hmdb", "pubchem", "pathbank")),
                         ("proteins", ("uniprot", "pathbank"))):
        for f in fields:
            seen: dict[str, str] = {}
            for el in getattr(ctx.pw, kind):
                v = getattr(el, f)
                if not v or is_placeholder(el):
                    continue
                if v in seen:
                    ctx.strip(el, [f], f"{f} {v} is already on {seen[v]}")
                else:
                    seen[v] = el.id


def uniprot_organism(ctx: Ctx) -> None:
    # from src/t2pw/pipeline/strict_quarantine.py:799-889 at 7d6d9dce (UniProt entry of another organism)
    for ck, p in _flagged(ctx, "uniprot_organism"):
        ctx.strip(p, ["uniprot"], f"the UniProt entry is from another organism: {ck.detail}")


def complex_component_identity(ctx: Ctx) -> None:
    # from src/t2pw/pwml/ir.py:3263-3280 and pipeline/stage_contracts.py:238-333 at 7d6d9dce
    for cx in ctx.pw.proteins:
        if not cx.members:
            continue
        flat = []
        for m in cx.members:  # a complex inside a complex is written as its parts
            sub = ctx.pw.protein(m)
            flat += sub.members if sub is not None and sub.members and sub.id != cx.id else [m]
        new = []
        for m in flat:
            mp = ctx.pw.protein(m)
            if mp is not None and not mp.members and not mp.uniprot and not is_placeholder(mp):
                new.append(ctx.placeholder().id)
            else:
                new.append(m)
        new = list(dict.fromkeys(new))
        if new != cx.members:
            before = list(cx.members)
            cx.members = new
            ctx.record(cx.id, "wrap", "members", before, new,
                       "a complex part with no UniProt id is written as PathBank's Unknown protein")


def protein_external_id(ctx: Ctx) -> None:
    # from src/t2pw/pwml/ir.py:3168-3175, pipeline/strict_quarantine.py:799-889, 3273-3505,
    # pwml/writer.py:1685-1693 at 7d6d9dce. Enzymes and transporters are wrapped (PathWhiz draws both as
    # complexes); a protein named only as a regulator is left out with its interactions.
    pw = ctx.pw
    for p in list(pw.proteins):
        if p.members or p.uniprot or is_placeholder(p):
            continue
        acting = [r.id for r in pw.reactions if p.id in r.enzymes] + \
                 [t.id for t in pw.transports if p.id in t.transporters]
        if acting:
            ph = ctx.placeholder()
            p.members = [ph.id]
            ctx.record(p.id, "wrap", "members", [], [ph.id],
                       "no UniProt id: written as a complex of PathBank's Unknown protein, keeping its name")
            continue
        regs = [g.id for g in pw.regulations if p.id in (g.regulator, g.target)]
        if regs:
            for g in regs:
                ctx.leave_out(g, f"names {p.name}, which has no UniProt id")
            ctx.leave_out(p.id, "no UniProt id and not an enzyme or transporter", also=regs)


def protein_species(ctx: Ctx) -> None:
    # from src/t2pw/pwml/ir.py:3160-3167, 3182-3189 at 7d6d9dce
    for p in ctx.pw.proteins:
        if p.taxon is None and ctx.pw.taxon is not None:
            ctx.set(p, "taxon", ctx.pw.taxon, "fill", "a PathWhiz protein needs a species; the pathway's is used")
