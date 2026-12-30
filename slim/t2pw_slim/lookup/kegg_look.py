"""Helpers of the KEGG frame, moved out of kegg.py (job 27) to keep that file under 400 lines; kegg.py imports them."""
from __future__ import annotations

import re
from typing import Any, Optional

from ..build.merge import rivals
from ..build.summary import _chain
from ..model import Participant, Pathway, Reaction
from .http import FetchError
from .sources_more import uniprot_search


def taxon_backs(pw: Pathway, f: Any, ecs: list[str]) -> tuple[bool, str]:
    """Job 117: KEGG lists no organism of that name, so a module step is solid only when UniProt has an entry, reviewed or not, of the
    taxon (its strains and subspecies included) with one of the step's EC numbers. (solid, what the step's ``why`` adds).
    After the first failed request UniProt is not asked again in the run: the fetcher, which both frame passes share, remembers."""
    lead, full = f'; KEGG lists no organism named "{pw.organism}"', [x for x in ecs if re.fullmatch(r"\d+\.\d+\.\d+\.\d+", x)]
    if not pw.taxon:
        return False, lead + " and it has no taxon id, so it is only possible"
    if not full:
        return False, lead + " and the step has no full EC number to ask UniProt for, so it is only possible"
    down = getattr(f, "uniprot_down", "")
    if not down:
        try:
            hit = uniprot_search(f, f"({' OR '.join('ec:' + x for x in full)}) AND taxonomy_id:{pw.taxon}", 1)
        except FetchError as e:
            down = f.uniprot_down = str(e)
    if down:
        if not pw.run.get("uniprot_down"):
            pw.run["uniprot_down"] = down
            pw.note("pathway", "warn", f"UniProt could not be reached ({down}), so it was not asked again for the species' enzymes and those KEGG steps are only possible.")
        return False, lead + " and UniProt could not be asked, so it is only possible"
    if hit:
        return True, f"{lead}; UniProt entry {hit[0]['accession']} ({hit[0]['organism']}) has its EC number"
    return False, lead + " and UniProt names no such enzyme, so it is only possible"


def unlabelled(pw: Pathway, f: Any, ecs: list[str], gene: dict) -> set[str]:
    """Job 133: the ECs of one reaction that get no enzyme label: another of its ECs has a KEGG gene in the organism, and this one has
    neither a gene nor any UniProt entry of the taxon (KEGG's gene link misses enzymes with several activities). A partial EC, no
    taxon or no answer from UniProt: the label stays."""
    out: set[str] = set()
    if not pw.taxon or not any(gene.get(x) for x in ecs):
        return out
    for x in ecs:
        if gene.get(x) or not re.fullmatch(r"\d+\.\d+\.\d+\.\d+", x) or getattr(f, "uniprot_down", ""):
            continue
        try:
            if not uniprot_search(f, f"(ec:{x}) AND taxonomy_id:{pw.taxon}", 1):
                out.add(x)
        except FetchError as e:
            f.uniprot_down = str(e)
            pw.note("pathway", "warn", f"UniProt could not be reached ({e}), so no further enzyme label was left out.")
    return out


def keep_ecs(m: Any, r: Any, step: Any, ev: Any, ecs: list[str], hide: set[str], new: bool) -> None:
    """The step keeps every EC number of the record ``step`` it was made from, a new step in KEGG's order: the Merger takes a step's
    ECs from its labels only. A joined step that the Merger gave none of the record's ECs (job 130, other cofactors) gets none."""
    if hide:
        side = lambda ps: [Participant(ref=m.compound(p.name, ev).id) for p in ps]  # noqa: E731
        if new:
            r.ec = [x for x in ecs if x in r.ec or x in hide]
        elif rivals(m.pw, r, Reaction(id="", inputs=side(step.inputs), outputs=side(step.outputs), evidence=[ev])) != "cofactor":
            r.ec += [x for x in ecs if x in hide and x not in r.ec]


def ec_of(pw: Pathway, r: Any) -> set[str]:
    """Every EC number of a reaction of ours: its own and those of its enzymes."""
    by = pw.by_id()
    return set(r.ec) | {e for pid in r.enzymes if (p := by.get(pid)) is not None for e in getattr(p, "ec", [])}


def from_another(pairs: set[tuple[str, str]], ins: set, start: set, made: set) -> bool:
    """Job 144. Does KEGG's pair data give a product of ``made`` to an input of ``ins`` that is not in ``start``, and to none in
    ``start``? All KEGG ids. No pair for the product, or a ``start`` compound with no KEGG id (None): False, nothing says where it comes from."""
    got = lambda xs, y: any((x, y) in pairs or (y, x) in pairs for x in xs)  # noqa: E731
    return None not in start and any(got(ins - start, y) and not got(start, y) for y in made)


def fed_elsewhere(pw: Pathway, f: Any, r: Any, start: set[str], made: set[str]) -> bool:
    """``from_another`` for step ``r`` of ours, by the RCLASS pairs of the KEGG reactions that have its main compounds. ``start`` and
    ``made`` are our compound ids. A step with one main input cannot take its product from another, so KEGG is not asked."""
    from .kegg_link import PAIR
    from .kegg_solid import _kegg_ids
    from .quote_confirm import _reactions
    ins = _kegg_ids(pw, r.inputs)[1]
    if len(ins) < 2:
        return False
    pairs = {p for e in _reactions(pw, f, r).values() for ln in e.get("RCLASS", []) for p in PAIR.findall(ln)}
    kegg = lambda ids: {pw.compound(i).kegg for i in ids}  # noqa: E731
    return from_another(pairs, ins, kegg(start), kegg(made))


def locate(pw: Pathway, ends: list[tuple[Optional[set[str]], Optional[set[str]]]], f: Any = None) -> tuple[set[int], dict[str, tuple[int, int]]]:
    """Which steps of an ordered database route do our reactions cover? ``ends[i]`` is (main inputs, main outputs) of step i
    as ids of our compounds, None where we do not know one of them; any source with an ordered route can use this (job 17).
    Returns (the indexes of steps one of our reactions matches exactly, {our reaction id: (i, j)}) where a reaction that
    matches no single step starts like step i and ends like step j > i: our lumped A -> C for the route's A -> B -> C. The
    shortest such span is taken. A reaction that a chain of our own steps already sums up (build/summary.py) is no lump:
    the chain is there under other names, and the route's steps would only repeat it. Nor is it one when KEGG's pairs make C
    from another input than A (job 144, ``fed_elsewhere``, asked only with a fetcher ``f``)."""
    sides = {r.id: ({p.ref for p in r.inputs}, {p.ref for p in r.outputs}) for r in pw.reactions}
    steps = [r for r in pw.reactions if r.status != "possible"]
    hit, lumps = set(), {}
    for rid, (ins, outs) in sides.items():
        exact = {i for i, (a, b) in enumerate(ends) if a and b and a <= ins and b <= outs}
        starts = [i for i, (a, _) in enumerate(ends) if a and a <= ins]
        spans = [(j - i, i, j) for i in starts for j, (_, b) in enumerate(ends) if j > i and b and b <= outs]
        hit |= exact
        if not exact and spans and not _chain(pw, r := pw.by_id()[rid], steps):  # type: ignore[arg-type]
            i, j = min(spans)[1:]
            if not (f and fed_elsewhere(pw, f, r, ends[i][0], ends[j][1])):
                lumps[rid] = i, j
    return hit, lumps


def look_up_added(pw: Pathway, f: Any, texts: Any, old_c: set[str], old_p: set[str]) -> None:
    """The compound and protein lookups for only what the check added (job 17). The other elements are hidden from the two
    passes, so nothing is looked up twice (no second evidence entry); chebi_families is merged, not rebuilt."""
    from . import abbrev, compounds, proteins
    all_c, all_p = pw.compounds, pw.proteins
    fam = {k: set(v) for k, v in (pw.run.get("chebi_families") or {}).items()}
    pw.compounds, pw.proteins = [c for c in all_c if c.id not in old_c], [p for p in all_p if p.id not in old_p]
    try:
        table = abbrev.expansions(texts)
        compounds.fill_compounds(pw, f, table)
        proteins.fill_proteins(pw, f, table)
    finally:
        pw.compounds = [c for c in all_c if c.id in old_c] + pw.compounds
        pw.proteins = [p for p in all_p if p.id in old_p] + pw.proteins
        for k, v in (pw.run.get("chebi_families") or {}).items():
            fam.setdefault(k, set()).update(v)
        pw.run["chebi_families"] = {k: sorted(v) for k, v in fam.items() if v}


def reverse_of(pw: Pathway, a: Optional[set[str]], b: Optional[set[str]]) -> Any:
    """Job 29: the paper's own step that runs from b to a, for a database step from a to b (the paper contradicts its direction)."""
    return next((r for r in pw.reactions if r.status == "stated" and a and b and
                 b <= {p.ref for p in r.inputs} and a <= {p.ref for p in r.outputs}), None)


def own_reactions(enzymes: list[dict]) -> set[str]:
    """The reactions KEGG's enzyme entries list as the enzyme's own, not after "(other)"."""
    return {x for e in enzymes for x in re.findall(r"R\d{5}", " ".join(e.get("ALL_REAC", [])).split("(other)")[0])}


def main_ones(f: Any, rn: dict, read: list[str], ok: set) -> set:
    """``ok`` narrowed for ``one_equation``: of several alternatives with an organism gene, the enzyme's own (EC 1.3.1.21 runs on NADPH;
    its NADH reaction is an "(other)"). ``ok`` as it is when KEGG's enzyme entry does not tell them apart."""
    from .kegg_parse import _get, parse_flat
    have = {x for x in read if x in ok}
    ecs = sorted({e for x in have for ln in rn[x].get("ENZYME", []) for e in ln.split() if "-" not in e}) if len(have) > 1 else []
    return have & own_reactions(parse_flat(_get(f, "get/" + "+".join("ec:" + e for e in ecs[:10]))) if ecs else []) or ok


def one_equation(read: list[str], sides: list, cur: Any, ok: set) -> tuple[Optional[str], list, list]:
    """One step for a route line of several reactions (``sides[i]``: (left, right) of (compound, coefficient) of ``read[i]``).
    When they differ only in currency (``cur``: NADH or NADPH) one whole equation, of the first reaction the organism has a gene
    for by EC (``ok``), else of the first listed: (that reaction, left, right). Else only what all share: (None, left, right)."""
    shared = [{c for c, _ in sides[0][i]}.intersection(*({c for c, _ in s[i]} for s in sides)) for i in (0, 1)]
    if all(cur(c) for s in sides for i in (0, 1) for c, _ in s[i] if c not in shared[i]):
        j = next((j for j, x in enumerate(read) if x in ok), 0)
        return read[j], *sides[j]
    left, right = ([t for t in sides[0][i] if t[0] in shared[i]] for i in (0, 1))
    return None, left, right


def already_made(reactions: list, made: Optional[set[str]], lumper: set[str], extra: bool) -> Any:
    """The step of ours, if any, that already makes the product ``made``: a route step would be a near-duplicate (job 14). The step of ours
    that lumps this part of the route (``lumper``) is not counted. For a further module of the pathway's name (``extra``, job 72)
    only a stated step counts: a second route ends in a product the first module makes, and its last step must not be lost.
    Job 164: a reversible step's written output is not counted, since it need not make it."""
    return next((x for x in reactions if x.id not in lumper and x.reversible is not True and (not extra or x.status == "stated")
                 and made and made & {p.ref for p in x.outputs}), None)


def acceptor_dropped(sides: list, left: list, right: list, cur: Any) -> bool:
    """``left`` -> ``right`` is a transfer with the acceptor gone (SAM -> SAH): one side of it is left with only currency, and
    every alternative reaction of ``sides`` loses a molecule that is not currency on both sides. One that loses only currency (NH3
    for glutamine) leaves a whole step; so does a kept acceptor whose donor went (homocysteine -> methionine)."""
    kept = [{c for c, _ in x} for x in (left, right)]
    return any(all(cur(c) for c in k) for k in kept) and all(
        all(any(c not in kept[i] and not cur(c) for c, _ in s[i]) for i in (0, 1)) for s in sides)


def reviewed(f: Any, taxon: Any, ecs: list[str]) -> dict[str, list[str]]:
    """Job 154d: KEGG has the organism but no gene for these EC numbers: {EC: [accession]} of a reviewed UniProt entry of the taxon
    (its strains included) with that EC. No taxon, a partial EC, no hit or no answer: nothing, and the step stays as it was."""
    out: dict[str, list[str]] = {}
    for x in ecs if taxon else []:
        if not re.fullmatch(r"\d+\.\d+\.\d+\.\d+", x) or getattr(f, "uniprot_down", ""):
            continue
        try:
            if hit := uniprot_search(f, f"(ec:{x}) AND taxonomy_id:{taxon} AND reviewed:true", 1):
                out[x] = ["UniProt:" + hit[0]["accession"]]  # not a KEGG gene id: callers skip it as Enzyme.gene
        except FetchError as e:
            f.uniprot_down = str(e)
    return out


def gene_label(code: str, g: str) -> str:
    """A KEGG gene id gets the organism code in front ("hsa:10720"); a UniProt one ("UniProt:Q...") already names its source."""
    return g if ":" in g else f"{code}:{g}"


def say_down(pw: Any, f: Any) -> None:
    """Job 154d: UniProt could not be asked for a gene KEGG lacks, so a "no gene" result there was not checked against UniProt; say it once."""
    if (down := getattr(f, "uniprot_down", "")) and not pw.run.get("uniprot_down"):
        pw.run["uniprot_down"] = down
        pw.note("pathway", "warn", f"UniProt could not be reached ({down}), so a step with no KEGG gene was not checked against UniProt and stays only possible.")
