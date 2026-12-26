"""The compound joins of build/rejoin.py, moved out for the line limit (job 219): one compound under two names."""
from __future__ import annotations

import re

from ..lookup.abbrev import COMMON, expand
from ..lookup.compounds import _rewrite_refs, long_short
from ..lookup.kegg_cpd import MARK
from ..model import Pathway
from ..vendor.currency import family
from .merge import GREEK, name_key


ANOMER = re.compile(r"\b(?:alpha|beta)-(?=(?:dl|d|l)-)")  # never "beta-alanine"
MARKS = (re.compile(r"(?<![a-z0-9])(d|l)-(?=\w)"), re.compile(r"\b(alpha|beta)-(?=[dl]-)"), re.compile(r"\(([rs])\)-"))
SHORT_P = re.compile(r"(?<=\d)[\s-]*p$", re.I)  # "ribulose 5-P"


def _read(name: str) -> tuple[str, set[str]]:  # (key without D/L marks, "-P" spelled out; the marks)
    s = ANOMER.sub("", name.casefold().translate(str.maketrans(GREEK)))
    return name_key(SHORT_P.sub("phosphate", MARK.sub("", s))), set(MARK.findall(s))


def _clash(a, b) -> bool:
    """Both write a D/L, anomer or (R)/(S) mark and share none. The other name decides, its synonyms where it is silent,
    but never on the anomer (databases list every anomer there). ChEBI's names carry HTML tags."""
    said = lambda names, mark: {m for n in names for m in  # noqa: E731
                                mark.findall(re.sub(r"<[^>]+>", "", n).casefold().translate(str.maketrans(GREEK)))}
    return any((x := said([a.name, *a.synonyms], m)) and (y := said([b.name], m) or m is not MARKS[1] and said(b.synonyms, m))
               and not x & y for m in MARKS)


def _one_compound(pw: Pathway, a, b) -> None:
    """``a`` joins ``b``: names, evidence, suggestions and every reference move."""
    b.synonyms = [s for s in dict.fromkeys([*b.synonyms, a.name, *a.synonyms]) if s != b.name]
    b.evidence += a.evidence
    b.suggestions = list(dict.fromkeys(b.suggestions + a.suggestions + ([a.chebi] if a.chebi and a.chebi != b.chebi else [])))
    b.side = b.side or a.side
    pw.compounds.remove(a)
    _rewrite_refs(pw, {a.id: b.id})
    pw.note(b.id, "info", f'"{a.name}" was joined to "{b.name}": one compound under two names.')


def join_side_names(pw: Pathway) -> None:
    """Job 130: one side of a step names one side molecule twice ("ferrous iron" and "Fe2+", "free ammonia" and "ammonia"): one
    compound, the one whose database id is that molecule's. "nad(p)" covers two molecules, so it never joins."""
    for r in pw.reactions:
        for side in (r.inputs, r.outputs):
            seen: dict[str, str] = {}
            for p in list(side):
                c = pw.compound(p.ref)
                f = c and family(re.sub(r"^free[\s-]+", "", c.name, flags=re.I))
                if not f or f == "nad(p)":
                    continue
                first = pw.compound(seen.setdefault(f, c.id))
                if first.id != c.id:
                    a, b = sorted((first, c), key=lambda x: family(None, x.chebi, x.kegg) == f)
                    for ps in (ps for x in pw.reactions for ps in (x.inputs, x.outputs)):
                        both = [q for q in ps if q.ref in (a.id, b.id)]
                        if len(both) == 2:  # a second name is not a second molecule: one participant, the larger given number
                            both[0].coef = max(both[0].coef or 0, both[1].coef or 0) or None
                            ps.remove(both[1])
                    _one_compound(pw, a, b)
                    seen[f] = b.id


def join_unmarked(pw: Pathway) -> None:
    """A97: an unmarked name joins the ONE compound that writes it with a mark, unless they clash, the other fixes an
    (R)/(S) it does not, or a step converts them. Late: earlier, a database step vanishes into the paper's hedged copy."""
    for a in list(pw.compounds):
        own = (long_short(a.name) or (a.name,))[0]
        key, marks = _read(own)
        short = SHORT_P.search(own)
        if (marks and not short) or not key:
            continue
        hits = [b for b in pw.compounds if b is not a
                and any(k == key and (m == marks if marks else m or short) for k, m in map(_read, [b.name, *b.synonyms]))]
        if len(hits) != 1 or _clash(a, b := hits[0]) or set(MARKS[2].findall(b.name.casefold())) - set(MARKS[2].findall(own.casefold())) \
                or any({a.id, b.id} <= {p.ref for p in r.inputs + r.outputs} for r in pw.reactions):
            continue
        _one_compound(pw, a, b)


def join_defined(pw: Pathway) -> None:
    """A146: a short compound name whose long form (the paper's own, or abbrev.COMMON) is another compound's NAME is that
    compound ("MCFAs" and "medium-chain fatty acid"; a class entry or a missing id kept them apart). Not when their ChEBI
    KEGG, HMDB, PubChem, PathBank or InChIKey ids differ, a step holds both, or two compounds carry the long name. A synonym is not enough."""
    plain = lambda n: name_key(n).removesuffix("s")  # noqa: E731
    for a in list(pw.compounds):
        long = expand(a.name, pw.run.get("short_names") or {}) or COMMON.get(a.name)
        hits = [b for b in pw.compounds if b is not a and long and plain(b.name) == plain(long)]
        if len(hits) != 1 or any({a.id, hits[0].id} <= {p.ref for p in r.inputs + r.outputs} for r in pw.reactions):
            continue
        b, ids = hits[0], ("chebi", "kegg", "hmdb", "pubchem", "pathbank", "inchikey")
        if any(getattr(a, k) and getattr(b, k) and getattr(a, k) != getattr(b, k) for k in ids):
            continue
        for k in (*ids, "cas", "drugbank", "formula", "charge", "smiles"):
            setattr(b, k, getattr(a, k) if getattr(b, k) is None else getattr(b, k))
        _one_compound(pw, a, b)
