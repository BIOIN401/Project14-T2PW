"""Job 442c: the record-side helpers of rhea.py (ChEBI ids of a side, enzyme class against the record, nucleoside triphosphate rules)."""
from __future__ import annotations

import re
from typing import Optional

from ..vendor import currency as CUR


def _side_ids(side: list[dict]) -> list[Optional[str]]:
    return [m.group(1) if (m := re.match(r"chebi:(\d+)", p.get("molid", ""), re.I)) else None for p in side]


_CLASSES = {"hydrolase": re.compile(r"esterase|hydrolase|lipase|phosphatase|peptidase|protease|amidase|glucosidase|"
                                    r"galactosidase", re.I),
            "ligase": re.compile(r"ligase|synthetase", re.I),
            "kinase": re.compile(r"kinase|atp synthase", re.I)}
_NTP = {"atp", "gtp", "utp", "ctp"}


def _fams(side: list[dict]) -> list[Optional[str]]:
    return [CUR.family(p.get("name"), i) for p, i in zip(side, _side_ids(side))]


def makes_ntp(ins: list[dict], outs: list[dict]) -> bool:
    """The record, read with ``ins`` as inputs, makes a nucleoside triphosphate it does not use."""
    return bool(set(_fams(outs)) & _NTP) and not set(_fams(ins)) & _NTP


def handles_ntp(names: list[str]) -> bool:
    """A named enzyme makes or uses ATP and its kin (a kinase, a ligase or synthetase, ATP synthase)."""
    return any(_CLASSES["ligase"].search(n) or _CLASSES["kinase"].search(n) for n in names)


def enzyme_clash(names: list[str], ins: list[dict], outs: list[dict]) -> Optional[str]:
    """Why the record cannot be the named enzymes' reaction, or None. A name's class fits when the record holds water
    (hydrolase) or a nucleoside triphosphate (ligase, kinase) on either side, so direction is left to the LLM and the
    rhea_direction check (succinyl-CoA synthetase makes GTP in the TCA cycle; a cyclohydrolase can release water). The
    record is refused only when every named enzyme has a class and none of them fits: a thioesterase is never matched
    to a CoA ligase record, which holds no water."""
    fams = set(_fams(ins)) | set(_fams(outs))
    fits = {"hydrolase": "h2o" in fams, "ligase": bool(fams & _NTP), "kinase": bool(fams & _NTP)}
    bad = []
    for n in names:
        classes = [k for k, rx in _CLASSES.items() if rx.search(n)]
        if not classes or any(fits[k] for k in classes):
            return None
        bad.append(f'"{n}" ({" or ".join(classes)})')
    return ("the record does not fit the enzyme class of " + ", ".join(bad)) if bad else None
