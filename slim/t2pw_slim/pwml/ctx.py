"""The working state of one PWML profile run: a copy of the payload, the PWML section and the change list.

Every rule changes the copy only through the helpers here, so every change leaves a record. The real
pathway.json is never opened for writing.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

from ..model import Evidence, Pathway, Protein

ACTIONS = ("strip_id", "rename", "fill", "wrap", "add", "split", "leave_out")
ID_FIELDS_COMPOUND = ("chebi", "kegg", "hmdb", "pubchem", "cas", "drugbank", "pathbank", "inchikey", "smiles")
ID_FIELDS_PROTEIN = ("uniprot", "drugbank", "ncbi_gene", "pathbank")

# PathBank's own "Unknown" protein, used as the one component of a complex whose protein has no UniProt id.
# from src/t2pw/pipeline/entity_identity.py:9-12, 339 and pipeline/strict_quarantine.py:3273-3505 at 7d6d9dce
PLACEHOLDER = {"name": "Unknown", "uniprot": "Unknown", "pathbank_protein_id": 9659,
               "species_name": "Arabidopsis thaliana", "pathbank_species_id": 4, "taxon": 3702}


class StopProfile(Exception):
    """The payload cannot be profiled (broken reference, no species). Nothing is written."""


@dataclass(frozen=True)
class Rule:
    name: str
    phase: str          # ids, names, vocabulary, structure, closure
    fn: Callable[["Ctx"], None]
    reason: str
    source: str         # old file:line the rule was ported from


class Ctx:
    def __init__(self, pw: Pathway, data_file: Callable[[str], Any] | None = None) -> None:
        self.pw = pw
        self.data_file = data_file or (lambda name: None)
        self.changes: list[dict] = []
        self.rule: Optional[Rule] = None
        self.removed: set[str] = set()
        self.dropped_checks = 0
        self._names: dict[str, str] = {}  # names of elements already left out, for later records
        self.pwml: dict = {"species": {}, "places": {}, "states": [], "spontaneous": [],
                           "interactions": {}, "nucleic_acids": [], "placeholder": None,
                           "complexes": [], "warnings": []}

    # ---- lookups ----
    def element(self, eid: str) -> Any:
        return self.pw.by_id().get(eid) or self.pw.place(eid)

    def name_of(self, eid: str) -> str:
        el = self.element(eid)
        return getattr(el, "name", "") if el is not None else self._names.get(eid, "")

    def uses(self, eid: str) -> list[str]:
        """Ids of every reaction, transport, regulation and complex that names eid."""
        out = []
        for r in self.pw.reactions:
            if eid in r.enzymes or any(p.ref == eid for p in r.inputs + r.outputs):
                out.append(r.id)
        for t in self.pw.transports:
            if eid in t.cargo or eid in t.transporters:
                out.append(t.id)
        for g in self.pw.regulations:
            if eid in (g.regulator, g.target):
                out.append(g.id)
        for p in self.pw.proteins:
            if eid in p.members:
                out.append(p.id)
        return out

    def warn(self, text: str) -> None:
        if text not in self.pwml["warnings"]:
            self.pwml["warnings"].append(text)

    # ---- the only ways a rule changes the copy ----
    def record(self, element: str, action: str, field: Optional[str] = None, before: Any = None,
               after: Any = None, reason: str = "", also: Iterable[str] = ()) -> dict:
        assert action in ACTIONS, action
        rule = self.rule
        rec = {"rule": rule.name if rule else "", "element": element, "name": self.name_of(element),
               "action": action, "field": field, "before": before, "after": after,
               "reason": reason or (rule.reason if rule else ""), "source": rule.source if rule else "",
               "also_left_out": list(also)}
        self.changes.append(rec)
        return rec

    def set(self, el: Any, field: str, value: Any, action: str, reason: str = "") -> bool:
        before = getattr(el, field)
        if before == value:
            return False
        setattr(el, field, value)
        eid = getattr(el, "id", None) or getattr(el, "key")
        self.record(eid, action, field, before, value, reason)
        return True

    def strip(self, el: Any, fields: Iterable[str], reason: str = "") -> int:
        n = 0
        for f in fields:
            if getattr(el, f, None) not in (None, ""):
                n += self.set(el, f, None, "strip_id", reason)
        return n

    def leave_out(self, eid: str, reason: str = "", also: Iterable[str] = ()) -> None:
        """Take one element out of the copy, with a record. Steps that named it are fixed by the closure rule."""
        pw = self.pw
        for lst in (pw.compounds, pw.proteins, pw.reactions, pw.transports, pw.regulations):
            for i, el in enumerate(lst):
                if el.id == eid:
                    self.record(eid, "leave_out", reason=reason, also=also)
                    self._names[eid] = getattr(el, "name", eid)
                    del lst[i]
                    self.removed.add(eid)
                    return

    def placeholder(self) -> Protein:
        """The PathBank Unknown protein, added once."""
        for p in self.pw.proteins:
            if p.name == PLACEHOLDER["name"] and p.uniprot == PLACEHOLDER["uniprot"]:
                return p
        pid = "p_unknown"
        while self.pw.protein(pid) is not None:
            pid += "_"
        p = Protein(id=pid, name=PLACEHOLDER["name"], uniprot=PLACEHOLDER["uniprot"],
                    pathbank=str(PLACEHOLDER["pathbank_protein_id"]), taxon=PLACEHOLDER["taxon"],
                    evidence=[Evidence(kind="db", db="PathBank", accession=str(PLACEHOLDER["pathbank_protein_id"]),
                                       note="PathBank's placeholder protein for an enzyme with no UniProt id")])
        self.pw.proteins.append(p)
        self.record(pid, "add", reason="PathBank's Unknown protein stands in for proteins with no UniProt id")
        self.pwml["placeholder"] = dict(PLACEHOLDER, id=pid)
        return p


def is_placeholder(p: Any) -> bool:
    return isinstance(p, Protein) and p.name == PLACEHOLDER["name"] and p.uniprot == PLACEHOLDER["uniprot"]
