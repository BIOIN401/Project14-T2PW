"""The final payload. One Pathway holds everything; every output reads only from it.

Field names follow the plan's data model exactly ("field names are final").
A check adds a Check record. Nothing here ever removes an element.
"""
from __future__ import annotations

import dataclasses
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional, Union

EvidenceKind = Literal["paper", "db", "common_sense"]
StepStatus = Literal["stated", "filled", "possible"]
Verdict = Literal["pass", "flag", "unknown"]



def clean(text: str, repl: str = "") -> str:
    """Control characters out of a string (a PDF's \x1c for gamma): they are no text, break the SBML (XML 1.0) and make the
    drawing's text layout raise. Tab, newline and carriage return stay. One helper for the PDF reader, the SBML and the drawing."""
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", repl, text)


@dataclass
class Evidence:
    kind: EvidenceKind
    paper: Optional[str] = None
    quote: Optional[str] = None
    db: Optional[str] = None
    accession: Optional[str] = None
    note: Optional[str] = None


@dataclass
class Check:
    name: str
    about: str
    verdict: Verdict
    source: str
    detail: str = ""
    field: Optional[str] = None


@dataclass
class Note:
    about: str
    level: Literal["info", "warn"]
    text: str


@dataclass
class Paper:
    id: str
    title: str = ""
    year: Optional[int] = None
    journal: Optional[str] = None
    authors: list[str] = field(default_factory=list)
    pmcid: Optional[str] = None
    doi: Optional[str] = None
    text_source: str = ""
    chars: int = 0
    found_by: Optional[str] = None


@dataclass
class Place:
    key: str
    name: str
    kind: Literal["compartment", "cell_type", "tissue", "cell_line"] = "compartment"
    go: Optional[str] = None
    cl: Optional[str] = None
    bto: Optional[str] = None
    cellosaurus: Optional[str] = None
    pathbank: Optional[str] = None
    inferred: bool = False
    evidence: list[Evidence] = field(default_factory=list)


@dataclass
class Compound:
    id: str
    name: str
    synonyms: list[str] = field(default_factory=list)
    chebi: Optional[str] = None
    kegg: Optional[str] = None
    hmdb: Optional[str] = None
    pubchem: Optional[str] = None
    cas: Optional[str] = None
    drugbank: Optional[str] = None
    pathbank: Optional[str] = None
    formula: Optional[str] = None
    charge: Optional[int] = None
    inchikey: Optional[str] = None
    smiles: Optional[str] = None
    nucleic: Optional[Literal["dna", "rna"]] = None
    is_class: bool = False
    suggestions: list[str] = field(default_factory=list)
    side: bool = False
    evidence: list[Evidence] = field(default_factory=list)


@dataclass
class Protein:
    id: str
    name: str
    gene: Optional[str] = None
    uniprot: Optional[str] = None
    drugbank: Optional[str] = None
    ncbi_gene: Optional[str] = None
    pathbank: Optional[str] = None
    taxon: Optional[int] = None
    ec: list[str] = field(default_factory=list)
    members: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)


@dataclass
class Participant:
    ref: str
    coef: Optional[float] = None


@dataclass
class Reaction:
    id: str
    inputs: list[Participant]
    outputs: list[Participant]
    enzymes: list[str] = field(default_factory=list)
    place: Optional[str] = None
    reversible: Optional[bool] = None
    status: StepStatus = "stated"
    rhea: Optional[str] = None
    ec: list[str] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    scope: str = "core"  # "neighbour": part of another pathway. "" (a UniProt line's step) reads as core but raises no other copy, so test != "neighbour"
    summary_of: list[str] = field(default_factory=list)  # set: sums up these steps, which are shown instead
    place_inferred: bool = False  # place taken from the stated steps on either side (build/place_infer.py)
    place_from: Optional[str] = None  # a database gave the place, e.g. "UniProt P12345" (lookup/db_place.py)
    # no place chosen: every place the enzymes' entries record, [{enzyme, accession, source: UniProt|GO, places}] (job 190)
    recorded_places: list[dict] = field(default_factory=list)
    why: str = ""  # why it belongs to the named pathway, or why it was not judged (build/scope.py)
    scoped: str = ""  # set: the status it had before the scope rule made it possible
    unconfirmed: bool = False  # possible only because no database confirms it (build/scope.py): the drawing always keeps it


@dataclass
class Transport:
    id: str
    cargo: list[str]
    from_place: Optional[str]
    to_place: Optional[str]
    transporters: list[str] = field(default_factory=list)
    status: StepStatus = "stated"
    evidence: list[Evidence] = field(default_factory=list)
    scope: str = "core"
    inferred_side: Optional[str] = None  # "from" or "to": that side is the other side of a named membrane (build/place_infer.py)
    why: str = ""  # build/scope.py, as on a Reaction
    unconfirmed: bool = False  # as on a Reaction


@dataclass
class Regulation:
    id: str
    regulator: str
    target: str
    effect: Literal["activates", "inhibits", "other"]
    evidence: list[Evidence] = field(default_factory=list)


Element = Union[Compound, Protein, Reaction, Transport, Regulation]
_PREFIX = {"c": "compounds", "p": "proteins", "r": "reactions", "t": "transports", "g": "regulations"}


@dataclass
class Pathway:
    name: str
    organism: str
    taxon: Optional[int] = None
    lineage: Optional[str] = None
    pathbank: Optional[str] = None
    papers: list[Paper] = field(default_factory=list)
    places: list[Place] = field(default_factory=list)
    compounds: list[Compound] = field(default_factory=list)
    proteins: list[Protein] = field(default_factory=list)
    reactions: list[Reaction] = field(default_factory=list)
    transports: list[Transport] = field(default_factory=list)
    regulations: list[Regulation] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)
    notes: list[Note] = field(default_factory=list)
    run: dict = field(default_factory=dict)

    # ---- small helpers (no rules) ----
    def organism_names(self) -> str:
        """The organism, then after a "|" the name typed for it when that differs (job 118): a paper may use either."""
        return "|".join(x for x in (self.organism, self.run.get("organism_typed")) if x)

    def note(self, about: str, level: str, text: str) -> None:
        """Add a note once. The same (about, text) pair is never written twice."""
        for n in self.notes:
            if n.about == about and n.text == text:
                return
        self.notes.append(Note(about=about, level=level, text=text))  # type: ignore[arg-type]

    def add_check(self, name: str, about: str, verdict: str, source: str,
                  detail: str = "", field: Optional[str] = None) -> Check:
        """Add or replace the Check with the same (name, about, field). Checks never touch elements."""
        ck = Check(name=name, about=about, verdict=verdict, source=source,  # type: ignore[arg-type]
                   detail=detail, field=field)
        for i, old in enumerate(self.checks):
            if old.name == name and old.about == about and old.field == field:
                self.checks[i] = ck
                return ck
        self.checks.append(ck)
        return ck

    def by_id(self) -> dict[str, Element]:
        out: dict[str, Element] = {}
        for lst in (self.compounds, self.proteins, self.reactions, self.transports, self.regulations):
            for el in lst:
                out[el.id] = el
        return out

    def compound(self, cid: str) -> Optional[Compound]:
        return next((c for c in self.compounds if c.id == cid), None)

    def protein(self, pid: str) -> Optional[Protein]:
        return next((p for p in self.proteins if p.id == pid), None)

    def protein_named(self, c: Compound) -> Optional[Protein]:
        """A compound with no chemical id under a protein's name or gene: a protein a paper moves or converts, so it is
        drawn as one (A145). Both elements stay; a molecule with any id is left a molecule."""
        if any((c.chebi, c.pubchem, c.hmdb, c.kegg, c.pathbank, c.drugbank, c.inchikey, c.smiles, c.formula, c.nucleic)):
            return None
        k = c.name.casefold()
        return next((p for p in self.proteins if k in (p.name.casefold(), (p.gene or "").casefold())), None)

    def place(self, key: Optional[str]) -> Optional[Place]:
        return next((p for p in self.places if p.key == key), None)

    def next_id(self, prefix: str) -> str:
        lst = getattr(self, _PREFIX[prefix])
        used = {el.id for el in lst}
        n = len(lst) + 1
        while f"{prefix}{n}" in used:
            n += 1
        return f"{prefix}{n}"

    def check(self) -> list[str]:
        """Internal consistency only. Returns problems, raises nothing, removes nothing."""
        problems: list[str] = []
        ids = self.by_id()
        seen: set[str] = set()
        for lst in (self.compounds, self.proteins, self.reactions, self.transports, self.regulations):
            for el in lst:
                if el.id in seen:
                    problems.append(f"duplicate id {el.id}")
                seen.add(el.id)
        place_keys = {p.key for p in self.places}
        if len(place_keys) != len(self.places):
            problems.append("duplicate place key")
        comp_ids = {c.id for c in self.compounds}
        prot_ids = {p.id for p in self.proteins}

        def place_ok(owner: str, key: Optional[str]) -> None:
            if key is not None and key not in place_keys:
                problems.append(f"{owner} points at missing place {key}")

        for p in self.proteins:
            for m in p.members:
                if m not in prot_ids:
                    problems.append(f"{p.id} member {m} is not a protein")
        for r in self.reactions:
            if not r.inputs:
                problems.append(f"{r.id} has no input")
            if not r.outputs:
                problems.append(f"{r.id} has no output")
            for part in r.inputs + r.outputs:
                if part.ref not in comp_ids:
                    problems.append(f"{r.id} points at missing compound {part.ref}")
            for e in r.enzymes:
                if e not in prot_ids:
                    problems.append(f"{r.id} points at missing protein {e}")
            place_ok(r.id, r.place)
        for t in self.transports:
            if not t.cargo:
                problems.append(f"{t.id} has no cargo")
            for c in t.cargo:
                if c not in comp_ids:
                    problems.append(f"{t.id} points at missing compound {c}")
            for e in t.transporters:
                if e not in prot_ids:
                    problems.append(f"{t.id} points at missing protein {e}")
            place_ok(t.id, t.from_place)
            place_ok(t.id, t.to_place)
        for g in self.regulations:
            if g.regulator not in ids:
                problems.append(f"{g.id} points at missing regulator {g.regulator}")
            if g.target not in ids:
                problems.append(f"{g.id} points at missing target {g.target}")
        known = set(ids) | place_keys | {"pathway"} | {p.id for p in self.papers}  # a note can be about a paper
        for ck in self.checks:
            if ck.about not in known:
                problems.append(f"check {ck.name} points at missing {ck.about}")
        for n in self.notes:
            if n.about not in known:
                problems.append(f"note points at missing {n.about}")
        for el in list(self.compounds) + list(self.proteins) + list(self.reactions) + list(self.transports):
            if not el.evidence:
                problems.append(f"{el.id} has no evidence")
        return problems

    # ---- save and load ----
    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def save(self, path: Union[str, Path]) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_dict(cls, d: dict) -> "Pathway":
        return _build(cls, d)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Pathway":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


_NESTED = {
    (Pathway, "papers"): Paper, (Pathway, "places"): Place, (Pathway, "compounds"): Compound,
    (Pathway, "proteins"): Protein, (Pathway, "reactions"): Reaction, (Pathway, "transports"): Transport,
    (Pathway, "regulations"): Regulation, (Pathway, "checks"): Check, (Pathway, "notes"): Note,
    (Reaction, "inputs"): Participant, (Reaction, "outputs"): Participant,
}


def _build(kls, raw: dict):
    """Build a dataclass from a dict. Unknown keys are ignored so old files still load."""
    names = {f.name for f in dataclasses.fields(kls)}
    kw = {}
    for k, v in raw.items():
        if k not in names:
            continue
        sub = _NESTED.get((kls, k))
        if k == "evidence":
            sub = Evidence
        if sub is not None and isinstance(v, list):
            v = [_build(sub, x) if isinstance(x, dict) else x for x in v]
        kw[k] = v
    return kls(**kw)
