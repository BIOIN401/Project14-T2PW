"""Clean model -> SBML Level 3 Version 2 text. Stdlib only, deterministic (same model, same bytes).

Nothing is invented: no initial amounts, no "Unknown" species. Stoichiometry is written only from the paper (the OQ-30
`stated_stoichiometry`, label paper, with its quote) or from the Rhea record OQ-40 anchored the reaction to (label db, with
the Rhea accession); every reference says which in `t2pw:stoichiometry`, and an unstated one is omitted, never a default 1.
`reversible` is a labelled placeholder unless the paper stated the direction (OQ-30 `reversible` beside its quote).
`bqbiol:is` carries only ids labelled paper/db AND confirmed by what the row records (VIS-30: compound db_status matched,
protein identity verified, never a legacy_pathwhiz_id_unverified match; a row a Rhea record added counts as confirmed by that
record); other ids are `bqbiol:isRelatedTo`. Inferred values, suggestions and conflicts stay in the t2pw annotation. Only
species a reaction or transport uses are declared; the rest are listed in `t2pw:unusedEntities`. KEGG ids appear only if the
model already holds them.
Modifiers (OQ-70): one reference per (species, SBO term), each with `t2pw:provenance`; a catalyst is SBO:0000013, a transporter
SBO:0000019 plus a `t2pw:transporter` element in the reference's annotation (never the catalyst term; SBO:0000284 draws libsbml
warnings 10708 / 10713), an inhibitor 0000020, a stimulator 0000459, other roles read as the drawing reads them (`sbo.role_sbo`). A signed
interaction is also written as an inhibitor / stimulator modifier on each reaction the paper states its target enzyme to catalyse, labelled with the weaker
of the link's and the target's own label in that step, never on a step where the target is only an inferred catalyst (OQ-70b), and the
regulator sits where the drawing draws the link's end (the link's own state, else the default state); the
`t2pw:interaction` annotation stays and says where it was realised (`modifierOn`) or why it was not (`annotationOnlyBecause`).
Identity and place logic is not changed here (OQ-50 owns it).
"""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

from t2pw.pipeline.entity_identity import IDENTITY_VERIFIED

from ..builder import _is_sentinel
from ..model import CleanModel, Field, Prov, entity_label
from . import sbo as S

from t2pw.vision.locations import NOT_STATED_NAME  # noqa: E402  (the one name of "no place" in the drawing, the SBML and the checks)

SBML_NS = "http://www.sbml.org/sbml/level3/version2/core"
T2PW_NS = "urn:t2pw:clean-model:1"
XHTML_NS = "http://www.w3.org/1999/xhtml"
UNSPEC_ID = "c_location_not_stated"  # OQ-50: the one compartment of a step whose place the paper does not state (named like the drawing's)
NOT_STATED_ON = "the target is only an inferred catalyst of these reactions: the paper does not put this regulator on those steps (the regulator and the link are still written)"
LEGACY_MATCH = "legacy_pathwhiz_id_unverified"  # compound_resolution.py: a PathBank id carried over without a name check
CONFIRMED_DB_STATUS = frozenset({"matched", "matched_offline_name_index"})  # compound row's db_status; PO question in VIS-30.md
_BAD_XML = re.compile("[^\t\n\r -퟿-�\U00010000-\U0010ffff]")

_RANK = {"paper": 2, "inferred": 1}  # any other label (unknown, default, ...) says nothing and ranks 0


def _weaker(a: Optional[str], b: Optional[str]) -> str:
    """The label that supports less: a claim resting on two premises is only as strong as the weaker one."""
    a, b = a or "unknown", b or "unknown"
    return a if _RANK.get(a, 0) <= _RANK.get(b, 0) else b


def _stronger(a: Optional[str], b: Optional[str]) -> str:
    """The label that supports more (the same fact reached by two routes keeps the better route)."""
    a, b = a or "unknown", b or "unknown"
    return a if _RANK.get(a, 0) >= _RANK.get(b, 0) else b


# ---- tiny XML tree ------------------------------------------------------------------------------------------------

def _clean(s: Any) -> str:
    return _BAD_XML.sub("", str(s))


def _esc(s: Any, attr: bool = False) -> str:
    s = _clean(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return s.replace('"', "&quot;").replace("\n", "&#10;").replace("\t", "&#9;").replace("\r", "&#13;") if attr else s


class El:
    def __init__(self, tag: str, attrs: Optional[Dict[str, Any]] = None, kids: Optional[List["El"]] = None,
                 text: Optional[str] = None) -> None:
        self.tag, self.text = tag, text
        self.attrs = {k: ("true" if v is True else "false" if v is False else v)
                      for k, v in (attrs or {}).items() if v is not None}
        self.kids = [k for k in (kids or []) if k is not None]

    def add(self, *kids: Optional["El"]) -> "El":
        self.kids += [k for k in kids if k is not None]
        return self

    def render(self, depth: int = 0) -> str:
        pad = "  " * depth
        a = "".join(' %s="%s"' % (k, _esc(v, True)) for k, v in self.attrs.items())
        if not self.kids and self.text is None:
            return "%s<%s%s/>\n" % (pad, self.tag, a)
        if not self.kids:
            return "%s<%s%s>%s</%s>\n" % (pad, self.tag, a, _esc(self.text), self.tag)
        return "%s<%s%s>\n%s%s</%s>\n" % (pad, self.tag, a, "".join(k.render(depth + 1) for k in self.kids), pad, self.tag)


def notes(paras: List[str]) -> Optional[El]:
    paras = [p for p in paras if p]
    if not paras:
        return None
    return El("notes", kids=[El("body", {"xmlns": XHTML_NS}, [El("p", text=p) for p in paras])])


# ---- helpers ------------------------------------------------------------------------------------------------------

def slug(s: Any) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", s.casefold()).strip("_")[:40] or "x"


def _lkey(name: Any) -> str:
    return re.sub(r"\s+", " ", str(name)).strip().casefold()


def _val(f: Any) -> Any:
    return None if f is None or f.absent or f.value in (None, "") else f.value


def _str(f: Any) -> Optional[str]:
    v = _val(f)
    return v if isinstance(v, str) else None


def _prov_attrs(p: Any) -> Dict[str, Any]:
    g = (lambda k: p.get(k)) if isinstance(p, dict) else (lambda k: getattr(p, k, None))
    return {"label": g("label"), "source": g("source"), "matchType": g("match_type"), "retrieved": g("retrieved")}


def _estimate(node: Any) -> Optional[Tuple[str, str]]:
    """D-W24 (2, 7a): (compartment_source, reasons) of a reaction / transport whose compartment was not stated; None if stated."""
    src = node.extras.get("compartment_source")
    if not isinstance(src, str) or not src:
        return None
    reasons = [str(e.get("reason")) for e in node.extras.get("compartment_estimate") or [] if isinstance(e, dict) and e.get("reason")]
    return src, " | ".join(reasons) or "no reason recorded"


# id type -> (identifiers.org prefix, normaliser returning the id or None, rdf qualifier)
def _digits(v: str) -> Optional[str]:
    m = re.fullmatch(r"(?:[A-Za-z]+[:_\s]?)?(\d+)", v.strip())
    return m.group(1) if m else None


def _rx(pattern: str):
    return lambda v: v.strip() if re.fullmatch(pattern, v.strip()) else None


_UNIPROT = r"([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2})"
IDTYPES = {
    "chebi": ("chebi", lambda v: ("CHEBI:" + _digits(v)) if _digits(v) and re.match(r"(?i)^(chebi[:_]?)?\d+$", v.strip()) else None, "bqbiol:is"),
    "uniprot": ("uniprot", _rx(_UNIPROT), "bqbiol:is"),
    "ec-code": ("ec-code", _rx(r"\d+\.(\d+|-)\.(\d+|-)\.(\d+|-|n\d+)"), "bqbiol:isVersionOf"),
    "go": ("go", lambda v: v.strip().upper() if re.fullmatch(r"(?i)GO:\d{7}", v.strip()) else None, "bqbiol:is"),
    "rhea": ("rhea", lambda v: _digits(v) if re.fullmatch(r"(?i)(rhea:)?\d+", v.strip()) else None, "bqbiol:is"),
    "taxonomy": ("taxonomy", lambda v: _digits(v) if re.fullmatch(r"\d+", v.strip()) else None, "bqbiol:hasTaxon"),
    "pubchem.compound": ("pubchem.compound", lambda v: _digits(v) if re.fullmatch(r"\d+", v.strip()) else None, "bqbiol:is"),
    "hmdb": ("hmdb", _rx(r"HMDB\d{5,7}"), "bqbiol:is"),
    "cas": ("cas", _rx(r"\d{2,7}-\d\d-\d"), "bqbiol:is"),
    "drugbank": ("drugbank", _rx(r"DB\d{5}"), "bqbiol:is"),
    "kegg.compound": ("kegg.compound", _rx(r"C\d{5}"), "bqbiol:is"),
    "kegg.reaction": ("kegg.reaction", _rx(r"R\d{5}"), "bqbiol:is"),
    # KEGG gene ids and Ensembl transcript/gene ids name the gene a polypeptide is encoded by, not the polypeptide itself
    "kegg.genes": ("kegg.genes", _rx(r"[a-z]{2,5}:\S+"), "bqbiol:isEncodedBy"),
    "ensembl": ("ensembl", lambda v: v.strip().split(".")[0] if re.fullmatch(r"ENS[A-Z]*P\d+(\.\d+)?", v.strip()) else None, "bqbiol:is"),
    "ensembl.encoded": ("ensembl", lambda v: v.strip().split(".")[0] if re.fullmatch(r"ENS[A-Z]*[GT]\d+(\.\d+)?", v.strip()) else None,
                        "bqbiol:isEncodedBy"),
}
# (entity kind, field name) -> id type. Fields are payload slots on the model object and/or db_layer item fields.
FIELD_IDTYPE = {
    ("compound", "chebi_id"): "chebi", ("compound", "kegg_id"): "kegg.compound", ("compound", "hmdb_id"): "hmdb",
    ("compound", "pubchem_cid"): "pubchem.compound", ("compound", "cas"): "cas", ("compound", "drugbank_id"): "drugbank",
    ("compound", "drugbank_mapped"): "drugbank",
    ("protein", "uniprot"): "uniprot", ("protein", "ec_number"): "ec-code", ("protein", "ec_numbers"): "ec-code",
    ("protein", "taxonomy_id"): "taxonomy", ("protein", "taxon_id"): "taxonomy", ("protein", "kegg_gene"): "kegg.genes",
    ("protein", "ensembl"): "ensembl", ("protein", "ensembl_gene"): "ensembl.encoded",
    ("location", "go_id"): "go",
    ("reaction", "rhea_id"): "rhea", ("reaction", "ec_number"): "ec-code", ("reaction", "kegg_reaction_id"): "kegg.reaction",
    ("reaction", "go_mf"): "go",
}
OBJ_FIELDS = {"compound": ("chebi_id", "kegg_id", "hmdb_id", "pubchem_cid", "cas", "drugbank_id", "drugbank_mapped"),
              "protein": ("uniprot", "ec_number", "ec_numbers", "taxonomy_id"),
              "location": ("go_id",), "reaction": ("rhea_id", "ec_number", "kegg_reaction_id", "go_mf")}


_GUARD_KEY = {"chebi": "chebi", "kegg.compound": "kegg", "hmdb": "hmdb", "pubchem.compound": "pubchem", "cas": "cas", "drugbank": "drugbank"}


def _compound_guard(obj: Any) -> Any:
    """VIS-17: the PWML writer's decision for this compound (refused short-name PathBank row's ids, KEGG SIDs)."""
    from t2pw.pwml.compound_id_guards import compound_id_guard
    return compound_id_guard(obj.to_raw())


class _Ids:
    """Collected ids of one object: valid ones for rdf, everything else for the t2pw provenance element."""

    def __init__(self) -> None:
        self.valid: List[Tuple[str, str, Dict[str, Any]]] = []  # (idtype, id, prov attrs)
        self.invalid: List[Tuple[str, str, Dict[str, Any]]] = []
        self.inferred: List[Tuple[str, Any, Dict[str, Any]]] = []
        self.related: set = set()  # (idtype, id) of valid ids written as isRelatedTo, not is (VIS-30 rule 1); `valid` is unchanged
        self.confirmed = True  # the owning row's identity is confirmed by what the data records
        self._seen: set = set()

    def add(self, idtype: str, raw: Any, prov: Any, field: str, guard: Any = None) -> None:
        label = _prov_attrs(prov)["label"]
        vals = raw if isinstance(raw, list) else [raw]
        for v in vals:
            if v in (None, ""):
                continue
            if guard is not None and guard.drops(_GUARD_KEY[idtype], v):
                continue
            if label not in ("paper", "db"):
                self.inferred.append((field, v, _prov_attrs(prov)))
                continue
            norm = IDTYPES[idtype][1](str(v))
            key = (idtype, norm or str(v))
            if key in self._seen:
                continue
            self._seen.add(key)
            pa = _prov_attrs(prov)
            if norm and IDTYPES[idtype][2] == "bqbiol:is" and (not self.confirmed or pa["matchType"] == LEGACY_MATCH):
                self.related.add(key)
            (self.valid if norm else self.invalid).append((idtype, norm or str(v), pa))


# ---- exporter -----------------------------------------------------------------------------------------------------

def _plain(v: Any) -> Optional[str]:
    return v.strip() if isinstance(v, str) and v.strip() else None

# OQ-72: SBML has one reversible flag and no "stated backward". A backward ("<") step keeps its reactants / products in the order written
# (the drawing's roles, the Rhea slots and the coefficients all follow that order) and says so in t2pw:direction.
DIRECTION_DRAWN = {">": "arrowhead at the product end", "<>": "arrowhead at each end", "<": "arrowhead at the substrate end only"}
DIRECTION_TEXT = {">": "forward: the listed reactants become the listed products",
                  "<>": "two-way: reversible=true",
                  "<": "backward: the step runs from the listed products to the listed reactants. SBML has no backward flag, so the "
                       "participants keep the order written and reversible=false"}


class _Ent:
    def __init__(self, kind: str, obj: Any, name: str, idx: int, rec: Optional[dict] = None) -> None:
        self.kind, self.obj, self.name, self.idx = kind, obj, name, idx
        self.eid = ""
        self.n = 0
        self.rec = rec           # OQ-50: the record of the resolved model (vision.drawing_model.Ents) this entity is
        self.row_name = name     # the first row's own name: what the database layer of the model is filed under
        self.row_names = {name}  # the own name of every row folded into this entity
        self.db_name: Optional[str] = None  # the database's name, when the name shown is the paper's own
        self.objs = [obj]        # the model object of every row folded into this entity (the first is ``obj``): the ids of all of them count


def _nm(name: Any) -> set:
    """One name or several, as a set (the database layer is filed under the own name of a row)."""
    return {name} if isinstance(name, str) else set(name or ())


class _Exporter:
    def __init__(self, model: CleanModel) -> None:
        from t2pw.clean_model.roundtrip import to_payload
        from t2pw.vision.drawing_model import resolve_model
        self.m = model
        self.omissions: List[Dict[str, Any]] = []
        self.sentinel_names: set = set()  # names of flagged Unknown objects: never an entity, however referenced
        self.sentinel_keys: set = set()   # resolved-model records of flagged Unknown rows
        self.sentinel_refs: Dict[str, int] = {}
        # OQ-50: identity (which rows are one entity, what each is called) and place (where each step and each participant is) are
        # decided ONCE, by the function the drawing reads too (vision.drawing_model.resolve_model). Nothing is decided here.
        self.res = resolve_model(to_payload(model))
        self._places()  # VIS-37: a state's place is tissue > cell type > subcellular location (vision.locations)
        self.state_ctx = {_str(s.name): s for s in (model.states or []) if _str(s.name)}
        self.layer = {k: list((model.db_layer or {}).get(k) or []) for k in ("items", "suggestions", "conflicts", "refused")}
        self._entities()
        self._steps()         # what every step writes and where: decides which places hold something
        self._compartments()  # only places something is in
        self.species: Dict[Tuple[int, Optional[str]], Dict[str, Any]] = {}
        self.live: set = set()  # entity numbers that have a declared species (set by build())
        # VIS-31: counted as written. OQ-70: stoichiometryStated is the coefficients the paper stated, stoichiometryFromDatabase the ones a
        # database record (Rhea) gave; every other reference is unstated and carries no coefficient.
        self.cnt = {"reactions": 0, "directionStated": 0, "speciesReferences": 0, "stoichiometryStated": 0, "stoichiometryFromDatabase": 0}
        self.rxrec: Dict[str, Dict[str, list]] = {}  # reaction id -> the species dicts it wrote: reactants, products, mods [(species, role)] (VIS-37 layout ids)
        self.ix_rx: Dict[int, List[str]] = {}  # OQ-70: interaction index -> ids of the reactions it was written on as a modifier
        self.ix_tx: Dict[int, List[str]] = {}  # OQ-71: interaction index -> ids of the transports whose transporter it regulates (annotation)
        self.ix_skipped: Dict[int, List[str]] = {}  # OQ-70b: interaction index -> ids of the reactions it was NOT written on because its target is only an inferred catalyst there
        self.regulators = self._regulators()

    # entities -------------------------------------------------------------------------------------------------
    def _row(self, pointer: str) -> Optional[Tuple[str, Any, int]]:
        """(kind, model object, index) of the payload row a pointer of the resolved model names."""
        lists = {"compounds": ("compound", self.m.compounds), "proteins": ("protein", self.m.proteins),
                 "protein_complexes": ("complex", self.m.complexes), "nucleic_acids": ("nucleic_acid", self.m.nucleic_acids)}
        m = re.fullmatch(r"/entities/(\w+)/(\d+)", pointer or "")
        if not m or m.group(1) not in lists:
            return None
        kind, lst = lists[m.group(1)]
        i = int(m.group(2))
        return (kind, lst[i], i) if lst and i < len(lst) else None

    def _entities(self) -> None:
        for kind, lst in (("compound", self.m.compounds), ("protein", self.m.proteins), ("complex", self.m.complexes),
                          ("nucleic_acid", self.m.nucleic_acids)):
            for o in lst or []:
                if _str(o.name) is None:
                    self.omissions.append({"kind": kind, "name": None, "reason": "entity without a name", "source": "sbml_export"})
        E = self.res.ents
        raw: List[_Ent] = []
        undeclared: List[dict] = []
        for rec in E.by_key.values():
            rows = [r for r in (self._row(p) for p in E.pointers.get(rec["key"]) or []) if r]
            if not rows:
                undeclared.append(rec)  # a name a step carries that no entity row declares (the drawing draws it as a compound too)
                continue
            kind, obj, idx = rows[0]
            name = _str(obj.name) or rec["name"]
            if "unknown_sentinel" in obj.flags or (kind == "protein" and name.strip().casefold() == "unknown"):
                self.sentinel_names.add(_lkey(name))
                self.sentinel_keys.add(rec["key"])
                self.omissions.append({"kind": kind, "name": name, "reason": "PathBank Unknown placeholder, not an entity", "source": "sbml_export"})
                continue
            e = _Ent(kind, obj, rec["name"], idx, rec)
            e.row_name = _str(obj.name) or rec["name"]
            e.row_names = {_str(o.name) for _, o, _ in rows if _str(o.name)}
            e.objs = [o for _, o, _ in rows]
            e.db_name = rec.get("db_name") or (e.row_name if _lkey(e.row_name) != _lkey(e.name) else None)
            for k, (kk, o, _i) in enumerate(rows[1:], 1):  # the identity rule (VIS-37, VIS-44) made these rows one entity: written once, and named
                ptr = (E.pointers.get(rec["key"]) or [])[k] if k < len(E.pointers.get(rec["key"]) or []) else ""
                how = ("repeats the name of an earlier row of the same kind" if any(d["pointer"] == ptr for d in rec.get("dup_rows", []))
                       else "carries a database id an earlier row of the same kind carries" if any(d["pointer"] == ptr for d in rec.get("id_merged", []))
                       else "is a complex that only wraps this protein (its one component)" if any(d["pointer"] == ptr for d in rec.get("wrapper_merged", []))
                       else "is named as a synonym by (or names) an earlier row of the same kind")
                a, b = self._row_ids(rows[0][1]), self._row_ids(o)
                diff = any(x in b and b[x] != v for x, v in a.items())
                self.omissions.append({"kind": kind, "name": _str(o.name), "source": "sbml_export",
                                       "reason": "row %s; the rows are one entity and the first is kept%s" % (
                                           how, ". ids of the earlier row: %s; ids of this row: %s" % (json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
                                           if diff or "repeats the name" in how else "")})
            raw.append(e)
        order = {"compound": 0, "protein": 1, "complex": 2, "nucleic_acid": 3}
        raw.sort(key=lambda e: (order[e.kind], e.name.casefold(), e.idx))
        self.ents: List[_Ent] = []
        self.by_rec: Dict[str, _Ent] = {}
        for e in raw:
            self._register(e)
        for rec in undeclared:
            e = _Ent("undeclared", None, rec["name"], -1, rec)
            self._register(e)

    @staticmethod
    def _row_ids(obj: Any) -> Dict[str, str]:
        """The database ids a row states (the drawing model's rule for 'different ids')."""
        from t2pw.vision.drawing_model import _ids
        raw = obj.to_raw()
        ids = _ids(raw)
        ids.update({k: str(raw[k]) for k in obj.IDS if raw.get(k) not in (None, "")})
        return ids

    def _register(self, e: _Ent) -> None:
        e.n = len(self.ents) + 1
        e.eid = "e_%d" % e.n
        self.ents.append(e)
        if e.rec is not None:
            self.by_rec[e.rec["key"]] = e

    def entity(self, name: Any, create: bool = True, role: str = "reaction_member", hint: str = "") -> Optional[_Ent]:
        """The entity a name stands for: what the drawing's resolver says (same role order, same hint)."""
        if not isinstance(name, str) or not name.strip():
            return None
        if _is_sentinel(name) or _lkey(name) in self.sentinel_names:  # every reference type: never a species/entry/modifier
            self.sentinel_refs[name] = self.sentinel_refs.get(name, 0) + 1
            return None
        rec = self.res.ents.resolve(name, role, hint, make=False)
        if rec is not None and rec["key"] in self.sentinel_keys:
            self.sentinel_refs[name] = self.sentinel_refs.get(name, 0) + 1
            return None
        e = self.by_rec.get(rec["key"]) if rec is not None else None
        if e is None and create:  # the resolved model made every name a step carries, so this is a name nothing in the model reaches
            e = _Ent("undeclared", None, name, -1)
            self._register(e)
        return e

    def _regulators(self) -> Dict[int, List[Tuple[int, Any, _Ent, str]]]:
        """OQ-70: target entity number -> [(interaction index, interaction, regulator entity, role word)] for every signed regulation
        link (kind activation / inhibition, sign positive / negative) between two declared entities. A link with no sign is no
        inhibitor and no stimulator and stays in the annotation only. Which reactions the target catalyses is decided per reaction."""
        out: Dict[int, List[Tuple[int, Any, _Ent, str]]] = {}
        for j, ix in enumerate(self.m.interactions or []):
            st = self.ix[j] if j < len(self.ix) else None  # OQ-50: the two entities the drawing draws the link between
            es, et = (st["a"], st["b"]) if st else (None, None)
            sign = {"positive": "activator", "negative": "inhibitor"}.get(_str(ix.sign) or "")
            if es is None or et is None or es is et or sign is None or _str(ix.kind) not in ("activation", "inhibition"):
                continue
            out.setdefault(et.n, []).append((j, ix, es, sign))
        return out

    def _own_names(self, e: Optional[_Ent]) -> set:
        """Every name a declared row answers to: its name, raw_name, synonyms, aliases (the resolver keeps the paper's spelling there)."""
        if e is None or e.obj is None:
            return {_lkey(e.name)} if e is not None else set()
        o = e.obj
        out = {_lkey(e.name)} | {_lkey(n) for n in e.row_names} | ({_lkey(e.db_name)} if e.db_name else set())
        for v in [o.extras.get("raw_name")] + [x for f in (_val(getattr(o, "synonyms", None)), o.extras.get("aliases")) for x in (f if isinstance(f, list) else [f])]:
            if isinstance(v, str) and v.strip():
                out.add(_lkey(v))
        return out

    def _places(self) -> None:
        """VIS-37 one location model. ``sloc``: state name -> the name of its place (a tissue, a cell type, an organelle of a cell
        type, or a plain subcellular location), so two cell types never share one cytosol and a transport between two tissues
        joins two compartments. ``self.place_of``: place name key -> Place. The places are the resolved model's (OQ-50)."""
        self.reg = self.res.reg
        self.sloc: Dict[str, str] = {}
        self.place_of: Dict[str, Any] = {}
        self.parent_of: Dict[str, str] = {}
        self.pname: Dict[str, str] = {}  # place name key -> place name (also for a place no compartment stands for)
        for s, pl in zip(self.res.states, self.res.place):
            nm = _plain(s.get("name"))
            if nm and pl is not None:
                self.sloc[nm] = pl.name

    def _note_place(self, pl: Any) -> None:
        """Remember a place and the chain of places above it (organelle > cell type > tissue)."""
        while pl is not None:
            k = _lkey(pl.name)
            self.pname.setdefault(k, pl.name)
            self.place_of.setdefault(k, pl)
            up = self.reg.parent(pl)
            if up is None or k in self.parent_of:
                break
            self.parent_of[k] = up.name
            pl = up

    @staticmethod
    def _lk(sp: Any) -> Optional[str]:
        """The compartment key of a resolved place (None: the place is not stated)."""
        return _lkey(sp.place.name) if sp.place is not None else None

    # steps ----------------------------------------------------------------------------------------------------
    def _unknown(self, ref: Any) -> bool:
        return ref.unknown or not isinstance(ref.entity.value, str)

    def _sentinel_ref(self, name: str) -> bool:
        """True (and counted) for a reference to the PathBank Unknown placeholder."""
        if _is_sentinel(name) or _lkey(name) in self.sentinel_names:
            self.sentinel_refs[name] = self.sentinel_refs.get(name, 0) + 1
            return True
        return False

    def _steps(self) -> None:
        """What every reaction, transport and interaction writes: its entities and the resolved place of each. No species yet."""
        from t2pw.vision import drawing_model as D
        res = self.res
        none = lambda why: D.StepPlace(None, "not_stated", None, why)  # noqa: E731
        self.rx: List[Dict[str, Any]] = []
        for i, rx in enumerate(self.m.reactions or []):
            sp = res.reactions[i] if i < len(res.reactions) and res.reactions[i] is not None else none("the step is not in the resolved model")
            st: Dict[str, Any] = {"place": sp, "reactants": [], "products": [], "mods": [], "notes": [], "slots": {"reactants": [], "products": []}}
            for key, lst in (("reactants", rx.reactants), ("products", rx.products)):
                for idx, ref in enumerate(lst or []):  # OQ-70: idx = the entry's position in the payload's inputs / outputs (a Rhea record's `slot`)
                    e = self.entity(ref.entity.value) if isinstance(ref.entity.value, str) and not ref.unknown else None
                    if e is None or ("unknown_sentinel" in (e.obj.flags if e.obj is not None else [])):
                        st["notes"].append("A participant was named only as Unknown or not at all; it is not written.")
                        continue
                    st[key].append((ref, e))
                    st["slots"][key].append(idx)
            for ref, dflt in [(r, "catalyst") for r in rx.catalysts or []] + [(r, "modifier") for r in rx.modifiers or []]:
                if self._unknown(ref) or self._sentinel_ref(ref.entity.value):
                    st["notes"].append("A catalyst or modifier was named only as Unknown; it is not written.")
                    continue
                enz, reg = D.split_actors({"enzymes": [ref.to_raw()]} if dflt == "catalyst" else {"modifiers": [ref.to_raw()]})
                rec = res.enzyme(enz[0][0], enz[0][1]) if enz else res.regulator(reg[0][0], reg[0][1]) if reg else None
                e = self.by_rec.get(rec["key"]) if rec is not None else None
                if rec is not None and e is None:  # a flagged Unknown row
                    self.sentinel_refs[ref.entity.value] = self.sentinel_refs.get(ref.entity.value, 0) + 1
                    st["notes"].append("A catalyst or modifier was named only as Unknown; it is not written.")
                    continue
                if e is None:  # what the drawing does not draw as an actor of the step (a compound as enzyme; a name no entity carries)
                    self.omissions.append({"kind": "reference", "name": ref.entity.value, "source": "sbml_export",
                                           "reason": "named as a %s of step %r but it is %s; the drawing does not draw it as one either" % (
                                               "catalyst" if enz else "modifier", _str(rx.name),
                                               "not a protein or complex" if enz else "no entity of the model")})
                    continue
                st["mods"].append((ref, e, dflt))
            self.rx.append(st)
        self.tr: List[Optional[Dict[str, Any]]] = []
        for i, t in enumerate(self.m.transports or []):
            plan = res.transports[i] if i < len(res.transports) else None
            cargo = self.by_rec.get(plan["elements"][0]["rec"]["key"]) if plan and plan["elements"] and not plan["withheld"] else None
            if plan is not None and plan["withheld"]:
                self.omissions.append({"kind": "transport", "name": _str(t.name), "source": "sbml_export",
                                       "reason": "a side names a biological state that is not in the list of states; the drawing withholds the transport too"})
                self.tr.append(None)
                continue
            if cargo is None:
                self.omissions.append({"kind": "transport", "name": _str(t.name), "reason": "no cargo stated", "source": "sbml_export"})
                self.tr.append(None)
                continue
            el = plan["elements"][0]
            more = []  # S9: every further cargo of the row is one more SBML reaction (the drawing draws them all)
            for extra in plan["elements"][1:]:
                ce = self.by_rec.get(extra["rec"]["key"])
                if ce is None:
                    self.omissions.append({"kind": "transport", "name": _str(t.name), "source": "sbml_export",
                                           "reason": "the cargo %r of the same transport is a flagged Unknown row, not written" % extra["rec"]["name"]})
                else:
                    more.append({"cargo": ce, "from": extra["from"], "to": extra["to"]})
            trs = [(x, self.by_rec.get(x["rec"]["key"])) for x in plan["transporters"]]
            self.tr.append({"cargo": cargo, "from": el["from"], "to": el["to"], "more": more, "transporters": [(x, e) for x, e in trs if e is not None], "notes": [
                "A transporter was named only as Unknown; it is not written." for ref in t.transporters or []
                if self._unknown(ref) or self._sentinel_ref(ref.entity.value)]})
        self.ix: List[Optional[Dict[str, Any]]] = []
        for j, ix in enumerate(self.m.interactions or []):
            r = res.interactions[j] if j < len(res.interactions) else None
            a = self.by_rec.get(r["left"]["key"]) if r else None
            b = self.by_rec.get(r["right"]["key"]) if r else None
            self.ix.append({"a": a, "b": b, "pa": r["left_place"], "pb": r["right_place"]} if a is not None and b is not None else None)
        # every place something is in
        for st in self.rx:
            self._note_place(st["place"].place)
        for st in self.tr:
            for sp in ([st["from"], st["to"]] + [x["place"] for x, _ in st["transporters"]]) if st else []:
                self._note_place(sp.place)
        for st in self.ix:
            for sp in ([st["pa"], st["pb"]]) if st else []:
                self._note_place(sp.place)

    # compartments ---------------------------------------------------------------------------------------------
    def _compartments(self) -> None:
        names: Dict[str, str] = {}

        def seen(n: Any) -> None:
            if isinstance(n, str) and n.strip():
                names.setdefault(_lkey(n), re.sub(r"\s+", " ", n).strip())

        # only a place something is in is a compartment (rule 5): the places of the steps' participants, in the order the steps come
        for st in self.rx:
            seen(st["place"].place.name if st["place"].place else None)
        for st in self.tr:
            for sp in ([st["from"], st["to"]] + [x["place"] for x, _ in st["transporters"]]) if st else []:
                seen(sp.place.name if sp.place else None)
        for st in self.ix:
            for sp in ([st["pa"], st["pb"]]) if st else []:
                seen(sp.place.name if sp.place else None)
        # B5: spellings of one place are merged once, by the resolved model (``Resolved._canon``); the steps already carry the one place. The
        # other spellings of it are listed here and still resolve to it (a location record spelled the other way).
        self.canon: Dict[str, str] = dict(self.res.alias_key)
        self.canon.update({k: k for k in names})
        self.comps: Dict[str, Dict[str, Any]] = {}
        used: set = set()
        for k in sorted(names):
            cid = "c_" + slug(names[k])
            base, i = cid, 2
            while cid in used or cid == UNSPEC_ID:
                cid, i = "%s_%d" % (base, i), i + 1
            used.add(cid)
            self.comps[k] = {"id": cid, "name": names[k], "objs": [], "also": list(self.res.place_also.get(k, [])), "members": [k]}
        for lo in self.m.locations or []:
            n = self.reg.name("location", _str(lo.name))
            if n and self.ck(n) in self.comps:
                self.comps[self.ck(n)]["objs"].append(lo)  # every spelling's record; the first is primary
            elif n:  # rule 5: a place nothing is in is no compartment; the paper's record of it is not lost, it is listed
                self.omissions.append({"kind": "location", "name": n, "source": "sbml_export",
                                       "reason": "nothing is in this place (no step, transport or link uses it), so it is not a compartment"})

    def ck(self, name: Any) -> str:
        """Canonical (merged) compartment key of a location name."""
        k = _lkey(name)
        return self.canon.get(k, k)

    def placed(self, e: _Ent) -> List[str]:
        """Compartment keys of the places the entity is recorded in (element_locations, a transport's sides)."""
        if e.rec is None:
            return []
        out: List[str] = []
        for pl in (self.res.known.get(e.rec["key"]) or {}).values():
            self.pname.setdefault(_lkey(pl.name), pl.name)
            k = self.ck(pl.name)
            if k not in out:
                out.append(k)
        return out

    # species --------------------------------------------------------------------------------------------------
    def _chain(self, k: str) -> List[str]:
        out = [k]
        while out[-1] in self.parent_of and self.ck(self.parent_of[out[-1]]) not in out:
            out.append(self.ck(self.parent_of[out[-1]]))
        return out

    def sp(self, e: _Ent, lk: Optional[str]) -> Dict[str, Any]:
        lk = self.canon.get(lk, lk) if lk else None
        key = (e.n, lk)
        if key not in self.species:
            cid = self.comps[lk]["id"] if lk else UNSPEC_ID
            self.species[key] = {"id": "s_%d_%s" % (e.n, cid[2:]), "ent": e, "lk": lk, "cid": cid}
        return self.species[key]

    # annotation pieces ----------------------------------------------------------------------------------------
    @staticmethod
    def _confirmed(kind: str, obj: Any) -> bool:
        """VIS-30 rule 1: only what the row already records. Compound: resolution matched it. Protein: identity verified.
        Other kinds keep their qualifier (a legacy match type still demotes an id, in _Ids.add)."""
        if obj is None:
            return True
        if kind == "compound":
            da = obj.extras.get("db_added")  # OQ-40: the row IS the participant of that record; its ChEBI id came from the record
            if isinstance(da, dict) and da.get("accession") and da.get("chebi_id"):
                d = _digits(str(da["chebi_id"]))
                if d is not None and d == _digits(str(_val(obj.chebi_id) or "")):
                    return True
            return _str(obj.db_status) in CONFIRMED_DB_STATUS
        if kind == "protein":
            st = _str(obj.identity_status)
            if st is None and not obj.mapping.absent and isinstance(obj.mapping.value, dict):
                st = obj.mapping.value.get("identity_status")
            return st == IDENTITY_VERIFIED
        return True

    def ids_for(self, kind: str, name: Optional[str], obj: Any, ids: Optional[_Ids] = None) -> _Ids:
        ids = ids or _Ids()
        ids.confirmed = self._confirmed(kind, obj)
        guard = _compound_guard(obj) if kind == "compound" and obj is not None else None  # VIS-17: the PWML writer's refusals
        for fld in OBJ_FIELDS.get(kind, ()):
            f = getattr(obj, fld, None) if obj is not None else None
            if f is None and obj is not None and fld in getattr(obj, "extras", {}):
                ids.add(FIELD_IDTYPE[(kind, fld)], obj.extras[fld], {"label": "db", "source": "payload"}, fld, guard)
            elif f is not None and not f.absent:
                ids.add(FIELD_IDTYPE[(kind, fld)], f.value, f.prov, fld, guard)
        for it in self.layer["items"]:
            if it.get("kind") == kind and it.get("entity") in _nm(name) and (kind, it.get("field")) in FIELD_IDTYPE:
                ids.add(FIELD_IDTYPE[(kind, it["field"])], it.get("value"), it.get("prov") or {}, it["field"], guard)
        return ids

    def ids_of(self, e: _Ent) -> _Ids:
        """The ids of an entity: the first row's, then, for each id type the first row lacks, the ids of the rows folded into it (OQ-50 B3: a
        merge of two rows must not lose a ChEBI id only the second row carries; an id type both rows state keeps the first row's value)."""
        ids = self.ids_for(e.kind, e.row_names, e.obj)
        for o in e.objs[1:]:
            more = self.ids_for(e.kind, e.row_names, o)
            have = {t for t, _, _ in ids.valid + ids.invalid}
            for x in more.valid:
                if x[0] not in have:
                    ids.valid.append(x)
                    if (x[0], x[1]) in more.related:
                        ids.related.add((x[0], x[1]))
            ids.invalid += [x for x in more.invalid if x[0] not in have]
            ids.inferred += [x for x in more.inferred if x not in ids.inferred]
        return ids

    def layer_elems(self, kind: str, name: Optional[str]) -> List[El]:
        out: List[El] = []
        for it in self.layer["items"]:
            if it.get("kind") == kind and it.get("entity") in _nm(name) and (kind, it.get("field")) not in FIELD_IDTYPE:
                out.append(El("t2pw:dbvalue", dict(_prov_attrs(it.get("prov") or {}), field=it.get("field"), accession=(it.get("prov") or {}).get("accession")),
                              text=json.dumps(it.get("value"), sort_keys=True, ensure_ascii=False)))
        for it in self.layer["suggestions"]:
            if it.get("kind") == kind and it.get("entity") in _nm(name):
                out.append(El("t2pw:suggestion", dict(_prov_attrs(it.get("prov") or {}), field=it.get("field"), usage="not an identifier"),
                              [El("t2pw:candidate", text=json.dumps(c, sort_keys=True, ensure_ascii=False)) for c in it.get("candidates") or []]))
        for it in self.layer["conflicts"]:
            if it.get("kind") == kind and it.get("entity") in _nm(name):
                out.append(El("t2pw:conflict", dict(_prov_attrs(it.get("prov") or {}), field=it.get("field")),
                              [El("t2pw:frozen", text=json.dumps(it.get("frozen"), sort_keys=True, ensure_ascii=False)),
                               El("t2pw:db", text=json.dumps(it.get("db"), sort_keys=True, ensure_ascii=False))]))
        for it in self.layer["refused"]:
            if it.get("kind") == kind and it.get("entity") in _nm(name):
                out.append(El("t2pw:refused", {"field": it.get("field"), "reason": it.get("reason")},
                              text=json.dumps(it.get("detail"), sort_keys=True, ensure_ascii=False)))
        return out

    @staticmethod
    def qualifier(ids: _Ids, idtype: str, i: str) -> str:
        return "bqbiol:isRelatedTo" if (idtype, i) in ids.related else IDTYPES[idtype][2]

    def confirmed_is(self, e: _Ent) -> List[str]:
        """identifiers.org URIs of the ids this entity is (bqbiol:is): the confirmed ones only."""
        if e.obj is None or e.kind not in ("compound", "protein"):
            return []
        ids = self.ids_of(e)
        return ["https://identifiers.org/%s/%s" % (IDTYPES[t][0], i) for t, i, _ in ids.valid if self.qualifier(ids, t, i) == "bqbiol:is"]

    def annotation(self, metaid: str, ids: Optional[_Ids], extra: List[El], more_rdf: Optional[List[Tuple[str, str]]] = None) -> Optional[El]:
        rdf_items: List[Tuple[str, str]] = list(more_rdf or [])
        t2: List[El] = []
        if ids is not None:
            for t, i, pv in ids.valid:
                q = self.qualifier(ids, t, i)
                rdf_items.append((q, "https://identifiers.org/%s/%s" % (IDTYPES[t][0], i)))
                t2.append(El("t2pw:id", dict(pv, qualifier=q, db=t, id=i)))
            for t, i, pv in ids.invalid:
                t2.append(El("t2pw:id", dict(pv, db=t, id=i, valid="false", usage="not written as an identifier")))
            for f, v, pv in ids.inferred:
                t2.append(El("t2pw:inferred", dict(pv, field=f, usage="not an identifier"), text=json.dumps(v, ensure_ascii=False)))
        kids: List[El] = []
        if rdf_items:
            quals: Dict[str, List[str]] = {}
            for q, u in rdf_items:
                if u not in quals.setdefault(q, []):
                    quals[q].append(u)
            desc = El("rdf:Description", {"rdf:about": "#" + metaid},
                      [El(q, kids=[El("rdf:Bag", kids=[El("rdf:li", {"rdf:resource": u}) for u in us])]) for q, us in quals.items()])
            kids.append(El("rdf:RDF", {"xmlns:rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
                                      "xmlns:bqbiol": "http://biomodels.net/biology-qualifiers/",
                                      "xmlns:bqmodel": "http://biomodels.net/model-qualifiers/"}, [desc]))
        if t2 or extra:  # SBML allows one top-level element per namespace inside an annotation
            kids.append(El("t2pw:info", kids=t2 + extra))
        return El("annotation", kids=kids) if kids else None

    # compartments / species / reactions -----------------------------------------------------------------------
    def compartment_el(self, k: Optional[str]) -> El:
        if k is None:
            return El("compartment", {"id": UNSPEC_ID, "metaid": "m_" + UNSPEC_ID, "name": NOT_STATED_NAME, "constant": True,
                                      "spatialDimensions": 3},  # a pseudo-compartment is not a place: no SBO term
                      [notes(["The paper did not state a location for the steps placed here, no place is shared by their participants, "
                              "and the pathway states no default place."])])
        c = self.comps[k]
        los = c["objs"]
        paras = ["Location name as written in the paper: %s." % c["name"]]
        if c["also"]:
            paras.append("Also written in the source as: %s. These spellings name the same place and are one compartment here." % "; ".join(c["also"]))
        for ev in dict.fromkeys(_str(lo.evidence) for lo in los if _str(lo.evidence)):
            paras.append('Evidence: "%s"' % ev)
        ctx = sorted({"%s%s%s" % (_str(s.species) or "", (", cell type " + _str(s.cell_type)) if _str(s.cell_type) else "",
                                  (", tissue " + _str(s.tissue)) if _str(s.tissue) else "")
                      for n, s in self.state_ctx.items() if self.ck(self.sloc.get(n) or "") == k and (_str(s.species) or _str(s.cell_type) or _str(s.tissue))})
        if ctx:
            paras.append("Context stated for this location: " + "; ".join(ctx) + ".")
        ids, extra, more = _Ids(), [], []
        pl = next((self.place_of[x] for x in c["members"] if x in self.place_of), None)
        if pl is not None and (pl.level in ("tissue", "cell_type") or pl.cell_type):  # VIS-37: the place the states name, tissue > cell type > subcellular location
            paras.append("Place: %s." % " > ".join(x for x in ([pl.tissue] if pl.level == "tissue" else [pl.cell_type, pl.sub]) if x))
        for mg in self.reg.merges():  # a term written more than one way is one term here; each spelling is listed
            if pl is not None and mg["kept"] in (pl.tissue, pl.cell_type, pl.sub):
                paras.append("The %s %s is written in the source as %s. These spellings differ only in case, spacing or singular / plural and are one term here." % (
                    mg["kind"], mg["kept"], "; ".join(mg["merged"])))
        up = next((self.parent_of[x] for x in c["members"] if x in self.parent_of), None)
        if up and self.ck(up) != k:  # a parent nothing is in is no compartment (rule 5): its name is still written, without a link
            if self.ck(up) in self.comps:
                more.append(("bqbiol:isPartOf", "#" + "m_" + self.comps[self.ck(up)]["id"]))
            extra.append(El("t2pw:parent", {"label": "inferred", "source": "tissue > cell type > subcellular location of the biological states"}, text=up))
        kinds: set = set()
        for nm in dict.fromkeys(_str(lo.name) for lo in los if _str(lo.name)):  # layer items are filed under the record's own name
            extra += self.layer_elems("location", nm)
        parents: set = set()
        for j, lo in enumerate(los):
            ids = self.ids_for("location", _str(lo.name), lo, ids if j else None)
            if _str(lo.kind) and _str(lo.kind) not in kinds:
                kinds.add(_str(lo.kind))
                extra.append(El("t2pw:kind", _prov_attrs(lo.kind.prov), text=_str(lo.kind)))
            par = _str(lo.parent)
            if par and par not in parents and self.ck(par) != k:
                parents.add(par)
                if self.ck(par) in self.comps:
                    more.append(("bqbiol:isPartOf", "#" + "m_" + self.comps[self.ck(par)]["id"]))
                extra.append(El("t2pw:parent", _prov_attrs(lo.parent.prov), text=par))
        dim = 2 if any(re.search(r"membrane|leaflet", n, re.I) for n in [c["name"]] + c["also"]) else 3
        return El("compartment", {"id": c["id"], "metaid": "m_" + c["id"], "name": c["name"], "constant": True, "sboTerm": "SBO:0000290",
                                  "spatialDimensions": dim},
                  [notes(paras), self.annotation("m_" + c["id"], ids, extra, more)])

    def member_els(self, o: Any) -> Tuple[List[El], List[str]]:
        """(t2pw:member elements, bqbiol:hasPart URIs = the members' confirmed ids) of a complex."""
        els: List[El] = []
        parts: List[str] = []
        for m in o.members or []:
            if m.unknown or not isinstance(m.entity.value, str):
                els.append(El("t2pw:member", {"unknown": True}))
            else:
                me = self.entity(m.entity.value, create=False)
                live = me is not None and me.n in self.live  # a member with no species is named only, never a dangling id
                els.append(El("t2pw:member", {"name": m.entity.value, "entityId": me.eid if live else None}))
                parts += self.confirmed_is(me) if me is not None else []
        return els, parts

    def _no_id(self, e: _Ent) -> bool:
        """OQ-F5: the row says it has no database id. An undeclared name has no row, so no id (a name a declared row lists as a synonym is
        that row's molecule: OQ-50's identity resolves it to that entity, which takes the row's answer)."""
        if e.kind != "undeclared":
            return e.obj is not None and "no_database_id" in e.obj.flags
        return True  # OQ-50: a name a declared row lists as a synonym resolves to that row's entity (identity), so it is not "undeclared" here

    def no_id_el(self, e: _Ent) -> El:
        return El("t2pw:noDatabaseId", text={"compound": "no ChEBI id in the data", "protein": "no UniProt id in the data"}.get(e.kind, "no database id in the data"))

    def species_el(self, s: Dict[str, Any]) -> El:
        e: _Ent = s["ent"]
        o = e.obj
        paras = ["%s: %s (provenance of the name: %s)." % (e.kind.replace("_", " "), e.name, o.name.prov.label if o is not None else "paper")]
        if e.kind == "undeclared":
            paras.append("Named in a process but not declared in the model entities; its type is not stated.")
        if e.db_name:  # OQ-50: the name shown is the paper's own; the database's name is kept here
            paras.append("Database name: %s." % e.db_name)
        pn = e.rec.get("place_note") if e.rec else None
        if pn:  # OQ-50 round 6: a known place this species is not written in; the string of the drawing's tooltip
            paras.append("Known place: %s." % pn)
        if s["lk"] is None:
            paras.append("Location not stated for this species; it sits in the location-not-stated compartment.")
        parts: List[str] = []  # VIS-30 rule 2: confirmed ids of a complex's members (bqbiol:hasPart)
        extra: List[El] = [El("t2pw:entity", {"entityId": e.eid, "kind": e.kind, "label": o.name.prov.label if o is not None else "paper"})]
        if e.db_name:
            extra.append(El("t2pw:databaseName", text=e.db_name))
        da = o.extras.get("db_added") if o is not None else None
        if isinstance(da, dict) and da.get("accession"):  # OQ-40 / D-OQ1: a molecule a database record added to a step; a consumer can filter on it
            paras.append("Added from the database record %s (not stated by the paper): %s." % (da["accession"], da.get("chebi_name") or e.name))
            extra.append(El("t2pw:dbAdded", {"label": "db", "source": da.get("source"), "accession": da["accession"], "chebiId": da.get("chebi_id"),
                                             "chebiName": da.get("chebi_name")}))
        if self._no_id(e):  # OQ-20: kept without an identifier; none is written for it. OQ-F5: says what is missing, nothing more
            extra.append(self.no_id_el(e))
        if pn:
            extra.append(El("t2pw:knownPlace", text=pn))
        for fld in ("gene_name", "synonyms"):
            v = _val(getattr(o, fld, None)) if o is not None else None
            if v:
                v = v if isinstance(v, list) else [v]
                paras.append("%s: %s." % (fld.replace("_", " ").capitalize(), ", ".join(map(str, v))))
                extra += [El("t2pw:" + ("geneName" if fld == "gene_name" else "synonym"), text=str(x)) for x in v]
        if e.kind == "complex":
            members = [m for m in (o.members or [])]
            known = [m for m in members if not m.unknown and isinstance(m.entity.value, str)]
            if not known:
                paras.append("Members of this complex are unknown (the paper did not name them).")
            else:
                paras.append("Members: %s%s." % (", ".join(m.entity.value for m in known),
                                                 "; %d further member(s) unknown" % (len(members) - len(known)) if len(members) > len(known) else ""))
            els, parts = self.member_els(o)
            extra += els
        ids = _Ids()
        if e.kind in ("compound", "protein"):
            ids = self.ids_of(e)
            extra += self.layer_elems(e.kind, e.row_names)
            for fld in ("inchikey", "formula", "smiles"):
                if o is not None and _val(getattr(o, fld, None)) is not None:
                    extra.append(El("t2pw:" + fld, _prov_attrs(getattr(o, fld).prov), text=str(getattr(o, fld).value)))
            if e.kind == "protein":
                if _val(o.inferred_suggestion) is not None:
                    extra.append(El("t2pw:suggestion", dict(_prov_attrs(o.inferred_suggestion.prov), field="uniprot", usage="not an identifier"),
                                    text=json.dumps(o.inferred_suggestion.value, sort_keys=True, ensure_ascii=False)))
                if _str(o.identity_status):
                    extra.append(El("t2pw:identityStatus", text=_str(o.identity_status)))
        mid = "m_" + s["id"]
        return El("species", {"id": s["id"], "metaid": mid, "name": e.name, "compartment": s["cid"], "hasOnlySubstanceUnits": False,
                              "boundaryCondition": False, "constant": False, "sboTerm": S.ENTITY_SBO[e.kind]},
                  [notes(paras), self.annotation(mid, ids, extra, [("bqbiol:hasPart", u) for u in parts])])

    @staticmethod
    def _stated(f: Any) -> bool:
        return f is not None and not f.absent and f.prov.label == "paper"

    @staticmethod
    def _number(v: Any) -> Optional[float]:
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else None

    def _completion(self, rx: Any) -> Optional[Dict[str, Any]]:
        """OQ-40: the reaction's Rhea record, when it has one (``completion.source`` rhea / rhea_generic with an accession)."""
        c = rx.extras.get("completion")
        return c if isinstance(c, dict) and c.get("source") in ("rhea", "rhea_generic") and c.get("rhea_id") else None

    def _coefficients(self, rx: Any) -> Dict[str, Any]:
        """The coefficient sources of one reaction, read once: ``paper`` {folded name: (number, quote)} from the Stage-1
        ``stated_stoichiometry``; ``db`` {(side, slot): participant} from the Rhea record; ``lost`` what could not be attached."""
        paper: Dict[str, Tuple[float, str]] = {}
        ss = rx.stated_stoichiometry
        if self._stated(ss) and isinstance(ss.value, dict):
            for k, v in ss.value.items():
                if isinstance(k, str) and self._number(v) is not None:
                    paper[_lkey(k)] = (self._number(v), ss.prov.quote or "")
        comp = self._completion(rx)
        db = {(p.get("side"), p.get("slot")): p for p in (comp or {}).get("participants") or []
              if isinstance(p, dict) and isinstance(p.get("slot"), int) and self._number(p.get("coefficient")) is not None}
        return {"paper": paper, "db": db, "comp": comp, "used": set(), "lost": []}

    def _coef(self, co: Dict[str, Any], side: str, idx: int, ref: Any, e: _Ent) -> Dict[str, Any]:
        """The coefficient of one participant: the paper's (a number the clean model labels ``paper``, or the Stage-1
        ``stated_stoichiometry`` entry for this name) before the database's (the Rhea participant at this slot). Never a default 1.
        ``db_added``: the participant itself came from the record, not from the paper."""
        out: Dict[str, Any] = {"value": None, "added": False}
        part = co["db"].get((side, idx))
        if part is not None:
            # the slot is trusted only while the entry there is still that molecule (the resolver renames rows, a later stage may reorder)
            was = part.get("name_at_anchoring")
            if isinstance(was, str) and _lkey(was) in self._own_names(e):
                out["db"] = (self._number(part["coefficient"]), part)
                out["added"] = bool(part.get("added"))
            else:
                co["lost"].append("%s slot %d of the Rhea record names %r, the step now has %r there" % (side, idx, was, e.name))
                out["label"] = "unknown"  # it may be a participant the record added: not called the paper's
        if self._stated(ref.stoichiometry) and self._number(ref.stoichiometry.value) is not None:
            out["paper"] = (self._number(ref.stoichiometry.value), ref.stoichiometry.prov.quote or "")
        else:
            key = next((k for k in co["paper"] if k in self._own_names(e)), None)
            if key is not None:
                co["used"].add(key)
                out["paper"] = co["paper"][key]
        if "paper" in out:
            out["value"], out["source"] = out["paper"][0], "paper"
        elif "db" in out:
            out["value"], out["source"] = out["db"][0], "db"
        return out

    def _spref(self, tag: str, sp: Dict[str, Any], coef: Optional[Dict[str, Any]] = None, comp: Optional[Dict[str, Any]] = None,
               label: Optional[str] = None) -> El:
        """A speciesReference. The coefficient attribute is written only for a value the paper stated or a database record gave; the
        annotation names which, and says whether the participant itself was stated by the paper or added from the record."""
        coef = coef or {"value": None, "added": False}
        st = coef.get("value")
        at: Dict[str, Any] = {"state": "stated" if st is not None else "unstated"}
        if st is not None and coef["source"] == "paper":
            at.update(source="paper", label="paper", quote=coef["paper"][1] or None)
            if "db" in coef and coef["db"][0] != st:  # both gave one and they differ: the paper's is written, the database's named
                at["databaseCoefficient"] = coef["db"][0]
        elif st is not None:
            c = comp or {}
            at.update(source="rhea", label="db", accession=c.get("rhea_id"), uri=c.get("rhea_uri"), retrieved=c.get("retrieved"))
        if coef.get("added") and comp:
            at.update(participantLabel="db", participantAccession=comp.get("rhea_id"))
        elif label:
            at["participantLabel"] = label
        self.cnt["speciesReferences"] += 1
        self.cnt["stoichiometryStated"] += st is not None and coef["source"] == "paper"
        self.cnt["stoichiometryFromDatabase"] += st is not None and coef["source"] == "db"
        return El(tag, {"species": sp["id"], "stoichiometry": st, "constant": True}, [El("annotation", kids=[El("t2pw:stoichiometry", at)])])

    def _modifier(self, sp: Dict[str, Any], ref: Any, seen: set, default: str = "modifier", term: Optional[str] = None,
                  label: Any = None, extra: Optional[List[El]] = None) -> Optional[El]:
        """A modifierSpeciesReference. One per (species, SBO term): a species that is a step's catalyst and also its activator is two
        references, never one (the second role is not dropped). It always says where the actor comes from (``t2pw:provenance``: the
        label the payload gave it, with source and accession when a database did) and the role word the payload used."""
        role = (_str(ref.role) if ref is not None else None) or default
        term = term or S.role_sbo(role)
        if (sp["id"], term) in seen:
            return None
        seen.add((sp["id"], term))
        pv = label if label is not None else ref.entity.prov
        info = [El("t2pw:provenance", {"label": pv.label, "source": pv.source, "accession": pv.accession}), El("t2pw:role", text=role)]
        return El("modifierSpeciesReference", {"species": sp["id"], "sboTerm": term},
                  [El("annotation", kids=[El("t2pw:info", kids=info + list(extra or []))])])

    @staticmethod
    def _mark_alternative(m: El, ref: Any, name: str, paras: List[str]) -> None:
        """OQ-41: a catalyst the payload marks as an alternative enzyme of the step (``alternative_group`` of one enzyme class, or ``alternative``
        for one no quote names, kept by the product owner's ruling) is written as the same modifier, named and annotated as an alternative, with
        its basis and the provenance of the row. The drawing says "alternative" on the same line."""
        x = ref.extras if isinstance(ref.extras, dict) else {}
        if not (x.get("alternative") or x.get("alternative_group") is not None):
            return
        to = [str(t) for t in x.get("alternative_to") or []]
        basis = str(x.get("alternative_basis") or "same enzyme class")
        prov = ref.provenance.value if not ref.provenance.absent else None
        m.attrs["name"] = "alternative enzyme: %s" % name
        alt = El("t2pw:alternativeEnzyme", {"basis": basis, "to": ", ".join(to) or None, "group": x.get("alternative_group"),
                                            "provenance": prov, "confidence": ref.confidence.value if not ref.confidence.absent else None})
        # SBML allows ONE annotation per element (libSBML error 10404): the mark goes inside the t2pw:info `_modifier` already wrote
        info = next((i for a in m.kids if a.tag == "annotation" for i in a.kids if i.tag == "t2pw:info"), None)
        if info is not None:
            info.kids.append(alt)
        else:
            m.kids.append(El("annotation", kids=[alt]))
        why = ("no quote of this step names it; it is listed because it is of the same enzyme class" if x.get("alternative")
               else "it is of the same enzyme class" if basis == "same_ec_class" else "a quote says \"or\"")
        paras.append("%s is an alternative enzyme of this step%s: %s (basis %s; provenance of the row: %s)." % (
            name, " to " + ", ".join(to) if to else "", why, basis.replace("_", " "), prov or "not recorded"))

    def _direction(self, rx: Any) -> Tuple[bool, bool]:
        """(reversible value, stated). Only a paper-labelled value counts as stated."""
        from t2pw.vision.drawing_model import _direction as read_direction
        for f in (rx.reversible, rx.direction):
            if self._stated(f):
                v = f.value
                if v is True or (isinstance(v, str) and read_direction(v) == "<>"):  # the one reader of direction words (the drawing's)
                    return True, True
                if v in (False, "irreversible", "->", ">", "forward"):
                    return False, True
        return False, False

    def _place_note(self, sp: Any, state: Optional[str], est: Optional[Tuple[str, str]], what: str = "reaction") -> str:
        """The sentence that says where a step is and how that was decided (OQ-50 rule 3): the same basis the drawing carries."""
        from t2pw.vision import locations as L
        if sp.basis in (L.STATED, L.INFERRED):
            if sp.basis == L.INFERRED and not est:
                return "Location of this %s is inferred, not stated by the paper (%s): %s." % (what, sp.why, sp.name)
            if est:
                return "Location (biological state %s, not stated in the paper record; %s): %s." % (state, est[0], sp.name)
            return "Location (from the paper's biological state %s): %s." % (state, sp.name)
        if sp.basis == L.SHARED:
            return "Location of this %s not stated; every participant is otherwise known to be in %s, so the step is placed there." % (what, sp.name)
        if sp.basis == L.PATHWAY:
            return "Location of this %s not stated; it is placed in %s, the pathway's default place." % (what, sp.name)
        if state:
            return "The step names the biological state %s, which states no place the paper gives; its location is not stated." % state
        return "Location of this %s not stated." % what

    @staticmethod
    def _row_prov(node: Any) -> Prov:
        """paper / inferred / unknown of a payload row (a link, a transport) by the clean model's own reading of its provenance."""
        return Prov(label=entity_label(node.to_raw()))

    def _regulation_info(self, j: int, ix: Any, target: _Ent, link: str, role: str) -> List[El]:
        return [El("t2pw:regulation", {"interaction": "i_%d" % (j + 1), "target": target.name, "kind": _str(ix.kind), "sign": _str(ix.sign),
                                       "relationship": _str(ix.relationship), "linkLabel": link, "targetRoleLabel": role,
                                       "note": "written on this reaction because the target catalyses it; the link itself stays in t2pw:interactions. "
                                               "Its provenance is the weaker of the link and of the target's role in this step."})]

    def _regulator_mods(self, targets: List[Tuple[_Ent, str]], step: str, seen: set) -> Tuple[List[El], List[Tuple[Dict[str, Any], str]]]:
        """The modifiers a step gets from signed links onto its catalysts: ``targets`` is [(entity, strongest label of that
        entity's role in this step, True when every statement of it in this step is an explicit ``inferred``)]. A step where the enzyme is only
        inferred gets no modifier (the link is drawn, so the regulator's species still exists). A regulator on a step needs two premises, the
        link and the target's role in it, so its label is the weaker of the two (paper only when both are paper; a role can only contribute
        paper or unknown here, an inferred one is skipped). One regulator reached through several targets or links is one modifier with the
        strongest label any of them gives. Returns the elements and the (species, role word) pairs for the layout."""
        best: Dict[Tuple[str, str], list] = {}
        for e, role_lbl, inferred in targets:
            for j, ix, es, word in self.regulators.get(e.n, []):
                s = self.sp(es, self._lk(self.ix[j]["pa"]))  # OQ-50: where the drawing draws the link's source end
                if inferred:  # OQ-70b: the paper does not put this enzyme on this step, so it does not put the regulator there either: no modifier here
                    self.ix_skipped.setdefault(j, [])
                    if step not in self.ix_skipped[j]:
                        self.ix_skipped[j].append(step)
                    continue
                link = self._row_prov(ix).label
                lbl = _weaker(link, role_lbl)
                self.ix_rx.setdefault(j, [])
                if step not in self.ix_rx[j]:
                    self.ix_rx[j].append(step)
                key = (s["id"], S.role_sbo(word))
                if key not in best or _RANK.get(lbl, 0) > _RANK.get(best[key][2], 0):
                    best[key] = [s, word, lbl, j, ix, e, link, role_lbl]
        mods, rec = [], []
        for s, word, lbl, j, ix, e, link, role_lbl in best.values():
            m = self._modifier(s, None, seen, word, label=Prov(label=lbl), extra=self._regulation_info(j, ix, e, link, role_lbl))
            if m is not None:
                mods.append(m)
                rec.append((s, word))
        return mods, rec

    def _completion_els(self, rx: Any, co: Dict[str, Any]) -> List[El]:
        """What the database says about this step (OQ-40): the Rhea record it was completed from, or that nothing completed it."""
        out: List[El] = []
        c = rx.extras.get("completion")
        if isinstance(c, dict) and self._completion(rx):
            out.append(El("t2pw:completion", {"source": c.get("source"), "label": "db", "accession": c.get("rhea_id"), "uri": c.get("rhea_uri"),
                                              "ec": c.get("ec"), "orientation": c.get("orientation"), "via": c.get("via"), "chosenBy": c.get("chosen_by"),
                                              "enzymeBasis": c.get("enzyme_basis"), "balance": c.get("balance"), "retrieved": c.get("retrieved")},
                          [El("t2pw:equation", text=c.get("equation") or "")]))
        elif isinstance(c, dict):
            out.append(El("t2pw:completion", {"source": "none", "reason": c.get("reason"),
                                              "note": "no database record completes this step: it has the participants the paper states and no coefficient from a record"},
                          [El("t2pw:detail", text=str(c.get("detail")))] if c.get("detail") else []))
        out += [El("t2pw:stoichiometryNote", text=x) for x in co["lost"]]
        out += [El("t2pw:stoichiometryNote", text="the paper states a coefficient for %r, which is no participant of this step; not written" % k)
                for k in co["paper"] if k not in co["used"]]
        return out

    def _ref_of(self, e: _Ent, refs: Any, role: str) -> Any:
        """The row of a step's list of actors (its transporters) that the resolved entity ``e`` is: it carries the actor's provenance label."""
        for r in refs or []:
            v = r.entity.value
            rc = self.res.ents.resolve(v, role, "", make=False) if isinstance(v, str) and v.strip() else None
            if rc is not None and self.by_rec.get(rc["key"]) is e:
                return r
        return None

    def reaction_el(self, i: int, rx: Any) -> El:
        rid = "r_%d" % i
        st = self.rx[i - 1]
        sp = st["place"]  # OQ-50: one place for the whole step (rule 3); the same the drawing reads
        lk = self._lk(sp)
        paras: List[str] = []
        if _str(rx.evidence):
            paras.append('Evidence: "%s"' % _str(rx.evidence))
        est = _estimate(rx)
        paras.append(self._place_note(sp, _str(rx.state), est))
        kids: List[El] = []
        parts = {}
        rec: Dict[str, list] = {"reactants": [], "products": [], "mods": []}
        co = self._coefficients(rx)  # OQ-70: where a coefficient can come from (the paper's stated_stoichiometry, the Rhea record)
        for tag, key in (("listOfReactants", "reactants"), ("listOfProducts", "products")):
            els = []
            side = "input" if tag == "listOfReactants" else "output"
            for (ref, e), idx in zip(st[key], st["slots"][key]):  # idx = the entry's position in the payload's inputs / outputs: the record's `slot`
                s = self.sp(e, lk)
                coef = self._coef(co, side, idx, ref, e)
                els.append(self._spref("speciesReference", s, coef, co["comp"], coef.get("label") or ref.entity.prov.label))
                rec[key].append(s)
            parts[tag] = els
        paras += st["notes"]
        self.rxrec[rid] = rec
        mods, seen, cats, cat_lbl, cat_inf = [], set(), [], {}, {}
        for ref, e, dflt in st["mods"]:
            if _str(ref.evidence) and ref.evidence.value != _str(rx.evidence):
                paras.append('Evidence for %s: "%s"' % (e.name, _str(ref.evidence)))
            s = self.sp(e, lk)
            m = self._modifier(s, ref, seen, dflt)
            if S.role_sbo(_str(ref.role) or dflt) == "SBO:0000013":
                if e not in cats:
                    cats.append(e)
                cat_lbl[e.n] = _stronger(cat_lbl.get(e.n), ref.entity.prov.label)
                cat_inf[e.n] = cat_inf.get(e.n, True) and _str(ref.provenance) == "inferred"  # the word the drawing marks (drawing_model._prov), not the lineage reading
            if m is not None:
                self._mark_alternative(m, ref, e.name, paras)
                mods.append(m)
                rec["mods"].append((s, dflt))
        # OQ-70 item 4: a regulator of an enzyme is a modifier on each reaction the paper states the enzyme to catalyse (OQ-70b: not where it is only inferred)
        rm, rr = self._regulator_mods([(e, cat_lbl[e.n], cat_inf[e.n]) for e in cats], rid, seen)
        mods += rm
        rec["mods"] += rr
        rev, rev_stated = self._direction(rx)
        # OQ-72: the direction the drawing shows (one reading, vision.drawing_model.drawn_direction), so that a step drawn "<>" (inferred
        # `reversible`, or `direction: both`) does not say reversible="false" in the SBML.
        from t2pw.vision.drawing_model import direction_stated, drawn_direction
        dir_raw = _val(rx.direction) if not rx.direction.absent else rx.extras.get("direction")
        rev_raw = None if rx.reversible.absent else rx.reversible.value
        quote = _str(rx.reversible_evidence) or ("paper" if self._stated(rx.reversible) or self._stated(rx.direction) else "")  # a paper-labelled field has its quote
        dd = drawn_direction(dir_raw, rev_raw, self._stated(rx.reversible))  # paper-labelled = it has its quote
        if dd == "<>":  # the arrow is two-way: reversible="true"; stated only beside its quote, the test the drawing's legend and tooltip use
            rev, rev_stated = True, direction_stated(dir_raw, rev_raw, quote)
        elif rev:
            rev, rev_stated = False, False
        rec["dir"] = dd  # the layout's Render section reads it: the heads of the step's lines follow it
        self.cnt["reactions"] += 1
        self.cnt["directionStated"] += rev_stated
        spon = "true" if self._stated(rx.spontaneous) and rx.spontaneous.value is True else "false" if self._stated(rx.spontaneous) and rx.spontaneous.value is False else "unstated"
        mid = "m_" + rid
        ids = self.ids_for("reaction", _str(rx.name), rx)
        cp = self._completion(rx)
        if cp:  # OQ-72: the Rhea record the step was completed from (OQ-40 keeps it in extras.completion) is the reaction's own database id
            ids.add("rhea", cp["rhea_id"], {"label": "db", "source": "rhea", "accession": cp["rhea_id"], "retrieved": cp.get("retrieved")}, "completion.rhea_id")
        extra = [El("t2pw:directionStated", text="true" if rev_stated else "false"), El("t2pw:spontaneous", text=spon),
                 El("t2pw:provenance", {"label": rx.name.prov.label if not rx.name.absent else "unknown"}),
                 El("t2pw:placeBasis", {"basis": sp.basis}, text=sp.why)]
        if rev and not rev_stated:
            extra.append(El("t2pw:reversibleNote", text="reversible=true follows the two-way arrow the drawing shows; the payload gives it without a paper quote, so it is not a paper-stated direction"))
        elif dd == "<" and quote:  # a backward step with its quote: the direction is stated (t2pw:direction), the flag has no value for "backward"
            extra.append(El("t2pw:reversibleNote", text='reversible=false: the payload gives this step backward (t2pw:direction value "<"), which the SBML flag has no value for; the quote that came with it is in t2pw:directionEvidence'))
            if _str(rx.reversible_evidence):
                extra.append(El("t2pw:directionEvidence", {"label": "paper"}, text=_str(rx.reversible_evidence)))
        elif not rev_stated:
            extra.append(El("t2pw:reversibleNote", text="reversible=false is the required SBML placeholder; the paper did not state a direction"))
        elif _str(rx.reversible_evidence):
            extra.append(El("t2pw:directionEvidence", {"label": "paper"}, text=_str(rx.reversible_evidence)))
        if dd != ">" or rev_stated or dir_raw is not None or not rx.reversible.absent:  # the direction the drawing's arrowheads show (OQ-72)
            own = rx.direction if not rx.direction.absent else None  # a "<" is the direction field's own value, never the quote of `reversible`
            lbl = "paper" if rev_stated and dd != "<" else own.prov.label if own is not None else "inferred"
            extra.append(El("t2pw:direction", {"value": dd, "label": lbl, "drawn": DIRECTION_DRAWN[dd]}, text=DIRECTION_TEXT[dd]))
        if est:
            extra.append(El("t2pw:compartmentSource", {"source": est[0]}, text=est[1]))
        extra += self._completion_els(rx, co)
        if _val(rx.step_index) is not None:
            extra.append(El("t2pw:stepIndex", _prov_attrs(rx.step_index.prov), text=str(rx.step_index.value)))
        extra += self.layer_elems("reaction", _str(rx.name))
        return El("reaction", {"id": rid, "metaid": mid, "name": _str(rx.name), "reversible": rev, "sboTerm": "SBO:0000176"},
                  [notes(paras), self.annotation(mid, ids, extra),
                   El("listOfReactants", kids=parts["listOfReactants"]) if parts["listOfReactants"] else None,
                   El("listOfProducts", kids=parts["listOfProducts"]) if parts["listOfProducts"] else None,
                   El("listOfModifiers", kids=mods) if mods else None])

    def _regulated_by(self, e: _Ent, ref: Any, tid: str) -> List[El]:
        """OQ-71: the signed links whose target is this transporter, as `t2pw:regulatedBy` beside `t2pw:transporter` in the transporter
        reference's annotation: regulator, sign, role word, provenance (the weaker of the link and the transporter's role in this transport,
        as for a reaction modifier). An annotation only, never a modifier (see transport_el)."""
        out = []
        for j, ix, es, word in self.regulators.get(e.n, []):
            link, role = self._row_prov(ix).label, ref.entity.prov.label if ref is not None else "unknown"
            self.ix_tx.setdefault(j, [])
            if tid not in self.ix_tx[j]:
                self.ix_tx[j].append(tid)
            out.append(El("t2pw:regulatedBy", {"interaction": "i_%d" % (j + 1), "regulator": es.name, "regulatorEntity": es.eid, "role": word,
                                               "kind": _str(ix.kind), "sign": _str(ix.sign), "relationship": _str(ix.relationship),
                                               "label": _weaker(link, role), "linkLabel": link, "targetRoleLabel": role,
                                               "note": "the link's target is this transporter: written as an annotation, not as a modifier "
                                                       "(the drawing draws the link entity to entity and the SBGN export has no arc on a transport)"}))
        return out

    def transport_els(self, i: int, t: Any) -> List[El]:
        """One reaction per cargo of the transport row (the first keeps the id ``t_<i>``)."""
        st = self.tr[i - 1]
        if st is None:  # no cargo, or a side the drawing withholds: listed in the omissions
            return []
        cargos = [(st["cargo"], st["from"], st["to"])] + [(c["cargo"], c["from"], c["to"]) for c in st["more"]]
        return [self.transport_el(i, t, k, *c) for k, c in enumerate(cargos)]

    def transport_el(self, i: int, t: Any, k: int, cargo: Any, fr: Any, to: Any) -> El:
        st = self.tr[i - 1]
        name = _str(t.name)
        paras = []
        if _str(t.evidence):
            paras.append('Evidence: "%s"' % _str(t.evidence))
        for side, sp in (("from", fr), ("to", to)):
            if sp.place is None:
                paras.append("The place the cargo %s is not stated; the cargo is written in the location-not-stated compartment on that side." % (
                    "leaves" if side == "from" else "arrives in"))
        paras.append("Mechanism: %s." % _str(t.mechanism) if _str(t.mechanism) else "")
        est = _estimate(t)
        if est:
            paras.append("Sides not stated in the paper record (%s): %s" % (est[0], est[1]))
        paras += st["notes"]
        ref_src, ref_dst = self.sp(cargo, self._lk(fr)), self.sp(cargo, self._lk(to))
        mods, seen, tmods, tbasis = [], set(), [], []
        tid = "t_%d" % i if k == 0 else "t_%d_%d" % (i, k + 1)
        mid = "m_" + tid
        for x, e in st["transporters"]:
            s = self.sp(e, self._lk(x["place"]))
            ref = self._ref_of(e, t.transporters, "transporter")
            # OQ-70: never the catalyst term. The role is SBO:0000019 plus `t2pw:transporter` (see sbo.MODIFIER for why not SBO:0000284)
            m = self._modifier(s, ref, seen, "transporter", term=S.MODIFIER, label=None if ref is not None else Prov(label="unknown"),
                               extra=[El("t2pw:transporter")] + self._regulated_by(e, ref, tid))
            if m is not None:
                mods.append(m)
                tmods.append((s, "transporter"))
                tbasis.append((e, x["place"]))
        # No regulator is a MODIFIER on a transport: the drawing draws a link to a transporter entity to entity and the SBGN export carries no
        # regulatory arc on a transport, so one here would be SBML-only content (cross_format: sbgn_regulatory_arc_missing). OQ-71: the link
        # is an annotation on the transporter's reference (`t2pw:regulatedBy`, see _regulated_by); it also stays in t2pw:interactions.
        self.rxrec[tid] = {"reactants": [ref_src], "products": [ref_dst], "mods": tmods}
        self.cnt["reactions"] += 1  # a transport's direction is never stated (placeholder), so directionStated is not raised
        label = t.name.prov.label if not t.name.absent else "unknown"
        inferred = []
        if label == "inferred":  # OQ-42 (not merged yet): a transport the pipeline added, not one the paper states
            why = next((t.extras[k].strip() for k in ("inferred_basis", "basis") if isinstance(t.extras.get(k), str) and t.extras[k].strip()), None)
            inferred = [El("t2pw:inferredTransport", {"label": "inferred"}, text=why or "inferred by the pipeline; the payload records no basis for it"),
                        El("t2pw:note", text="not stated in the paper")]
        return El("reaction", {"id": tid, "metaid": mid, "name": name, "reversible": False, "sboTerm": "SBO:0000655"},
                  [notes(paras),
                   self.annotation(mid, None, [El("t2pw:directionStated", text="false"), El("t2pw:spontaneous", text="unstated"),
                                               El("t2pw:reversibleNote", text="reversible=false is the required SBML placeholder; the paper did not state a direction"),
                                               El("t2pw:provenance", {"label": label}),
                                               *inferred,
                                               El("t2pw:placeBasis", {"side": "from", "basis": fr.basis}, text=fr.why),
                                               El("t2pw:placeBasis", {"side": "to", "basis": to.basis}, text=to.why),
                                               *[El("t2pw:placeBasis", {"side": "transporter", "entity": e.name, "basis": pl.basis}, text=pl.why) for e, pl in tbasis],
                                               *([El("t2pw:compartmentSource", {"source": est[0]}, text=est[1])] if est else [])]),
                   El("listOfReactants", kids=[self._spref("speciesReference", ref_src, None, None, None)]),
                   El("listOfProducts", kids=[self._spref("speciesReference", ref_dst, None, None, None)]),
                   El("listOfModifiers", kids=mods) if mods else None])

    def interaction_el(self, j: int, ix: Any) -> El:
        kind = _str(ix.kind) or "other_unsigned"
        sign = _str(ix.sign) or "unsigned"
        sbo = S.KIND_SBO.get(kind, S.GENERIC_INTERACTION)
        if sign == "unsigned" and kind in ("activation", "inhibition"):
            sbo = S.GENERIC_INTERACTION
        s, t = _str(ix.source), _str(ix.target)
        st = self.ix[j] if j < len(self.ix) else None  # the entities and places the drawing draws the two ends in
        es = st["a"] if st else self.entity(s, create=False, role="interaction")
        et = st["b"] if st else self.entity(t, create=False, role="interaction")
        kids = []
        q = _str(ix.evidence)
        note = " ".join(x for x in ((("Relationship as written: %s." % ix.relationship.value) if _val(ix.relationship) is not None else ""),
                                    ('Evidence: "%s"' % q) if q else "") if x)
        if note:
            kids.append(El("t2pw:note", text=note))
        live = lambda x: x is not None and x.n in self.live  # noqa: E731  an entity with no species is named only
        sa = self.species.get((es.n, self.canon.get(self._lk(st["pa"]), self._lk(st["pa"])))) if st else None
        sb = self.species.get((et.n, self.canon.get(self._lk(st["pb"]), self._lk(st["pb"])))) if st else None
        rxs = self.ix_rx.get(j, [])
        # OQ-70 item 4: a signed link whose target catalyses a written reaction is also a modifier on each such reaction where the catalyst is stated (never on a transport);
        # any other link (no sign, an operon or gene target that no reaction uses) is written here only, and no species is made for it
        skipped = [x for x in self.ix_skipped.get(j, []) if x not in rxs]  # steps where it was not written because the target is only an inferred catalyst
        why = None if rxs else ("the link has no sign (neither activation nor inhibition)" if sign == "unsigned" or kind not in ("activation", "inhibition")
                                else "an end is not a declared entity" if es is None or et is None
                                else "the link joins an entity to itself: it regulates no other participant" if es is et
                                else NOT_STATED_ON if skipped
                                else "the target is the transporter of a transport and of no reaction: a regulator is written on reactions, not on transports "
                                     "(the drawing and the SBGN export carry none there)" if any(x is et for tt in self.tr if tt for _, x in tt["transporters"])
                                else "the target is the catalyst of no written reaction")
        return El("t2pw:interaction", {"id": "i_%d" % (j + 1), "source": es.eid if live(es) else None, "target": et.eid if live(et) else None,
                                        "sourceName": s, "targetName": t,
                                        "sourceSpecies": sa["id"] if sa else None, "targetSpecies": sb["id"] if sb else None,
                                        "kind": kind, "sign": sign, "sbo": sbo, "relationship": _str(ix.relationship),
                                        "label": ix.kind.prov.label if not ix.kind.absent else "inferred",
                                        "provenance": self._row_prov(ix).label,
                                        "modifierOn": " ".join(rxs) if rxs else None, "annotationOnlyBecause": why,
                                        "regulatesTransporterOn": " ".join(self.ix_tx[j]) if self.ix_tx.get(j) else None,
                                        "notOn": " ".join(skipped) if skipped else None, "notOnBecause": NOT_STATED_ON if skipped else None,
                                        "undeclaredEndpoint": True if (es is None or et is None) else None},
                  kids + ([El("t2pw:placeBasis", {"side": "source", "basis": st["pa"].basis}, text=st["pa"].why),
                           El("t2pw:placeBasis", {"side": "target", "basis": st["pb"].basis}, text=st["pb"].why)] if st else []))

    # document -------------------------------------------------------------------------------------------------
    def build(self, layout: Optional[Dict[str, Any]] = None) -> El:
        m, pw = self.m, self.m.pathway
        # a step the paper calls possible / unclear is drawn dashed in the T2PW drawing; this file has no way to say "possible", so it is
        # left out and listed under t2pw:omissions
        for rx in m.reactions or []:
            if rx.extras.get("certainty") == "possible":
                self.omissions.append({"kind": "reaction", "name": _str(rx.name), "source": "sbml_export",
                                       "reason": "possible step: the paper calls it unclear; drawn dashed in the T2PW drawing"})
        reactions = [self.reaction_el(i, rx) for i, rx in enumerate(m.reactions or [], 1) if rx.extras.get("certainty") != "possible"]
        transports = [x for i, t in enumerate(m.transports or [], 1) for x in self.transport_els(i, t)]
        for st in self.ix:  # OQ-50: an entity a regulation link ends on is drawn in its place, so it is a species there
            if st:
                self.sp(st["a"], self._lk(st["pa"]))
                self.sp(st["b"], self._lk(st["pb"]))
        # VIS-30 rule 3: only a species some reaction or transport uses is declared. The rest are listed, not dropped.
        self.live = {k[0] for k in self.species}
        unused: List[El] = []
        for e in self.ents:
            if e.kind == "undeclared":
                continue
            placed = self.placed(e)
            gone = [lk for lk in placed if (e.n, lk) not in self.species]
            if not placed and e.n not in self.live:
                gone = [None]  # never placed and never used
            if not gone:
                continue
            ids = self.ids_of(e) if e.kind in ("compound", "protein") else _Ids()
            unused.append(El("t2pw:entity", {"name": e.name, "kind": e.kind, "entityId": e.eid, "hasSpecies": e.n in self.live,
                                             "unusedIn": "; ".join((self.comps[lk]["name"] if lk in self.comps else self.pname.get(lk, lk)) if lk else NOT_STATED_NAME for lk in gone)},
                             [El("t2pw:id", dict(pv, qualifier=self.qualifier(ids, t, i), db=t, id=i)) for t, i, pv in ids.valid]
                             + [El("t2pw:id", dict(pv, db=t, id=i, valid="false", usage="not written as an identifier")) for t, i, pv in ids.invalid]
                             + ([self.no_id_el(e)] if self._no_id(e) else [])  # OQ-12b review S3: an unused entity says it has no id too
                             + (self.member_els(e.obj)[0] if e.kind == "complex" else [])))  # membership of a dropped complex stays
        sps = sorted(self.species.values(), key=lambda s: (s["ent"].n, s["cid"]))
        used_unspec = any(s["lk"] is None for s in sps)
        comp_els = [self.compartment_el(k) for k in sorted(self.comps)]
        if used_unspec:  # a compartment is written only when a species is in it (OQ-50 rule 5)
            comp_els.append(self.compartment_el(None))
        sp_els = [self.species_el(s) for s in sps]

        # model-level
        pm, pmc, doi = _str(pw.pmid), _str(pw.pmcid), _str(pw.doi)
        title = _str(pw.title)
        rdf: List[Tuple[str, str]] = []
        if pm and pw.pmid.prov.label in ("paper", "db") and re.fullmatch(r"\d+", pm.strip()):  # a guessed pmid stays in t2pw:meta
            rdf.append(("bqmodel:isDescribedBy", "https://identifiers.org/pubmed/" + pm.strip()))
        if pmc and re.fullmatch(r"PMC\d+", pmc.strip()):
            rdf.append(("bqmodel:isDescribedBy", "https://identifiers.org/pmc/" + pmc.strip()))
        if doi and re.fullmatch(r"10\.\d{4,9}/\S+", doi.strip()):
            rdf.append(("bqmodel:isDescribedBy", "https://identifiers.org/doi/" + doi.strip()))
        tax = _str(pw.taxon_id) or (str(pw.taxon_id.value) if _val(pw.taxon_id) is not None else None)
        if tax and re.fullmatch(r"\d+", tax):
            rdf.append(("bqbiol:hasTaxon", "https://identifiers.org/taxonomy/" + tax))
        meta = []
        for k, f in (("title", pw.title), ("shortName", pw.short_name), ("pmid", pw.pmid), ("pmcid", pw.pmcid), ("doi", pw.doi),
                     ("authors", pw.authors), ("year", pw.year), ("organism", pw.organism), ("taxonId", pw.taxon_id),
                     ("pathwayClass", pw.pathway_class), ("tool", pw.tool), ("toolVersion", pw.tool_version),
                     ("runDate", pw.run_date), ("mode", pw.mode)):
            if _val(f) is not None:
                v = f.value
                meta.append(El("t2pw:meta", dict(_prov_attrs(f.prov), key=k), text="; ".join(map(str, v)) if isinstance(v, list) else str(v)))
        lic = [x.value for x in pw.licences if isinstance(x.value, str)]
        omis = [El("t2pw:omission", {"kind": r.kind, "name": r.name, "reason": r.reason, "source": r.source}) for r in m.removed]
        omis += [El("t2pw:omission", {k: o.get(k) for k in ("kind", "name", "reason", "source")}) for o in self.omissions]
        omis += [El("t2pw:omission", {"kind": "reference", "name": n, "source": "sbml_export",
                                      "reason": "PathBank Unknown placeholder referenced %d time(s) as participant, catalyst, transporter or endpoint; not written" % c})
                 for n, c in sorted(self.sentinel_refs.items())]
        omis += [El("t2pw:omission", {"kind": r.get("kind"), "name": r.get("entity"), "reason": "database value refused: %s (%s)" % (r.get("reason"), r.get("field")),
                                      "source": "db_layer"}) for r in self.layer["refused"]]
        ixs = [self.interaction_el(j, ix) for j, ix in enumerate(m.interactions or [])]
        extra = meta + [El("t2pw:licence", text=x) for x in lic]
        extra.append(El("t2pw:statedCounts", dict(self.cnt)))
        extra.append(El("t2pw:omissions", {"count": len(omis)}, omis))
        extra.append(El("t2pw:interactions", {"count": len(ixs), "note": "SBML core has no interaction object; a signed link whose target catalyses "
                                                                          "a written reaction is also a modifier on each such reaction where the paper states that catalyst (modifierOn; notOn lists the reactions where the catalyst is only inferred), never on a transport; these are not reactions"}, ixs))
        mnp = [x for x in m.extras["top"].get("mentioned_not_placed") or [] if isinstance(x, dict) and isinstance(x.get("name"), str)]
        if mnp:  # the paper names them and assigns them to no step: listed here, never written as species
            extra.append(El("t2pw:mentionedNotPlaced", {"count": len(mnp), "note": "named by the paper, assigned to no step; not written as species"},
                            [El("t2pw:mentioned", {"name": x["name"], "kind": x.get("entity_type"), "role": x.get("role"), "reason": x.get("reason"),
                                                   "source": x.get("source"), "evidenceNote": x.get("evidence_note")},
                                [El("t2pw:evidence", text=x["evidence"])] if isinstance(x.get("evidence"), str) and x["evidence"].strip() else [])
                             for x in mnp]))
        if unused:
            extra.append(El("t2pw:unusedEntities", {"count": len(unused), "note": "entities no reaction or transport uses as a species; not declared as SBML species" + (" (or used only by a possible step listed under t2pw:omissions)" if any(o.get("kind") == "reaction" for o in self.omissions) else "")}, unused))
        mid = "m_model"
        pcs = [
            "Exported from the T2PW clean model. Values the paper did not state are omitted or marked unstated, never filled with defaults.",
            "No initial amount or concentration is given: the paper states none.",
            "Units: substance and extent in mole, time in second, volume in litre, area in square metre are declared so the model is unit-consistent; no compartment size or amount is stated.",
            ("%d entities are listed under t2pw:unusedEntities in the model annotation, not declared as species: the paper names them but no reaction or transport uses them (or, if hasSpecies is true, not in the listed compartments)." % len(unused)) if unused else "",
            "Reaction direction: reversible=\"false\" is the SBML-required placeholder unless t2pw:directionStated is true, or the payload gives an unquoted two-way direction the drawing shows (then reversible=\"true\", directionStated=false and a reversibleNote says so).",
            "Direction stated for %d of %d reactions and transports; stoichiometry stated for %d of %d participant references, taken from a database record for %d more. Unstated stoichiometry is omitted (legal in SBML L3V2); unstated direction is written as the required placeholder reversible=\"false\" and flagged t2pw:directionStated=false." % (
                self.cnt["directionStated"], self.cnt["reactions"], self.cnt["stoichiometryStated"], self.cnt["speciesReferences"],
                self.cnt["stoichiometryFromDatabase"]),
            "A coefficient or a molecule that a database record gave is labelled db with the record's accession (t2pw:stoichiometry, t2pw:dbAdded); the rest is the paper's or unstated.",
            "Interactions are listed in the t2pw annotation of this model because SBML core has no interaction object; a signed link whose target catalyses a written reaction is also written as an inhibitor or stimulator modifier on each such reaction where the paper states that catalyst (never where it is only inferred, never on a transport).",
        ]
        pcs += ["Database attribution: " + x for x in lic] or ["No database attribution lines are recorded in the model."]
        model_name = title or pmc
        sq_metre = El("unitDefinition", {"id": "u_metre2", "name": "square metre"},
                      [El("listOfUnits", kids=[El("unit", {"kind": "metre", "exponent": 2, "scale": 0, "multiplier": 1})])])
        model = El("model", {"id": "t2pw_" + (slug(pmc) if pmc else "model"), "metaid": mid, "name": model_name,
                             "substanceUnits": "mole", "timeUnits": "second", "volumeUnits": "litre", "areaUnits": "u_metre2",
                             "extentUnits": "mole"},
                   [notes(pcs), self.annotation(mid, None, extra, rdf),
                    El("listOfUnitDefinitions", kids=[sq_metre]),
                    El("listOfCompartments", kids=comp_els), El("listOfSpecies", kids=sp_els) if sp_els else None,
                    El("listOfReactions", kids=reactions + transports) if reactions or transports else None])
        attrs: Dict[str, Any] = {"xmlns": SBML_NS, "xmlns:t2pw": T2PW_NS, "level": 3, "version": 2}
        if layout is not None:  # VIS-37 phase 2: Layout + Render, optional packages; everything they add is one block at the end of the model
            from .sbml_layout import LAYOUT_NS, RENDER_NS, layout_el
            model.add(layout_el(self, layout))
            attrs = {"xmlns": SBML_NS, "xmlns:t2pw": T2PW_NS, "xmlns:layout": LAYOUT_NS, "xmlns:render": RENDER_NS, "level": 3, "version": 2,
                     "layout:required": False, "render:required": False}
        return El("sbml", attrs, [model])


def sbml_text(model: CleanModel, layout: Optional[Dict[str, Any]] = None) -> str:
    """``layout``: the drawing's geometry (``vision.diagram.drawing_geometry``). Without it the bytes are exactly what they were."""
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + _Exporter(model).build(layout).render()


def write_sbml(model: CleanModel, path: str) -> str:
    text = sbml_text(model)
    with open(path, "wb") as fh:
        fh.write(text.encode("utf-8"))
    return path


def sbml_for_run(run_dir: str) -> str:
    """Exporters never look anything up (D-003): call ``fill_model`` on the model first if wanted."""
    from ..builder import build_from_run
    return sbml_text(build_from_run(run_dir))
