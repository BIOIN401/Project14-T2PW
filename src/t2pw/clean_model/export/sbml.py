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

SBML_NS = "http://www.sbml.org/sbml/level3/version2/core"
T2PW_NS = "urn:t2pw:clean-model:1"
XHTML_NS = "http://www.w3.org/1999/xhtml"
UNSPEC_ID = "c_unspecified_location"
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

# OQ-72: SBML has one reversible flag and no "stated backward". A backward ("<") step keeps its reactants / products in the order written
# (the drawing's roles, the Rhea slots and the coefficients all follow that order) and says so in t2pw:direction.
DIRECTION_DRAWN = {">": "arrowhead at the product end", "<>": "arrowhead at each end", "<": "arrowhead at the substrate end only"}
DIRECTION_TEXT = {">": "forward: the listed reactants become the listed products",
                  "<>": "two-way: reversible=true",
                  "<": "backward: the step runs from the listed products to the listed reactants. SBML has no backward flag, so the "
                       "participants keep the order written and reversible=false"}


class _Ent:
    def __init__(self, kind: str, obj: Any, name: str, idx: int) -> None:
        self.kind, self.obj, self.name, self.idx = kind, obj, name, idx
        self.eid = ""
        self.n = 0


class _Exporter:
    def __init__(self, model: CleanModel) -> None:
        self.m = model
        self.omissions: List[Dict[str, Any]] = []
        self.sentinel_names: set = set()  # names of flagged Unknown objects: never an entity, however referenced
        self.sentinel_refs: Dict[str, int] = {}
        self._places()  # VIS-37: a state's place is tissue > cell type > subcellular location (vision.locations)
        self.state_ctx = {_str(s.name): s for s in (model.states or []) if _str(s.name)}
        self.layer = {k: list((model.db_layer or {}).get(k) or []) for k in ("items", "suggestions", "conflicts", "refused")}
        self._compartments()  # before _entities: placement keys are canonical (merged) compartment keys
        self._entities()
        self.species: Dict[Tuple[int, Optional[str]], Dict[str, Any]] = {}
        self.ambig: Dict[Tuple[int, str], str] = {}  # VIS-41: (entity n, place key) -> the note on a species placed in several places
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
    def _entities(self) -> None:
        raw: List[_Ent] = []
        for kind, lst in (("compound", self.m.compounds), ("protein", self.m.proteins), ("complex", self.m.complexes),
                          ("nucleic_acid", self.m.nucleic_acids)):
            for i, o in enumerate(lst or []):
                name = _str(o.name)
                if name is None:
                    self.omissions.append({"kind": kind, "name": None, "reason": "entity without a name", "source": "sbml_export"})
                elif "unknown_sentinel" in o.flags or (kind == "protein" and name.strip().casefold() == "unknown"):
                    self.sentinel_names.add(_lkey(name))
                    self.omissions.append({"kind": kind, "name": name, "reason": "PathBank Unknown placeholder, not an entity",
                                           "source": "sbml_export"})
                else:
                    raw.append(_Ent(kind, o, name, i))
        order = {"compound": 0, "protein": 1, "complex": 2, "nucleic_acid": 3}
        raw.sort(key=lambda e: (order[e.kind], e.name.casefold(), e.idx))
        self.ents: List[_Ent] = []
        self.by_name: Dict[str, _Ent] = {}
        self.by_fold: Dict[str, _Ent] = {}
        seen: Dict[Tuple[str, str], _Ent] = {}
        for e in raw:
            k = (e.kind, _lkey(e.name))
            if k in seen:  # VIS-37: a second row of one (kind, name) is the same entity: not its own entity or "unused" entry ...
                a, b = self._row_ids(seen[k]), self._row_ids(e)
                if not (any(x in b and b[x] != v for x, v in a.items()) or any(x in a and a[x] != v for x, v in b.items())):
                    self.omissions.append({"kind": e.kind, "name": e.name, "source": "sbml_export",
                                           "reason": "row repeats the name of an earlier row of the same kind; the two rows are one entity (the first is kept)"})
                    continue
                # ... unless the two rows carry different ids: then it stays its own, visible entity (as before) and both id sets are named
                self.omissions.append({"kind": e.kind, "name": e.name, "source": "sbml_export",
                                       "reason": "row repeats the name of an earlier row of the same kind but with different ids; kept as its own entity. ids of the earlier row: %s; ids of this row: %s" % (
                                           json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))})
            else:
                seen[k] = e
            self._register(e)
        self.placed: Dict[int, List[str]] = {}  # entity n -> location keys in placement order
        for rows in self.m.placements.values():
            for pl in rows:
                e = self.entity(_str(pl.entity), create=False)
                for loc in self.sloc_all.get(_str(pl.state), []):  # VIS-41: every place a repeated state name stands for
                    if e is not None:
                        ks = self.placed.setdefault(e.n, [])
                        ck = self.ck(loc)
                        if ck not in ks:
                            ks.append(ck)

    @staticmethod
    def _row_ids(e: _Ent) -> Dict[str, str]:
        """The database ids a row states (the drawing model's rule for 'different ids')."""
        from t2pw.vision.drawing_model import _ids
        raw = e.obj.to_raw()
        ids = _ids(raw)
        ids.update({k: str(raw[k]) for k in e.obj.IDS if raw.get(k) not in (None, "")})
        return ids

    def _register(self, e: _Ent) -> None:
        e.n = len(self.ents) + 1
        e.eid = "e_%d" % e.n
        self.ents.append(e)
        self.by_name.setdefault(e.name, e)
        self.by_fold.setdefault(_lkey(e.name), e)

    def entity(self, name: Any, create: bool = True) -> Optional[_Ent]:
        if not isinstance(name, str) or not name.strip():
            return None
        if _is_sentinel(name) or _lkey(name) in self.sentinel_names:  # every reference type: never a species/entry/modifier
            self.sentinel_refs[name] = self.sentinel_refs.get(name, 0) + 1
            return None
        e = self.by_name.get(name) or self.by_fold.get(_lkey(name))
        if e is None and create:
            e = _Ent("undeclared", None, name, -1)
            self._register(e)
        return e

    def _lookup(self, name: Any) -> Optional[_Ent]:
        """The declared entity of a name, counting nothing (``entity`` counts a reference to the Unknown placeholder as an omission)."""
        if not isinstance(name, str) or not name.strip() or _is_sentinel(name) or _lkey(name) in self.sentinel_names:
            return None
        return self.by_name.get(name) or self.by_fold.get(_lkey(name))

    def _regulators(self) -> Dict[int, List[Tuple[int, Any, _Ent, str]]]:
        """OQ-70: target entity number -> [(interaction index, interaction, regulator entity, role word)] for every signed regulation
        link (kind activation / inhibition, sign positive / negative) between two declared entities. A link with no sign is no
        inhibitor and no stimulator and stays in the annotation only. Which reactions the target catalyses is decided per reaction."""
        out: Dict[int, List[Tuple[int, Any, _Ent, str]]] = {}
        for j, ix in enumerate(self.m.interactions or []):
            es, et = self._lookup(_str(ix.source)), self._lookup(_str(ix.target))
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
        out = {_lkey(e.name)}
        for v in [o.extras.get("raw_name")] + [x for f in (_val(getattr(o, "synonyms", None)), o.extras.get("aliases")) for x in (f if isinstance(f, list) else [f])]:
            if isinstance(v, str) and v.strip():
                out.add(_lkey(v))
        return out

    def _places(self) -> None:
        """VIS-37 one location model. ``sloc``: state name -> the name of its place (a tissue, a cell type, an organelle of a cell
        type, or a plain subcellular location), so two cell types never share one cytosol and a transport between two tissues
        joins two compartments. ``self.place_of``: place name key -> Place. A payload with no tissue and no cell type gets the
        subcellular locations it always had (spelling variants of one term merged)."""
        from t2pw.vision import locations as L
        ex = self.m.extras.get("entities") if isinstance(self.m.extras.get("entities"), dict) else {}
        states = [{"name": _str(s.name), "tissue": _str(s.tissue), "cell_type": _str(s.cell_type), "subcellular_location": _str(s.location)}
                  for s in (self.m.states or []) if _str(s.name)]
        self.reg = L.Registry().scan({"biological_states": states, "entities": {
            "tissues": ex.get("tissues"), "cell_types": ex.get("cell_types"),
            "subcellular_locations": [{"name": _str(lo.name)} for lo in self.m.locations or []]}})
        from t2pw.pwml.ir import _norm
        self.sloc, self.place_of, self.parent_of, self.sloc_all, self.sloc_norm = {}, {}, {}, {}, {}
        p0 = self.reg.place(states[0]) if states else None
        self.default_place = p0.name if p0 else None  # the drawing's default state is the first one
        self.state_by_loc: Dict[str, set] = {}  # _norm(location text) -> state keys, for a step that names its state by its location
        for s in states:
            pl = self.reg.place(s)
            lt = L.sub_text({"subcellular_location": s["subcellular_location"]})
            if lt and pl is not None:
                self.state_by_loc.setdefault(_norm(lt), set()).add(_norm(s["name"]))
            if pl is not None:
                self.sloc[s["name"]] = pl.name
                if _lkey(pl.name) not in [_lkey(x) for x in self.sloc_all.setdefault(s["name"], [])]:
                    self.sloc_all[s["name"]].append(pl.name)
                if _lkey(pl.name) not in [_lkey(x) for x in self.sloc_norm.setdefault(_norm(s["name"]), [])]:
                    self.sloc_norm[_norm(s["name"])].append(pl.name)  # VIS-41: a step names its state as the drawing reads it (case, spacing)
                self.place_of.setdefault(_lkey(pl.name), pl)
                while pl is not None:  # the chain of places the data names: organelle > cell type > tissue
                    up = self.reg.parent(pl)
                    if up is None or _lkey(pl.name) in self.parent_of:
                        break
                    self.parent_of[_lkey(pl.name)] = up.name
                    self.place_of.setdefault(_lkey(up.name), up)
                    pl = up

    def _one(self, state: Any) -> Optional[str]:
        """The place a step's state name stands for, read once the way the drawing reads it (``drawing_model.state``): the exact name,
        else its ``_norm`` key (case, spacing), else the one state at a location of that name, else "<name> state"; None when it
        resolves to nothing or to several places."""
        from t2pw.pwml.ir import _norm
        name = state if isinstance(state, str) else _str(state)
        if not name:
            return None
        if name in self.sloc:
            return self.sloc[name]
        n = _norm(name)
        keys = {n} if n in self.sloc_norm else {k for k in self.state_by_loc.get(n, ()) if k in self.sloc_norm}
        if not keys and _norm("%s state" % name) in self.sloc_norm:
            keys = {_norm("%s state" % name)}
        places = {_lkey(p): p for k in keys for p in self.sloc_norm[k]}
        return next(iter(places.values())) if len(places) == 1 else None

    def _at(self, f: Any, state: Any) -> Optional[str]:
        """A reaction side's or transport end's location: the place of the state it was derived from, else the field itself."""
        return self._one(state) or _str(f)

    # compartments ---------------------------------------------------------------------------------------------
    def _compartments(self) -> None:
        names: Dict[str, str] = {}

        def seen(n: Any) -> None:
            if isinstance(n, str) and n.strip():
                names.setdefault(_lkey(n), re.sub(r"\s+", " ", n).strip())

        for lo in self.m.locations or []:
            seen(self.reg.name("location", _str(lo.name)))  # spelling variants of one location are one name
            seen(_str(lo.parent))
        for v in [x for xs in self.sloc_all.values() for x in xs] + list(self.parent_of.values()):
            seen(v)
        for rx in self.m.reactions or []:
            for r in (rx.reactants or []) + (rx.products or []):
                seen(self._at(r.location, rx.state))
        for t in self.m.transports or []:
            seen(self._at(t.from_location, t.from_state))
            seen(self._at(t.to_location, t.to_state))
        # VIS-30 rule 4: spellings of one place merge, by the renderer's own tables (SYNONYM_FAMILY, order-free name_tokens).
        # Not display_family's membrane branch: that would join the two leaflets of a membrane, which are different places.
        # VIS-37: an organelle of a cell type merges only with the same cell type's organelle ("cytosol" / "cytoplasm" of one cell type).
        from t2pw.vision.diagram.render import display_family
        ends = [(self._at(t.from_location, t.from_state), self._at(t.to_location, t.to_state)) for t in self.m.transports or []]
        moves = {frozenset((_lkey(a), _lkey(b))) for a, b in ends if a and b}  # a transport's two sides are two places: never one compartment
        groups: Dict[Any, List[str]] = {}
        for k, n in names.items():  # insertion order = first seen in the data
            pl = self.place_of.get(k)
            sub_of_ct = pl is not None and pl.level == "sub" and pl.cell_type
            fam = display_family(pl.sub if sub_of_ct else n, None)
            gk = fam if fam[1] else ("raw", k)  # no a-z0-9 token (non-ASCII name): never merged
            if sub_of_ct and fam[1]:
                gk = (_lkey(pl.cell_type), fam)
            if any(frozenset((x, k)) in moves for x in groups.get(gk, ())):
                gk = ("apart", k)
            groups.setdefault(gk, []).append(k)
        self.canon: Dict[str, str] = {k: ks[0] for ks in groups.values() for k in ks}
        self.comps: Dict[str, Dict[str, Any]] = {}
        used: set = set()
        for ks in sorted(groups.values(), key=lambda g: g[0]):
            k = ks[0]
            cid = "c_" + slug(names[k])
            base, i = cid, 2
            while cid in used or cid == UNSPEC_ID:
                cid, i = "%s_%d" % (base, i), i + 1
            used.add(cid)
            self.comps[k] = {"id": cid, "name": names[k], "objs": [], "also": [names[x] for x in ks[1:]], "members": ks}
        for lo in self.m.locations or []:
            n = self.reg.name("location", _str(lo.name))
            if n:
                self.comps[self.ck(n)]["objs"].append(lo)  # every spelling's record; the first is primary

    def ck(self, name: Any) -> str:
        """Canonical (merged) compartment key of a location name."""
        k = _lkey(name)
        return self.canon.get(k, k)

    # species --------------------------------------------------------------------------------------------------
    def _chain(self, k: str) -> List[str]:
        out = [k]
        while out[-1] in self.parent_of and self.ck(self.parent_of[out[-1]]) not in out:
            out.append(self.ck(self.parent_of[out[-1]]))
        return out

    def pick(self, e: _Ent, hint: Optional[str], near: Any = (), rplace: Optional[str] = None) -> Optional[str]:
        """The place of a reference with no location of its own. One stated placement: that one. Several (VIS-41), in order:
        the place of the step's own state (``rplace``) if it is one of them; the one the step's other participants (``near``)
        share; the place all of them lie in; else none: unspecified, with a note listing them. Every choice is in the notes."""
        if hint:
            return _lkey(hint)
        locs = self.placed.get(e.n, [])
        if len(locs) <= 1:
            return locs[0] if locs else None
        shared = [k for k in locs if k in near]
        if rplace in locs:  # the payload's first state (the drawing's default) counts only when it is one of the placements
            pick, how = rplace, "the place of the step's biological state"
        elif len(shared) == 1:
            pick, how = shared[0], "the place of the other participants of this step"
        else:
            common = next((x for x in self._chain(locs[0]) if all(x in self._chain(k) for k in locs[1:])), None)
            pick, how = (common, "the place all of them lie in") if common else (None, "")
        names = " and ".join(self.comps[k]["name"] for k in locs)
        self.ambig[(e.n, pick)] = ("Placed in %s in the data; a step with no location of its own uses %s: %s." % (names, how, self.comps[pick]["name"])
                                   if pick else "Placed in %s in the data and nothing in the data decides which one this step uses; "
                                   "it sits in the unspecified-location compartment." % names)
        return pick

    def _reg_place(self, e: _Ent, ix: Any, hint: Optional[str], near: Any = (), rplace: Optional[str] = None) -> Optional[str]:
        """Where the species of a regulator written from a link sits. The drawing draws such a link entity to entity, in the place of the link's own
        state, or in its default state when the link states none (drawing_model.state), whatever the data places the molecule in elsewhere. So
        the regulator is the one molecule in that place, not one more molecule in each step it regulates. A link whose state names nothing the
        drawing can read is drawn in the default state too. No default state at all: the species the molecule already has (the first one
        written) is reused; else a molecule the data places in exactly one place keeps it; any other regulator is placed as every other participant."""
        at = self._one(_str(ix.state)) or self.default_place
        if at:
            return self.ck(at)
        have = [lk for (n, lk) in self.species if n == e.n]
        if have:
            return have[0]
        locs = self.placed.get(e.n, [])
        return locs[0] if len(locs) == 1 else self.pick(e, hint, near, rplace)

    def _near(self, refs: Any, rx: Any) -> set:
        """Canonical location keys of a step's participants whose place is already known (their own, or one stated placement)."""
        out = set()
        for ref in refs:
            e = self.entity(ref.entity.value, create=False) if isinstance(ref.entity.value, str) and not ref.unknown else None
            if e is None:
                continue
            at = self._at(ref.location, rx.state)
            locs = self.placed.get(e.n, [])
            k = _lkey(at) if at else locs[0] if len(locs) == 1 else None
            if k:
                out.add(self.canon.get(k, k))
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
            if it.get("kind") == kind and it.get("entity") == name and (kind, it.get("field")) in FIELD_IDTYPE:
                ids.add(FIELD_IDTYPE[(kind, it["field"])], it.get("value"), it.get("prov") or {}, it["field"], guard)
        return ids

    def layer_elems(self, kind: str, name: Optional[str]) -> List[El]:
        out: List[El] = []
        for it in self.layer["items"]:
            if it.get("kind") == kind and it.get("entity") == name and (kind, it.get("field")) not in FIELD_IDTYPE:
                out.append(El("t2pw:dbvalue", dict(_prov_attrs(it.get("prov") or {}), field=it.get("field"), accession=(it.get("prov") or {}).get("accession")),
                              text=json.dumps(it.get("value"), sort_keys=True, ensure_ascii=False)))
        for it in self.layer["suggestions"]:
            if it.get("kind") == kind and it.get("entity") == name:
                out.append(El("t2pw:suggestion", dict(_prov_attrs(it.get("prov") or {}), field=it.get("field"), usage="not an identifier"),
                              [El("t2pw:candidate", text=json.dumps(c, sort_keys=True, ensure_ascii=False)) for c in it.get("candidates") or []]))
        for it in self.layer["conflicts"]:
            if it.get("kind") == kind and it.get("entity") == name:
                out.append(El("t2pw:conflict", dict(_prov_attrs(it.get("prov") or {}), field=it.get("field")),
                              [El("t2pw:frozen", text=json.dumps(it.get("frozen"), sort_keys=True, ensure_ascii=False)),
                               El("t2pw:db", text=json.dumps(it.get("db"), sort_keys=True, ensure_ascii=False))]))
        for it in self.layer["refused"]:
            if it.get("kind") == kind and it.get("entity") == name:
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
        ids = self.ids_for(e.kind, e.name, e.obj)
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
            return El("compartment", {"id": UNSPEC_ID, "metaid": "m_" + UNSPEC_ID, "name": "unspecified location", "constant": True,
                                      "spatialDimensions": 3},  # a pseudo-compartment is not a place: no SBO term
                      [notes(["The paper did not state a location for the entities placed here."])])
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
        if up and self.ck(up) in self.comps and self.ck(up) != k:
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
            if par and par not in parents and self.ck(par) in self.comps and self.ck(par) != k:
                parents.add(par)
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
        """OQ-F5: the row says it has no database id. An undeclared name that a declared row lists as a synonym is that row's molecule
        (the drawing draws it as that node): it takes that row's answer; any other undeclared name has no row, so no id."""
        if e.kind != "undeclared":
            return e.obj is not None and "no_database_id" in e.obj.flags
        k = _lkey(e.name)
        for x in self.by_name.values():
            if x.obj is not None and any(isinstance(y, str) and _lkey(y) == k for y in (_val(getattr(x.obj, "synonyms", None)) or [])):
                return "no_database_id" in x.obj.flags
        return True

    def no_id_el(self, e: _Ent) -> El:
        return El("t2pw:noDatabaseId", text={"compound": "no ChEBI id in the data", "protein": "no UniProt id in the data"}.get(e.kind, "no database id in the data"))

    def species_el(self, s: Dict[str, Any]) -> El:
        e: _Ent = s["ent"]
        o = e.obj
        paras = ["%s: %s (provenance of the name: %s)." % (e.kind.replace("_", " "), e.name, o.name.prov.label if o is not None else "paper")]
        if e.kind == "undeclared":
            paras.append("Named in a process but not declared in the model entities; its type is not stated.")
        if s["lk"] is None and (e.n, None) not in self.ambig:
            paras.append("Location not stated for this species; it sits in the unspecified-location compartment.")
        if (e.n, s["lk"]) in self.ambig:
            paras.append(self.ambig[(e.n, s["lk"])])
        parts: List[str] = []  # VIS-30 rule 2: confirmed ids of a complex's members (bqbiol:hasPart)
        extra: List[El] = [El("t2pw:entity", {"entityId": e.eid, "kind": e.kind, "label": o.name.prov.label if o is not None else "paper"})]
        da = o.extras.get("db_added") if o is not None else None
        if isinstance(da, dict) and da.get("accession"):  # OQ-40 / D-OQ1: a molecule a database record added to a step; a consumer can filter on it
            paras.append("Added from the database record %s (not stated by the paper): %s." % (da["accession"], da.get("chebi_name") or e.name))
            extra.append(El("t2pw:dbAdded", {"label": "db", "source": da.get("source"), "accession": da["accession"], "chebiId": da.get("chebi_id"),
                                             "chebiName": da.get("chebi_name")}))
        if self._no_id(e):  # OQ-20: kept without an identifier; none is written for it. OQ-F5: says what is missing, nothing more
            extra.append(self.no_id_el(e))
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
            ids = self.ids_for(e.kind, e.name, o)
            extra += self.layer_elems(e.kind, e.name)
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
        m.kids.append(El("annotation", kids=[El("t2pw:alternativeEnzyme", {"basis": basis, "to": ", ".join(to) or None, "group": x.get("alternative_group"),
                                                                           "provenance": prov, "confidence": ref.confidence.value if not ref.confidence.absent else None})]))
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

    @staticmethod
    def _row_prov(node: Any) -> Prov:
        """paper / inferred / unknown of a payload row (a link, a transport) by the clean model's own reading of its provenance."""
        return Prov(label=entity_label(node.to_raw()))

    def _regulation_info(self, j: int, ix: Any, target: _Ent, link: str, role: str) -> List[El]:
        return [El("t2pw:regulation", {"interaction": "i_%d" % (j + 1), "target": target.name, "kind": _str(ix.kind), "sign": _str(ix.sign),
                                       "relationship": _str(ix.relationship), "linkLabel": link, "targetRoleLabel": role,
                                       "note": "written on this reaction because the target catalyses it; the link itself stays in t2pw:interactions. "
                                               "Its provenance is the weaker of the link and of the target's role in this step."})]

    def _regulator_mods(self, targets: List[Tuple[_Ent, str]], step: str, seen: set, place: Any) -> Tuple[List[El], List[Tuple[Dict[str, Any], str]]]:
        """The modifiers a step gets from signed links onto its catalysts: ``targets`` is [(entity, strongest label of that
        entity's role in this step, True when every statement of it in this step is an explicit ``inferred``)]. A step where the enzyme is only
        inferred gets no modifier (the link is drawn, so the regulator's species still exists). A regulator on a step needs two premises, the
        link and the target's role in it, so its label is the weaker of the two (paper only when both are paper; a role can only contribute
        paper or unknown here, an inferred one is skipped). One regulator reached through several targets or links is one modifier with the
        strongest label any of them gives. Returns the elements and the (species, role word) pairs for the layout."""
        best: Dict[Tuple[str, str], list] = {}
        for e, role_lbl, inferred in targets:
            for j, ix, es, word in self.regulators.get(e.n, []):
                s = self.sp(es, place(es, ix))  # the regulator is drawn (the link is), so its species exists in the drawn place whatever happens below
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

    def _place_basis(self, st: Optional[str], hint: Optional[str], est: Any) -> str:
        """How the step's place was decided, for a reader: stated / default (the state is a default, not a statement) / estimated /
        unresolved (a state that matches no state of the list) / not_stated. An annotation only; the place itself is decided elsewhere."""
        if est:
            return "estimated"
        if not st:
            return "not_stated"
        if not hint:
            return "unresolved"
        s = self.state_ctx.get(st)
        loc = (_str(s.location) or "").casefold() if s is not None else ""
        stages = {x.get("stage") for x in (s.lineage.value if s is not None and isinstance(s.lineage.value, list) else []) if isinstance(x, dict)}
        if st == "__auto_state__" or (s is not None and s.extras.get("subcellular_location_is_default") is True) or (loc == "cell" and "audit_repair" in stages):
            return "default"
        return "stated"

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

    def reaction_el(self, i: int, rx: Any) -> El:
        rid = "r_%d" % i
        st = _str(rx.state)
        hint = self._one(st) if st else None  # the same single reading for the hint, the sides (_at) and the placement rule
        paras: List[str] = []
        if _str(rx.evidence):
            paras.append('Evidence: "%s"' % _str(rx.evidence))
        est = _estimate(rx)
        if hint and est:
            paras.append("Location (biological state %s, not stated in the paper record; %s): %s." % (st, est[0], hint))
        elif hint:
            paras.append("Location (from the paper's biological state %s): %s." % (st, hint))
        elif st:
            paras.append("The step names the biological state %s, which matches no state of the paper's list; its location is not resolved." % st)
        else:
            paras.append("Location of this reaction not stated.")
        kids: List[El] = []
        parts = {}
        rec: Dict[str, list] = {"reactants": [], "products": [], "mods": []}
        # a stated state that resolves to nothing never lets the siblings decide: it goes to rule 3/4 with its note
        near = self._near(list(rx.reactants or []) + list(rx.products or []), rx) if not st or hint else set()
        # the payload's first state (drawing_model's default) when the step states none
        rplace = self.ck(self.default_place) if not st and self.default_place else None
        co = self._coefficients(rx)  # OQ-70: where a coefficient can come from (the paper's stated_stoichiometry, the Rhea record)
        for tag, lst in (("listOfReactants", rx.reactants), ("listOfProducts", rx.products)):
            els = []
            side = "input" if tag == "listOfReactants" else "output"
            for idx, ref in enumerate(lst or []):  # idx = the entry's position in the payload's inputs / outputs: the record's `slot`
                e = self.entity(ref.entity.value) if isinstance(ref.entity.value, str) and not ref.unknown else None
                if e is None or ("unknown_sentinel" in (e.obj.flags if e.obj is not None else [])):
                    paras.append("A participant was named only as Unknown or not at all; it is not written.")
                    continue
                at = self._at(ref.location, rx.state)  # the place of the step's state (VIS-37), else the participant's own
                lk = _lkey(at) if at else None
                s = self.sp(e, lk if lk else self.pick(e, None, near, rplace))
                coef = self._coef(co, side, idx, ref, e)
                els.append(self._spref("speciesReference", s, coef, co["comp"], coef.get("label") or ref.entity.prov.label))
                rec["reactants" if tag == "listOfReactants" else "products"].append(s)
            parts[tag] = els
        self.rxrec[rid] = rec
        mods, seen, cats, cat_lbl, cat_inf = [], set(), [], {}, {}
        for ref, dflt in [(r, "catalyst") for r in rx.catalysts or []] + [(r, "modifier") for r in rx.modifiers or []]:
            e = self.entity(ref.entity.value) if isinstance(ref.entity.value, str) and not ref.unknown else None
            if e is None or (e.obj is not None and "unknown_sentinel" in e.obj.flags):
                paras.append("A catalyst or modifier was named only as Unknown; it is not written.")
                continue
            if _str(ref.evidence) and ref.evidence.value != _str(rx.evidence):
                paras.append('Evidence for %s: "%s"' % (e.name, _str(ref.evidence)))
            s = self.sp(e, self.pick(e, hint, near, rplace))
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
        rm, rr = self._regulator_mods([(e, cat_lbl[e.n], cat_inf[e.n]) for e in cats], rid, seen, lambda es, ix: self._reg_place(es, ix, hint, near, rplace))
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
                 El("t2pw:provenance", {"label": rx.name.prov.label if not rx.name.absent else "unknown"})]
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
        extra.append(El("t2pw:placeBasis", {"basis": self._place_basis(st, hint, est)}))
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
            link, role = self._row_prov(ix).label, ref.entity.prov.label
            self.ix_tx.setdefault(j, [])
            if tid not in self.ix_tx[j]:
                self.ix_tx[j].append(tid)
            out.append(El("t2pw:regulatedBy", {"interaction": "i_%d" % (j + 1), "regulator": es.name, "regulatorEntity": es.eid, "role": word,
                                               "kind": _str(ix.kind), "sign": _str(ix.sign), "relationship": _str(ix.relationship),
                                               "label": _weaker(link, role), "linkLabel": link, "targetRoleLabel": role,
                                               "note": "the link's target is this transporter: written as an annotation, not as a modifier "
                                                       "(the drawing draws the link entity to entity and the SBGN export has no arc on a transport)"}))
        return out

    def transport_el(self, i: int, t: Any) -> Optional[El]:
        name = _str(t.name)
        cargo = self.entity(t.cargo.value) if isinstance(_val(t.cargo), str) else None
        if cargo is None:
            self.omissions.append({"kind": "transport", "name": name, "reason": "no cargo stated", "source": "sbml_export"})
            return None
        fr, to = self._at(t.from_location, t.from_state), self._at(t.to_location, t.to_state)
        paras = []
        if _str(t.evidence):
            paras.append('Evidence: "%s"' % _str(t.evidence))
        if not fr or not to:
            paras.append("The paper-derived record has no %s; the cargo is written in %s." % (
                "from-location and no to-location" if not fr and not to else "from-location" if not fr else "to-location",
                "the unspecified-location compartment" if not fr and not to else "the unspecified-location compartment on that side"))
        paras.append("Mechanism: %s." % _str(t.mechanism) if _str(t.mechanism) else "")
        est = _estimate(t)
        if est:
            paras.append("Sides not stated in the paper record (%s): %s" % (est[0], est[1]))
        ref_src, ref_dst = self.sp(cargo, _lkey(fr) if fr else None), self.sp(cargo, _lkey(to) if to else None)
        mods, seen, tmods = [], set(), []
        tid, mid = "t_%d" % i, "m_t_%d" % i
        for ref in t.transporters or []:
            e = self.entity(ref.entity.value) if isinstance(ref.entity.value, str) and not ref.unknown else None
            if e is None or (e.obj is not None and "unknown_sentinel" in e.obj.flags):
                paras.append("A transporter was named only as Unknown; it is not written.")
                continue
            s = self.sp(e, self.pick(e, None))
            # OQ-70: never the catalyst term. The role is SBO:0000019 plus `t2pw:transporter` (see sbo.MODIFIER for why not SBO:0000284)
            m = self._modifier(s, ref, seen, "transporter", term=S.MODIFIER, extra=[El("t2pw:transporter")] + self._regulated_by(e, ref, tid))
            if m is not None:
                mods.append(m)
                tmods.append((s, "transporter"))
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
                                               El("t2pw:placeBasis", {"basis": "estimated" if est else "stated" if fr and to else "not_stated"}),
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
        es, et = self.entity(s, create=False), self.entity(t, create=False)
        kids = []
        q = _str(ix.evidence)
        note = " ".join(x for x in ((("Relationship as written: %s." % ix.relationship.value) if _val(ix.relationship) is not None else ""),
                                    ('Evidence: "%s"' % q) if q else "") if x)
        if note:
            kids.append(El("t2pw:note", text=note))
        live = lambda x: x is not None and x.n in self.live  # noqa: E731  an entity with no species is named only
        rxs = self.ix_rx.get(j, [])
        # OQ-70 item 4: a signed link whose target catalyses a written reaction is also a modifier on each such reaction where the catalyst is stated (never on a transport);
        # any other link (no sign, an operon or gene target that no reaction uses) is written here only, and no species is made for it
        skipped = [x for x in self.ix_skipped.get(j, []) if x not in rxs]  # steps where it was not written because the target is only an inferred catalyst
        why = None if rxs else ("the link has no sign (neither activation nor inhibition)" if sign == "unsigned" or kind not in ("activation", "inhibition")
                                else "an end is not a declared entity" if es is None or et is None
                                else "the link joins an entity to itself: it regulates no other participant" if es is et
                                else NOT_STATED_ON if skipped
                                else "the target is the transporter of a transport and of no reaction: a regulator is written on reactions, not on transports "
                                     "(the drawing and the SBGN export carry none there)" if any(self._lookup(r.entity.value) is et for t in (self.m.transports or []) for r in (t.transporters or []))
                                else "the target is the catalyst of no written reaction")
        return El("t2pw:interaction", {"id": "i_%d" % (j + 1), "source": es.eid if live(es) else None, "target": et.eid if live(et) else None,
                                        "sourceName": s, "targetName": t,
                                        "kind": kind, "sign": sign, "sbo": sbo, "relationship": _str(ix.relationship),
                                        "label": ix.kind.prov.label if not ix.kind.absent else "inferred",
                                        "provenance": self._row_prov(ix).label,
                                        "modifierOn": " ".join(rxs) if rxs else None, "annotationOnlyBecause": why,
                                        "regulatesTransporterOn": " ".join(self.ix_tx[j]) if self.ix_tx.get(j) else None,
                                        "notOn": " ".join(skipped) if skipped else None, "notOnBecause": NOT_STATED_ON if skipped else None,
                                        "undeclaredEndpoint": True if (es is None or et is None) else None}, kids)

    # document -------------------------------------------------------------------------------------------------
    def build(self, layout: Optional[Dict[str, Any]] = None) -> El:
        m, pw = self.m, self.m.pathway
        reactions = [self.reaction_el(i, rx) for i, rx in enumerate(m.reactions or [], 1)]
        transports = [x for x in (self.transport_el(i, t) for i, t in enumerate(m.transports or [], 1)) if x is not None]
        # VIS-30 rule 3: only a species some reaction or transport uses is declared. The rest are listed, not dropped.
        self.live = {k[0] for k in self.species}
        unused: List[El] = []
        for e in self.ents:
            if e.kind == "undeclared":
                continue
            gone = [lk for lk in self.placed.get(e.n, []) if (e.n, lk) not in self.species]
            if not self.placed.get(e.n) and e.n not in self.live:
                gone = [None]  # never placed and never used
            if not gone:
                continue
            ids = self.ids_for(e.kind, e.name, e.obj) if e.kind in ("compound", "protein") else _Ids()
            unused.append(El("t2pw:entity", {"name": e.name, "kind": e.kind, "entityId": e.eid, "hasSpecies": e.n in self.live,
                                             "unusedIn": "; ".join(self.comps[lk]["name"] if lk else "unspecified location" for lk in gone)},
                             [El("t2pw:id", dict(pv, qualifier=self.qualifier(ids, t, i), db=t, id=i)) for t, i, pv in ids.valid]
                             + [El("t2pw:id", dict(pv, db=t, id=i, valid="false", usage="not written as an identifier")) for t, i, pv in ids.invalid]
                             + ([self.no_id_el(e)] if self._no_id(e) else [])  # OQ-12b review S3: an unused entity says it has no id too
                             + (self.member_els(e.obj)[0] if e.kind == "complex" else [])))  # membership of a dropped complex stays
        sps = sorted(self.species.values(), key=lambda s: (s["ent"].n, s["cid"]))
        used_unspec = any(s["lk"] is None for s in sps)
        comp_els = [self.compartment_el(k) for k in sorted(self.comps)]
        if used_unspec or not comp_els:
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
            extra.append(El("t2pw:unusedEntities", {"count": len(unused), "note": "entities no reaction or transport uses as a species; not declared as SBML species"}, unused))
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
