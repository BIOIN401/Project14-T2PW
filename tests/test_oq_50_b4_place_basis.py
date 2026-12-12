"""OQ-50 B4: a place is labelled "stated" only if the paper stated it.

a organism_default is a pipeline fill-in; b a place reached through an inferred state merge; c a defaulted / generic "cell" taken from a
state's name; d a transport's one estimated side must not make the stated side estimated; e a shared place built on estimated
element locations. Everything not stated is labelled "inferred" (or "not_stated") in the drawing model and in the SBML alike.
"""
from __future__ import annotations

import copy

from test_oq_50_one_model import NOT_STATED, _drawing, _drawn_places, _payload, _root, _sbml_places

from t2pw.service.final_payload_merge import resolve_states
from t2pw.vision import drawing_model as D
from t2pw.vision import locations as L


def _sbml_basis(p, rid="r_1"):
    root = _root(p)
    for r in root.findall(".//{*}reaction"):
        if r.get("id") == rid:
            return r.find(".//{*}placeBasis").get("basis")


def _both(p):
    return _drawing(p)["processes"]["reactions"][0]["place_basis"], _sbml_basis(p)


R = {"name": "r", "inputs": ["A"], "outputs": ["B"]}


def test_a_organism_default_is_inferred_never_stated():
    for src in ("organism_default", "neighbour_estimate", "llm_estimate", "estimated"):
        p = _payload(reactions=[dict(R, biological_state="cytosol", compartment_source=src)])
        assert _both(p) == (L.INFERRED, L.INFERRED), src
    assert _both(_payload(reactions=[dict(R, biological_state="cytosol")])) == (L.STATED, L.STATED)


def test_b_a_place_reached_through_an_inferred_merge_is_inferred_but_a_direct_reference_stays_stated():
    p = _payload(states=[{"name": "mito hepatocyte", "species": "Homo sapiens", "cell_type": "hepatocyte", "subcellular_location": "mitochondrion"},
                         {"name": "mito", "species": "Homo sapiens", "subcellular_location": "mitochondrion"}],
                 extra_entities={"cell_types": [{"name": "hepatocyte"}]},
                 reactions=[dict(R, biological_state="mito"), {"name": "r2", "inputs": ["B"], "outputs": ["A"], "biological_state": "mito hepatocyte"}])
    out = copy.deepcopy(p)
    assert resolve_states(out, {})["merged"]
    dm = _drawing(out)
    assert [r["place_basis"] for r in dm["processes"]["reactions"]] == [L.INFERRED, L.STATED]
    assert _sbml_basis(out) == L.INFERRED and _sbml_basis(out, "r_2") == L.STATED
    assert _drawn_places(dm) == _sbml_places(_root(out))


def test_c_a_state_named_cell_with_no_place_of_its_own_is_not_stated():
    p = _payload(locations=("cytosol", "cell"), states=[{"name": "cell state", "species": "Homo sapiens"},
                                                           {"name": "cytosol", "species": "Homo sapiens", "subcellular_location": "cytosol"}],
                 reactions=[dict(R, biological_state="cell state")])
    assert _both(p) == (L.NOT_STATED, L.NOT_STATED)
    assert _drawn_places(_drawing(p))["r"] == _sbml_places(_root(p))["r"] == NOT_STATED


def test_d_only_the_estimated_side_of_a_transport_is_inferred():
    t = {"name": "A in", "cargo": "A", "from_biological_state": "cytosol", "to_biological_state": "mito", "compartment_source": "neighbour_estimate",
         "compartment_estimate": [{"field": "to_biological_state", "to_state": "mito", "source": "neighbour_estimate", "reason": "x"}]}
    el = D.resolve_model(_payload(transports=[t])).transports[0]["elements"][0]
    assert (el["from"].basis, el["to"].basis) == (L.STATED, L.INFERRED)
    t2 = {k: v for k, v in t.items() if k != "compartment_estimate"}  # no per-side list: the one source is all there is, both sides
    el2 = D.resolve_model(_payload(transports=[t2])).transports[0]["elements"][0]
    assert (el2["from"].basis, el2["to"].basis) == (L.INFERRED, L.INFERRED)


def test_e_a_shared_place_built_on_estimated_locations_is_inferred_not_shared():
    def els(src):
        row = lambda n: {"compound": n, "biological_state": "mito", **({"compartment_source": src} if src else {})}  # noqa: E731
        return {"compound_locations": [row("A"), row("B")], "protein_locations": []}
    assert _both(_payload(element_locations=els(None), reactions=[R])) == (L.SHARED, L.SHARED)
    assert _both(_payload(element_locations=els("organism_default"), reactions=[R])) == (L.INFERRED, L.INFERRED)
