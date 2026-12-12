"""OQ-50 round 4 N2 / N4: what the gap resolver wrote is never the paper's statement.

Real shapes (menaquinone, enterobactin): a location row `provenance_lineage` stage gap_resolution, origin inferred, uncertainty "...the
compartment is this stage's default, not a reported one"; a state it synthesised ("AutoState_...") with the same stage and origin.
"""
from __future__ import annotations

from test_oq_50_one_model import _payload, _root

from t2pw.vision import drawing_model as D
from t2pw.vision import locations as L

DEFAULT = [{"stage": "gap_resolution", "origin": "inferred", "support": "unsupported", "review_required": True, "sources": [],
            "reason": "gap resolution created this location row to place compound 'A' at 'cell'",
            "uncertainty": "no location evidence was retrieved for this entity; the compartment is this stage's default, not a reported one"}]
SYNTH = [{"stage": "gap_resolution", "origin": "inferred", "support": "derived", "review_required": False, "sources": [], "uncertainty": "",
          "reason": "gap resolution synthesized this biological state to place protein 'P' at 'mitochondrion'"}]


def _p(lineage=None, state_lineage=None, step_state=None):
    rows = [{"compound": n, "biological_state": "mito", **({"provenance_lineage": lineage} if lineage else {})} for n in ("A", "B")]
    states = [{"name": "cytosol", "species": "Homo sapiens", "subcellular_location": "cytosol"},
              {"name": "mito", "species": "Homo sapiens", "subcellular_location": "mitochondrion",
               **({"provenance_lineage": state_lineage} if state_lineage else {})}]
    step = {"name": "r", "inputs": ["A"], "outputs": ["B"], **({"biological_state": step_state} if step_state else {})}
    return _payload(states=states, element_locations={"compound_locations": rows, "protein_locations": []}, reactions=[step])


def test_a_stateless_step_is_shared_when_the_paper_locates_its_participants():
    sp = D.resolve_model(_p()).reactions[0]
    assert (sp.basis, sp.name) == (L.SHARED, "mitochondrion")  # control: the same rows without the gap resolver's lineage


def test_a_gap_resolver_default_row_places_nothing():
    r = D.resolve_model(_p(lineage=DEFAULT))
    assert r.reactions[0].basis == L.NOT_STATED
    assert "otherwise known" not in "".join(x.why for x in r.reactions)
    assert "is otherwise known to be in" not in "".join(e.text or "" for e in _root(_p(lineage=DEFAULT)).iter() if e.tag.endswith("placeBasis"))


def test_a_state_the_gap_resolver_made_is_inferred_not_stated():
    sp = D.resolve_model(_p(state_lineage=SYNTH, step_state="mito")).reactions[0]
    assert (sp.basis, sp.name) == (L.INFERRED, "mitochondrion")
    assert D.resolve_model(_p(step_state="mito")).reactions[0].basis == L.STATED  # control
