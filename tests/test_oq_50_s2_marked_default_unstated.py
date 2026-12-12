"""OQ-50 S2 (part C): final_payload_compartments treats a state the pipeline wrote as a default (OQ-12 marker) like a placeholder.

A step naming such a state states no place, so the neighbour estimate must place it, as it does a step with no state or an
``__auto_state__`` one. Before, only the NAME was tested, so a marked "cell state" kept its steps "stated".
"""
from __future__ import annotations

from test_l7_estimate_compartments import _payload, _rx, _st, _by_name

from t2pw.service.final_payload_compartments import _unstated, estimate_compartments


def _p(marked):
    cell = _st("cell state", "cell", **({"subcellular_location_is_default": True} if marked else {}))
    return _payload([_st("ER state", "endoplasmic reticulum"), cell],
                    [_rx("A", ["lanosterol"], ["FF-MAS"], "ER state"), _rx("B", ["FF-MAS"], ["T-MAS"], "cell state")])


def test_a_step_naming_a_marked_default_state_is_estimated_from_its_neighbour():
    p = _p(True)
    estimate_compartments(p, {})
    assert _by_name(p)["B"]["biological_state"] == "ER state" and _by_name(p)["B"]["compartment_source"] == "neighbour_estimate"


def test_a_real_cell_state_stays_stated():
    p = _p(False)
    estimate_compartments(p, {})
    assert _by_name(p)["B"]["biological_state"] == "cell state" and "compartment_source" not in _by_name(p)["B"]


def test_unstated_reads_the_marker_only_when_the_states_are_given():
    sts = [{"name": "cell state", "subcellular_location_is_default": True}]
    assert _unstated("cell state", sts) and not _unstated("cell state") and not _unstated("other", sts)
