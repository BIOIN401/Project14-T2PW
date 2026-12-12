"""OQ-50 round 3: the checks know a folded wrapper complex.

The kit reported "protein complex X is in the payload but in no drawn node (not folded into one either)" and "enzyme X is not on the drawn
step" for every one-protein wrapper complex the drawing folded into its protein (B2). The drawing was right: the node carries the protein and
lists the wrapper in `wrapper_merged`; the checks only read `dup_rows`, `id_merged` and `synonym_merged`.
"""
from __future__ import annotations

import copy

from test_oq_50_b2_wrapper_fold import _p
from test_oq_50_one_model import X, _drawing, build_from_payload

from t2pw.vision import diagram, drawing_model as D
from t2pw.vision.checks import output_checks as OC


def _errors(found):
    return [f for f in found if f["severity"] == "error"]


def test_a_folded_wrapper_complex_is_drawn_and_its_step_names_it_as_the_enzyme():
    p = _p()
    dm, rep = D.from_payload(copy.deepcopy(p), "Demo")
    assert dm["entities"]["protein_complexes"] == []  # folded: the wrapper has no node of its own
    assert _errors(OC.model_vs_drawing(p, p, dm, rep, {})) == []


def test_the_sbml_vs_drawing_check_reads_the_wrapper_name_as_the_nodes_alias():
    p = _p()
    dm = _drawing(p)
    sbml = X.sbml_text(build_from_payload(copy.deepcopy(p), {}))
    assert _errors(OC.drawing_vs_sbml(dm, p, diagram.drawing_geometry(dm), sbml)) == []
