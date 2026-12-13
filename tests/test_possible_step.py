"""A step the paper calls possible / unclear is kept: drawn dashed with a legend entry, left out of the SBML.
A payload without the field is unchanged."""
import copy
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_clean_model_sbml import payload as sbml_payload  # noqa: E402
from test_vision_drawing_model import payload as draw_payload  # noqa: E402

import t2pw.vision.diagram as diagram  # noqa: E402
from t2pw.clean_model import build_from_payload  # noqa: E402
from t2pw.clean_model.export import sbml as X  # noqa: E402
from t2pw.pipeline.pipeline import _build_extraction_prompt, clean_stage_one  # noqa: E402
from t2pw.service.final_payload_merge import merge_states_and_duplicates  # noqa: E402
from t2pw.vision.drawing_model import from_payload  # noqa: E402


def _possible(p, i=0):
    p = copy.deepcopy(p)
    p["processes"]["reactions"][i]["certainty"] = "possible"
    return p


def test_dashed_edge_and_legend_entry_for_a_possible_step():
    dm, _ = from_payload(_possible(draw_payload()), "A pathway")
    assert dm["processes"]["reactions"][0]["possible"] is True
    svg = diagram.render_svg(dm)
    assert 'data-poss="1"' in svg and 'stroke-dasharray="6 4"' in svg and "possible step" in svg
    assert diagram.selfcheck(dm, svg) == {"ok": True, "failures": []}


def test_a_payload_without_the_field_draws_as_before():
    dm, _ = from_payload(draw_payload(), "A pathway")
    assert "possible" not in dm["processes"]["reactions"][0]
    svg = diagram.render_svg(dm)
    assert "data-poss" not in svg and "possible step" not in svg


def test_sbml_leaves_the_possible_step_out_and_otherwise_matches():
    meta = {"pmcid": "PMC1", "pmid": "123", "title": "t"}
    plain = X.sbml_text(build_from_payload(sbml_payload(), meta))
    marked = X.sbml_text(build_from_payload(_possible(sbml_payload(), 1), meta))
    n = lambda s: len(ET.fromstring(s).findall(".//{%s}reaction" % X.SBML_NS))  # noqa: E731
    assert n(marked) == n(plain) - 1
    om = [(o.get("kind"), o.get("name"), o.get("reason")) for o in ET.fromstring(marked).iter("{%s}omission" % X.T2PW_NS)]
    assert ("reaction", "B to A", "possible step: the paper calls it unclear; drawn dashed in the T2PW drawing") in om
    again = X.sbml_text(build_from_payload(sbml_payload(), meta))
    assert again == plain  # no field: byte-identical, run to run


def test_the_cleaner_carries_only_the_value_possible():
    def row(c):
        r = {"inputs": ["A"], "outputs": ["B"], "name": "x", "evidence": "e"}
        if c is not None:
            r["certainty"] = c
        return {"processes": {"reactions": [r]}}
    assert clean_stage_one(row("possible"))["processes"]["reactions"][0]["certainty"] == "possible"
    assert "certainty" not in clean_stage_one(row("sure"))["processes"]["reactions"][0]
    assert "certainty" not in clean_stage_one(row(None))["processes"]["reactions"][0]


def test_the_extraction_prompt_asks_for_the_flag_only_when_switched_on(monkeypatch):
    monkeypatch.delenv("T2PW_POSSIBLE_STEPS", raising=False)
    assert "certainty" not in _build_extraction_prompt("text", None, None)
    monkeypatch.setenv("T2PW_POSSIBLE_STEPS", "1")
    assert '"certainty": "possible"' in _build_extraction_prompt("text", None, None)


def _two_copies(first, second):
    p = draw_payload()
    a = copy.deepcopy(p["processes"]["reactions"][0])
    b = copy.deepcopy(a)
    b["name"] = "alpha to beta again"
    a.pop("enzymes"), b.pop("enzymes")  # no actors: nothing defers the copies
    for row, c in ((a, first), (b, second)):
        if c:
            row["certainty"] = c
    p["processes"]["reactions"] = [a, b]
    return p


def test_the_merge_lets_the_plain_copy_win():
    for first, second in (("possible", None), (None, "possible")):
        p = _two_copies(first, second)
        merge_states_and_duplicates(p)
        rows = p["processes"]["reactions"]
        assert len(rows) == 1 and "certainty" not in rows[0], (first, second)
    p = _two_copies("possible", "possible")
    merge_states_and_duplicates(p)
    assert p["processes"]["reactions"][0]["certainty"] == "possible"
