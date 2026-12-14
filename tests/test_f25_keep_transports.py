"""F25: a transport the PWML withholds (a side names no biological state) stays in the drawing and the SBML.

PWML is not a deliverable of the web run, so ``transport_withheld_from_pwml`` only omits the transport under ``strict_db`` (the
explicit PWML path). A drawing / SBML run keeps it; the drawing model marks the unstated side ``not_stated`` (drawing hover
"place: not stated", SBML ``t2pw:placeBasis``). A transport that is broken for a real reason is still refused.
"""

from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from test_strict_quarantine import _glutathione_payload  # noqa: E402

from t2pw.clean_model.builder import build_from_payload  # noqa: E402
from t2pw.clean_model.export.sbml import sbml_text  # noqa: E402
from t2pw.pipeline.strict_quarantine import quarantine_and_close  # noqa: E402
from t2pw.vision import diagram  # noqa: E402
from t2pw.vision.drawing_model import from_payload  # noqa: E402

NAME = "Glycine uptake"


def _payload(cargo: str = "glycine") -> dict:
    """Glutathione plus one import whose from side ("extracellular") is no state of the payload (item 56's shape)."""
    p = _glutathione_payload()
    for i, c in enumerate(p["entities"]["compounds"]):  # the IR refuses a compound row no resolution ran on
        c.update({"db_status": "matched", "chebi_id": "CHEBI:%d" % (1001 + i)})
    p["entities"]["species"][0]["classification"] = "Eukaryote"
    p["entities"]["proteins"].append({"name": "glycine transporter", "species": "Homo sapiens", "mapped_ids": {"uniprot": "P48067"}})
    p["element_locations"]["protein_locations"].append({"protein": "glycine transporter", "biological_state": "cytosol"})
    p["processes"].setdefault("transports", []).append({
        "name": NAME, "cargo": cargo, "from_biological_state": "extracellular", "to_biological_state": "cytosol",
        "transporters": [{"entity": "glycine transporter", "entity_type": "protein", "protein": "glycine transporter"}],
    })
    return p


def _names(result) -> list:
    return [t["name"] for t in result.payload["processes"].get("transports", [])]


def test_the_transport_survives_the_drawing_and_sbml_run_with_its_side_marked_not_stated() -> None:
    result = quarantine_and_close(deepcopy(_payload()), strict_db=False)
    assert result.ok, result.refusal_reasons
    assert _names(result) == [NAME]

    dm, report = from_payload(result.payload, "t")
    assert report["withheld_transports"] == []
    assert [(w["transport"], w["side"], w["biological_state"]) for w in report["transport_states_unknown"]] == [(NAME, "left", "extracellular")]
    [t] = dm["processes"]["transports"]
    [el] = t["transport_elements"]
    assert (el["left_place_basis"], el["right_place_basis"]) == ("not_stated", "stated")  # no compartment is invented
    svg = diagram.render_svg(dm)
    assert "place: 'extracellular' is not a stated place" in svg and "place: not a stated place" in svg  # the drawing's hover and badge
    assert "not stated by the paper" not in svg  # the side named a state; the paper did not leave it out

    sbml = sbml_text(build_from_payload(result.payload, {}), layout=diagram.drawing_geometry(dm))
    assert 'name="%s"' % NAME in sbml
    assert 'side="from" basis="not_stated"' in sbml and 'side="to" basis="stated"' in sbml  # t2pw:placeBasis
    assert "location_not_stated" in sbml  # the one existing "location not stated" compartment, not a made-up one


def test_the_pwml_path_still_withholds_it() -> None:
    result = quarantine_and_close(deepcopy(_payload()), strict_db=True)
    assert _names(result) == []
    assert [q["reason"] for q in result.quarantine_report["quarantined"]] == ["transport_withheld_from_pwml"]


def test_a_transport_with_a_broken_reference_is_still_dropped() -> None:
    result = quarantine_and_close(deepcopy(_payload(cargo="no such molecule")), strict_db=False)
    assert NAME not in _names(result)
    reasons = [q["reason"] for q in result.quarantine_report["quarantined"]]
    assert reasons and "transport_withheld_from_pwml" not in reasons, reasons


def test_a_transporter_naming_an_unknown_state_is_marked_and_reported_not_inferred() -> None:
    p = _payload()
    p["processes"]["transports"][0]["transporters"][0]["biological_state"] = "nowhere"
    p["element_locations"]["protein_locations"] = [r for r in p["element_locations"]["protein_locations"] if r["protein"] != "glycine transporter"]
    result = quarantine_and_close(deepcopy(p), strict_db=False)
    assert _names(result) == [NAME]
    dm, report = from_payload(result.payload, "t")
    [tr] = dm["processes"]["transports"][0]["transporters"]
    assert tr["place_basis"] == "not_stated" and "is not a stated place" in tr["place_why"]  # not "the transporter states no place of its own"
    assert {(w.get("transporter"), w["biological_state"]) for w in report["transport_states_unknown"]} >= {("glycine transporter", "nowhere")}


def test_a_transporter_in_the_not_stated_box_passes_the_drawing_checks_with_its_reason_on_hover() -> None:
    """Round 3: the box a transporter of an unknown state sits in is drawn with its label (the selfcheck had failed on it)."""
    from test_oq_00a_output_checks import World, base, errs

    p = base()
    p["processes"]["transports"][0]["transporters"][0]["biological_state"] = "nowhere"
    w = World(p)
    found = w.findings("model_vs_drawing")
    assert errs(found) == [], errs(found)
    assert any(f["severity"] == "warning" and "Trans one" in f["detail"] for f in found)
    svg = w.svgs["bands"]
    assert ">location not stated<" in svg
    assert "place: 'nowhere' is not a stated place" in svg  # the transporter pill's hover
