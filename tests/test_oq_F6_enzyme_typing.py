"""OQ-F6 review 2, B2: an enzyme that IS in the payload but typed protein/protein_complex differently from the step is a PathWhiz
typing rule (PWML-only); it must not cost the user the drawing and the SBML. A truly dangling enzyme is still refused.
PMC12983300 (VftPS) and PMC13438895 (MetF, MetE) are real runs."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from t2pw.vision import generate as G
from t2pw.vision.payload import build_big_payload
from t2pw.vision.view import DEFAULT, FULL, PAPER_ONLY

D = Path(__file__).parent / "data" / "vision" / "generate"
TYPING = ["pmc12983300_enzyme_typing_final_mapped.json", "pmc13438895_enzyme_typing_final_mapped.json"]


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    monkeypatch.setenv("T2PW_OFFLINE_CURATOR", "1")


def _big(name):
    return build_big_payload(json.loads((D / name).read_text(encoding="utf-8")))


@pytest.mark.parametrize("name", TYPING)
@pytest.mark.parametrize("scope", [DEFAULT, PAPER_ONLY, FULL])
@pytest.mark.parametrize("fmt", ["svg", "sbml"])
def test_a_typing_mismatch_still_draws_and_gives_sbml(name, scope, fmt):
    assert G.generate(_big(name), scope, fmt, offline=True)


def test_a_dangling_enzyme_is_still_refused():
    p = {"entities": {"proteins": [{"name": "A"}], "protein_complexes": []},
         "processes": {"reactions": [{"name": "r", "enzymes": [{"entity": "Ghost", "entity_type": "protein"}]}]}}
    with pytest.raises(G.GenerateError, match="enzyme_reference_not_found"):
        G._refuse_content(p, support=False)
    p["entities"]["proteins"].append({"name": "Ghost"})
    G._refuse_content(p, support=False)  # in a bucket: not dangling
