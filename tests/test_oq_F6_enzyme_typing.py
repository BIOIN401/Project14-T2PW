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
# the export controls the two runs were taken under (their quarantine_report.json, which is not committed)
TYPING = [("pmc12983300_enzyme_typing_final_mapped.json", {"strict_db": True, "export_mode": "pathwhiz", "pathway_context": {"key_compounds": [
              "cdpc3pt", "cdpnpt", "cwl", "cwp", "cyclodipeptides", "ftmpt1", "verrucofortine", "vftpt"]}}),
          ("pmc13438895_enzyme_typing_big.json", {"strict_db": True, "export_mode": "pathwhiz", "pathway_context": {"key_compounds": [
              "510methylenetetrahydrofolate", "5methyltetrahydrofolate 5methyl thf", "homocysteine", "mete", "metf", "meth", "methionine",
              "sadenosylmethionine", "vitamin b12"]}})]


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    monkeypatch.setenv("T2PW_OFFLINE_CURATOR", "1")


def _big(name):
    d = json.loads((D / name).read_text(encoding="utf-8"))
    return d if name.endswith("_big.json") else build_big_payload(d)  # _big.json: the run's whole payload as big_from_run built it (lineage included)


@pytest.mark.parametrize("name,opts", TYPING)
@pytest.mark.parametrize("scope", [DEFAULT, PAPER_ONLY, FULL])
@pytest.mark.parametrize("fmt", ["svg", "sbml"])
def test_a_typing_mismatch_still_draws_and_gives_sbml(name, opts, scope, fmt):
    assert G.generate(_big(name), scope, fmt, export=opts, offline=True)


def test_a_dangling_enzyme_is_still_refused():
    p = {"entities": {"proteins": [{"name": "A"}], "protein_complexes": []},
         "processes": {"reactions": [{"name": "r", "inputs": ["x"], "outputs": ["y"],
                                 "enzymes": [{"entity": "Ghost", "entity_type": "protein"}]}]}}
    p["entities"]["compounds"] = [{"name": "x"}, {"name": "y"}]
    with pytest.raises(G.GenerateError, match="enzyme_reference_not_found"):
        G._refuse_content(p, support=False)
    p["entities"]["proteins"].append({"name": "Ghost"})
    G._refuse_content(p, support=False)  # in a bucket: not dangling
