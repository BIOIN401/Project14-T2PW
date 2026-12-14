"""F24: GA 1, GA 4 and GA carried one KEGG id (a rejected gap-resolver candidate was forced in), and the id merge then wrote
"GA 9 -> GA 4" as "GA 9 -> GA 1". Two layers: a selector's explicit "reject all" assigns nothing, and compounds that are the
same word with different numbers are never merged on a shared cross-reference id. Real duplicates (same id, variant names) still merge."""
import json
import xml.etree.ElementTree as ET

from t2pw.clean_model import build_from_payload
from t2pw.clean_model.export import sbml as X
from t2pw.curation import gap_resolver as G
from t2pw.vision.drawing_model import resolve_model

NS = {"s": X.SBML_NS}


def _payload(rows, rx_in, rx_out):
    return {
        "biological_states": [{"name": "cyto", "species": "Escherichia coli", "subcellular_location": "cytoplasm"}],
        "entities": {"species": [{"name": "Escherichia coli", "taxonomy_id": "562"}],
                     "subcellular_locations": [{"name": "cytoplasm"}], "compounds": rows},
        "element_locations": {"compound_locations": []},
        "processes": {"reactions": [{"name": "r1", "inputs": [rx_in], "outputs": [rx_out], "biological_state": "cyto"}],
                      "transports": [], "interactions": []}}


def _species(rows, rx_in, rx_out):
    root = ET.fromstring(X.sbml_text(build_from_payload(_payload(rows, rx_in, rx_out), {})).encode("utf-8"))
    return {s.get("name") for s in root.findall("s:model/s:listOfSpecies/s:species", NS)}


def test_numbered_compounds_sharing_a_kegg_id_stay_two_species():
    rows = [{"name": "GA 9", "mapped_ids": {}}, {"name": "GA 1", "mapped_ids": {"kegg": "C11484"}},
            {"name": "GA 4", "mapped_ids": {"kegg": "C11484"}}, {"name": "GA", "mapped_ids": {"kegg": "C11484"}}]
    names = _species(rows, "GA 9", "GA 4")
    assert {"GA 9", "GA 4"} <= names  # GA 1 is no step participant here
    both = _species(rows, "GA 1", "GA 4")
    assert {"GA 1", "GA 4"} <= both
    assert "GA" in _species(rows, "GA", "GA 4") and "GA 1" in _species(rows, "GA 1", "GA")  # the generic GA is its own species too


def test_subscript_digits_count_as_numbers():
    rows = [{"name": "GA\u2081", "kegg_id": "C11484"}, {"name": "GA\u2084", "kegg_id": "C11484"}]
    assert {"GA\u2081", "GA\u2084"} <= _species(rows, "GA\u2081", "GA\u2084")


def test_the_drawing_model_keeps_them_apart_too():
    ents = resolve_model(_payload([{"name": "GA 1", "mapped_ids": {"kegg": "C11484"}}, {"name": "GA 4", "mapped_ids": {"kegg": "C11484"}}],
                                  "GA 1", "GA 4")).ents
    assert {r["name"] for r in ents.by_key.values()} >= {"GA 1", "GA 4"}


def test_real_duplicates_with_one_primary_id_still_merge():
    rows = [{"name": "ATP", "chebi_id": "CHEBI:15422"}, {"name": "adenosine triphosphate", "chebi_id": "CHEBI:15422"}, {"name": "ADP"}]
    names = _species(rows, "ATP", "ADP")
    assert "ATP" in names and "adenosine triphosphate" not in names
    same_number = [{"name": "GA 4", "kegg_id": "C11864"}, {"name": "GA4", "kegg_id": "C11864"}, {"name": "GA 9"}]
    assert "GA4" not in _species(same_number, "GA 9", "GA 4")  # same digits: one compound written twice


def test_an_explicit_reject_all_from_the_selector_picks_nothing_when_the_flag_is_on(monkeypatch):
    monkeypatch.setenv("T2PW_ID_REJECT", "1")
    cands = [{"source": "api", "provider": "CompoundAPI", "confidence": 0.9, "mapped_ids": {"kegg": "C11484"}},
             {"source": "api", "provider": "CompoundAPI", "confidence": 0.5, "mapped_ids": {"kegg": "C00001"}}]

    def run(reply):
        monkeypatch.setattr(G, "chat", lambda *a, **k: reply)
        return G._llm_choose_id_candidate(issue={}, candidates=cands, background_context=None, use_llm=True, temperature=0, max_tokens=None)

    assert run(json.dumps({"selected_index": -1, "confidence": None, "reason": "ambiguous abbreviation"}))["selected_index"] == -1
    assert run(json.dumps({"selected_index": 1, "confidence": 0.9, "reason": "x"}))["selected_index"] == 1
    assert run("not json")["selected_index"] == 0  # an unreadable reply keeps the old deterministic fallback


def test_flag_off_keeps_the_base_fallback(monkeypatch):
    monkeypatch.delenv("T2PW_ID_REJECT", raising=False)
    monkeypatch.setattr(G, "chat", lambda *a, **k: json.dumps({"selected_index": -1, "reason": "x"}))
    c = [{"source": "api", "confidence": 0.9, "mapped_ids": {"kegg": "C1"}}, {"source": "api", "confidence": 0.5, "mapped_ids": {"kegg": "C2"}}]
    assert G._llm_choose_id_candidate(issue={}, candidates=c, background_context=None, use_llm=True, temperature=0, max_tokens=None)["selected_index"] == 0
