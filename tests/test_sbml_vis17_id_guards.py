"""VIS-17: both SBML exporters (clean model ``ours.sbml``, ``json_to_sbml.build_sbml``) refuse the compound ids the PWML
writer refuses (VIS-13/16: the ids of a PathBank row matched on a short name that means another compound; VIS-15: a KEGG
PubChem SUBSTANCE id written as a CID) and keep the correct ones."""
from __future__ import annotations

import json

from t2pw.clean_model import build_from_payload
from t2pw.clean_model.export.sbml import sbml_text
from t2pw.sbml.json_to_sbml import build_sbml

UMP_FULL = "UDP-N-Acetylmuramoyl-L-alanyl-D-glutamyl-L-lysyl-D-alanyl-D-alanine"


def _ump() -> dict:  # VIS-13: UMP -> 41234 on the short name "UMP"; CHEBI 17277 / CID 440448 are that row's
    ids = {"chebi": "CHEBI:17277", "pubchem": "440448"}
    return {"name": "UMP", "pathbank_compound_id": 41234, "pathwhiz_id": 41234, "chebi_id": "CHEBI:17277", "pubchem_cid": "440448",
            "mapped_ids": {**ids, "pathbank_compound_id": "41234"},
            "mapping_meta": {"pathbank_compound_id": 41234, "resolved_name": UMP_FULL,
                             "candidates": [{"pathbank_compound_id": 41234, "name": UMP_FULL, "short_name": "UMP", "mapped_ids": ids}]}}


def _gtp() -> dict:  # a real abbreviation: PathBank lists "GTP" among the row's names
    ids = {"hmdb": "HMDB0001273", "kegg": "C00044", "pubchem": "6830"}
    return {"name": "GTP", "pathbank_compound_id": 986, "hmdb_id": "HMDB0001273", "kegg_id": "C00044", "pubchem_cid": "6830",
            "mapped_ids": {**ids, "pathbank_compound_id": "986"},
            "mapping_meta": {"pathbank_compound_id": 986, "resolved_name": "Guanosine triphosphate",
                             "candidates": [{"pathbank_compound_id": 986, "name": "Guanosine triphosphate", "short_name": "GTP", "mapped_ids": ids}]}}


def _farnesyl() -> dict:  # VIS-15: 135626581 is KEGG's PubChem SUBSTANCE id of farnesyl phosphate, not a CID
    return {"name": "farnesyl phosphate", "kegg_id": "C03428", "pubchem_cid": "135626581", "chebi_id": "CHEBI:58208",
            "mapped_ids": {"kegg": "C03428", "pubchem": "135626581", "chebi": "58208"},
            "enrichment": {"compound": {"kegg": {"status": "ok", "cross_references": {"pubchem_sid": "135626581"}}}}}


def _serotonin() -> dict:
    return {"name": "serotonin", "pubchem_cid": "5202", "kegg_id": "C00780",
            "mapped_ids": {"kegg": "C00780", "pubchem": "5202"}}


def _payload() -> dict:
    return {"biological_states": [{"name": "cyto", "species": "Escherichia coli", "subcellular_location": "cytoplasm"}],
            "entities": {"species": [{"name": "Escherichia coli", "taxonomy_id": "562"}], "subcellular_locations": [{"name": "cytoplasm"}],
                         "compounds": [_ump(), _gtp(), _farnesyl(), _serotonin()], "proteins": [], "protein_complexes": []},
            "element_locations": {"compound_locations": []},
            "processes": {"reactions": [{"name": "r", "inputs": ["UMP", "GTP"], "outputs": ["farnesyl phosphate", "serotonin"],
                                         "biological_state": "cyto"}], "transports": []}}


def _check(text: str) -> None:
    for wrong in ("17277", "440448", "135626581", "41234"):
        assert wrong not in text, wrong
    for kept in ("HMDB0001273", "C00044", "6830", "5202", "C00780", "58208", "C03428"):
        assert kept in text, kept


def test_clean_model_sbml_drops_what_the_pwml_refuses() -> None:
    text = sbml_text(build_from_payload(_payload(), {"pmcid": "PMC1"}))
    _check(text)
    assert 'name="UMP"' in text or ">UMP<" in text  # the species itself stays


def test_json_to_sbml_drops_what_the_pwml_refuses(tmp_path) -> None:
    src, out = tmp_path / "in.json", tmp_path / "m.sbml"
    src.write_text(json.dumps(_payload()), encoding="utf-8")
    build_sbml(src, out, tmp_path / "r.json", tmp_path / "r.txt", default_compartment_name="cell")
    text = out.read_text(encoding="utf-8")
    _check(text)
    assert 'name="UMP"' in text
