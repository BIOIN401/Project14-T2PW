"""Optional extras: the verifier only adds checks; extend adds only possible steps."""
import json

from sample import FakeFetcher, FakeLLM, make

from t2pw_slim.checks.verify import verify
from t2pw_slim.model import Compound
from t2pw_slim.possible.extend import extend


def test_verify_adds_checks_only():
    pw = make()
    before = json.dumps(pw.to_dict()["reactions"])
    counts = verify(pw, FakeLLM({"verify": {"verdict": "vague", "why": "too general"}}), {})
    assert counts == {"vague": 1}
    assert json.dumps(pw.to_dict()["reactions"]) == before
    assert [c.verdict for c in pw.checks if c.name == "step_verifier"] == ["flag"]


def test_extend_adds_possible_step_next_to_ours():
    pw = make()
    pw.compounds[1].chebi = "CHEBI:2"
    pw.compounds.append(Compound(id="c9", name="X", chebi="CHEBI:9"))
    f = FakeFetcher({
        "species/all": [{"taxId": "9606", "displayName": "Homo sapiens"}],
        "mapping/": [{"stId": "R-HSA-1", "displayName": "Test pathway"}],
        "containedEvents": [{"stId": "R-HSA-10", "schemaClass": "Reaction"},
                            {"stId": "R-HSA-11", "schemaClass": "Reaction"}],
        "query/R-HSA-10": {"displayName": "B to C", "input": [1], "output": [2], "catalystActivity": []},
        "participants/R-HSA-10": [
            {"peDbId": 1, "displayName": "B [cytosol]", "schemaClass": "SimpleEntity",
             "refEntities": [{"identifier": "2"}]},
            {"peDbId": 2, "displayName": "C [cytosol]", "schemaClass": "SimpleEntity",
             "refEntities": [{"identifier": "3"}]}],
        "query/R-HSA-11": {"displayName": "A to B", "input": [1], "output": [2]},
        "participants/R-HSA-11": [
            {"peDbId": 1, "displayName": "A", "schemaClass": "SimpleEntity", "refEntities": [{"identifier": "1"}]},
            {"peDbId": 2, "displayName": "B", "schemaClass": "SimpleEntity", "refEntities": [{"identifier": "2"}]}],
    })
    n = extend(pw, f, None)
    assert n == 1  # A -> B is already a paper step
    r = pw.reactions[-1]
    assert r.status == "possible" and pw.compound(r.outputs[0].ref).chebi == "CHEBI:3"
    assert [p for p in pw.check() if "c9" not in p] == []
