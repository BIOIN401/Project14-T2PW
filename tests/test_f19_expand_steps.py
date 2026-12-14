"""F19: a lumped step becomes Rhea's own steps (``final_payload_expand``). Offline: a fake Rhea fetcher and a stub ChEBI (a synthetic chain
alpha -> beta -> gamma -> delta, three enzymes, one Rhea record each; the molecules are plain names, not real chemistry)."""
from __future__ import annotations

import copy

import pytest

from t2pw.clean_model.fill.cache import Cache
from t2pw.service import final_payload_expand as X
from t2pw.service import final_payload_reactions as R

NAMES = {"1": "alpha", "2": "beta", "3": "gamma", "4": "delta", "5": "gamma2"}


class FakeChebi:
    gaps = 0

    def __init__(self, net):
        pass

    def rec(self, cid):
        n = NAMES.get(str(cid))
        return {"formula": "C6H12O6", "charge": 0, "ascii_name": n, "name": n, "synonyms": []} if n else None

    def names(self, cid):
        return {R._nk(NAMES[str(cid)])} if str(cid) in NAMES else set()

    def skeleton(self, cid):
        return None

    def concrete(self, cid):
        return True

    def family(self, cid):
        return frozenset({str(cid)})

    def parents(self, ids):
        return set()

    def is_a(self, starts, targets):
        return False


def _part(cid):
    return f'<span class="participant"><span class="stoichiometry"></span><a data-molid="chebi:{cid}">{NAMES[cid]}</a><span class="location"></span></span>'


def _hit(n, a, b):
    return {"id": n, "equation": f"{NAMES[a]} = {NAMES[b]}", "status": "approved", "balanced": True, "transport": False, "htmlequation": f"{_part(a)} = {_part(b)}"}


class Fake:
    refused, circuit_open = 0, False

    def __init__(self, table):
        self.table = table

    def get_json(self, url, params=None):
        return {"results": self.table.get((params or {}).get("query"), [])}


CHAIN = {"uniprot:P11111": [_hit(101, "1", "2")], "uniprot:P22222": [_hit(102, "2", "3")], "uniprot:P33333": [_hit(103, "3", "4")]}


def _payload():
    return {"entities": {"compounds": [{"name": "alpha", "chebi_id": "CHEBI:1"}, {"name": "delta", "chebi_id": "CHEBI:4"}],
                         "proteins": [{"name": f"E{i}", "uniprot": f"P{i}{i}{i}{i}{i}"} for i in (1, 2, 3)]},
            "processes": {"reactions": [{"name": "lump", "inputs": ["alpha"], "outputs": ["delta"], "enzymes": [{"entity": f"E{i}"} for i in (1, 2, 3)],
                                         "evidence": "alpha is converted to delta by E1, E2 and E3 in the paper."}]},
            "reaction_order": ["lump"]}


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv(R.SWITCH, "1")
    monkeypatch.setenv(X.SWITCH, "1")
    monkeypatch.setattr(R, "_Chebi", FakeChebi)


def _run(table=CHAIN, payload=None):
    p = payload or _payload()
    rep = R.anchor_reactions(p, {"fetcher": Fake(table), "cache": Cache(None), "today": "2026-12-13", "offline": True})
    return p, rep


def test_chain_expands_and_the_lump_is_quarantined():
    p, rep = _run()
    rx = p["processes"]["reactions"]
    assert rep["expansion"]["expanded"] == 1 and [r["name"] for r in rx] == ["alpha to beta", "beta to gamma", "gamma to delta"]
    assert [r["completion"]["rhea_id"] for r in rx] == ["RHEA:101", "RHEA:102", "RHEA:103"]
    assert [r["inputs"][0] for r in rx] == ["alpha", "beta", "gamma"] and p["reaction_order"] == [r["name"] for r in rx]
    assert [e["entity"] for e in rx[1]["enzymes"]] == ["E2"]
    q = p["quarantined_locked_reactions"][0]
    assert q["reason"] == X.REASON and q["reaction_name"] == "lump" and len(q["expanded_into"]) == 3


def test_added_step_is_marked_as_database_not_paper():
    rx = _run()[0]["processes"]["reactions"][0]
    assert rx["source_route"]["source"] == "rhea" and rx["source_route"]["accession"] == "RHEA:101" and rx["source_route"]["tier"] == 3
    assert rx["expanded_from"] == "lump" and "evidence" not in rx and rx["completion"]["source"] == "rhea"
    assert {e["origin"] for e in rx["provenance_lineage"]} == {"database_grounded"}


def test_refuses_when_an_enzyme_has_no_record():
    p, rep = _run({k: v for k, v in CHAIN.items() if k != "uniprot:P33333"})
    assert rep["expansion"]["refused"] == {"no_chain": 1}
    assert [r["name"] for r in p["processes"]["reactions"]] == ["lump"] and "quarantined_locked_reactions" not in p


def test_refuses_two_chains():
    p, rep = _run({**CHAIN, "uniprot:P22222": [_hit(102, "2", "3"), _hit(105, "2", "5")], "uniprot:P33333": [_hit(103, "3", "4"), _hit(106, "5", "4")]})
    assert rep["expansion"]["refused"] == {"several_chains": 1} and [r["name"] for r in p["processes"]["reactions"]] == ["lump"]


def test_second_pass_changes_nothing():
    p, _ = _run()
    again = copy.deepcopy(p)
    rep = R.anchor_reactions(again, {"fetcher": Fake(CHAIN), "cache": Cache(None), "today": "2026-12-13", "offline": True})
    assert again == p and rep["expansion"]["expanded"] == 0


def test_switch_off_is_the_anchoring_alone(monkeypatch):
    monkeypatch.delenv(X.SWITCH)
    p, rep = _run()
    assert "expansion" not in rep and [r["name"] for r in p["processes"]["reactions"]] == ["lump"] and "quarantined_locked_reactions" not in p


def test_the_expanded_chain_survives_consolidation(monkeypatch):
    monkeypatch.setenv(R.CONSOLIDATION_SWITCH, "1")
    p, _ = _run()
    before = copy.deepcopy(p["processes"]["reactions"])
    R.consolidate_reactions(p, {"cache": Cache(None), "today": "2026-12-13"})
    assert p["processes"]["reactions"] == before


def test_a_database_row_that_is_not_an_expanded_step_keeps_its_label():
    from t2pw.clean_model.model import entity_label
    row = {"source_route": {"source": "rhea", "accession": "RHEA:1"}, "provenance_lineage": [{"origin": "database_grounded"}]}
    assert entity_label(row) == "inferred" and entity_label({**row, "expanded_from": "lump"}) == "db"


def test_an_expanded_locked_step_is_accounted_for_by_strict_quarantine():
    from t2pw.pipeline.strict_quarantine import _reconcile_locked_reactions

    p = _payload()
    p["processes"]["reactions"][0]["locked_reaction_id"] = "rxn_lock_001"
    p["locked_reaction_filter_report"] = {"locked_reactions_found": 1, "exported_locked_reactions": 1}
    p = _run(payload=p)[0]
    assert p["quarantined_locked_reactions"][0]["locked_reaction_id"] == "rxn_lock_001"
    out = _reconcile_locked_reactions(p, [], {})
    assert out["unaccounted_locked_reactions"] == 0
    assert p["locked_reaction_filter_report"]["unaccounted_locked_reactions"] == 0
