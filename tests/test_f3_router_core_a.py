"""F3 core-A: the source router's frame (service/final_payload_router.py). Offline, hand-built fixtures, no model call, no network.

One test per behaviour: the writer and its carriers, ``sources_of`` and the markers, the lookup statuses and the gate, the gap finder, the stage seam
(order, idempotence, fail open, rollback), report mode, the OQ-40 / OQ-42 labels, and the switch-OFF byte identity. ``T2PW_SOURCE_ROUTER`` is pinned
per test; the default stays OFF.
"""
from __future__ import annotations

import copy
import itertools
import json
import socket
import sys
import time
import types
from pathlib import Path

import pytest

import t2pw.service.final_payload as fp
import t2pw.service.final_payload_reactions as R
import t2pw.service.final_payload_router as RT
import t2pw.service.final_payload_stages as ST
from t2pw.clean_model.fill.cache import Cache, request_key
from t2pw.clean_model.fill.http import FetchError

TODAY = "2026-12-11"
PAPER = "In the cytosol the enzyme converts glutamate to glutamine with ammonia and ATP, as shown in Figure 2 of this study."
QUOTE = "converts glutamate to glutamine with ammonia and ATP"


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setattr("t2pw.clean_model.fill.cache.Cache._path", lambda self, key: None)  # memory only
    monkeypatch.delenv("T2PW_OUTPUT_STAGES", raising=False)
    monkeypatch.delenv("T2PW_FINAL_PAYLOAD_BUDGET_S", raising=False)
    monkeypatch.delenv(RT.MODE_SWITCH, raising=False)
    monkeypatch.delenv(R.SWITCH, raising=False)
    monkeypatch.setenv(RT.SWITCH, "1")


@pytest.fixture
def stages(monkeypatch):
    """The router's own three stages only (what the stages file registers, without the Rhea stage), through the same installer."""
    lst = []
    RT.install_stages(lst)
    monkeypatch.setattr(ST, "STAGES", lst)
    return lst


def hide_plugins(monkeypatch, only=None):
    for name in RT.PLUGIN_MODULES:
        if only is None or name.endswith(only):
            monkeypatch.setitem(sys.modules, name, None)  # an import of it fails: source_not_built


class _Net:
    """A fetcher that must never be asked."""
    refused = 0
    circuit_open = False
    exhausted = False

    def get_json(self, url, params=None):
        raise AssertionError("the router asked the network: " + str(url))

    get_text = get_json


def ctx(**kw):
    return {"fetcher": _Net(), "cache": Cache(folder=None), "today": TODAY, "chat_fn": None, "offline": True, "state": None, "organism": "", **kw}


def cmp_(name, **ids):
    return {"name": name, "class": "compound", "provenance": "extracted", **ids}


def payload():
    """Four steps: one with a Rhea 'none' completion, one with no evidence, plus a compound, protein and complex without an id."""
    return {
        "entities": {
            "compounds": [cmp_("glutamate", chebi_id="29985"), cmp_("glutamine", mapped_ids={"chebi": "CHEBI:28300"}), cmp_("ornithine"),
                          cmp_("MK-x", mapped_ids={"kegg": "C00077"}), cmp_("gas", no_database_id=True)],
            "proteins": [{"name": "GS", "mapped_ids": {"uniprot": "P0A1"}}, {"name": "OTC"}],
            "protein_complexes": [{"name": "glutamine synthetase", "identity_status": "placeholder",
                                   "components": [{"name": "Unknown", "stoichiometry": 1, "mapped_ids": {"uniprot": "Unknown", "pathbank_protein_id": 9659}}]},
                                  {"name": "GS complex", "components": [{"name": "GS", "mapped_ids": {"uniprot": "P0A1"}}]}]},
        "processes": {"reactions": [
            {"name": "GS reaction", "inputs": ["glutamate", "ammonia"], "outputs": ["glutamine"], "evidence": QUOTE,
             "completion": {"source": "none", "reason": "no_fitting_record", "detail": "1 Rhea record(s) looked at", "candidates": []}},
            {"name": "OTC reaction", "inputs": ["ornithine"], "outputs": ["citrulline"], "evidence": "x", "review_reasons": ["evidence_names_no_participant: x"],
             "completion": {"source": "none", "reason": "direction_not_evidenced", "detail": "d"}},
            {"name": "ASL reaction", "inputs": ["a"], "outputs": ["b"], "evidence": "y", "review_reasons": ["evidence_is_pathway_name: y"],
             "completion": {"source": "none", "reason": "candidates_incomplete", "detail": "a query had no answer"}},
            {"name": "plain reaction", "inputs": ["c"], "outputs": ["d"], "evidence": "z", "reversible": True}],
            "transports": [], "interactions": []},
    }


def blob(p):
    return json.dumps(p, sort_keys=True)


def gaps_of(p, kind=None):
    return [g for g in p[RT.SECTION_KEY]["gaps"] if kind in (None, g["kind"])]


# ======================================================================================================================================
# the writer: it raises without a source (review 2, C2)
# ======================================================================================================================================

BAD = [dict(tier=3, source="", accession="R1"), dict(tier=3, source="rhea", accession=""), dict(tier=3, source="llm", accession="R1"),
       dict(tier=3, source="model", accession="x"), dict(tier=2, source="guess", accession="x"), dict(tier=4, source="x", accession="y"),
       dict(tier=5, rule=""), dict(tier=5, rule="Bad Rule"), dict(tier=4, quote=QUOTE, pmid="1", text=None),
       dict(tier=4, quote="too short", pmid="1", text=PAPER), dict(tier=4, quote="a sentence the paper never says anywhere at all", pmid="1", text=PAPER),
       dict(tier=4, quote=QUOTE, text=PAPER), dict(tier=2, quote=QUOTE, pmid="1", text=PAPER), dict(tier=7, source="rhea", accession="R1"),
       dict(tier=3, source="gpt-4o-mini", accession="12345"), dict(tier=3, source="pubmed search", accession="12345"), dict(tier=3, source="rhea", accession="Unknown"),
       dict(tier=3, source="kegg", accession="unmapped"), dict(tier=3, source="rhea", accession="not an id"), dict(tier=3, source="kegg", accession="X1234"),
       dict(tier=3, source="uniprot", accession="OTC"), dict(tier=3, source="reactome", accession="R-1"), dict(tier=3, source="go", accession="GO:12"),
       dict(tier=1, source="rhea", accession="RHEA:1"), dict(tier=3, source="pathbank", accession="P1"), dict(tier=2, source="pathbank", accession="Unknown"),
       dict(tier=3, source="user", accession="u1"), dict(tier=2, source="pathbank_gpt-4o-mini", accession="1"),
       dict(tier=2, source="pathbank (model's guess)", accession="1"), dict(tier=True, source="user", accession="x"), dict(tier=3.0, source="rhea", accession="RHEA:1")]


@pytest.mark.parametrize("kw", BAD)
def test_write_raises_without_a_usable_source_and_leaves_the_payload_alone(kw):
    p = payload()
    before = blob(p)
    with pytest.raises(RT.SourceError):
        RT.write(p, {"op": "new_row", "list": "compounds", "row": {"name": "ATP"}}, mode="added", **kw)
    assert blob(p) == before


def test_write_refuses_a_mode_that_does_not_fit_the_operation():
    p = payload()
    with pytest.raises(ValueError):
        RT.write(p, {"op": "new_row", "list": "compounds", "row": {"name": "ATP"}}, mode="corroborated", tier=3, source="rhea", accession="RHEA:1")
    with pytest.raises(ValueError):
        RT.write(p, {"op": "corroborate", "row": p["entities"]["compounds"][0]}, mode="added", tier=3, source="rhea", accession="RHEA:1")


@pytest.mark.parametrize("tier,source,prov", [(2, "pathbank", "db"), (3, "rhea", "db")])
def test_a_created_row_carries_tier_provenance_route_lineage_and_a_marker(tier, source, prov):
    p = payload()
    assert RT.write(p, {"op": "new_row", "list": "compounds", "row": {"name": "ATP", "chebi_id": "30616"}}, mode="added", tier=tier, source=source,
                    accession="RHEA:14781", gap="g1", retrieved=TODAY)
    row = p["entities"]["compounds"][-1]
    assert (row["tier"], row["provenance"]) == (tier, prov)
    assert row["source_route"]["source"] == source and row["source_route"]["accession"] == "RHEA:14781" and row["source_route"]["tier_name"] == RT.TIER_NAMES[tier]
    assert row["source_route"]["gap"] == "g1" and row["source_route"]["retrieved"] == TODAY
    assert {"organism", "cross_check", "not_duplicate"} <= set(row["source_route"]["checks"])
    lin = row["provenance_lineage"][-1]
    assert (lin["stage"], lin["origin"], lin["sources"][0]["source_id"]) == ("gap_resolution", "database_grounded", "RHEA:14781")
    assert RT.markers_of(row) == ["source_route"]


def test_a_row_is_never_added_twice():
    p = payload()
    with pytest.raises(RT.WriteRefused):
        RT.write(p, {"op": "new_row", "list": "compounds", "row": {"name": "Glutamate"}}, mode="added", tier=3, source="rhea", accession="RHEA:1")
    assert len(p["entities"]["compounds"]) == 5


def test_a_verified_paper_quote_is_a_tier_4_source_and_stores_its_hash():
    p = payload()
    RT.write(p, {"op": "new_reaction", "row": {"name": "new step", "inputs": ["glutamate"], "outputs": ["glutamine"]}}, mode="added", tier=4, quote=QUOTE,
             pmid="12345", text=PAPER)
    rx = p["processes"]["reactions"][-1]
    sr = rx["source_route"]
    assert (rx["tier"], rx["provenance"], sr["pmid"], sr["quote_verified"]) == (4, "literature", "12345", True) and len(sr["quote_sha256"]) == 64
    assert rx["provenance_lineage"][-1]["origin"] == "rag_literature" and rx["provenance_lineage"][-1]["sources"][0]["source_id"] == "12345"


def test_a_named_rule_is_a_tier_5_source_and_reads_as_inferred():
    p = payload()
    RT.write(p, {"op": "new_transport", "row": {"name": "t"}}, mode="added", tier=5, rule="some_named_rule")
    t = p["processes"]["transports"][-1]
    assert (t["tier"], t["provenance"], t["source_route"]["rule"], t["source_route"]["accession"]) == (5, "inferred", "some_named_rule", "rule:some_named_rule")
    lin = t["provenance_lineage"][-1]
    assert (lin["origin"], lin["sources"][0]["source_type"], lin["sources"][0]["source_id"]) == ("inferred", "named_rule", "rule:some_named_rule")


def test_a_participant_added_to_a_stated_step_has_its_own_source_and_the_step_stays_the_papers():
    p = payload()
    rx = p["processes"]["reactions"][3]
    before_prov = rx.get("provenance")
    RT.write(p, {"op": "participant", "reaction": rx, "side": "input", "name": "ATP", "chebi_id": "CHEBI:30616"}, mode="added", tier=3, source="reactome", accession="R-HSA-1")
    RT.write(p, {"op": "participant", "reaction": rx, "side": "output", "name": "ADP"}, mode="added", tier=2, source="pathbank", accession="77")
    assert rx["inputs"] == ["c", "ATP"] and rx["outputs"] == ["d", "ADP"] and rx.get("provenance") == before_prov and "source_route" not in rx
    a, b = rx["router_added"]
    assert (a["side"], a["slot"], a["name_at_anchoring"], a["source"], a["accession"], a["tier"]) == ("input", 1, "ATP", "reactome", "R-HSA-1", 3)
    assert (b["slot"], b["source"], b["tier"]) == (1, "pathbank", 2)  # two sources on one step keep their own labels
    assert R.current_name(p, rx, a) == "ATP"  # the slot is joined by OQ-40's own reader
    assert RT.markers_of(rx) == ["router_added"]
    assert not RT.write(p, {"op": "participant", "reaction": rx, "side": "input", "name": "ATP"}, mode="added", tier=3, source="reactome", accession="R-HSA-1")
    assert len(rx["router_added"]) == 2 and rx["inputs"] == ["c", "ATP"]


def test_a_participant_is_refused_when_stated_already_or_the_step_has_a_rhea_completion():
    p = payload()
    rx = p["processes"]["reactions"][3]
    with pytest.raises(RT.WriteRefused):
        RT.write(p, {"op": "participant", "reaction": rx, "side": "input", "name": "C"}, mode="added", tier=3, source="reactome", accession="R-HSA-1")
    rx["completion"] = {"source": "rhea", "rhea_id": "RHEA:1"}
    with pytest.raises(RT.WriteRefused):
        RT.write(p, {"op": "participant", "reaction": rx, "side": "input", "name": "ATP"}, mode="added", tier=3, source="reactome", accession="R-HSA-1")
    assert "router_added" not in rx and rx["inputs"] == ["c"]


def test_an_id_on_a_paper_row_goes_in_router_ids_and_changes_neither_provenance_nor_the_added_markers():
    p = payload()
    row = p["entities"]["compounds"][2]
    assert RT.write(p, {"op": "id", "row": row, "field": "kegg_id", "value": "C00077"}, mode="added", tier=3, source="kegg", accession="C00077",
                    checks={"not_duplicate": "ok"}, retrieved=TODAY)
    assert row["kegg_id"] == "C00077" and row["provenance"] == "extracted" and "source_route" not in row and "tier" not in row
    assert row["router_ids"][0]["checks"]["not_duplicate"] == "ok" and row["router_ids"][0]["source"] == "kegg"
    assert RT.markers_of(row) == ["router_ids"] and RT.MARKER_ACTION["router_ids"] == "clear_listed_ids"
    assert not RT.write(p, {"op": "id", "row": row, "field": "kegg_id", "value": "C00077"}, mode="added", tier=3, source="kegg", accession="C00077")
    with pytest.raises(RT.WriteRefused):  # a filled slot is never overwritten
        RT.write(p, {"op": "id", "row": row, "field": "kegg_id", "value": "C99999"}, mode="added", tier=3, source="kegg", accession="C99999")


def test_a_conflict_is_recorded_the_papers_value_is_kept_and_nothing_is_marked_as_added():
    p = payload()
    rx = p["processes"]["reactions"][0]
    RT.write(p, {"op": "conflict", "row": rx, "conflict": {"field": "direction", "paper_value": "A to B", "db_value": "B to A"}}, mode="corroborated", tier=3,
             source="reactome", accession="R-HSA-2")
    c = rx["source_conflicts"][0]
    assert (c["kept"], c["db_source"], c["db_accession"], c["paper_value"]) == ("paper", "reactome", "R-HSA-2", "A to B") and rx["source_conflict"] is True
    assert "source_route" not in rx and "tier" not in rx
    assert all(RT.MARKER_ACTION[m] == "leave" for m in RT.markers_of(rx))


def test_a_match_adds_corroborated_by_and_a_lineage_entry_and_no_row():
    p = payload()
    rx = p["processes"]["reactions"][0]
    n = len(p["processes"]["reactions"])
    assert RT.write(p, {"op": "corroborate", "row": rx}, mode="corroborated", tier=3, source="reactome", accession="R-HSA-3", gap="g")
    assert not RT.write(p, {"op": "corroborate", "row": rx}, mode="corroborated", tier=3, source="reactome", accession="R-HSA-3")
    assert len(p["processes"]["reactions"]) == n and rx["corroborated_by"] == [{"tier": 3, "source": "reactome", "accession": "R-HSA-3"}]
    assert rx["provenance_lineage"][-1]["origin"] == "database_grounded" and "source_route" not in rx
    assert [s["db"] for s in RT.sources_of(rx)] == ["reactome"]


def test_every_marker_has_an_action_and_every_added_thing_carries_a_marker():
    assert set(RT.ADDED_MARKERS) == set(RT.MARKER_ACTION) and set(RT.MARKER_ACTION.values()) <= {"drop_row", "drop_listed_participants", "clear_listed_ids", "leave"}
    p = payload()
    RT.write(p, {"op": "new_row", "list": "compounds", "row": {"name": "ATP"}}, mode="added", tier=3, source="rhea", accession="RHEA:1")
    RT.write(p, {"op": "new_reaction", "row": {"name": "r"}}, mode="added", tier=2, source="pathbank", accession="1")
    RT.write(p, {"op": "new_transport", "row": {"name": "t"}}, mode="added", tier=3, source="reactome", accession="R-HSA-5")
    RT.write(p, {"op": "participant", "reaction": p["processes"]["reactions"][3], "side": "input", "name": "ATP"}, mode="added", tier=3, source="reactome", accession="R-HSA-1")
    RT.write(p, {"op": "id", "row": p["entities"]["compounds"][2], "field": "kegg_id", "value": "C00001"}, mode="added", tier=3, source="kegg", accession="C00001")
    added = [p["entities"]["compounds"][-1], p["processes"]["reactions"][-1], p["processes"]["transports"][-1], p["processes"]["reactions"][3], p["entities"]["compounds"][2]]
    assert all(RT.markers_of(r) for r in added)


# ======================================================================================================================================
# sources_of: one definition for F2
# ======================================================================================================================================

def test_sources_of_gives_f2s_shape_for_every_tier():
    p = payload()
    RT.write(p, {"op": "new_row", "list": "compounds", "row": {"name": "a"}}, mode="added", tier=2, source="pathbank", accession="9")
    RT.write(p, {"op": "new_row", "list": "compounds", "row": {"name": "b"}}, mode="added", tier=3, source="rhea", accession="RHEA:2")
    RT.write(p, {"op": "new_row", "list": "compounds", "row": {"name": "c"}}, mode="added", tier=4, quote=QUOTE, file="mine.txt", text=PAPER)
    RT.write(p, {"op": "new_row", "list": "compounds", "row": {"name": "d"}}, mode="added", tier=5, rule="r_one")
    RT.write(p, {"op": "new_row", "list": "compounds", "row": {"name": "e"}}, mode="added", tier=1, source="user", accession="CHEBI:1")
    a, b, c, d, e = (RT.sources_of(r)[0] for r in p["entities"]["compounds"][-5:])
    assert (a["type"], a["db"], a["id"], a["tier"], a["verified"], a["scope"]) == ("db", "pathbank", "9", 2, True, "row")
    assert (b["type"], b["db"], b["id"], b["tier"]) == ("db", "rhea", "RHEA:2", 3)
    assert (c["type"], c["id"], c["tier"], c["verified"]) == ("quote", "mine.txt", 4, True) and len(c["quote_sha256"]) == 64
    assert (d["type"], d["rule"], d["tier"]) == ("rule", "r_one", 5)
    assert (e["db"], e["tier"]) == ("user", 1)
    assert all({"type", "tier", "verified", "via", "scope"} <= set(s) for s in (a, b, c, d, e))


def test_a_paper_row_with_only_ids_conflicts_or_corroboration_carries_no_drop_the_row_marker():
    p = payload()
    row = p["processes"]["reactions"][0]
    comp = p["entities"]["compounds"][2]
    RT.write(p, {"op": "id", "row": comp, "field": "kegg_id", "value": "C00077"}, mode="added", tier=3, source="kegg", accession="C00077")
    RT.write(p, {"op": "conflict", "row": row, "conflict": {"field": "enzyme", "db_value": "x"}}, mode="corroborated", tier=3, source="reactome", accession="R-HSA-2")
    RT.write(p, {"op": "corroborate", "row": row}, mode="corroborated", tier=3, source="reactome", accession="R-HSA-3")
    for r in (row, comp):
        assert RT.markers_of(r) and not {"source_route", "db_added", "inferred_transport"} & set(RT.markers_of(r))
        assert "drop_row" not in {RT.MARKER_ACTION[m] for m in RT.markers_of(r)}


def test_a_participant_source_does_not_source_the_step_and_a_plain_row_has_none():
    p = payload()
    rx = p["processes"]["reactions"][3]
    RT.write(p, {"op": "participant", "reaction": rx, "side": "input", "name": "ATP"}, mode="added", tier=3, source="reactome", accession="R-HSA-1")
    s = RT.sources_of(rx)
    assert [(x["scope"], x["participant"]) for x in s] == [("participant", "ATP")]
    assert RT.sources_of(p["entities"]["compounds"][0]) == [] and RT.sources_of(None) == []


def test_f2_contract():
    sc = pytest.importorskip("t2pw.vision.checks.source_count")
    if "final_payload_router" not in Path(sc.__file__).read_text(encoding="utf-8"):  # the F2 hook is core-B's, its own commit after F2 merges (C10)
        pytest.skip("F2's hook for the router's sources is absent")
    p = payload()
    for tier, kw in ((2, dict(source="pathbank", accession="9")), (3, dict(source="reactome", accession="R-HSA-1")), (5, dict(rule="r_one"))):
        RT.write(p, {"op": "new_row", "list": "compounds", "row": {"name": f"n{tier}"}}, mode="added", tier=tier, **kw)
        assert sc.db_sources(p["entities"]["compounds"][-1], "compound")


# ======================================================================================================================================
# lookup statuses and the gate
# ======================================================================================================================================

def test_not_checked_needs_a_reason_and_the_status_set_is_closed():
    for reason in RT.NOT_CHECKED_REASONS:
        assert RT.make_try(3, "x", RT.NOT_CHECKED, reason)["status"] == "not_checked"
    with pytest.raises(ValueError):
        RT.make_try(3, "x", RT.NOT_CHECKED, "")
    with pytest.raises(ValueError):
        RT.make_try(3, "x", RT.NOT_CHECKED, "whatever")
    with pytest.raises(ValueError):
        RT.make_try(3, "x", "maybe", "")
    assert RT.make_try(3, "x", RT.SEARCHED_NOTHING)["reason"] == ""


def test_a_gap_with_any_not_checked_try_and_no_found_is_never_nothing_found():
    g = RT.make_gap("missing_id", "x", "w")
    assert RT.gap_status(g) == "open_not_looked"
    g["tries"] = [RT.make_try(3, "a", RT.SEARCHED_NOTHING)]
    assert RT.gap_status(g) == "open_nothing_found"
    g["tries"].append(RT.make_try(3, "b", RT.NOT_CHECKED, "source_down"))
    assert RT.gap_status(g) == "open_partly_not_checked"
    g["tries"].append(RT.make_try(3, "c", RT.FOUND))
    assert RT.gap_status(g) == "open_found_not_written"  # a found try on an open gap is not a closed gap
    assert RT.gap_status(dict(g, state="closed")) == "closed"
    assert RT.gap_status(dict(g, state="rolled_back")) == "rolled_back"


def test_the_gate_is_closed_without_a_fetcher_or_with_budget_zero(monkeypatch):
    assert RT.Gate({}).closed_reason == "no_fetcher"
    assert RT.Gate(ctx()).closed_reason is None
    monkeypatch.setenv("T2PW_FINAL_PAYLOAD_BUDGET_S", "0")
    assert RT.Gate(ctx()).closed_reason == "offline"
    monkeypatch.delenv("T2PW_FINAL_PAYLOAD_BUDGET_S")
    spent, open_ = _Net(), _Net()
    spent.exhausted, open_.circuit_open = True, True
    assert RT.Gate(ctx(fetcher=spent)).closed_reason == "budget_spent" and RT.Gate(ctx(fetcher=open_)).closed_reason == "circuit_open"


def test_one_dead_host_closes_only_that_host_and_the_time_budget_is_global():
    class Real(_Net):  # the shape of final_payload._Budget
        open_hosts = {"rest.uniprot.org"}
        deadline = time.monotonic() + 100
        refused = 1
        exhausted = True
        circuit_open = True

    g = RT.Gate(ctx(fetcher=Real()))
    assert g.closed_reason is None  # not every host
    assert g.closed_for("rest.uniprot.org") == "circuit_open" and g.closed_for("www.ebi.ac.uk") is None
    assert g.ask("gap", "uniprot", "rest.uniprot.org") == "circuit_open" and g.ask("gap", "chebi", "www.ebi.ac.uk") is None
    Real.deadline = time.monotonic() - 1
    assert RT.Gate(ctx(fetcher=Real())).closed_reason == "budget_spent"
    assert RT.Gate(ctx(fetcher=Real())).v4_seconds(None, "reactome") == 120.0  # V4 has its own limit: the shared 300 s do not close it (review 4, 7)
    assert RT.Gate(ctx(fetcher=None)).v4_seconds(None, "pathbank") == 0.0
    Real.deadline = time.monotonic() + 1000
    assert RT.Gate(ctx(fetcher=Real())).v4_seconds(None, "pathbank") == 150.0 and RT.Gate(ctx(fetcher=Real())).v4_seconds(None, "reactome") == 120.0


def test_ctx_offline_means_no_model_call_and_does_not_close_the_gate():
    assert RT.Gate(ctx(offline=True)).closed_reason is None


def test_caps_ninth_request_per_gap_and_fifth_per_source():
    g = RT.Gate(ctx())
    assert [g.ask("gap", "uniprot") for _ in range(4)] == [None] * 4
    assert g.ask("gap", "uniprot") == "cap_reached"  # 5th for one source
    assert [g.ask("gap", s) for s in ("a", "a", "a", "a")] == [None] * 4  # 8 in all
    assert g.ask("gap", "b") == "cap_reached"  # the 9th for the gap
    assert g.ask("other gap", "uniprot") is None  # caps are per gap


def test_a_host_that_errors_three_times_in_a_row_stops_being_asked_and_a_success_resets():
    g = RT.Gate(ctx())
    for _ in range(2):
        g.note_error("rest.uniprot.org")
    g.note_ok("rest.uniprot.org")
    for _ in range(3):
        assert g.ask("gap", "uniprot", "rest.uniprot.org") is None
        g.note_error("rest.uniprot.org")
    assert g.ask("gap", "uniprot", "rest.uniprot.org") == "source_down" and g.ask("gap", "kegg", "rest.kegg.jp") is None


def test_an_empty_answer_is_searched_nothing_only_after_the_canary_answered():
    g = RT.Gate(ctx())
    assert g.empty_answer("h") == (RT.NOT_CHECKED, "source_down")
    g.note_canary("h", True)
    assert g.empty_answer("h") == (RT.SEARCHED_NOTHING, "") and g.empty_answer("other") == (RT.NOT_CHECKED, "source_down")


def test_v4_deadline_is_min_of_120_and_the_job_deadline_and_zero_when_closed(monkeypatch):
    g = RT.Gate(ctx())
    assert g.v4_seconds() == 120.0 and g.v4_seconds({}) == 120.0
    monkeypatch.setattr(RT.time, "time", lambda: 1000.0)
    assert g.v4_seconds({fp.DEADLINE_STATE_KEY: 1000.0 + fp.DEADLINE_MARGIN_S + 30}) == pytest.approx(30.0)
    assert g.v4_seconds({fp.DEADLINE_STATE_KEY: 900.0}) == 0.0
    assert RT.Gate({}).v4_seconds() == 0.0


# ======================================================================================================================================
# the gap finder
# ======================================================================================================================================

def test_missing_ids_compound_protein_and_the_unknown_sentinel_complex():
    gaps = RT.find_missing_ids(payload())
    got = {(g["element"], g["why"]) for g in gaps}
    assert got == {("ornithine", "no_compound_id"), ("OTC", "no_uniprot_id"), ("glutamine synthetase", "complex_components_without_uniprot"),
                   ("MK-x", "no_chebi_has_other_id")}
    mk = next(g for g in gaps if g["element"] == "MK-x")
    assert mk["has"] == ["kegg_id"] and mk["listed_only"] and RT.plan_tries(mk, RT.Gate(ctx())) == []  # listed, no lookup would add anything
    cx = next(g for g in gaps if g["element"] == "glutamine synthetase")
    assert (cx["components_without_id"], cx["components"], cx["identity_status"]) == (1, 1, "placeholder")  # review 2, C5
    assert not any(g["element"] in ("gas", "GS", "GS complex", "glutamate", "glutamine") for g in gaps)  # no_database_id, real ids


def test_a_protein_whose_only_id_is_the_unknown_sentinel_is_a_gap():
    p = {"entities": {"proteins": [{"name": "X", "uniprot": "Unknown"}, {"name": "Y", "drugbank_id": "DB00001"}]}}
    assert [g["element"] for g in RT.find_missing_ids(p)] == ["X"]


def test_the_generated_unknown_sentinel_protein_row_is_not_an_element_its_wrapper_is():
    sentinel = {"name": "Unknown", "pathbank_protein_id": 9659, "uniprot_id": "Unknown", "mapped_ids": {"uniprot": "Unknown", "pathbank_protein_id": 9659},
                "mapping_meta": {"chosen_rule": "pathbank_unknown_protein_fallback", "cross_species_placeholder": True}, "uniprot": "UNKNOWN"}
    assert RT.find_missing_ids({"entities": {"proteins": [sentinel]}}) == []


def test_missing_participants_only_for_a_step_rhea_judged_for_a_reason_that_is_not_direction_or_spontaneity():
    gaps = RT.find_missing_participants(payload())
    assert {g["element"] for g in gaps} == {"GS reaction", "ASL reaction"}
    tries = {g["element"]: g["tries"][0] for g in gaps}
    assert (tries["GS reaction"]["status"], tries["GS reaction"]["reason"]) == (RT.SEARCHED_NOTHING, "no_fitting_record")
    assert (tries["ASL reaction"]["status"], tries["ASL reaction"]["reason"]) == (RT.NOT_CHECKED, "partial")  # an incomplete answer is not "nothing found"
    p = payload()
    p["processes"]["reactions"][0]["completion"]["reason"] = "spontaneous_reaction"
    assert {g["element"] for g in RT.find_missing_participants(p)} == {"ASL reaction"}


@pytest.mark.parametrize("reason,status,why", [("no_candidate_record", "searched_nothing", ""), ("no_fitting_record", "searched_nothing", ""),
                                               ("several_fitting_records", "searched_nothing", "several_fitting_records"),
                                               ("enzymes_disagree", "searched_nothing", "enzymes_disagree"),
                                               ("no_main_participant_on_a_side", "not_checked", "no_query_possible"),
                                               ("no_query_possible", "not_checked", "no_query_possible"), ("candidates_incomplete", "not_checked", "partial")])
def test_the_rhea_outcome_becomes_one_status(reason, status, why):
    t = RT._rhea_try({"reason": reason, "detail": "d"})
    assert (t["status"], t["tier"], t["source"]) == (status, 3, "rhea") and (not why or t["reason"] == why)


def test_rhea_candidates_that_were_seen_and_not_accepted_are_kept_not_called_found():
    cands = [{"rhea_id": f"RHEA:{i}", "equation": "a = b"} for i in range(12)]
    for reason in ("several_fitting_records", "enzymes_disagree"):
        t = RT._rhea_try({"reason": reason, "detail": "d", "candidates": cands})
        assert t["status"] == RT.SEARCHED_NOTHING and t["reason"] == reason and len(t["candidates"]) == 8  # found means accepted and written
    t = RT._rhea_try({"reason": "no_main_participant_on_a_side", "detail": "d"})
    assert t["status"] == RT.NOT_CHECKED and t["reason"] == "no_query_possible" and "candidates" not in t


def test_direction_is_listed_only():
    gaps = RT.find_missing_directions(payload())
    assert {g["element"] for g in gaps} == {"OTC reaction", "ASL reaction"} and all(g["listed_only"] for g in gaps)  # GS has a quote: no gap
    assert all(g["why"].startswith("direction_not_evidenced: ") for g in gaps)
    p = payload()
    p["processes"]["reactions"][1]["reversible"] = False  # a step that states its direction is never listed
    assert {g["element"] for g in RT.find_missing_directions(p)} == {"ASL reaction"}
    assert all(RT.plan_tries(g, RT.Gate(ctx())) == [] for g in gaps)  # no lookup is planned for it


def test_place_gaps_are_recorded_as_absent_without_oq_42_and_read_from_it_when_present(monkeypatch):
    monkeypatch.setitem(sys.modules, "t2pw.service.final_payload_compartment_gaps", None)  # an import of it fails
    gaps, why = RT.find_place_gaps(payload())
    assert gaps == [] and why
    mod = types.ModuleType("t2pw.service.final_payload_compartment_gaps")
    mod.find_gaps = lambda p, lookup: ([{"molecule": "ornithine", "used_in": "matrix", "used_by": ["OTC reaction"], "made_in": ["cytosol"], "reason": "states_unmerged"},
                                        {"molecule": "citrulline", "used_in": "cytosol", "used_by": ["ASS"], "made_in": ["matrix"]}], {})
    monkeypatch.setitem(sys.modules, "t2pw.service.final_payload_compartment_gaps", mod)
    gaps, why = RT.find_place_gaps(payload())
    assert why is None and [(g["element"], g["why"], g["step"]) for g in gaps] == [("ornithine", "states_unmerged", "OTC reaction"), ("citrulline", "no_transport_stated", "ASS")]
    mod.find_gaps = lambda p, lookup: 1 / 0
    assert RT.find_place_gaps(payload())[0] == []  # a raising finder never stops the others


def test_missing_steps_one_gap_per_pair_of_disconnected_parts_and_open_ends_are_listed_not_counted():
    p = {"entities": {"compounds": [cmp_("a", chebi_id="1"), cmp_("A alias", chebi_id="1", synonyms=["a"])]},
         "processes": {"reactions": [{"name": "r1", "inputs": ["a", "ATP"], "outputs": ["b", "ADP"]}, {"name": "r2", "inputs": ["A alias"], "outputs": ["b"]},
                                     {"name": "r3", "inputs": ["x"], "outputs": ["y"]}, {"name": "r4", "inputs": ["p"], "outputs": ["q"]}],
                       "transports": [{"name": "t", "cargo": "y"}]}}
    gaps, ends = RT.find_missing_steps(p)
    assert len(gaps) == 3 and {g["kind"] for g in gaps} == {"missing_step"}  # three parts: {a, b}, {x, y}, {p, q}; currency (ATP, ADP) joins nothing
    assert all(len(g["parts"]) == 2 for g in gaps) and RT.find_missing_steps(p)[0] == gaps
    assert sorted(e["element"] for e in ends) == ["a", "p", "x"]  # used, never made or brought in (a's alias counts as a)
    assert RT.find_missing_steps({"processes": {"reactions": [{"name": "r", "inputs": ["a"], "outputs": ["b"]}, {"name": "s", "inputs": ["b"], "outputs": ["c"]}]}})[0] == []


def f2_reader(monkeypatch, module):
    """Force what ``find_unsourced`` reads as F2: ``None`` is "absent", a module is a stand-in. The package attribute goes too, or ``from pkg import mod``
    would hand back the real F2 whatever ``sys.modules`` says (F2 is on this tree)."""
    import t2pw.vision.checks as checks
    monkeypatch.delattr(checks, "source_count", raising=False)
    monkeypatch.setitem(sys.modules, "t2pw.vision.checks.source_count", module)


def test_unsourced_elements_need_f2_and_a_paper_text_and_are_otherwise_recorded_not_checked(monkeypatch):
    f2_reader(monkeypatch, None)
    assert RT.find_unsourced(payload(), PAPER)[0] == [] and RT.find_unsourced(payload(), PAPER)[1].startswith("source_not_built")
    mod = types.ModuleType("t2pw.vision.checks.source_count")
    mod.db_sources = lambda row, kind: [{"type": "db"}] if row.get("completion", {}).get("rhea_id") else []
    mod.PaperText = lambda raw, label: raw
    mod.quote_status = lambda q, text: "verbatim" if q and q in text else "no"
    f2_reader(monkeypatch, mod)
    assert RT.find_unsourced(payload(), None)[1] == "not_checked: no paper text"
    p = payload()
    r0, r1, r2, r3 = p["processes"]["reactions"]
    r0["evidence"], r1["evidence"], r3["evidence"] = QUOTE, "words the paper never says", "other words not in the paper"
    r2["completion"] = {"source": "rhea", "rhea_id": "RHEA:1"}
    RT.write(p, {"op": "new_reaction", "row": {"name": "added", "inputs": ["m"], "outputs": ["n"]}}, mode="added", tier=3, source="reactome", accession="R-HSA-1")
    gaps, why = RT.find_unsourced(p, PAPER)
    assert why is None and {g["element"] for g in gaps} == {"OTC reaction", "plain reaction"}  # a verbatim quote, a db record and a router source each count


def test_gap_ids_are_stable_and_name_based():
    assert RT.gap_id("missing_id", "L-Ornithine ", "") == RT.gap_id("missing_id", "l ornithine", "")
    assert RT.gap_id("missing_id", "a", "s1") != RT.gap_id("missing_id", "a", "s2")


# ======================================================================================================================================
# stages: registration, switch, report mode
# ======================================================================================================================================

def test_the_real_registry_holds_the_three_router_stages_around_anchoring():
    names = [n for n, _ in ST.STAGES]
    assert names.index(RT.STAGE_IDS) < names.index("reaction_anchoring") < names.index(RT.STAGE_FILL) < names.index(RT.STAGE_REPORT) == len(names) - 1


ORDER = ["resolve_states", RT.STAGE_IDS, "chebi_crosscheck", "reaction_anchoring", "reaction_consolidation", RT.STAGE_FILL, "compartment_gaps", "quote_gate",
         RT.STAGE_REPORT]
OTHERS = ["resolve_states", "chebi_crosscheck", "reaction_anchoring", "reaction_consolidation", "compartment_gaps", "quote_gate"]


@pytest.mark.parametrize("present", [list(c) for n in range(len(OTHERS) + 1) for c in itertools.combinations(OTHERS, n)])
def test_relative_stage_order_holds_with_any_subset_of_the_other_stages(present):
    lst = [(n, (lambda p, c: {})) for n in present[::-1]]  # registered in the wrong order on purpose: the input order is theirs, not ours
    lst.sort(key=lambda s: ORDER.index(s[0]))              # the other branches register in their own, correct, relative order
    RT.install_stages(lst)
    names = [n for n, _ in lst]
    assert [n for n in ORDER if n in names] == names and len(names) == len(present) + 3
    RT.install_stages(lst)
    assert [n for n, _ in lst] == names  # installing twice changes nothing


def test_the_switch_is_off_in_code_and_parses_like_its_siblings(monkeypatch):
    monkeypatch.delenv(RT.SWITCH)
    assert not RT.enabled()
    for v, want in (("1", True), ("true", True), ("YES", True), ("on", True), ("", False), ("0", False), ("off", False)):
        monkeypatch.setenv(RT.SWITCH, v)
        assert RT.enabled() is want
    monkeypatch.delenv(RT.SWITCH)
    monkeypatch.delenv(R.SWITCH, raising=False)
    assert R.anchoring_enabled() is False  # no other flag reader was touched: Rhea anchoring is still OFF unless asked


def test_switch_off_every_stage_skips_and_the_payload_is_byte_identical(stages, monkeypatch):
    monkeypatch.delenv(RT.SWITCH)
    p = payload()
    before = blob(p)
    reps = ST.apply_output_stages(p, ctx())
    assert set(reps) == set(RT.ROUTER_STAGES) and all(r == {"skipped": "switch_off", "switch": RT.SWITCH} for r in reps.values())
    assert blob(p) == before


def test_report_mode_adds_only_the_report_and_changes_nothing_else(stages, monkeypatch):
    monkeypatch.setenv(RT.MODE_SWITCH, "report")
    p = payload()
    before = copy.deepcopy(p)
    reps = ST.apply_output_stages(p, ctx())
    assert set(p) - set(before) == {RT.SECTION_KEY}
    assert {k: v for k, v in p.items() if k != RT.SECTION_KEY} == before
    assert reps[RT.STAGE_IDS]["written"] == 0 and reps[RT.STAGE_FILL]["written"] == 0 and reps[RT.STAGE_REPORT] == p[RT.SECTION_KEY]
    sec = p[RT.SECTION_KEY]
    assert sec["mode"] == "report" and sec["lookups"] == "open" and sec["tiers"] == {}
    assert "unsourced_element: not_checked: no paper text" in sec["kinds_not_built"]  # F2 is on this tree: the finder runs, and has no paper text to read
    kinds = {g["kind"] for g in sec["gaps"]}
    assert kinds == {"missing_id", "missing_participant", "missing_direction", "missing_step"} and all(g["state"] == "open" for g in sec["gaps"])


def test_the_default_mode_is_add_and_with_no_plugin_installed_nothing_is_written(stages, monkeypatch):
    assert RT.mode() == "add"  # unset: add (D5); report is the explicit fallback
    for v in ("", "add", "ADD", "whatever"):
        monkeypatch.setenv(RT.MODE_SWITCH, v)
        assert RT.mode() == "add"
    monkeypatch.setenv(RT.MODE_SWITCH, "Report")
    assert RT.mode() == "report"
    monkeypatch.delenv(RT.MODE_SWITCH)
    hide_plugins(monkeypatch)
    p = payload()
    before = copy.deepcopy(p)
    reps = ST.apply_output_stages(p, ctx())
    sec = p[RT.SECTION_KEY]
    assert sec["mode"] == "add" and "mode_note" not in sec
    assert {k: v for k, v in p.items() if k != RT.SECTION_KEY} == before  # no plug-in module: nothing to write
    assert sec["plugin_status"]["fill_ids:lookups"] == sec["plugin_status"]["fill:outer"] == "source_not_built"
    assert reps[RT.STAGE_IDS]["written"] == 0 and reps[RT.STAGE_IDS]["plugins"]["lookups"]["status"] == "source_not_built"


def test_offline_the_gaps_are_open_partly_not_checked_with_the_reason_never_nothing_found(stages, monkeypatch):
    for label, why in (("budget0", "offline"), ("nofetcher", "no_fetcher")):
        if label == "budget0":
            monkeypatch.setenv("T2PW_FINAL_PAYLOAD_BUDGET_S", "0")
        else:
            monkeypatch.delenv("T2PW_FINAL_PAYLOAD_BUDGET_S")
        p = payload()
        ST.apply_output_stages(p, ctx(fetcher=None) if label == "nofetcher" else ctx())
        sec = p[RT.SECTION_KEY]
        assert sec["lookups"] == why
        for g in sec["gaps"]:
            if g.get("listed_only"):
                continue
            assert RT.gap_status(g) == "open_partly_not_checked", g
            assert why in {t["reason"] for t in g["tries"]}
        assert not [g for g in sec["gaps"] if RT.gap_status(g) == "open_nothing_found"]


def test_unreliable_hmdb_stays_unreliable_even_when_the_gate_is_closed(stages):
    p = payload()
    ST.apply_output_stages(p, ctx(fetcher=None))
    g = next(g for g in gaps_of(p, "missing_id") if g["element"] == "ornithine")
    assert {t["source"]: t["reason"] for t in g["tries"]} == {"hmdb": "source_unreliable", "kegg": "no_fetcher", "pubchem": "no_fetcher"}


def test_no_model_is_called_and_no_socket_is_opened(stages, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network")
    monkeypatch.setattr(socket.socket, "connect", boom)
    import requests
    import pymysql
    monkeypatch.setattr(requests.Session, "request", boom)
    monkeypatch.setattr(pymysql, "connect", boom)
    chat = lambda *a, **k: (_ for _ in ()).throw(AssertionError("a model call"))  # noqa: E731
    p = payload()
    before = copy.deepcopy(p)
    reps = ST.apply_output_stages(p, ctx(chat_fn=chat, offline=False, fetcher=None))
    assert not any("error" in r for r in reps.values())
    assert set(p) - set(before) == {RT.SECTION_KEY} and {k: v for k, v in p.items() if k != RT.SECTION_KEY} == before


# ======================================================================================================================================
# idempotence (review 2, C1), the merging report, fail open
# ======================================================================================================================================

def test_the_stage_list_is_idempotent_on_a_payload_with_open_gaps(stages):
    assert ST.non_idempotent_stages(payload(), ctx()) == []
    once = payload()
    ST.apply_output_stages(once, ctx())
    twice = copy.deepcopy(once)
    ST.apply_output_stages(twice, ctx())
    assert blob(once) == blob(twice)


def test_the_report_merges_and_keeps_a_gap_closed_in_an_earlier_pass(stages):
    p = payload()
    ST.apply_output_stages(p, ctx())
    closed = copy.deepcopy(next(g for g in gaps_of(p, "missing_id") if g["element"] == "ornithine"))
    closed["state"], closed["tries"].append(RT.make_try(3, "kegg", RT.FOUND, "", "q"))
    for g in p[RT.SECTION_KEY]["gaps"]:
        if g["id"] == closed["id"]:
            g.update(state="closed", tries=closed["tries"])
    p["entities"]["compounds"][2]["kegg_id"] = "C00077"  # what the write did: the gap is no longer found
    ST.apply_output_stages(p, ctx())
    kept = next(g for g in gaps_of(p) if g["id"] == closed["id"])
    assert kept["state"] == "closed" and any(t["status"] == "found" for t in kept["tries"])
    snap = blob(p)
    ST.apply_output_stages(p, ctx())
    assert blob(p) == snap  # a no-op when nothing is new


def test_an_open_gap_that_is_no_longer_found_becomes_closed_and_a_found_try_survives_a_refresh():
    prev = [dict(RT.make_gap("missing_id", "x", "w"), tries=[RT.make_try(3, "kegg", RT.FOUND)]), RT.make_gap("missing_id", "y", "w")]
    now = [RT.make_gap("missing_id", "x", "w2")]
    now[0]["tries"] = [RT.make_try(3, "kegg", RT.NOT_CHECKED, "offline")]
    out = RT.merge_gaps(prev, now)
    x, y = out[0], out[1]
    assert x["element"] == "x" and x["why"] == "w2" and x["tries"][0]["status"] == RT.FOUND  # refreshed, found try kept
    assert (y["state"], y["closed_by"]) == ("closed", "no_longer_a_gap")
    assert RT.merge_gaps(out, now) == out


def test_a_raising_finder_rolls_the_stage_back_and_the_next_stage_still_runs(stages, monkeypatch):
    monkeypatch.setattr(RT, "find_missing_ids", lambda p: 1 / 0)
    p = payload()
    before = copy.deepcopy(p)
    reps = ST.apply_output_stages(p, ctx())
    assert reps[RT.STAGE_IDS]["error"].startswith("ZeroDivisionError") and reps[RT.STAGE_REPORT]["error"].startswith("ZeroDivisionError")
    assert p == before and RT.STAGE_FILL in reps and "error" not in reps[RT.STAGE_FILL]


def test_the_shared_gate_lives_from_stage_2_to_stage_9_and_a_second_pass_starts_fresh(stages):
    c = ctx()
    p = payload()
    ST.apply_output_stages(p, c)
    assert RT.CTX_KEY not in c
    seen = []
    orig = RT.source_router_ids
    ST.STAGES[0] = (RT.STAGE_IDS, lambda pl, cx: seen.append(cx.get(RT.CTX_KEY)) or orig(pl, cx))
    ST.apply_output_stages(p, c)
    ST.apply_output_stages(p, c)
    assert seen[0] is None and seen[1] is None  # nothing left over from the pass before


def test_a_step_the_router_added_or_completed_is_skipped_by_anchoring_so_pass_two_writes_nothing_on_it(monkeypatch):
    """Review 2 / B2: with Rhea lookups ANSWERED, anchoring on a stage-added step would write ``direction_not_evidenced``; the skip line stops that."""
    recorded = json.loads((Path(__file__).parent / "data" / "oq40" / "recorded.json").read_text(encoding="utf-8"))
    table = {request_key("json", e["url"], e["params"] or None): e["value"] for e in recorded}

    class Answering(_Net):
        def get_json(self, url, params=None):
            k = request_key("json", url, params)
            if k not in table:
                raise FetchError("not recorded")
            return copy.deepcopy(table[k])

        get_text = get_json

    monkeypatch.setenv(R.SWITCH, "1")
    lst = [("reaction_anchoring", R.anchor_reactions)]
    RT.install_stages(lst)
    monkeypatch.setattr(ST, "STAGES", lst)
    p = payload()
    p["entities"]["compounds"] += [cmp_("pimelic acid", chebi_id="30531", mapped_ids={"chebi": "30531"}, synonyms=["Pimelic acid", "Pimelate", "Heptanedioic acid", "6-Carboxyhexanoate"]),
                                    cmp_("pimeloyl-CoA", chebi_id="15504", mapped_ids={"chebi": "15504"}, synonyms=["pimeloyl-coa", "6-Carboxyhexanoyl-CoA"])]
    p["processes"]["reactions"] = [
        {"name": "BioW step", "inputs": ["pimelic acid"], "outputs": ["pimeloyl-CoA"], "evidence": "BioW converts pimelic acid to pimeloyl-CoA",
         "enzymes": [{"entity": "BioW complex"}]},
        {"name": "completed step", "inputs": ["c"], "outputs": ["d"], "evidence": ""}]
    p["entities"]["proteins"] = [{"name": "BioW", "uniprot": "Q6GE10", "ec_numbers": ["6.2.1.14"], "mapped_ids": {"uniprot": "Q6GE10"}}]
    p["entities"]["protein_complexes"] = [{"name": "BioW complex", "components": [{"name": "BioW", "mapped_ids": {"uniprot": "Q6GE10"}}]}]
    RT.write(p, {"op": "participant", "reaction": p["processes"]["reactions"][1], "side": "input", "name": "ATP"}, mode="added", tier=3, source="reactome", accession="R-HSA-9")
    RT.write(p, {"op": "new_reaction", "row": {"name": "bridge", "inputs": ["x"], "outputs": ["y"]}}, mode="added", tier=3, source="reactome", accession="R-HSA-8")
    c = ctx(fetcher=Answering())
    ST.apply_output_stages(p, c)
    rxs = {r["name"]: r for r in p["processes"]["reactions"]}
    assert rxs["BioW step"]["completion"]["source"] == "rhea"  # the step the paper states is anchored (the lookups were answered)
    assert "completion" not in rxs["completed step"] and "completion" not in rxs["bridge"]  # the router's own are left alone
    assert ST.non_idempotent_stages(copy.deepcopy(p), c) == []


# ======================================================================================================================================
# labels for what OQ-40 and OQ-42 added (brief 3.1 item 7, review C4)
# ======================================================================================================================================

def labelled_payload():
    p = payload()
    p["entities"]["compounds"].append({"name": "AMP", "provenance": "enriched", "chebi_id": "16027", "db_added": {"source": "rhea", "accession": "RHEA:14781", "chebi_id": "CHEBI:16027"}})
    p["processes"]["reactions"][3]["completion"] = {"source": "rhea", "rhea_id": "RHEA:14781", "retrieved": "2026-12-10",
                                                    "participants": [{"side": "output", "name": "AMP", "added": True, "slot": 1}, {"side": "input", "name": "c", "added": False}]}
    p["processes"]["transports"] = [{"name": "ornithine transport", "provenance": "database_grounded", "db_added": {"source": "rhea", "accession": "RHEA:61116"},
                                     "inferred_transport": {"kind": "compartment_gap"}},
                                    {"name": "old transport", "inferred_transport": {"kind": "compartment_gap"}}]
    return p


def test_oq40_and_oq42_additions_get_a_tier_from_their_own_recorded_source_and_keep_their_provenance(stages):
    p = labelled_payload()
    ST.apply_output_stages(p, ctx())
    amp = p["entities"]["compounds"][-1]
    assert (amp["tier"], amp["source_route"]["source"], amp["source_route"]["accession"], amp["provenance"]) == (3, "rhea", "RHEA:14781", "enriched")
    part = p["processes"]["reactions"][3]["completion"]["participants"][0]
    assert part["source_route"]["accession"] == "RHEA:14781" and part["source_route"]["retrieved"] == "2026-12-10" and "source_route" not in p["processes"]["reactions"][3]["completion"]["participants"][1]
    t1, t2 = p["processes"]["transports"]
    assert t1["tier"] == 3 and t1["source_route"]["accession"] == "RHEA:61116" and t1["provenance"] == "database_grounded" and "source_route" not in t2
    assert [u["element"] for u in p[RT.SECTION_KEY]["unsourced_added"]] == ["old transport"]  # no source, no label: listed, never invented
    assert p[RT.SECTION_KEY]["tiers"] == {"online_database": 3}


def test_the_labels_are_written_once_and_a_second_pass_changes_nothing(stages):
    p = labelled_payload()
    ST.apply_output_stages(p, ctx())
    snap = blob(p)
    ST.apply_output_stages(p, ctx(today="2099-01-01"))
    assert blob(p) == snap
    assert ST.non_idempotent_stages(labelled_payload(), ctx()) == []


def test_a_db_added_row_without_an_accession_is_listed_not_labelled(stages):
    p = payload()
    p["entities"]["compounds"].append({"name": "Z", "db_added": {"source": "rhea"}})
    ST.apply_output_stages(p, ctx())
    assert "source_route" not in p["entities"]["compounds"][-1] and p[RT.SECTION_KEY]["unsourced_added"][0]["element"] == "Z"


# ======================================================================================================================================
# the plug-in rule and the rollback
# ======================================================================================================================================

def test_other_stages_are_detected_at_run_time_by_name(stages, monkeypatch):
    plug = RT.detect_plugins()
    assert plug["chebi_crosscheck"] is False and plug["compartment_gaps"] is False and plug["outer"] is False
    monkeypatch.setattr(ST, "STAGES", stages + [("chebi_crosscheck", lambda p, c: {}), ("compartment_gaps", lambda p, c: {})])
    plug = RT.detect_plugins()
    assert plug["chebi_crosscheck"] is True and plug["compartment_gaps"] is True and plug["quote_gate"] is False


def test_the_router_module_imports_no_other_branchs_code_at_load():
    src = Path(RT.__file__).read_text(encoding="utf-8")
    head = src.split("# ---- switches", 1)[0]
    for name in ("compartment_gaps", "chebi_check", "consolidation", "quote_gate", "source_count"):
        assert name not in head.split('"""', 2)[2], name  # only the docstring may mention them
    imports = [ln for ln in src.splitlines() if ln.startswith(("import ", "from "))]
    assert not [ln for ln in imports if "router_outer" in ln or "router_lookups" in ln]  # the plug-ins are named by string and imported at stage time


def test_a_refusing_resolver_rolls_the_stages_back_and_the_gap_list_comes_back_marked_rolled_back(stages, monkeypatch):
    from t2pw.pwml.prefreeze_resolution import PrefreezeResolutionError
    monkeypatch.setenv("T2PW_FINAL_PAYLOAD", "1")
    p = payload()
    seeded = RT.make_gap("missing_id", "gone molecule", "no_compound_id")
    seeded.update(state="closed", tries=[RT.make_try(3, "kegg", RT.FOUND)])
    p[RT.SECTION_KEY] = {"schema": RT.SCHEMA, "gaps": [seeded]}  # an earlier pass closed this gap
    calls = []

    def resolve(pl):
        calls.append(copy.deepcopy(pl))
        if len(calls) == 1:
            raise PrefreezeResolutionError("c", "refused: the router's report is in the payload")
        return {"ok": True}

    res, rep = fp.prefreeze_with_final_fill(p, resolve, {"likely_organism": "Homo sapiens"}, {}, fetcher=_Net())
    assert res == {"ok": True} and "output_stages_rolled_back_after_resolver_error" in rep and len(calls) == 2
    sec = p[RT.SECTION_KEY]
    assert sec["rolled_back"] is True
    by = {g["id"]: g for g in sec["gaps"]}
    assert by[seeded["id"]]["state"] == "rolled_back"
    assert any(g["state"] == "open" for g in sec["gaps"]) and {g["id"] for g in sec["open_gaps"]} <= set(by)
    assert sec["open_gaps"] and all(g["state"] == "open" for g in sec["open_gaps"])


def test_the_rollback_call_is_a_no_op_without_a_router_report(monkeypatch):
    p = {"a": 1}
    fp._restore_router_report(p, {})
    fp._restore_router_report(p, {"output_stages": {"other": {}}})
    assert p == {"a": 1} and RT.rolled_back_section({"output_stages": {RT.STAGE_REPORT: {"skipped": "switch_off"}}}) is None


# ======================================================================================================================================
# switch OFF: the stage list on and off the router is byte-identical
# ======================================================================================================================================

def test_with_the_switch_off_the_real_stage_list_gives_the_payload_the_list_without_the_router_gives(monkeypatch):
    monkeypatch.delenv(RT.SWITCH)
    a, b = labelled_payload(), labelled_payload()
    ST.apply_output_stages(a, ctx())  # the real registry, router included
    monkeypatch.setattr(ST, "STAGES", [s for s in ST.STAGES if s[0] not in RT.ROUTER_STAGES])
    ST.apply_output_stages(b, ctx())
    assert blob(a) == blob(b)



# ======================================================================================================================================
# core-A review 1 (B1-B4, S1-S6) and brief review 3 (D1, D5)
# ======================================================================================================================================

def test_b1_a_zero_missing_participant_count_with_anchoring_off_is_not_checked_not_zero(stages, monkeypatch):
    p = payload()
    for rx in p["processes"]["reactions"]:
        rx.pop("completion", None)
    ST.apply_output_stages(p, ctx())
    nc = p[RT.SECTION_KEY]["not_checked"]["missing_participant"]
    assert nc["count"] == 4 and nc["reason"] == "source_off" and "GS reaction" in nc["steps"] and not gaps_of(p, "missing_participant")
    assert p[RT.SECTION_KEY]["plugins"]["plugins_on"]["reaction_anchoring"] is False
    monkeypatch.setenv(R.SWITCH, "1")  # anchoring on, but it gave this step no answer
    q = payload()
    ST.apply_output_stages(q, ctx())
    nc = q[RT.SECTION_KEY]["not_checked"]["missing_participant"]
    assert nc["reason"] == "no_answer" and nc["steps"] == ["plain reaction"]  # the steps with a completion are not listed
    assert "source_off" in RT.NOT_CHECKED_REASONS and "no_answer" in RT.NOT_CHECKED_REASONS


def _fake_f2(monkeypatch):
    mod = types.ModuleType("t2pw.vision.checks.source_count")
    mod.db_sources = lambda row, kind: []
    mod.PaperText = lambda raw, label: raw
    mod.quote_status = lambda q, text: "verbatim" if q and q in text else "no"
    monkeypatch.setitem(sys.modules, "t2pw.vision.checks.source_count", mod)


def test_b2_a_pass_without_paper_text_does_not_close_the_unsourced_gaps_of_an_earlier_pass(stages, monkeypatch):
    _fake_f2(monkeypatch)
    p = payload()
    ST.apply_output_stages(p, ctx(paper_text=PAPER))
    assert {g["state"] for g in gaps_of(p, "unsourced_element")} == {"open"} and gaps_of(p, "unsourced_element")
    ST.apply_output_stages(p, ctx())  # no paper text this time
    assert {g["state"] for g in gaps_of(p, "unsourced_element")} == {"open"}
    assert any(x.startswith("unsourced_element: not_checked") for x in p[RT.SECTION_KEY]["kinds_not_built"])
    # the same at the merge: a finder that did not run closes nothing, one that ran and found nothing does
    prev = [RT.make_gap("unsourced_element", "r", "w", "r"), RT.make_gap("missing_id", "x", "w")]
    out = {g["kind"]: g for g in RT.merge_gaps(prev, [], ran=["missing_id"])}
    assert out["unsourced_element"]["state"] == "open" and out["missing_id"]["state"] == "closed"
    assert RT.merge_gaps(prev, [], ran=None)[0]["state"] == "closed"


def test_s3_stereo_names_are_not_one_molecule():
    pairs = [("alpha-D-glucose", "beta-D-glucose"), ("\u03b1-D-glucose", "\u03b2-D-glucose"), ("(+)-catechin", "(-)-catechin"), ("(+)-catechin", "(\u2212)-catechin"),
             ("alpha-tocopherol", "gamma-tocopherol"), ("\u03b1-tocopherol", "\u03b3-tocopherol")]
    for a, b in pairs:
        assert RT._key(a) != RT._key(b), (a, b)
        assert RT.gap_id("missing_id", a) != RT.gap_id("missing_id", b)
    assert RT._key("\u03b1-D-glucose") == RT._key("alpha D glucose") and RT._key("L-Ornithine ") == RT._key("l ornithine")


def test_s5_the_rolled_back_section_recomputes_its_counts_and_drops_the_labels(stages):
    p = payload()
    ST.apply_output_stages(p, ctx())
    rep_ = {"output_stages": {RT.STAGE_REPORT: copy.deepcopy(p[RT.SECTION_KEY])}}
    rep_["output_stages"][RT.STAGE_REPORT].update(tiers={"online_database": 3}, unsourced_added=[{"element": "x", "why": "y"}])
    sec = RT.rolled_back_section(rep_)
    assert sec["tiers"] == {} and sec["unsourced_added"] == [] and sec["rolled_back"] is True
    assert sec["by_status"] == RT._counts(sec["gaps"])[1] and sum(sec["by_status"].values()) == len([g for g in sec["gaps"] if not g.get("listed_only")])


def test_s4_s2_listed_only_gaps_are_counted_apart_and_never_as_open(stages):
    p = payload()
    ST.apply_output_stages(p, ctx())
    sec = p[RT.SECTION_KEY]
    assert "missing_direction" not in sec["open_by_kind"] and sec["listed_by_kind"]["missing_direction"] == 2
    assert sec["listed_by_kind"] == {"missing_direction": 2, "missing_id": 1}
    listed = [g for g in sec["gaps"] if g.get("listed_only")]
    assert sum(sec["listed_by_kind"].values()) == len(listed)
    assert sum(sec["by_status"].values()) == len(sec["gaps"]) - len(listed)


def test_s6_steps_that_share_a_name_share_one_gap_with_a_count():
    p = payload()
    p["processes"]["reactions"].append(copy.deepcopy(p["processes"]["reactions"][2]))
    (g,) = [x for x in RT.find_missing_participants(p) if x["element"] == "ASL reaction"]
    assert g["count"] == 2
    assert [x["count"] for x in RT.find_missing_participants(payload()) if x["element"] == "ASL reaction"] == [1]


def test_b4_an_id_never_overwrites_a_slot_filled_through_mapped_ids_and_must_be_real():
    p = payload()
    row = next(c for c in p["entities"]["compounds"] if c["name"] == "MK-x")  # mapped_ids.kegg is filled
    before = blob(p)
    with pytest.raises(RT.WriteRefused):
        RT.write(p, {"op": "id", "row": row, "field": "kegg_id", "value": "C99999"}, mode="added", tier=3, source="kegg", accession="C99999")
    for bad in ("Unknown", "", "none"):
        orn = next(c for c in p["entities"]["compounds"] if c["name"] == "ornithine")
        with pytest.raises(RT.WriteRefused):
            RT.write(p, {"op": "id", "row": orn, "field": "chebi_id", "value": bad}, mode="added", tier=3, source="chebi", accession="15729")
    prot = {"name": "ZZ", "mapped_ids": {"uniprot": "P12345"}}  # a real UniProt id is there
    p["entities"]["proteins"].append(prot)
    before = blob(p)
    with pytest.raises(RT.WriteRefused):
        RT.write(p, {"op": "id", "row": prot, "field": "uniprot", "value": "Q9Y6K9"}, mode="added", tier=3, source="uniprot", accession="Q9Y6K9")
    assert blob(p) == before


def test_b4_a_new_row_may_not_bring_its_own_source_carriers():
    for carrier in ("router_added", "router_ids", "corroborated_by", "source_route", "tier", "source_conflicts", "db_added"):
        p = payload()
        before = blob(p)
        with pytest.raises(RT.WriteRefused):
            RT.write(p, {"op": "new_row", "list": "compounds", "row": {"name": "ATP", carrier: 1}}, mode="added", tier=3, source="chebi", accession="15422")
        assert blob(p) == before
    p = payload()
    assert RT.write(p, {"op": "new_row", "list": "compounds", "row": {"name": "ATP"}}, mode="added", tier=2, source="pathbank", accession="PW1:ATP")
    assert RT.write(p, {"op": "new_row", "list": "compounds", "row": {"name": "ADP"}}, mode="added", tier=3, source="rhea", accession="RHEA:12345")


def test_b4_a_label_with_a_refused_source_is_listed_not_raised(stages):
    p = payload()
    p["entities"]["compounds"].append(cmp_("zz", db_added={"source": "gpt-4o-mini", "accession": "12345"}))
    ST.apply_output_stages(p, ctx())
    sec = p[RT.SECTION_KEY]
    assert any(u["element"] == "zz" for u in sec["unsourced_added"])
    assert "source_route" not in p["entities"]["compounds"][-1]


# ---- D1: lookups that core-B and outer plug in without editing the router -----------------------------------------------------------

def _fake_plugin(monkeypatch, name="t2pw.service.final_payload_router_lookups"):
    mod = types.ModuleType(name)
    mod.calls = []

    def fill_ids(pl, cx, gate):
        mod.calls.append("fill_ids")
        gaps = {g["element"]: g for g in RT.find_missing_ids(pl)}
        written = 0
        if "ornithine" in gaps:  # one id closed
            row = next(c for c in pl["entities"]["compounds"] if c["name"] == "ornithine")
            written += bool(RT.write(pl, {"op": "id", "row": row, "field": "chebi_id", "value": "15729"}, mode="added", tier=3, source="chebi", accession="15729",
                                     gap=gaps["ornithine"]["id"]))
            gate.add_try(gaps["ornithine"], RT.make_try(3, "chebi", RT.FOUND, "", "ornithine"))
            gate.close(gaps["ornithine"], "chebi")
        if "OTC" in gaps:  # one candidate refused: seen, not accepted
            gate.add_try(gaps["OTC"], RT.make_try(3, "uniprot", RT.SEARCHED_NOTHING, "organism_mismatch", "OTC", candidates=[{"accession": "P00480", "organism": "human"}]))
        return {"written": written}

    def fill(pl, cx, gate):
        mod.calls.append("fill")
        open_ = [g for g in RT.find_missing_participants(pl) if g["state"] == "open" and g["element"] == "GS reaction"]
        written = 0
        if open_:  # one participant filled
            rx = pl["processes"]["reactions"][0]
            written += bool(RT.write(pl, {"op": "participant", "reaction": rx, "side": "input", "name": "ATP"}, mode="added", tier=3, source="reactome",
                                     accession="R-HSA-70614", gap=open_[0]["id"]))
            gate.add_try(open_[0], RT.make_try(3, "reactome", RT.FOUND, "", "GS"))
            gate.close(open_[0], "reactome")
        return {"written": written}

    mod.fill_ids, mod.fill = fill_ids, fill
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


def test_d1_a_plugin_module_is_called_by_the_stages_and_what_it_did_shows_after_pass_one_and_stays_after_pass_two(stages, monkeypatch):
    hide_plugins(monkeypatch, "outer")
    mod = _fake_plugin(monkeypatch)
    p = payload()
    reps = ST.apply_output_stages(p, ctx())
    assert mod.calls == ["fill_ids", "fill"] and reps[RT.STAGE_IDS]["written"] == 1 and reps[RT.STAGE_FILL]["written"] == 1
    sec = p[RT.SECTION_KEY]
    by = {g["id"]: g for g in sec["gaps"]}
    orn = by[RT.gap_id("missing_id", "ornithine")]
    assert orn["state"] == "closed" and orn["closed_by"] == "chebi" and [t["status"] for t in orn["tries"]] == ["found"]  # closed id
    part = by[RT.gap_id("missing_participant", "GS reaction", "GS reaction")]
    assert part["state"] == "closed" and any(t["status"] == "found" for t in part["tries"])  # filled participant
    otc = by[RT.gap_id("missing_id", "OTC")]
    uni = next(t for t in otc["tries"] if t["source"] == "uniprot")
    assert otc["state"] == "open" and uni["status"] == "searched_nothing" and uni["candidates"][0]["accession"] == "P00480"  # refused candidate
    assert otc["tries"] == sorted(otc["tries"], key=lambda t: (t["tier"], t["source"]))
    assert p["entities"]["compounds"][2]["chebi_id"] == "15729" and "ATP" in p["processes"]["reactions"][0]["inputs"]
    assert sec["plugin_status"]["fill_ids:lookups"] == "ran" and sec["plugin_status"]["fill:outer"] == "source_not_built"
    once = copy.deepcopy(p)
    ST.apply_output_stages(p, ctx())
    assert blob(p) == blob(once)  # pass 2 changes nothing, the three results are still there
    assert mod.calls == ["fill_ids", "fill", "fill_ids", "fill"]


def test_d1_planned_not_checked_rows_never_overwrite_what_a_plugin_found_or_searched(stages, monkeypatch):
    _fake_plugin(monkeypatch)
    p = payload()
    ST.apply_output_stages(p, ctx(fetcher=None))  # the gate is closed: every planned row would read no_fetcher
    otc = next(g for g in gaps_of(p, "missing_id") if g["element"] == "OTC")
    assert {t["source"]: t["status"] for t in otc["tries"]}["uniprot"] == "searched_nothing"
    old = [RT.make_try(3, "kegg", RT.SEARCHED_NOTHING, "no_hit")]
    assert RT._merge_tries(old, [RT.make_try(3, "kegg", RT.NOT_CHECKED, "offline")])[0]["status"] == "searched_nothing"
    assert RT._merge_tries([RT.make_try(3, "kegg", RT.NOT_CHECKED, "offline")], [RT.make_try(3, "kegg", RT.SEARCHED_NOTHING, "no_hit")])[0]["status"] == "searched_nothing"


def test_d1_a_raising_plugin_is_rolled_back_and_recorded_and_a_nested_import_error_is_an_error_not_source_not_built(stages, monkeypatch):
    hide_plugins(monkeypatch, "outer")
    mod = _fake_plugin(monkeypatch)

    def bad(pl, cx, gate):
        pl["entities"]["compounds"].append({"name": "half written"})
        gate.ledger["x"] = {"id": "x"}
        raise RuntimeError("boom")

    mod.fill_ids = bad
    p = payload()
    before = copy.deepcopy(p)
    reps = ST.apply_output_stages(p, ctx())
    assert reps[RT.STAGE_IDS]["plugins"]["lookups"]["status"] == "error" and reps[RT.STAGE_IDS]["plugins"]["lookups"]["rolled_back"]
    assert [c["name"] for c in p["entities"]["compounds"]] == [c["name"] for c in before["entities"]["compounds"]]
    assert p[RT.SECTION_KEY]["plugin_status"]["fill_ids:lookups"].startswith("error")
    assert RT.STAGE_FILL in reps and "error" not in reps[RT.STAGE_FILL]  # the next plug-in call and stage still ran
    monkeypatch.delitem(sys.modules, "t2pw.service.final_payload_router_lookups")
    real = RT.importlib.import_module

    def nested(name, *a, **k):
        if name.endswith("router_lookups"):
            raise ModuleNotFoundError("No module named 'some_dependency'", name="some_dependency")
        return real(name, *a, **k)

    monkeypatch.setattr(RT.importlib, "import_module", nested)
    q = payload()
    reps = ST.apply_output_stages(q, ctx())
    assert reps[RT.STAGE_IDS]["plugins"]["lookups"]["status"] == "error"  # a missing dependency of a built plug-in is not "not built"
    assert reps[RT.STAGE_IDS]["plugins"]["outer"]["status"] == "source_not_built"


def test_d1_report_mode_calls_no_plugin(stages, monkeypatch):
    mod = _fake_plugin(monkeypatch)
    monkeypatch.setenv(RT.MODE_SWITCH, "report")
    p = payload()
    before = copy.deepcopy(p)
    ST.apply_output_stages(p, ctx())
    assert mod.calls == [] and {k: v for k, v in p.items() if k != RT.SECTION_KEY} == before
    assert p[RT.SECTION_KEY]["plugin_status"]["fill_ids:lookups"] == "report_mode"


def test_d1_the_ledger_takes_a_gap_id_as_the_brief_names_it(stages):
    g = RT.Gate(ctx())
    gid = RT.gap_id("missing_id", "ornithine")
    g.record(gid, RT.make_try(3, "chebi", RT.SEARCHED_NOTHING, "no_hit"))
    g.record(gid, RT.make_try(3, "chebi", RT.NOT_CHECKED, "offline"))  # never overwrites a real outcome
    g.close(gid, "chebi")
    assert g.ledger[gid]["state"] == "closed" and g.ledger[gid]["tries"][0]["status"] == "searched_nothing"



# ======================================================================================================================================
# core-A review 2 (N1-N6) and brief review 4
# ======================================================================================================================================

def _id_plugin(monkeypatch, fill_ids):
    mod = types.ModuleType("t2pw.service.final_payload_router_lookups")
    mod.fill_ids = fill_ids
    monkeypatch.setitem(sys.modules, "t2pw.service.final_payload_router_lookups", mod)


def _fill_orn(pl, cx, gate):
    gaps = {g["element"]: g for g in RT.find_missing_ids(pl)}
    row = next(c for c in pl["entities"]["compounds"] if c["name"] == "ornithine")
    RT.write(pl, {"op": "id", "row": row, "field": "chebi_id", "value": "15729"}, mode="added", tier=3, source="chebi", accession="15729", gap=gaps["ornithine"]["id"])
    gate.record(gaps["ornithine"], RT.make_try(3, "chebi", RT.FOUND, "", "ornithine"))
    gate.close(gaps["ornithine"], "chebi")
    return {"written": 1}


def test_n1_a_later_stage_that_drops_the_id_reopens_the_gap_the_finder_wins(stages, monkeypatch):
    _id_plugin(monkeypatch, _fill_orn)

    def cross_check(pl, cx):  # what OQ-18's drop does: the id is gone again
        row = next(c for c in pl["entities"]["compounds"] if c["name"] == "ornithine")
        row.pop("chebi_id", None)
        row.pop("router_ids", None)
        return {}

    stages.insert(1, ("chebi_crosscheck", cross_check))
    p = payload()
    ST.apply_output_stages(p, ctx())
    g = next(x for x in gaps_of(p, "missing_id") if x["element"] == "ornithine")
    assert g["state"] == "open" and RT.gap_status(g) == "open_found_not_written" and any(t["status"] == "found" for t in g["tries"])
    ST.apply_output_stages(p, ctx())
    assert [x for x in gaps_of(p, "missing_id") if x["element"] == "ornithine"][0]["state"] == "open"


def test_n1_two_rows_that_share_a_name_keep_the_gap_open_while_one_has_nothing(stages, monkeypatch):
    def fill(pl, cx, gate):
        gaps = {g["element"]: g for g in RT.find_missing_ids(pl)}
        row = [c for c in pl["entities"]["compounds"] if c["name"] == "dup"][0]
        RT.write(pl, {"op": "id", "row": row, "field": "chebi_id", "value": "15729"}, mode="added", tier=3, source="chebi", accession="15729")
        gate.close(gaps["dup"], "chebi")
        return {"written": 1}

    _id_plugin(monkeypatch, fill)
    p = payload()
    p["entities"]["compounds"] += [cmp_("dup"), cmp_("dup")]
    ST.apply_output_stages(p, ctx())
    g = next(x for x in gaps_of(p, "missing_id") if x["element"] == "dup")
    assert g["state"] == "open" and g["count"] == 1  # one row filled, the other has nothing: the finder sees one gap and it is open
    assert ST.non_idempotent_stages(p, ctx()) == []


def test_n1_dedupe_one_open_record_keeps_the_shared_gap_open_in_either_order():
    a, b = RT.make_gap("missing_participant", "S", "w", "S"), RT.make_gap("missing_participant", "S", "w", "S")
    a["state"] = "closed"
    for order in ([a, b], [b, a]):
        (g,) = RT._dedupe(order)
        assert g["state"] == "open" and g["count"] == 2


def test_n1_a_plugin_that_returns_a_bad_written_value_is_not_an_error_and_a_failed_stage_cannot_close_a_gap(stages, monkeypatch):
    def fill(pl, cx, gate):
        _fill_orn(pl, cx, gate)
        return {"written": ["x"]}

    _id_plugin(monkeypatch, fill)
    p = payload()
    reps = ST.apply_output_stages(p, ctx())
    assert reps[RT.STAGE_IDS]["written"] == 0 and "error" not in reps[RT.STAGE_IDS]
    # the seam restored the payload after a failing stage but the ledger stayed: the finder still wins
    c = ctx()
    p2 = payload()
    c[RT.CTX_KEY] = gate = RT.Gate(c)
    gid = RT.gap_id("missing_id", "ornithine")
    gate.record(gid, RT.make_try(3, "chebi", RT.FOUND))
    gate.close(gid, "chebi")
    RT.source_router_report(p2, c)
    assert next(x for x in gaps_of(p2, "missing_id") if x["element"] == "ornithine")["state"] == "open"


def test_n2_a_replay_without_rhea_answers_does_not_close_the_open_participant_gaps(stages):
    p = payload()
    ST.apply_output_stages(p, ctx())
    assert {g["element"] for g in gaps_of(p, "missing_participant")} == {"GS reaction", "ASL reaction"}
    for rx in p["processes"]["reactions"]:  # the rollback put the gap list back without the completions
        rx.pop("completion", None)
    ST.apply_output_stages(p, ctx())
    gs = [g for g in gaps_of(p, "missing_participant")]
    assert {g["element"] for g in gs} == {"GS reaction", "ASL reaction"} and {g["state"] for g in gs} == {"open"}
    assert p[RT.SECTION_KEY]["not_checked"]["missing_participant"]["count"] == 4


def test_n2_a_ledger_entry_of_a_kind_whose_finder_did_not_run_is_not_closed(stages, monkeypatch):
    monkeypatch.setitem(sys.modules, "t2pw.vision.checks.source_count", None)  # F2 absent: unsourced_element did not run
    c = ctx()
    c[RT.CTX_KEY] = gate = RT.Gate(c)
    gid = RT.gap_id("unsourced_element", "OTC reaction", "OTC reaction")
    gate.record(gid, RT.make_try(3, "reactome", RT.NOT_CHECKED, "source_not_built"))
    p = payload()
    RT.source_router_report(p, c)
    g = next(x for x in gaps_of(p) if x["id"] == gid)
    assert g["state"] == "open"


def test_n3_a_sign_in_the_middle_or_at_the_end_is_not_part_of_the_name():
    for a, b in (("NAD(+)", "NAD+"), ("H(+)", "H+"), ("NADP(+)", "NADP+"), ("NH4(+)", "NH4+"), ("Na(+)", "Na+"), ("Cl(-)", "Cl-"), ("Cl(\u2212)", "Cl-")):
        assert RT._key(a) == RT._key(b), (a, b)
    assert RT._key("(+)-catechin") != RT._key("(-)-catechin") and RT._key("(+)-catechin") != RT._key("(\u2212)-catechin")
    assert RT._key("(+)-catechin") == RT._key("(+)catechin")
    p = payload()
    p["processes"]["reactions"][0]["inputs"].append("NAD+")
    with pytest.raises(RT.WriteRefused):  # reused, never added twice
        RT.write(p, {"op": "participant", "reaction": p["processes"]["reactions"][0], "side": "input", "name": "NAD(+)"}, mode="added", tier=3, source="reactome",
                 accession="R-HSA-1")


def test_n4_write_takes_only_known_id_fields_real_values_and_the_label_of_an_added_row():
    p = payload()
    orn = next(c for c in p["entities"]["compounds"] if c["name"] == "ornithine")
    bad = [dict(field="provenance", value="literature"), dict(field="KEGG_ID", value="C00001"), dict(field="chebi_id", value="banana"),
           dict(field="chebi_id", value="999", acc="CHEBI:15422"), dict(field="kegg_id", value="C00002", acc="C00001"), dict(field="uniprot", value="Uniprot"), dict(field="uniprot_id", value="Q9Y6K9")]
    for b in bad:
        src = {"kegg_id": "kegg", "uniprot": "uniprot", "uniprot_id": "uniprot"}.get(b["field"], "chebi")
        with pytest.raises((RT.WriteRefused, RT.SourceError)):  # a wrong field or value is refused whichever check sees it first
            RT.write(p, {"op": "id", "row": orn, "field": b["field"], "value": b["value"]}, mode="added", tier=3, source=src, accession=b.get("acc", b["value"]))
    for field, value in (("provenance", "literature"), ("KEGG_ID", "C00001")):  # a valid source and accession, the field itself is wrong
        with pytest.raises(RT.WriteRefused):
            RT.write(p, {"op": "id", "row": orn, "field": field, "value": value}, mode="added", tier=3, source="kegg", accession="C00001")
    mk = next(c for c in p["entities"]["compounds"] if c["name"] == "MK-x")
    mk["mapped_ids"] = {"KEGG": "C00077"}  # an upper-case key still fills the slot
    mk_before = blob(mk)
    with pytest.raises(RT.WriteRefused):
        RT.write(p, {"op": "id", "row": mk, "field": "kegg_id", "value": "C00099"}, mode="added", tier=3, source="kegg", accession="C00099")
    assert blob(mk) == mk_before
    paper_row = next(c for c in p["entities"]["compounds"] if c["name"] == "glutamate")
    with pytest.raises(RT.WriteRefused):  # a paper row never gets a source_route (its PWML action would drop the row)
        RT.write(p, {"op": "label", "row": paper_row}, mode="added", tier=3, source="chebi", accession="29985")
    assert "source_route" not in paper_row and orn.get("chebi_id") is None
    assert RT.write(p, {"op": "id", "row": orn, "field": "chebi_id", "value": "CHEBI:15729"}, mode="added", tier=3, source="chebi", accession="15729")


def test_n5_after_a_rollback_the_section_lists_the_steps_whose_rhea_results_are_gone(stages):
    p = payload()
    ST.apply_output_stages(p, ctx())
    report = {"output_stages": {RT.STAGE_REPORT: copy.deepcopy(p[RT.SECTION_KEY])}}
    for rx in p["processes"]["reactions"]:
        rx.pop("completion", None)
    sec = RT.rolled_back_section(report, p)
    assert sec["not_checked"]["missing_participant"]["count"] == 4 and "rolled back" in sec["rolled_back_note"]
    assert RT.rolled_back_section(report)["not_checked"] == report["output_stages"][RT.STAGE_REPORT]["not_checked"]  # without a payload: as it was


def test_n5_the_real_seam_puts_the_not_checked_list_back_after_a_refusing_resolver(stages, monkeypatch):
    p = payload()
    report = {"output_stages": {RT.STAGE_REPORT: dict(RT.build_section(p, RT.Gate(ctx()), TODAY))}}
    for rx in p["processes"]["reactions"]:
        rx.pop("completion", None)
    p.pop(RT.SECTION_KEY, None)
    fp._restore_router_report(p, report)
    assert p[RT.SECTION_KEY]["rolled_back"] is True and p[RT.SECTION_KEY]["not_checked"]["missing_participant"]["count"] == 4


def test_n6_candidates_seen_and_refused_have_their_own_status_word():
    g = RT.make_gap("missing_id", "x", "w")
    g["tries"] = [RT.make_try(3, "uniprot", RT.SEARCHED_NOTHING, "organism_mismatch", "x", candidates=[{"accession": "P1"}])]
    assert RT.gap_status(g) == "open_candidates_refused"
    g["tries"].append(RT.make_try(3, "kegg", RT.NOT_CHECKED, "offline"))
    assert RT.gap_status(g) == "open_partly_not_checked"  # an unchecked source still wins the word


def test_r4_oq42_gaps_of_one_molecule_and_step_stay_separate_and_say_who_searched(stages, monkeypatch):
    mod = types.ModuleType("t2pw.service.final_payload_compartment_gaps")
    mod.find_gaps = lambda p, lookup: ([{"molecule": "ornithine", "used_in": "matrix", "used_by": ["OTC reaction"], "made_in": ["cytosol"], "reason": "states_unmerged"},
                                        {"molecule": "ornithine", "used_in": "cytosol", "used_by": ["OTC reaction"], "made_in": ["matrix"],
                                         "reason": "no_database_transport_record"}], {})
    mod.enabled = lambda: True
    monkeypatch.setitem(sys.modules, "t2pw.service.final_payload_compartment_gaps", mod)
    p = payload()
    ST.apply_output_stages(p, ctx())
    gs = gaps_of(p, "missing_place_or_transport")
    assert len(gs) == 2 and {g["why"] for g in gs} == {"states_unmerged", "no_database_transport_record"}
    assert all(g["handled_by"] == "compartment_gaps" and g["tries"] == [] for g in gs)  # no pathbank / reactome row that reads "not checked"
    assert {RT.gap_status(g) for g in gs} == {"open_handled_by_compartment_gaps"}  # not "open_not_looked": the router claims no search of its own



# ======================================================================================================================================
# core-A review 3 (P1-P5)
# ======================================================================================================================================

def test_p1_a_uniprot_id_is_written_in_the_field_the_clean_model_reads():
    from t2pw.clean_model.model import Protein
    p = payload()
    row = {"name": "OTC2"}
    p["entities"]["proteins"].append(row)
    with pytest.raises(RT.WriteRefused):  # the model knows only "uniprot": a "uniprot_id" would read closed and show nothing
        RT.write(p, {"op": "id", "row": row, "field": "uniprot_id", "value": "P00480"}, mode="added", tier=3, source="uniprot", accession="P00480")
    assert RT.write(p, {"op": "id", "row": row, "field": "uniprot", "value": "P00480"}, mode="added", tier=3, source="uniprot", accession="P00480")
    assert Protein.from_raw(row).uniprot.value == "P00480" and RT.protein_id(row) == "P00480"


def _record_down(pl, cx, gate):
    gaps = {g["element"]: g for g in RT.find_missing_ids(pl)}
    gate.record(gaps["OTC"], RT.make_try(3, "uniprot", RT.NOT_CHECKED, "source_down", "gene OTC human"))
    return {"written": 0}


def test_p2_a_planned_row_never_replaces_what_a_lookup_recorded(stages, monkeypatch):
    hide_plugins(monkeypatch, "outer")
    mod = types.ModuleType("t2pw.service.final_payload_router_lookups")
    mod.fill_ids = _record_down
    monkeypatch.setitem(sys.modules, "t2pw.service.final_payload_router_lookups", mod)
    p = payload()
    ST.apply_output_stages(p, ctx())

    def uni():
        g = next(x for x in gaps_of(p, "missing_id") if x["element"] == "OTC")
        return next(t for t in g["tries"] if t["source"] == "uniprot")

    assert (uni()["reason"], uni()["query"]) == ("source_down", "gene OTC human") and not uni().get("planned")
    once = copy.deepcopy(p[RT.SECTION_KEY])
    RT.source_router_report(p, ctx())  # the report stage alone: a planned row is made up again for uniprot
    assert p[RT.SECTION_KEY] == once
    assert ST.non_idempotent_stages(p, ctx()) == []
    mod.fill_ids = lambda pl, cx, g: {"written": 0}  # a later run records nothing
    ST.apply_output_stages(p, ctx(fetcher=None))
    assert (uni()["reason"], uni()["query"]) == ("source_down", "gene OTC human")  # the old record survives a closed gate
    monkeypatch.setenv(RT.MODE_SWITCH, "report")
    ST.apply_output_stages(p, ctx())
    assert (uni()["reason"], uni()["query"]) == ("source_down", "gene OTC human")  # ... and a pass in report mode
    # a planned row still replaces an older planned one, and a new recorded outcome replaces an old not_checked
    a = [dict(RT.make_try(3, "kegg", RT.NOT_CHECKED, "offline"), planned=True)]
    assert RT._merge_tries(a, [dict(RT.make_try(3, "kegg", RT.NOT_CHECKED, "no_fetcher"), planned=True)])[0]["reason"] == "no_fetcher"
    assert RT._merge_tries([RT.make_try(3, "kegg", RT.NOT_CHECKED, "source_down")], [RT.make_try(3, "kegg", RT.NOT_CHECKED, "budget_spent")])[0]["reason"] == "budget_spent"


def test_p3_an_id_the_cross_check_refused_is_never_written_back_and_a_broken_lineage_leaves_the_row_alone():
    p = payload()
    row = next(c for c in p["entities"]["compounds"] if c["name"] == "ornithine")
    row["rejected_mapped_ids"] = {"chebi": "CHEBI:15422"}
    before = blob(row)
    for v in ("15422", "CHEBI:15422"):
        with pytest.raises(RT.WriteRefused):
            RT.write(p, {"op": "id", "row": row, "field": "chebi_id", "value": v}, mode="added", tier=3, source="chebi", accession="15422")
    assert blob(row) == before
    row2 = next(c for c in p["entities"]["compounds"] if c["name"] == "gas")
    row2.pop("no_database_id")
    from t2pw.pipeline import lineage as LIN
    row2[LIN.LINEAGE_KEY] = [{"stage": "chebi_crosscheck", "origin": "database_grounded", "support": "direct", "paper_explicit": "not_explicit", "reason": "r",
                              "review_required": False, "sources": []}]
    before2 = blob(row2)
    with pytest.raises(Exception) as ei:
        RT.write(p, {"op": "id", "row": row2, "field": "chebi_id", "value": "16526"}, mode="added", tier=3, source="chebi", accession="16526")
    assert blob(row2) == before2  # not half written: no id, no router_ids
    ok = next(c for c in p["entities"]["compounds"] if c["name"] == "glutamine")
    assert RT.write(p, {"op": "id", "row": ok, "field": "hmdb_id", "value": "HMDB0000641"}, mode="added", tier=3, source="hmdb", accession="HMDB0000641")
    assert not RT.write(p, {"op": "id", "row": ok, "field": "hmdb_id", "value": "HMDB0000641"}, mode="added", tier=3, source="hmdb", accession="HMDB0000641")


def test_p4_an_id_the_cross_check_dropped_again_is_no_source_and_no_tier():
    p = payload()
    row = next(c for c in p["entities"]["compounds"] if c["name"] == "ornithine")
    RT.write(p, {"op": "id", "row": row, "field": "chebi_id", "value": "15729"}, mode="added", tier=3, source="chebi", accession="15729")
    assert [x["scope"] for x in RT.sources_of(row)] == ["id"] and RT._labelled_counts(p) == {"online_database": 1}
    row.pop("chebi_id")  # what OQ-18's _drop does
    assert RT.sources_of(row) == [] and RT._labelled_counts(p) == {}


# core-A review 4, B5 (OQ-41 side): the other blockers (B1 to B4) are the source router's own and are not part of F12
def test_b5_oq41_does_not_merge_a_step_the_router_wrote_into_a_paper_step(monkeypatch):
    monkeypatch.setenv(R.CONSOLIDATION_SWITCH, "1")
    p = {"entities": {"compounds": [cmp_("pimeloyl-CoA", chebi_id="1"), cmp_("KAPA", chebi_id="2")], "proteins": [{"name": "BioF"}, {"name": "BioX"}], "protein_complexes": []},
         "processes": {"reactions": [{"name": "KAPA synthesis", "inputs": ["pimeloyl-CoA"], "outputs": ["KAPA"], "evidence": QUOTE, "enzymes": [{"name": "BioF"}]}],
                       "transports": [], "interactions": []}}
    assert RT.write(p, {"op": "new_reaction", "row": {"name": "pimeloyl-CoA to KAPA", "inputs": ["pimeloyl-CoA"], "outputs": ["KAPA"], "enzymes": [{"name": "BioX"}]}},
                    mode="added", tier=3, source="reactome", accession="R-HSA-5")
    before = copy.deepcopy(p)
    R.consolidate_reactions(p, ctx(fetcher=None))
    rx = p["processes"]["reactions"]
    assert [r["name"] for r in rx] == ["KAPA synthesis", "pimeloyl-CoA to KAPA"]  # nothing merged
    assert rx[0]["enzymes"] == [{"name": "BioF"}] and "source_route" in rx[1] and rx == before["processes"]["reactions"]
    # a paper step the router added a participant to is left alone too
    q = copy.deepcopy(before)
    q["processes"]["reactions"][0]["router_added"] = [{"side": "input", "slot": 1, "name": "ATP", "tier": 3, "source": "reactome", "accession": "R-HSA-5"}]
    R.consolidate_reactions(q, ctx(fetcher=None))
    assert len(q["processes"]["reactions"]) == 2
