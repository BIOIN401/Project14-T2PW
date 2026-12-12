"""OFFLINE DEFAULT-PATH TEST (D-W23 a, FINAL-PAYLOAD-P5 sec. 0.2 / review R3-2): the REAL defaults, end to end.

``tests/equivalence/llm_replay.py`` pins ``T2PW_FINAL_PAYLOAD=0`` and ``T2PW_PWML_LAYOUT=v1`` for the two equivalence files
(they compare against a recorded run made before those defaults flipped). This file replays the same recorded case with BOTH
variables left UNSET, i.e. final payload on and layout v2, through the whole default path (the real app and the real
``run_pathway``), with the final payload's network fetcher faked as a dead network (every request a ``FetchError``), so no
request leaves the machine. It asserts that the run completes, writes a PWML, the final payload ran and failed open, the app
and ``run_pathway`` arms agree on the PWML bytes and the canonical payload, and the PWML is v2 layout.

RUN IT IN ITS OWN PROCESS (one pytest invocation naming only this file), like the two equivalence files:
``harness.replay_env`` refuses a process that already imported the LLM client.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from equivalence import harness, llm_replay  # noqa: E402


class _DeadNetwork:
    """Stands in for ``UrllibFetcher``: records the request, then fails like an unreachable network."""

    timeout, retries = 30.0, 3
    urls: list = []

    def __init__(self, throttle=None) -> None:
        pass

    def _go(self, url, params=None):
        from t2pw.clean_model.fill.http import FetchError

        type(self).urls.append(url)
        raise FetchError("network unreachable (offline default-path test)")

    get_json = get_text = _go


@pytest.fixture(scope="module")
def default_path(tmp_path_factory):
    fixture = harness.load_fixture()
    mp = pytest.MonkeyPatch()
    try:
        harness.replay_env(mp, fixture)
        # The two defaults under test: unset, exactly as a deployment without the variables runs.
        mp.delenv("T2PW_FINAL_PAYLOAD", raising=False)
        mp.delenv("T2PW_PWML_LAYOUT", raising=False)
        mp.setattr("t2pw.clean_model.fill.http.UrllibFetcher", _DeadNetwork)
        mp.setattr("t2pw.clean_model.fill.cache.Cache._path", lambda self, key: None)  # memory-only cache
        import os

        from t2pw.pwml.layout import layout_version
        from t2pw.service.final_payload import final_payload_enabled

        # read here: tests/conftest.py re-pins T2PW_FINAL_PAYLOAD=0 for every test function, after this module fixture ran
        defaults = {"unset": "T2PW_FINAL_PAYLOAD" not in os.environ and "T2PW_PWML_LAYOUT" not in os.environ,
                    "final_payload": final_payload_enabled(), "layout": layout_version()}
        base = tmp_path_factory.mktemp("equivalence_default_path")
        app = harness.run_app_arm(base / "app", llm_replay.Cassette("replay", fixture["entries"]), 240.0, fixture["case"])
        app_requests = len(_DeadNetwork.urls)
        pathway = harness.run_pathway_arm(app, base / "pathway", llm_replay.Cassette("replay", fixture["entries"]),
                                          fixture["case"])
        yield {"defaults": defaults, "app": app, "pathway": pathway, "app_requests": app_requests, "all_requests": len(_DeadNetwork.urls)}
    finally:
        mp.undo()


def test_the_defaults_are_final_payload_on_and_layout_v2(default_path):
    assert default_path["defaults"] == {"unset": True, "final_payload": True, "layout": "v2"}


def test_the_run_completes_and_writes_a_pwml(default_path):
    app, pathway = default_path["app"], default_path["pathway"]
    assert app["outcome"]["status"] == "pass" and app["xml"], app["outcome"]
    assert pathway["result"]["status"] == "pass" and pathway["xml"], pathway["result"]


def test_the_final_payload_ran_on_both_arms_and_failed_open(default_path):
    # each arm reached the (faked, dead) network, so the default hook ran; neither run failed because of it
    assert default_path["app_requests"] > 0 and default_path["all_requests"] > default_path["app_requests"]
    for arm in (default_path["app"], default_path["pathway"]):
        assert arm["misses"] == [] and arm["refused"] == [], (arm["misses"][:3], arm["refused"][:5])  # nothing left the machine
        assert [row for row in arm["unused"] if row[0] == "llm"] == []
    from t2pw.service.final_payload import FINAL_PAYLOAD_FILL_FIELD

    assert FINAL_PAYLOAD_FILL_FIELD not in (default_path["app"]["canonical_payload"] or {})  # a dead network fills nothing


def test_the_app_and_run_pathway_agree(default_path):
    app, pathway = default_path["app"], default_path["pathway"]
    assert pathway["xml"] == app["xml"]
    assert app["canonical_payload"] and pathway["canonical_payload"] == app["canonical_payload"]
    assert pathway["pwml_files"] == app["pwml_files"]


def test_the_pwml_is_layout_v2(default_path):
    # The writer always emits the (possibly empty) <membrane-visualizations/> section, so a substring test would also pass for v1.
    # v2 adds one membrane-visualization and one label-location per compartment; v1 leaves both sections empty.
    from lxml import etree

    root = etree.fromstring(default_path["app"]["xml"])
    assert len(root.findall(".//membrane-visualizations/membrane-visualization")) > 0
    assert len(root.findall(".//label-locations/label-location")) > 0


# OQ-12b (b), PO ruling 2026-12-12: the final payload takes the species off PathBank's "Unknown" placeholder protein (D-W24 7c, L8),
# keeps it under a lookup field no biology reader reads, and records what it did.  The recorded run was made before that step, so
# these are the leaves that step changes on the sour fixture (protein 5 is the Unknown protein; the guard test below checks that),
# named one by one.  Every other difference still fails.
_UNKNOWN = "/entities/proteins/5"
PLACEHOLDER_LEAVES_REMOVED = {f"{_UNKNOWN}/{k}" for k in ("organism", "pathbank_species_id", "species", "species_id", "taxonomy_id")}
_ROLE = "PathWhiz lookup key binding PathBank record 9659; not the enzyme's species (D-W24 7c, L8)"
_NOT_ASSERTED = "D-W24 7c, L8: PathBank's Unknown record stands for an unidentified enzyme; no species is asserted for it"
# path -> the value the replay must hold there (review S1: a wrong value at a named path turns the test red)
PLACEHOLDER_LEAVES_ADDED = {
    f"{_UNKNOWN}/pathwhiz_lookup_species/name": "Arabidopsis thaliana", f"{_UNKNOWN}/pathwhiz_lookup_species/pathbank_species_id": 4,
    f"{_UNKNOWN}/pathwhiz_lookup_species/species_id": 4, f"{_UNKNOWN}/pathwhiz_lookup_species/taxonomy_id": "3702",
    f"{_UNKNOWN}/pathwhiz_lookup_species/role": _ROLE, f"{_UNKNOWN}/species_not_asserted": _NOT_ASSERTED,
    "/final_payload_evidence/decision": "D-W24 6, L8", "/final_payload_evidence/paper_text": True,
    "/final_payload_evidence/flagged_elements": 0,
    "/final_payload_evidence/placeholder_species_removed/0": "Arabidopsis thaliana"}  # the evidence record exists because a species was removed

# OQ-12b item 6 (PO ruling 2026-12-12): a complex with no members and no known species (``cross_species_placeholder``) loses the
# placeholder's own species the same way (complex 3, "voltage-gated Ca++ channel"); the lookup key stays under the same field.
_CX = "/entities/protein_complexes/3"
PLACEHOLDER_LEAVES_REMOVED |= {f"{_CX}/{k}" for k in ("organism", "pathbank_species_id", "species", "species_id")}
PLACEHOLDER_LEAVES_ADDED.update({
    f"{_CX}/pathwhiz_lookup_species/name": "Arabidopsis thaliana", f"{_CX}/pathwhiz_lookup_species/pathbank_species_id": 4,
    f"{_CX}/pathwhiz_lookup_species/taxonomy_id": "3702",
    f"{_CX}/pathwhiz_lookup_species/role": "PathWhiz lookup key of the placeholder member; not the complex's species (D-W24 7c, L8)",
    f"{_CX}/species_not_asserted": "D-W24 7c, L8: the complex has no known members and no species; no species is asserted for it"})

# OQ-12b, a SECOND group the ruling did not name (reported to the coordinator): the new recording names two taste-cell states twice
# ("Type III cell ..." beside "... of Type III cell"), and the default-ON state merge folds the duplicates (``final_payload_merge``).
# Rows 9 and 11 are folded into 6 and 7, so rows 10 and 11 vanish, 8 and 9 take the next rows' content, and five references are
# re-pointed.  Named leaf by leaf; the ``final_payload_merge`` record the step writes is allowed as a prefix, like the title record.
MERGE_LEAVES_REMOVED = {f"/biological_states/{i}/{k}" for i, ks in {
    9: ("cell_type",), 10: ("cell_type", "evidence", "name", "species", "subcellular_location", "tissue"),
    11: ("evidence", "name", "species", "subcellular_location", "tissue")}.items() for k in ks}
MERGE_LEAVES_ADDED = {"/biological_states/6/aliases/0": "Type III cell apical membrane",
                      "/biological_states/7/aliases/0": "Type III cell synaptic vesicle"}
_VESICLE, _APICAL = "Synaptic vesicle in Type III cell", "Apical membrane of Type III cell"
MERGE_LEAVES_CHANGED = {  # path -> the value after the merge
    "/biological_states/8/evidence": "entering H+ ions directly depolarize the taste cells",
    "/biological_states/8/name": "Type III cell cytosol", "/biological_states/8/subcellular_location": "cytosol",
    "/biological_states/9/evidence": "permeation of H+ through an apical ion channel",
    "/biological_states/9/name": "Extracellular space near taste bud", "/biological_states/9/subcellular_location": "extracellular",
    "/element_locations/compound_locations/9/biological_state": _VESICLE, "/element_locations/protein_locations/6/biological_state": _APICAL,
    "/element_locations/protein_locations/7/biological_state": _APICAL, "/entities/compounds/1/element_states/3/biological_state": _VESICLE,
    "/processes/transports/3/from_biological_state": _VESICLE}
_ADDED_PREFIXES = ("/final_payload_pathway/", "/final_payload_merge/")


def unexplained_differences(live: dict, new: dict) -> list:
    """Every leaf difference between the recorded live payload and the replayed default-path payload that the default-ON final
    payload does not explain: the ``retrieved_at`` stamps, the title and merge records, and the leaves named above."""

    a, b = harness.leaves(live), harness.leaves(new)
    expected = {**PLACEHOLDER_LEAVES_ADDED, **MERGE_LEAVES_ADDED}
    out = [("removed", k) for k in sorted(set(a) - set(b)) if k not in PLACEHOLDER_LEAVES_REMOVED | MERGE_LEAVES_REMOVED]
    out += [("added", k) for k in sorted(set(b) - set(a))
            if not k.startswith(_ADDED_PREFIXES) and (k not in expected or b[k] != expected[k])]
    out += [("changed", k) for k in sorted(set(a) & set(b))
            if a[k] != b[k] and not k.endswith("/retrieved_at") and (k not in MERGE_LEAVES_CHANGED or b[k] != MERGE_LEAVES_CHANGED[k])]
    return out


def test_the_app_payload_is_the_recorded_live_payload_plus_the_final_payload_title(default_path):
    """Against the recorded live run (made with the final payload off): the same leaves, except the ``retrieved_at`` stamps (live
    wall-clock times; the replay freezes the clock), the ``final_payload_pathway`` record the default-ON title step adds (a dead
    network falls back to the paper's own title), the Unknown placeholder's species (D-W24 7c) and the state merge (see above).
    Nothing else may differ."""

    live = harness.load_fixture()["recorded"]["canonical_payload"]
    assert unexplained_differences(live, default_path["app"]["canonical_payload"]) == []


def _live():
    return harness.load_fixture()["recorded"]["canonical_payload"]


def test_the_placeholder_leaves_are_those_of_the_unknown_protein():
    row = _live()["entities"]["proteins"][5]
    assert row["name"] == "Unknown" and row["mapping_meta"]["chosen_rule"] == "pathbank_unknown_protein_fallback"
    assert {k for k in harness.leaves(row, _UNKNOWN)} >= {k for k in PLACEHOLDER_LEAVES_REMOVED if k.startswith(_UNKNOWN)}


def _explained(live):
    """The recorded payload after the three default-ON steps that explain every named leaf, run by the product's own functions."""

    import copy

    from t2pw.service.final_payload_evidence import _strip_complex_placeholder_species, strip_placeholder_species
    from t2pw.service.final_payload_merge import merge_states_and_duplicates

    new = copy.deepcopy(live)
    merge_states_and_duplicates(new)
    assert strip_placeholder_species(new) == ["Arabidopsis thaliana"]
    assert _strip_complex_placeholder_species(new) == ["Arabidopsis thaliana"]
    return new


def test_the_real_steps_change_exactly_the_named_leaves():
    """Not a hand-made list: the product's own merge, protein strip and complex strip, run on the recorded payload, give a payload
    with no unexplained difference, and the removed and added placeholder leaves equal the named ones exactly, value for value."""

    live = _live()
    new = _explained(live)
    assert unexplained_differences(live, new) == []
    a, b = harness.leaves(live), harness.leaves(new)
    assert {k for k in set(a) - set(b) if "/biological_states/" not in k} == PLACEHOLDER_LEAVES_REMOVED
    added = {k: b[k] for k in set(b) - set(a) if k.startswith(("/entities/", "/biological_states/")) and "/aliases/" not in k}
    assert added == {k: v for k, v in PLACEHOLDER_LEAVES_ADDED.items() if k.startswith("/entities/")}
    assert {k: b[k] for k in MERGE_LEAVES_CHANGED} == MERGE_LEAVES_CHANGED


@pytest.mark.parametrize("mutate", [
    lambda p: p["entities"]["proteins"][0].__setitem__("species", "Homo sapiens"),          # another protein's species
    lambda p: p["entities"]["proteins"][5].__setitem__("name", "Kir2.1"),                   # the placeholder's own name
    lambda p: p["entities"]["proteins"][5].__setitem__("taxonomy_id", "9606"),              # a placeholder leaf, wrong value
    lambda p: p["entities"]["proteins"][5].__setitem__("note", "extra"),                    # a new leaf on the placeholder
    lambda p: p["entities"]["proteins"][5]["pathwhiz_lookup_species"].__setitem__("name", "Homo sapiens"),  # wrong lookup species
    lambda p: p["entities"]["protein_complexes"][3]["pathwhiz_lookup_species"].__setitem__("name", "Homo sapiens"),
    lambda p: p["entities"]["protein_complexes"][3].__setitem__("species", "Homo sapiens"),  # a species on the stripped complex
    lambda p: p["entities"]["proteins"].pop(1),                                             # a removed protein
    lambda p: p["processes"]["transports"][0].__setitem__("from_biological_state", "x"),   # an unrelated reference
    lambda p: p["entities"]["protein_complexes"][0].__setitem__("species", "Homo sapiens"),  # another complex's species
    # review S1: a re-pointed reference that points at a wrong place, or a merged state that says something else
    lambda p: p["processes"]["transports"][3].__setitem__("from_biological_state", "Synaptic cleft"),
    lambda p: p["element_locations"]["protein_locations"][6].__setitem__("biological_state", "Type III cell cytosol"),
    lambda p: p["biological_states"][8].__setitem__("subcellular_location", "extracellular"),
], ids=["other-protein-species", "placeholder-name", "placeholder-leaf-value", "placeholder-new-leaf", "lookup-species",
        "complex-lookup-species", "complex-species-back", "protein-removed", "unrelated-reference", "other-complex-species",
        "transport-wrong-place", "protein-location-wrong-state", "state-wrong-location"])
def test_an_unrelated_difference_still_turns_the_comparison_red(mutate):
    live = _live()
    new = _explained(live)
    assert unexplained_differences(live, new) == []  # the explained differences alone are green
    mutate(new)
    assert unexplained_differences(live, new) != []
