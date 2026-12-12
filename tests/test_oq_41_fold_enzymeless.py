"""OQ-41 round 8 (product owner ruling): a step with NO enzyme folds into the same step that HAS one (irino-h1: M4 and NPC were each written twice).

The enzyme and both quotes stay; the merged step is the enzyme step (its provenance). Never folded: a different direction or place, or an enzyme-less step
with two or more enzyme steps of different enzyme sets to choose from (kept and flagged). Offline, hand-made payloads, no network, no LLM.
"""
from __future__ import annotations

import copy

import pytest

from t2pw.clean_model.fill.cache import Cache
from t2pw.service import final_payload_reactions as R

STATES = [{"name": "cytosol state", "species": "Homo sapiens", "subcellular_location": "cytosol"},
          {"name": "nucleus state", "species": "Homo sapiens", "subcellular_location": "nucleus"}]


@pytest.fixture(autouse=True)
def _switches(monkeypatch):
    monkeypatch.setenv(R.CONSOLIDATION_SWITCH, "1")
    monkeypatch.delenv(R.SWITCH, raising=False)


def ctx():
    return {"fetcher": None, "cache": Cache(folder=None), "today": "2026-12-13", "chat_fn": None, "offline": True, "state": None, "organism": ""}


def enz(name, ev, prov="extracted"):
    return {"entity": name, "entity_type": "protein", "role": "catalyst", "evidence": ev, "confidence": 1.0, "provenance": prov}


def rx(name, outs, ev, enzymes=(), state=None, **kw):
    r = {"name": name, "inputs": ["irinotecan"], "outputs": list(outs), "enzymes": [copy.deepcopy(e) for e in enzymes], "scope": "core", "evidence": ev, **kw}
    if state:
        r["biological_state"] = state
    return r


def payload(rows):
    return {"biological_states": copy.deepcopy(STATES),
            "entities": {"compounds": [{"name": n, "class": "compound"} for n in ("irinotecan", "M4", "NPC")],
                         "proteins": [{"name": n, "class": "protein"} for n in ("CYP3A4", "CYP3A5", "CES1")], "protein_complexes": []},
            "processes": {"reactions": rows, "transports": [], "interactions": []}, "reaction_order": [r["name"] for r in rows]}


EV_M4, EV_M4_B = "CYP3A4/5 converts irinotecan to M4", "M4 is formed from irinotecan"
EV_NPC, EV_NPC_B = "CYP3A4/5 converts irinotecan to NPC", "NPC is formed from irinotecan"


def irino(extra=()):
    e = [enz("CYP3A4", EV_M4), enz("CYP3A5", EV_M4)]
    e2 = [enz("CYP3A4", EV_NPC), enz("CYP3A5", EV_NPC)]
    return payload([rx("CYP3A4/5-mediated conversion of irinotecan to M4", ["M4"], EV_M4, e),
                    rx("formation of M4 from irinotecan", ["M4"], EV_M4_B),
                    rx("CYP3A4/5-mediated conversion of irinotecan to NPC", ["NPC"], EV_NPC, e2),
                    rx("formation of NPC from irinotecan", ["NPC"], EV_NPC_B), *extra])


def names(p):
    return [r["name"] for r in p["processes"]["reactions"]]


def quotes_of(r):
    return " | ".join([str(r.get("evidence") or "")] + [q.get("quote", "") if isinstance(q, dict) else str(q) for q in r.get("evidence_quotes") or []])


def test_the_enzymeless_steps_fold_into_the_enzyme_steps_and_both_quotes_stay():
    p = irino()
    R.consolidate_reactions(p, ctx())
    rs = p["processes"]["reactions"]
    assert len(rs) == 2, names(p)
    for r, out, ev, evb in ((rs[0], "M4", EV_M4, EV_M4_B), (rs[1], "NPC", EV_NPC, EV_NPC_B)):
        assert r["outputs"] == [out] and r["name"].startswith("CYP3A4/5-mediated")
        assert sorted(a["entity"] for a in r["enzymes"]) == ["CYP3A4", "CYP3A5"] and all(a["provenance"] == "extracted" for a in r["enzymes"])
        q = quotes_of(r)
        assert ev in q and evb in q  # the evidence of both copies is kept
    assert {m["reaction"] for m in p[R.CONSOLIDATION_FIELD]["merged"]} == {"formation of M4 from irinotecan", "formation of NPC from irinotecan"}


def test_the_fold_is_idempotent():
    p = irino()
    R.consolidate_reactions(p, ctx())
    once = copy.deepcopy(p["processes"]["reactions"])
    R.consolidate_reactions(p, ctx())
    assert p["processes"]["reactions"] == once


def test_an_enzymeless_step_with_two_enzyme_steps_of_different_enzymes_is_kept_and_flagged_not_folded():
    p = payload([rx("CYP3A4 makes M4", ["M4"], "CYP3A4 converts irinotecan to M4", [enz("CYP3A4", "CYP3A4 converts irinotecan to M4")], reversible=False),
                 rx("CES1 makes M4", ["M4"], "CES1 converts irinotecan to M4", [enz("CES1", "CES1 converts irinotecan to M4")], reversible=True),  # two routes that stay apart
                 rx("formation of M4 from irinotecan", ["M4"], EV_M4_B)])
    R.consolidate_reactions(p, ctx())
    assert len(names(p)) == 3
    bare = next(r for r in p["processes"]["reactions"] if r["name"].startswith("formation"))
    assert any(f.get("flag") == "no_enzyme_could_fold_into_several" for f in bare["flags"])


@pytest.mark.parametrize("what", ["place", "direction", "state"])
def test_it_is_not_folded_when_the_place_or_direction_differs(what):
    e = [enz("CYP3A4", EV_M4)]
    a = rx("CYP3A4-mediated conversion of irinotecan to M4", ["M4"], EV_M4, e, state="cytosol state")
    b = rx("formation of M4 from irinotecan", ["M4"], EV_M4_B, state="nucleus state" if what != "direction" else "cytosol state")
    if what == "direction":
        b["direction"] = "<"
    if what == "state":
        b["biological_state"] = "nucleus state"
    p = payload([a, b])
    R.consolidate_reactions(p, ctx())
    assert len(names(p)) == 2


def test_a_step_with_another_product_is_not_folded():
    p = payload([rx("CYP3A4 makes M4", ["M4"], EV_M4, [enz("CYP3A4", EV_M4)]), rx("formation of NPC from irinotecan", ["NPC"], EV_NPC_B)])
    R.consolidate_reactions(p, ctx())
    assert len(names(p)) == 2


def test_a_step_that_says_it_is_the_spontaneous_route_is_a_separate_route_and_is_not_folded():
    p = payload([rx("CYP3A4 makes M4", ["M4"], EV_M4, [enz("CYP3A4", EV_M4)]), rx("spontaneous formation of M4 from irinotecan", ["M4"], "M4 also forms spontaneously")])
    R.consolidate_reactions(p, ctx())
    assert len(names(p)) == 2
