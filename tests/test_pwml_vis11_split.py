"""VIS-11: a currency compound and a transporter are drawn once per use (src/t2pw/pwml/layout.py _split_shared / _renumber)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import t2pw.pwml.layout as lay  # noqa: E402
from t2pw.pwml.layout import relayout  # noqa: E402
from test_pwml_vis5_layout import _chain, _cl, _ids  # noqa: E402


def _items(transports=False):
    comps, prots, pcvs, edges, rvs = _chain(3)
    comps.append(_cl(50, 1))  # ATP, used by reactions 0 and 1 through one location
    for i in (0, 1):
        edges.append({"id": 700 + i, "path": "M0 0", "hidden": False, "options": '{"start_arrow": false}'})
        rvs[i]["reaction_compound_visualizations"].append({"compound-location-id": 50, "edge-id": 700 + i, "side": "Left"})
    items = {"biological-states": [{"id": 1, "name": "cytosol state", "subcellular-location-id": 11}],
             "subcellular-locations": [{"id": 11, "name": "cytosol"}],
             "compounds": [{"id": c["compound-id"], "name": "ATP" if c["id"] == 50 else f"C{c['id']}"} for c in comps],
             "proteins": [{"id": 100 + i, "name": f"E{i}"} for i in range(3)],
             "compound-locations": comps, "protein-locations": prots, "protein-complex-visualizations": pcvs,
             "edges": edges, "reaction-visualizations": rvs}
    if transports:  # complex visualization 300 carries two transports; compound 3 is the cargo of both
        items["edges"] += [{"id": 800 + i, "path": "M0 0", "hidden": False, "options": "{}"} for i in range(4)]
        items["transport-visualizations"] = [
            {"id": 900 + k, "transport-id": k, "transport_transporter_visualizations": [
                {"id": 950 + k, "protein-complex-visualization-id": 300}],
             "transport_compound_visualizations": [
                {"compound-location-id": 1, "edge-id": 800 + 2 * k, "side": "Left"},
                {"compound-location-id": 2, "edge-id": 801 + 2 * k, "side": "Right"}]} for k in (0, 1)]
    return items


def test_a_currency_location_shared_by_two_reactions_gets_one_copy_per_use_after_the_first():
    items = _items()
    made = lay._split_shared(items)
    atp = [l for l in items["compound-locations"] if l["compound-id"] == 50]
    uses = [m["compound-location-id"] for rv in items["reaction-visualizations"] for m in rv["reaction_compound_visualizations"]
            if m["edge-id"] in (700, 701)]
    assert len(atp) == 2 and len(set(uses)) == 2 and uses[0] == 50 and uses[1] in made
    assert [l["id"] for l in items["compound-locations"] if l["compound-id"] != 50] == [1, 2, 3, 4]  # nothing else moves
    assert len(items["compounds"]) == 5 and len(items["edges"]) == 8  # no entity or edge record is added


def test_a_non_currency_compound_stays_one_location():
    items = _items()
    items["compounds"][-1]["name"] = "lipid X"
    assert lay._split_shared(items) == {} and len(items["compound-locations"]) == 5


def test_a_transporter_used_by_two_transports_is_copied_with_its_subunit_and_location():
    items = _items(transports=True)
    lay._split_shared(items)
    t0, t1 = [tv["transport_transporter_visualizations"][0] for tv in items["transport-visualizations"]]
    assert t0["protein-complex-visualization-id"] == 300 and t1["protein-complex-visualization-id"] != 300
    new = next(p for p in items["protein-complex-visualizations"] if p["id"] == t1["protein-complex-visualization-id"])
    sub = new["protein_complex_protein_visualizations"][0]
    assert sub["id"] != 400 and sub["protein-location-id"] != 100
    twin = next(l for l in items["protein-locations"] if l["id"] == sub["protein-location-id"])
    assert twin["protein-id"] == 100 and twin["biological-state-id"] == 1


def test_relayout_gives_real_ids_and_draws_each_use_at_its_own_place():
    items = _items(transports=True)
    ids = _ids()
    relayout(items, ids)
    all_ids = [it["id"] for sec in ("compound-locations", "protein-locations", "protein-complex-visualizations") for it in items[sec]]
    assert len(all_ids) == len(set(all_ids)) and max(all_ids) < lay.SPLIT_BASE and min(i for i in all_ids if i > 1000) > 1000
    ts = [tv["transport_transporter_visualizations"][0]["protein-complex-visualization-id"] for tv in items["transport-visualizations"]]
    assert ts[0] != ts[1]
    locs = {l["id"]: l for l in items["protein-locations"]}
    pl = {p["id"]: p for p in items["protein-complex-visualizations"]}
    spots = {(locs[pl[t]["protein_complex_protein_visualizations"][0]["protein-location-id"]]["x"],
              locs[pl[t]["protein_complex_protein_visualizations"][0]["protein-location-id"]]["y"]) for t in ts}
    assert len(spots) == 2  # two drawn transporters, not one box drawn twice


def test_hidden_binding_edges_do_not_size_the_canvas():
    items = {"edges": [{"id": 1, "path": "M0 0 C0 5000 0 5000 0 100", "hidden": True},
                       {"id": 2, "path": "M0 0 C0 10 0 10 0 20", "hidden": False}]}
    assert lay._drawn_bottom(items) < 100
