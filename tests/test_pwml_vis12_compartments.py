"""VIS-12: root compartment boxes are ordered by the transports between them (src/t2pw/pwml/layout.py, arrange / nest)."""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import t2pw.pwml.layout as lay  # noqa: E402
from test_pwml_vis5_layout import _chain, _cl, _ids  # noqa: E402

KINDS = {1: "golgi", 2: "lysosome", 3: "peroxisome", 4: "vacuole"}


def _items():
    """Four organelle boxes: 1 (long chain) and 2 (chain) are big; 3 and 4 hold one compound each; transports 1->4, 2->3 (x2)."""
    comps, prots, pcvs, edges, rvs = _chain(4, state=1, first_id=1)
    c2, p2, v2, e2, r2 = _chain(3, state=2, first_id=11)
    for p_ in p2:
        p_["id"] += 100
        p_["protein-id"] += 100
    for pc in v2:
        pc["id"] += 100
        for m in pc["protein_complex_protein_visualizations"]:
            m["id"] += 100
            m["protein-location-id"] += 100
    for e in e2:
        e["id"] += 100
    for r, pc in zip(r2, range(3)):
        r["id"] += 100
        r["reaction-id"] += 100
        r["reaction_enzyme_visualizations"] = [{"protein-complex-visualization-id": 400 + pc}]
        for m in r["reaction_compound_visualizations"]:
            m["edge-id"] += 100
    comps += c2 + [_cl(21, 3), _cl(22, 4), _cl(23, 3)]
    edges += e2 + [{"id": 900 + i, "path": "M0 0", "hidden": False, "options": "{}"} for i in range(6)]
    tv = [{"id": 950 + k, "transport-id": k, "transport_transporter_visualizations": [],
           "transport_compound_visualizations": [{"compound-location-id": a, "edge-id": 900 + 2 * k, "side": "Left"},
                                                 {"compound-location-id": b, "edge-id": 901 + 2 * k, "side": "Right"}]}
          for k, (a, b) in enumerate(((5, 22), (14, 21), (13, 23)))]
    return {"biological-states": [{"id": i, "name": f"s{i}", "subcellular-location-id": 10 + i} for i in KINDS],
            "subcellular-locations": [{"id": 10 + i, "name": n} for i, n in KINDS.items()],
            "compounds": [{"id": c["compound-id"], "name": f"C{c['id']}"} for c in comps],
            "proteins": [{"id": p_["protein-id"], "name": f"E{p_['id']}"} for p_ in prots + p2],
            "compound-locations": comps, "protein-locations": prots + p2, "protein-complex-visualizations": pcvs + v2,
            "edges": edges, "reaction-visualizations": rvs + r2, "transport-visualizations": tv}


def _cargo_distance(items):
    loc = {l["id"]: l for l in items["compound-locations"]}
    ctr = lambda i: (float(loc[i]["x"]) + 100, float(loc[i]["y"]) + 95)  # noqa: E731
    return sum(math.dist(ctr(a), ctr(b)) for a, b in ((5, 22), (14, 21), (13, 23)))


def _run(arrange):
    items = _items()
    lay._relayout(items, _ids(), None, None, arrange=arrange)
    return items


def test_arranged_boxes_keep_every_record_and_id():
    plain, arranged = _run(0), _run(1)
    for sec in ("compound-locations", "edges", "reaction-visualizations", "transport-visualizations"):
        assert [r["id"] for r in plain[sec]] == [r["id"] for r in arranged[sec]]


def test_the_best_arrangement_is_not_farther_from_its_cargo_than_the_plain_order():
    plain = _cargo_distance(_run(0))
    assert min(_cargo_distance(_run(n)) for n in (1, 2, 3)) < plain


def _canvas(items, **kw):
    ids = _ids()
    w, h = lay.relayout(items, ids, None, None)
    return w, h


def test_relayout_is_deterministic():
    import json
    a, b = _items(), _items()
    wa, wb = _canvas(a), _canvas(b)
    assert wa == wb and json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_the_chooser_never_returns_a_costlier_layout_than_the_plain_one():
    plain = _items()
    w, h = lay._relayout(plain, _ids(), None, None)
    chosen = _items()
    cw, ch = lay.relayout(chosen, _ids(), None, None)
    assert lay._layout_cost(chosen, cw, ch) <= lay._layout_cost(plain, w, h) + 1e-6


def test_a_variant_whose_edges_grow_too_much_is_not_taken(monkeypatch):
    monkeypatch.setattr(lay, "COMP_LEN_GROWTH", -0.99)  # no variant can be that much shorter
    capped, plain = _items(), _items()
    lay.relayout(capped, _ids(), None, None)
    first = lay.LAYOUT_CANDIDATES[0]
    monkeypatch.setattr(lay, "LAYOUT_CANDIDATES", (first,))
    lay._relayout(plain, _ids(), None, None, *first)
    pos = lambda it: [(l["x"], l["y"]) for l in it["compound-locations"]]  # noqa: E731
    assert pos(capped) == pos(plain) or lay._edge_total(capped) <= lay._edge_total(plain) * 1.0001
