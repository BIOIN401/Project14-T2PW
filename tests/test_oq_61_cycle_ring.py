"""OQ-61: a closed cycle is drawn as a ring. Loop detection on small hand-made graphs (a loop, a chain, a loop with a branch, two loops),
the ring plan, the ring as one more candidate (gated on crossings, backward arrows and selfcheck failures), a pathway with no loop (or a
ring that loses the gate) drawn byte for byte as before, and the ring's drawing complete (selfcheck, every node and region in the
geometry the SBML layout reads, the flow one way round, the transports on the border between the two boxes)."""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import pytest

from t2pw.vision import diagram
from t2pw.vision.diagram import render as R
from t2pw.vision.drawing_model import from_payload

NS = "{http://www.w3.org/2000/svg}"


# ---- hand-made payloads ---------------------------------------------------------------------------------------------------------
def _ent(names):
    return [{"name": n} for n in names]


def _payload(mols, reactions, transports=(), states=(("cyto state", "cytoplasm"),), prots=()):
    return {"entities": {"compounds": _ent(mols), "proteins": _ent(prots), "protein_complexes": [],
                         "subcellular_locations": _ent(sorted({s[1] for s in states}))},
            "biological_states": [{"name": n, "subcellular_location": loc} for n, loc in states],
            "processes": {"reactions": list(reactions), "transports": list(transports), "interactions": []}}


def _rx(name, ins, outs, state="cyto state", enzyme=None):
    r = {"name": name, "inputs": list(ins), "outputs": list(outs), "biological_state": state}
    if enzyme:
        r["enzymes"] = [{"entity": enzyme, "entity_type": "protein", "role": "catalyst"}]
    return r


def _tr(name, cargo, a, b, carrier=None):
    t = {"name": name, "cargo": cargo, "from_biological_state": a, "to_biological_state": b}
    if carrier:
        t["transporters"] = [{"entity": carrier, "entity_type": "protein", "biological_state": a}]
    return t


def cycle(n):
    """n steps in one place, each with its enzyme: m0 -> m1 -> ... -> m(n-1) -> m0."""
    mols = [f"m{i}" for i in range(n)]
    return _payload(mols, [_rx(f"step {i}", [mols[i]], [mols[(i + 1) % n]], enzyme=f"E{i}") for i in range(n)], prots=[f"E{i}" for i in range(n)])


def chain(n):
    mols = [f"m{i}" for i in range(n + 1)]
    return _payload(mols, [_rx(f"step {i}", [mols[i]], [mols[i + 1]], enzyme=f"E{i}") for i in range(n)], prots=[f"E{i}" for i in range(n)])


def cycle_with_branch():
    p = cycle(5)
    p["entities"]["compounds"] += _ent(["side1", "side2"])
    p["processes"]["reactions"] += [_rx("branch out", ["m2"], ["side1"]), _rx("branch on", ["side1"], ["side2"])]
    return p


def two_loops():
    """Two 4-step loops that share the molecule m0 (a figure of eight)."""
    a, b = ["m0", "a1", "a2", "a3"], ["m0", "b1", "b2", "b3"]
    rxs = [_rx(f"a{i}", [a[i]], [a[(i + 1) % 4]]) for i in range(4)] + [_rx(f"b{i}", [b[i]], [b[(i + 1) % 4]]) for i in range(4)]
    return _payload(sorted(set(a + b)), rxs)


def urea(branch=True, back=True):
    """The urea cycle: ornithine -> citrulline in the matrix, citrulline out, three steps in the cytosol, ornithine back in (``back``)."""
    st = (("matrix state", "mitochondrial matrix"), ("cyto state", "cytoplasm"))
    mols = ["ornithine", "carbamoyl phosphate", "citrulline", "aspartate", "argininosuccinate", "fumarate", "arginine", "urea",
            "ATP", "AMP", "diphosphate", "water", "phosphate"]
    rxs = [_rx("OTC", ["ornithine", "carbamoyl phosphate"], ["citrulline", "phosphate"], "matrix state", "OTC"),
           _rx("ASS1", ["citrulline", "aspartate", "ATP"], ["argininosuccinate", "AMP", "diphosphate"], "cyto state", "ASS1"),
           _rx("ASL", ["argininosuccinate"], ["arginine", "fumarate"], "cyto state", "ASL"),
           _rx("ARG1", ["arginine", "water"], ["ornithine", "urea"], "cyto state", "ARG1")]
    prots = ["OTC", "ASS1", "ASL", "ARG1", "ORNT1"]
    tr = [_tr("citrulline out", "citrulline", "matrix state", "cyto state", "ORNT1")]
    if back:
        tr.append(_tr("ornithine in", "ornithine", "cyto state", "matrix state", "ORNT1"))
    if branch:
        mols += ["nitric oxide", "putrescine"]
        rxs += [_rx("NOS", ["arginine"], ["nitric oxide"], "cyto state", "NOS"), _rx("ODC", ["ornithine"], ["putrescine"], "cyto state", "ODC")]
        prots += ["NOS", "ODC"]
    return _payload(mols, rxs, tr, st, prots)


def three_places():
    """A loop through the cytosol, the matrix and the nucleus: three places."""
    st = (("cyto state", "cytoplasm"), ("mito state", "mitochondrial matrix"), ("nuc state", "nucleus"))
    mols = ["m0", "m1", "m2", "m3"]
    rxs = [_rx("A", ["m0"], ["m1"]), _rx("B", ["m1"], ["m2"], "mito state"), _rx("C", ["m2"], ["m3"], "nuc state"), _rx("D", ["m3"], ["m0"])]
    tr = [_tr("t1", "m1", "cyto state", "mito state"), _tr("t2", "m2", "mito state", "nuc state"), _tr("t3", "m3", "nuc state", "cyto state")]
    return _payload(mols, rxs, tr, st)


def model(p):
    dm, _rep = from_payload(p, "OQ-61 test")
    return dm, R.build(dm)


def loops(p):
    return R.find_loops(model(p)[1])


# ---- 1. loop detection ----------------------------------------------------------------------------------------------------------
def test_1_a_loop_is_found_with_its_steps_in_flow_order():
    m = model(cycle(5))[1]
    (lp,) = R.find_loops(m)
    assert len(lp["steps"]) == 5 and len({j.id for j in lp["steps"]}) == 5 and len(lp["mols"]) == 5
    for i, mol in enumerate(lp["mols"]):  # the molecule after step i is its product and the substrate of step i + 1
        a, b = lp["steps"][i], lp["steps"][(i + 1) % 5]
        assert any(e.kind == "prod" and e.a is a and e.b is mol for e in m.edges)
        assert any(e.kind == "sub" and e.a is mol and e.b is b for e in m.edges)


def test_1_a_chain_has_no_loop():
    assert loops(chain(6)) == []


def test_1_a_loop_of_fewer_than_four_steps_is_not_a_ring():
    assert loops(cycle(3)) == []
    assert len(loops(cycle(4))) == 1


def test_1_a_loop_with_a_branch_is_one_loop_and_the_branch_is_not_in_it():
    m = model(cycle_with_branch())[1]
    (lp,) = R.find_loops(m)
    assert len(lp["steps"]) == 5
    out = {n.id for n in m.nodes.values() if n.kind == "junction" and n.label in ("R6", "R7")}  # the two branch steps
    assert len(out) == 2 and not out & {j.id for j in lp["steps"]}


def cycle_dirs(n, dirs):
    """cycle(n) with the stated direction of step i set to dirs[i] (steps not in ``dirs`` keep the default)."""
    p = cycle(n)
    for i, d in dirs.items():
        p["processes"]["reactions"][i]["direction"] = d
    return p


def test_1_one_step_stated_backward_does_not_close_the_loop():
    # step 3 stated "<" runs m4 -> m3, so m2 -> m3 is not made: the six steps are not a ring (and not drawn as one)
    assert loops(cycle_dirs(6, {3: "<"})) == []
    assert loops(cycle_dirs(4, {1: "<"})) == []


def test_1_three_of_six_steps_stated_backward_do_not_close_the_loop():
    assert loops(cycle_dirs(6, {0: "<", 2: "<", 4: "<"})) == []


def test_1_a_reversible_step_still_links_and_a_forward_one_is_unchanged():
    assert len(loops(cycle_dirs(6, {3: "<>"}))[0]["steps"]) == 6
    assert len(loops(cycle_dirs(6, {i: ">" for i in range(6)}))[0]["steps"]) == 6
    assert len(loops(cycle_dirs(6, {i: "<>" for i in range(6)}))[0]["steps"]) == 6


def test_1_a_backward_step_off_the_loop_leaves_the_loop_alone():
    p = cycle_with_branch()
    p["processes"]["reactions"][-1]["direction"] = "<"  # the branch step, not in the loop
    assert len(loops(p)[0]["steps"]) == 5


def test_1_two_loops_are_both_found():
    found = loops(two_loops())
    assert len(found) == 2 and all(len(lp["steps"]) == 4 for lp in found)
    assert not {j.id for j in found[0]["steps"]} & {j.id for j in found[1]["steps"]}


def test_1_a_transport_counts_as_a_step_and_urea_is_one_loop_of_six():
    (lp,) = loops(urea())
    assert len(lp["steps"]) == 6 and sorted(j.jkind for j in lp["steps"]).count("transport") == 2


def test_1_urea_without_the_return_transport_is_an_open_chain():
    assert loops(urea(back=False)) == []


# ---- 2. the ring plan -----------------------------------------------------------------------------------------------------------
def test_2_a_cycle_in_one_place_is_two_arcs_of_its_drawings():
    plan, why = R.ring_pick(model(cycle(6))[1])
    assert plan is not None and not why and plan["tr"] is None and len(plan["places"]) == 1
    assert len(plan["R"]) + len(plan["L"]) == len(plan["seq"]) == 12  # six steps and six molecules
    assert not {n.id for n in plan["R"]} & {n.id for n in plan["L"]}


def test_2_urea_spans_the_matrix_and_the_cytosol_with_a_transport_at_the_top_and_the_bottom_of_the_border():
    plan, why = R.ring_pick(model(urea())[1])
    assert plan is not None, why
    top, bottom = plan["tr"]
    assert top.jkind == bottom.jkind == "transport" and top is not bottom and len(plan["places"]) == 2
    assert {n.label for n in plan["L"] if n.kind == "junction"} == {"R1"}  # the organelle's arc carries the matrix step


def test_2_a_loop_through_three_places_is_left_to_the_ordinary_layouts():
    m = model(three_places())[1]
    assert len(R.find_loops(m)) == 1
    plan, why = R.ring_pick(m)
    assert plan is None and "three" in why


def test_2_a_chain_gives_no_plan():
    plan, why = R.ring_pick(model(chain(6))[1])
    assert plan is None and why


# ---- 3. the ring as one more candidate: nothing else changes --------------------------------------------------------------------
def _no_ring(monkeypatch):
    monkeypatch.setattr(R, "ring_pick", lambda m: (None, "off"))


def _plain():
    return _payload(["alpha", "beta"], [_rx("alpha to beta", ["alpha"], ["beta"], enzyme="EnzA")], prots=["EnzA"])


@pytest.mark.parametrize("p", [chain(6), _plain(), urea(back=False), cycle(3)])
def test_3_a_pathway_without_a_loop_offers_no_ring_and_is_drawn_as_before(p, monkeypatch):
    dm = model(p)[0]
    rows = list(diagram.candidates(dm))
    assert rows and not [r for r in rows if r[0] == "ring"]
    with_code = diagram.render_svg(dm)
    _no_ring(monkeypatch)
    assert diagram.render_svg(dm) == with_code
    assert [r[3] for r in diagram.candidates(dm)] == [r[3] for r in rows]


@pytest.mark.parametrize("style", ["bands", "cell", "spine"])
def test_3_an_explicit_style_never_gets_a_ring(style, monkeypatch):
    dm = model(cycle(6))[0]
    rows = list(diagram.candidates(dm, style))
    assert rows and {r[0] for r in rows} == {style}
    with_code = diagram.render_svg(dm, style=style)
    _no_ring(monkeypatch)
    assert diagram.render_svg(dm, style=style) == with_code


def test_3_the_ring_is_taken_only_when_it_is_no_worse_and_scores_lower():
    dm = model(cycle(6))[0]
    rows = list(diagram.candidates(dm))
    best = min((r for r in rows if r[0] != "ring"), key=lambda r: r[7])
    rings = [r for r in rows if r[0] == "ring"]
    assert rings and all(r[6]["crossings"] <= best[6]["crossings"] and r[6]["backward_products"] <= best[6]["backward_products"] for r in rings)
    chosen = diagram._draw(dm)
    assert chosen[0] == "ring" and min(r[7] for r in rings) < best[7]  # a plain cycle: the ring wins
    assert chosen[1] == min(rows, key=lambda r: r[7])[3]


def test_3_a_ring_that_crosses_or_runs_backward_more_than_the_best_drawing_is_not_offered():
    dm = model(cycle(6))[0]
    rows = list(diagram.candidates(dm))
    best = min((r for r in rows if r[0] != "ring"), key=lambda r: r[7])
    assert list(diagram._ring_rows(dm, "b", best))  # as good as the best: offered
    for key in ("crossings", "backward_products"):  # the best drawing is cleaner than any ring can be
        better = best[:6] + (dict(best[6], **{key: -1}),) + best[7:]
        assert list(diagram._ring_rows(dm, "b", better)) == []


def test_3_an_ordinary_drawing_that_wins_is_byte_identical_to_the_one_without_the_ring_code(monkeypatch):
    p = cycle_with_branch()  # a loop in one place: the ring's corner arrow runs backward once, the cell drawing has none, so the ring loses the gate
    dm = model(p)[0]
    rows = list(diagram.candidates(dm))
    best = min((r for r in rows if r[0] != "ring"), key=lambda r: r[7])
    assert best[6]["backward_products"] == 0 and not [r for r in rows if r[0] == "ring"]
    with_code = diagram.render_svg(dm)
    assert "data-style=\"ring\"" not in with_code
    _no_ring(monkeypatch)
    assert diagram.render_svg(dm) == with_code


@pytest.mark.parametrize("branch", [True, False])
def test_3_the_urea_cycle_is_drawn_as_a_ring_when_that_is_no_worse_and_scores_lower(branch):
    dm = model(urea(branch=branch))[0]
    rows = list(diagram.candidates(dm))
    best = min((r for r in rows if r[0] != "ring"), key=lambda r: r[7])
    chosen = diagram._draw(dm)
    assert chosen[0] == "ring" and 'data-style="ring"' in chosen[1]
    ring = min((r for r in rows if r[0] == "ring"), key=lambda r: r[7])
    assert ring[6]["crossings"] <= best[6]["crossings"] and ring[6]["backward_products"] <= best[6]["backward_products"] and ring[7] < best[7]
    assert ring[6]["crossings"] == 0 and diagram.selfcheck(dm, chosen[1])["ok"]


def test_3_style_ring_without_a_loop_falls_back_to_the_ordinary_choice():
    dm = model(chain(6))[0]
    assert diagram.render_svg(dm, style="ring") == diagram.render_svg(dm)


# ---- 4. the ring drawing is complete --------------------------------------------------------------------------------------------
def ring_row(p, shape=None):
    dm = model(p)[0]
    rows = [r for r in diagram.candidates(dm, "ring") if r[0] == "ring" and (shape is None or r[1] == shape)]
    assert rows, "no ring row"
    return dm, rows[0]


RINGS = [cycle(6), cycle(4), cycle(9), cycle_with_branch(), two_loops(), urea(), urea(branch=False)]


@pytest.mark.parametrize("shape", R.RING_SHAPES)
@pytest.mark.parametrize("p", RINGS)
def test_4_the_ring_drawing_passes_selfcheck_and_draws_every_node_once(p, shape):
    dm, (s, o, t, svg, m, lay, q, score) = ring_row(p, shape)
    res = diagram.selfcheck(dm, svg)
    assert res == {"ok": True, "failures": []}, res["failures"]
    root = ET.fromstring(svg)
    ents = [g.get("data-ent") for g in root.iter(NS + "g") if "n" in (g.get("class") or "").split() and g.get("data-ent")]
    steps = [g.get("data-p") for g in root.iter(NS + "g") if "jn" in (g.get("class") or "").split() and g.get("data-k")]
    assert len(steps) == len({n.id for n in m.nodes.values() if n.kind == "junction"})
    assert q["node_overlaps"] == 0 and len(ents) >= len({n.ent for n in m.nodes.values() if n.kind != "junction"})


@pytest.mark.parametrize("p", [cycle(6), urea()])
def test_4_the_geometry_the_sbml_layout_reads_holds_every_node_inside_a_region(p):
    dm = model(p)[0]
    g = diagram.drawing_geometry(dm, style="ring")
    assert g["style"] == "ring" and g["nodes"] and g["regions"] and g["cell_boxes"]
    n_nodes = len(R.build(dm).nodes)
    assert len(g["nodes"]) >= n_nodes  # the layout adds the transporter pills
    held = {i for r in g["regions"] for i in r["nodes"]}
    for i, n in enumerate(g["nodes"]):
        if n["kind"] != "junction" and not n["side"] and n["comp"] is not None:  # a transporter pill sits on the border: no place of its own
            assert i in held, n["label"]  # every molecule and protein sits in a place box
        assert 0 <= n["x"] and n["x"] + n["w"] <= g["W"] and 0 <= n["y"] and n["y"] + n["h"] <= g["H"], n["label"]
    assert all(e["pts"] for e in g["edges"])


def test_4_the_flow_runs_clockwise_once_round_the_ring():
    dm, (s, o, t, svg, m, lay, q, score) = ring_row(cycle(8))
    by = {n.label: n for n in m.nodes.values() if n.kind == "junction"}
    pts = [(by[x].x, by[x].y) for x in m.ring["steps"]]  # the steps in flow order
    cx, cy = sum(x for x, _ in pts) / len(pts), sum(y for _, y in pts) / len(pts)
    ang = [math.atan2(y - cy, x - cx) for x, y in pts]
    turn = [(b - a) % (2 * math.pi) for a, b in zip(ang, ang[1:] + ang[:1])]
    assert all(0 < d < math.pi for d in turn) and abs(sum(turn) - 2 * math.pi) < 1e-6  # screen coordinates: increasing angle = clockwise


def test_4_urea_transports_sit_on_the_border_between_the_two_boxes_and_the_matrix_is_on_the_left():
    dm, (s, o, t, svg, m, lay, q, score) = ring_row(urea())
    g = diagram.drawing_geometry(dm, style="ring")
    org = next(r for r in g["regions"] if r["role"] == "organelle")
    border = org["x"] + org["w"]
    tr = [n for n in g["nodes"] if n["kind"] == "junction" and n.get("jkind") == "transport"]
    assert len(tr) == 2 and all(abs(n["x"] + n["w"] / 2 - border) <= 30 for n in tr)
    assert abs((tr[0]["y"] - tr[1]["y"])) > 200  # one at the top of the border, one at the bottom
    matrix_step = next(n for n in g["nodes"] if n["kind"] == "junction" and n.get("jkind") == "reaction" and n["x"] + n["w"] <= border)
    assert matrix_step["label"] == "R1"
    cyt = [n for n in g["nodes"] if n["kind"] == "junction" and n.get("jkind") == "reaction" and n["label"] in ("R2", "R3", "R4")]
    assert len(cyt) == 3 and all(n["x"] >= border - 5 for n in cyt)


def test_4_what_hangs_off_the_ring_lies_outside_it_and_the_branch_leaves_outward():
    dm, (s, o, t, svg, m, lay, q, score) = ring_row(cycle_with_branch(), "tall")
    by = {n.label: n for n in m.nodes.values() if n.kind == "junction"}
    ring = {by[x].id for x in m.ring["steps"]}
    xs = [by[x].x for x in m.ring["steps"]]
    mid = (min(xs) + max(xs)) / 2
    for n in m.nodes.values():
        if n.kind == "junction" and n.id not in ring:  # a branch step is beyond the ring's columns, never inside them
            assert n.x < min(xs) - 20 or n.x > max(xs) + 20, n.label
    enz = [n for n in m.nodes.values() if n.kind == "protein"]
    assert enz and all(abs(n.x - mid) > 20 for n in enz)


def urea_regulated():
    """The urea with two regulation links (an activation and an inhibition): the page has the Show / Hide regulation toggle, two views."""
    p = urea()
    p["entities"]["compounds"] += _ent(["N-acetylglutamate"])
    p["processes"]["interactions"] = [
        {"name": "NAG activates OTC", "left": "N-acetylglutamate", "right": "OTC", "interaction_type": "activation", "biological_state": "matrix state"},
        {"name": "ornithine inhibits NOS", "left": "ornithine", "right": "NOS", "interaction_type": "inhibition", "biological_state": "cyto state"}]
    return p


@pytest.mark.parametrize("shape", R.RING_SHAPES)
def test_4_both_regulation_views_of_a_ring_pass_selfcheck_and_every_node_is_in_the_geometry(shape):
    dm, (s, o, t, svg, m, lay, q, score) = ring_row(urea_regulated(), shape)
    root = ET.fromstring(svg)
    views = {g.get("class") for g in root.iter(NS + "g") if (g.get("class") or "") in ("view-core", "view-full")}
    assert views == {"view-core", "view-full"} and m.full is not None  # the toggle exists: both views were laid out as rings
    assert diagram.selfcheck(dm, svg) == {"ok": True, "failures": []}
    g = diagram.drawing_geometry(dm, style="ring")
    for v in (g, g["full"]):
        held = {i for r in v["regions"] for i in r["nodes"]}
        for i, n in enumerate(v["nodes"]):
            if n["kind"] != "junction" and not n["side"] and n["comp"] is not None:
                assert i in held, n["label"]
            assert 0 <= n["x"] and n["x"] + n["w"] <= v["W"] and 0 <= n["y"] and n["y"] + n["h"] <= v["H"], n["label"]


def test_3_a_loop_search_that_raises_leaves_the_drawing_as_it_was(monkeypatch):
    dm = model(cycle(6))[0]
    _no_ring(monkeypatch)
    plain = diagram.render_svg(dm)
    monkeypatch.undo()

    def boom(m):
        raise RuntimeError("loop search broke")
    monkeypatch.setattr(R, "find_loops", boom)
    assert diagram.render_svg(dm) == plain


def urea_with_island():
    """The urea plus a part joined to the loop by nothing: glutamate in the matrix, glutamate in the cytosol, a transport between them,
    a step on each side (the island reaches over the border)."""
    p = urea(branch=False)
    p["entities"]["compounds"] += _ent(["glutamate", "N-acetylglutamate", "glutamine"])
    p["entities"]["proteins"] += _ent(["NAGS", "GLUL", "GLS2"])
    p["processes"]["reactions"] += [_rx("NAGS", ["glutamate"], ["N-acetylglutamate"], "matrix state", "NAGS"),
                                    _rx("GLUL", ["glutamate"], ["glutamine"], "cyto state", "GLUL")]
    p["processes"]["transports"].append(_tr("glutamate in", "glutamate", "cyto state", "matrix state", "GLS2"))
    return p


@pytest.mark.parametrize("p", [urea(), urea_with_island()])
def test_4_every_drawing_lies_inside_the_box_of_its_own_place(p):
    dm = model(p)[0]
    g = diagram.drawing_geometry(dm, style="ring")
    assert g["style"] == "ring"
    for r in g["regions"]:
        for i in r["nodes"]:
            n = g["nodes"][i]
            cx, cy = n["x"] + n["w"] / 2, n["y"] + n["h"] / 2
            assert r["x"] <= cx <= r["x"] + r["w"] and r["y"] <= cy <= r["y"] + r["h"], (n["label"], r["role"])
    sides = {n["label"]: (n["x"] + n["w"] / 2) for n in g["nodes"] if n["kind"] != "junction"}
    org = next(r for r in g["regions"] if r["role"] == "organelle")
    border = org["x"] + org["w"]
    for n in g["nodes"]:
        if n["kind"] == "junction" and n.get("jkind") == "transport":
            assert abs(n["x"] + n["w"] / 2 - border) <= 30, n["label"]  # every transport, the island's too, sits on the border
    assert sides


def test_3_a_selfcheck_that_raises_on_the_ring_leaves_the_ordinary_drawing(monkeypatch):
    dm = model(cycle(6))[0]
    rows = list(diagram.candidates(dm))
    best = min((r for r in rows if r[0] != "ring"), key=lambda r: r[7])
    assert diagram._draw(dm)[0] == "ring" and list(diagram._ring_rows(dm, "b", best))  # as it stands the ring is offered and wins
    _no_ring(monkeypatch)
    plain = diagram.render_svg(dm)
    monkeypatch.undo()
    real = diagram.check_svg

    def check(ir, svg):
        if 'data-style="ring"' in svg:
            raise RuntimeError("selfcheck broke on the ring")
        return real(ir, svg)
    monkeypatch.setattr(diagram, "check_svg", check)
    assert list(diagram._ring_rows(dm, "b", best)) == []
    assert diagram.render_svg(dm) == plain


def test_3_a_ring_is_not_offered_with_as_many_selfcheck_failures_as_the_best_drawing(monkeypatch):
    dm = model(cycle(6))[0]
    best = min((r for r in diagram.candidates(dm) if r[0] != "ring"), key=lambda r: r[7])
    ring_fails = lambda n: (lambda ir, svg: ["f"] * n if 'data-style="ring"' in svg else ["f", "f"])  # noqa: E731  the best drawing has two
    monkeypatch.setattr(diagram, "check_svg", ring_fails(2))
    assert list(diagram._ring_rows(dm, "b", best)) == []  # as many: not offered
    monkeypatch.setattr(diagram, "check_svg", ring_fails(3))
    assert list(diagram._ring_rows(dm, "b", best)) == []  # more: not offered
    monkeypatch.setattr(diagram, "check_svg", ring_fails(1))
    assert list(diagram._ring_rows(dm, "b", best))  # strictly fewer: offered
    monkeypatch.setattr(diagram, "check_svg", ring_fails(0))
    assert list(diagram._ring_rows(dm, "b", best))  # none: offered


def test_1_a_search_that_runs_out_of_its_budget_says_so_and_draws_no_ring(monkeypatch):
    dm = model(cycle(6))[0]
    m = R.build(dm)
    assert R.find_loops(m) and not m.loops_truncated and R.ring_pick(m)[0] is not None
    _no_ring(monkeypatch)
    plain = diagram.render_svg(dm)
    monkeypatch.undo()
    monkeypatch.setattr(R, "RING_BUDGET", 2)
    m = R.build(dm)
    plan, why = R.ring_pick(m)
    assert plan is None and m.loops_truncated and "budget" in why
    assert diagram.render_svg(dm) == plain
