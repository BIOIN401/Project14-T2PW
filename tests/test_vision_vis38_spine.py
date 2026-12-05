"""VIS-38: lines never run through nodes they do not end at; in the spine an enzyme stands by its own step."""
import importlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from t2pw.vision import diagram as D
from t2pw.vision.diagram import render as R

SC = importlib.import_module("t2pw.vision.diagram.selfcheck")  # the package attribute `selfcheck` is the function

SVG = ('<svg xmlns="http://www.w3.org/2000/svg"><g class="view-core">'
       '<g class="jn reaction" data-p="R1" data-k="r1"><title>R1</title><rect x="0" y="0" width="30" height="20"/></g>'
       '<g class="n compound" data-ent="compound:a" data-p="R1"><title>mid</title><rect x="100" y="0" width="60" height="20"/></g>'
       '<g class="n compound" data-ent="compound:b" data-p="R1"><title>end</title><rect x="200" y="0" width="60" height="20"/></g>'
       '<g class="n complex" data-ent="protein_complex:e" data-p="R2"><title>enzyme of R2</title><rect x="0" y="-80" width="30" height="20"/></g>'
       '<g class="edges"><path class="e prod" data-p="R1" data-ek="prod" data-e="compound:b" d="M30,10 L200,10"/></g>'
       '</g></svg>')


def _issues(svg, spine=False):
    out = []
    SC.check_geometry(SC.view_of(ET.fromstring(svg), "view-core"), spine, "core", out)
    return out


def test_line_through_a_node_fails():
    out = _issues(SVG)
    assert len(out) == 1 and "'mid'" in out[0] and "does not end at" in out[0]


def test_line_that_goes_round_passes():
    ok = SVG.replace("M30,10 L200,10", "M30,10 L30,40 L200,40 L200,20")
    assert _issues(ok) == []


def test_enzyme_next_to_a_foreign_step_fails_only_in_spine():
    assert not any("enzyme" in i for i in _issues(SVG))
    out = _issues(SVG.replace('y="-80"', 'y="-50"'), spine=True)  # the enzyme of R2 sits right above R1
    assert any("enzyme of R2" in i and "stands next to step R1" in i for i in out)


def test_own_enzyme_rows_puts_each_enzyme_by_its_own_step():
    a, b = NS(id="a", kind="junction", row=0, layer=1, cat_of=[]), NS(id="b", kind="junction", row=1, layer=1, cat_of=[])
    za = NS(id="za", kind="complex", row=2, layer=1, cat_of=[a])  # under b: reads as b's enzyme
    zb = NS(id="zb", kind="complex", row=-1, layer=1, cat_of=[b])  # over a: reads as a's enzyme
    R.own_enzyme_rows([a, b, za, zb], {"a"})
    assert a.row == 0  # the pinned step stays
    rows = {n.id: n.row for n in (a, b, za, zb)}
    assert len(set(rows.values())) == 4
    assert abs(rows["za"] - rows["a"]) == 1 and abs(rows["zb"] - rows["b"]) == 1


BASE = Path("C:/t/vis-runs/new1203-out/legs")
IRS = {"urea": BASE / "urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/strict/pwml_ir.json",
       "artemisinin": BASE / "artemisinin-r2/2026-12-04_2040/papers/PMC12022088/strict/pwml_ir.json"}


@pytest.mark.parametrize("slug", sorted(IRS))
def test_spine_has_no_line_through_a_node_and_no_foreign_enzyme(slug):
    if not IRS[slug].exists():
        pytest.skip("pwml_ir.json not available")
    ir = json.loads(IRS[slug].read_text(encoding="utf-8"))
    style, svg, m, lay = D._draw(ir, "spine")
    assert m.route_fail == 0
    assert D.selfcheck(ir, svg) == {"ok": True, "failures": []}


def _hops(*edges):
    es = [NS(pts=p, kind=k, rev=False) for p, k in edges]
    return R.hops_svg(NS(edges=es), {"kind": "spine", "spine_rows": [], "rowh": 50})


def test_hop_stays_clear_of_an_arrowhead():
    far = _hops(([(0, 100), (100, 100)], "prod"), ([(50, 0), (50, 200)], "sub"))
    assert 'class="hop ' in far  # the crossing is 50 px from the arrow: bridged
    near = _hops(([(0, 100), (60, 100)], "prod"), ([(50, 0), (50, 200)], "sub"))
    assert 'class="hop ' not in near  # 10 px from the arrowhead: a plain crossing


def _shared_cat_segments(svg):
    root = ET.fromstring(svg)
    view = SC.view_of(root, "view-core")
    by = {}
    for el in view.iter(SC.NS + "path"):
        c = SC._cls(el)
        if "e" in c and el.get("data-p") and len(c) > 1:
            by.setdefault(el.get("data-p"), []).append((c[1], SC._pts(el.get("d"))))

    def segs(p):
        for a, b in zip(p, p[1:]):
            if abs(a[1] - b[1]) < .5 and abs(a[0] - b[0]) > .5:
                yield "h", a[1], min(a[0], b[0]), max(a[0], b[0])
            elif abs(a[0] - b[0]) < .5 and abs(a[1] - b[1]) > .5:
                yield "v", a[0], min(a[1], b[1]), max(a[1], b[1])
    n = 0
    for lines in by.values():
        for k, p in lines:
            for k2, q in lines:
                if k == "cat" and k2 in ("sub", "prod", "xin", "xout"):
                    n += sum(1 for a in segs(p) for b in segs(q) if a[0] == b[0] and abs(a[1] - b[1]) < 1 and min(a[3], b[3]) - max(a[2], b[2]) > 8)
    return n


def test_spine_catalysis_line_does_not_run_along_a_product_line():
    if not IRS["artemisinin"].exists():
        pytest.skip("pwml_ir.json not available")
    ir = json.loads(IRS["artemisinin"].read_text(encoding="utf-8"))
    assert _shared_cat_segments(D._draw(ir, "spine")[1]) == 0


def _catalysis_route(owner):
    rt = R.Router(300, 100)
    rt.uh[(7, 5)] = 1  # one cell of a horizontal line laid across the way, owned by `owner`
    rt.own_h[(7, 5)] = {owner}
    node = lambda i, x: NS(id=i, x=x, y=55, rect=lambda pad=0, x=x: (x - 4 - pad, 51 - pad, x + 4 + pad, 59 + pad))  # noqa: E731
    return rt.route(node("enz", 25), node("J", 125), None, mine={"enz", ("cat", "J")}, step="J")


def test_catalysis_line_overlaps_only_its_own_step_cheaply():
    assert len({y for _, y in _catalysis_route("J")}) == 1  # along the step's own line: straight on
    assert len({y for _, y in _catalysis_route("other")}) > 1  # along an unrelated line: goes round
