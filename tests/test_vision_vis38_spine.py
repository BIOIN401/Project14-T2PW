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
