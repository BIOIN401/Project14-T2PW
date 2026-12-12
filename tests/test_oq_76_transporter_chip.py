"""OQ-76 (d5): a transporter drawn in the "location not stated" band says the place the paper states for it (sour-taste T5 OTOP1 sat in that band
while its data-comp and the SBML said Type III cells); one drawn where its place is stated says nothing more.
(d6): the dark-mode membrane colours also reach a standalone SVG, where the .dg element is the document root."""
from __future__ import annotations

import re
from pathlib import Path

from test_oq_50_one_model import _drawing, _payload

from t2pw.vision import diagram


def _p(state):
    st = [{"name": "ts", "species": "Homo sapiens", "subcellular_location": "cell", "cell_type": "Type III cells"}]
    return _payload(compounds=["A"], proteins=["T"], states=st, locations=("cell",),
                    transports=[{"name": "A in", "cargo": "A", "transporters": [{"entity": "T", "biological_state": state}]}],
                    element_locations={"compound_locations": [], "protein_locations": []})


def _chips(svg):
    return re.findall(r'class="chip"[^>]*>([^<]*)<', svg)


def test_a_transporter_in_the_not_stated_band_names_its_stated_place():
    svg = diagram.render_svg(_drawing(_p("ts")), style="bands")
    assert "location not stated" in svg  # the scene: the transport's ends are not stated
    assert any(c.startswith("Type III ce") for c in _chips(svg))  # cut to the free room of this 332 px canvas (review 1 S2); the transporter's hover text has it whole
    assert "Type III cells" in _chips(diagram.render_svg(_drawing(_p("ts")), style="cell"))
    assert "\nplace: Type III cells" in svg  # the hover text of the transporter has the whole place, whatever the caption was cut to


def test_the_dark_membrane_colours_do_not_need_a_dg_below_the_root():
    css = (Path(diagram.__file__).parent / "diagram.css").read_text(encoding="utf-8").replace("\r\n", "\n")
    dark = css[css.index("prefers-color-scheme: dark){\n:root:not"):css.index(".dg .band[class*=")]
    assert " .mt-er{" in dark and " .dg .mt-" not in dark
