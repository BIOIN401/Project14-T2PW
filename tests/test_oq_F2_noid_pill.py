"""F2 beside the task (review 4): a transporter without a database id that is drawn as a pill carries the same "!" mark as any other node
(render.py built the pill without copying ``noid``). Same payload helpers as OQ-F5."""
from __future__ import annotations

import xml.etree.ElementTree as ET

import test_oq_F5_no_id_flag as F5


def test_a_transporter_pill_without_an_id_is_marked_like_its_node() -> None:
    p = F5._payload()
    p["entities"]["subcellular_locations"].append({"name": "extracellular space"})
    p["biological_states"].append({"name": "extracellular space", "species": "Homo sapiens", "subcellular_location": "extracellular space"})
    p["element_locations"]["compound_locations"].append({"compound": "A", "biological_state": "extracellular space"})
    p["processes"]["transports"] = [{"name": "A uptake", "cargo": "A", "from_biological_state": "extracellular space", "to_biological_state": "cytosol",
                                     "transporters": [{"entity": "BioX"}]}]
    _kept, svg, _sbml = F5._outputs(p)
    nodes = [g for g in ET.fromstring(svg).iter(F5.NS + "g")
             if g.get("data-ent") and "BioX" in "".join(t.text or "" for t in g if t.tag == F5.NS + "title")]
    assert len(nodes) == 2                                          # the enzyme node and the transporter pill
    assert [g.get("data-noid") for g in nodes] == ["1", "1"]
    assert all("mark noid" in ET.tostring(g, encoding="unicode") for g in nodes)
