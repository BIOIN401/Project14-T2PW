"""OQ-50 S9: a transport row with several cargos is one SBML reaction per cargo (the drawing draws every cargo)."""
from __future__ import annotations

from test_oq_50_one_model import _drawing, _payload, _root


def test_every_cargo_of_a_transport_is_written():
    t = {"name": "import", "cargo": "A", "from_biological_state": "cytosol", "to_biological_state": "mito",
         "transport_elements": [{"element": "A"}, {"element": "B"}]}
    p = _payload(transports=[t])
    drawn = [e["entity_key"] for e in _drawing(p)["processes"]["transports"][0]["transport_elements"]]
    assert len(drawn) == 2
    root = _root(p)
    species = {s.get("id"): s.get("name") for s in root.findall(".//{*}species")}
    cargo = [species[r.find("{*}listOfReactants/{*}speciesReference").get("species")] for r in root.findall(".//{*}reaction") if r.get("id", "").startswith("t_")]
    assert cargo == ["A", "B"]
