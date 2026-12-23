"""The drawing that is kept was scored on the SVG that is written: the toggle view's texts count too."""
from t2pw_slim.vendor import diagram
from t2pw_slim.vendor.layout_metrics import svg_layout_metrics


def _ref(etype, key):
    return {"entity_type": etype, "entity_key": key}


def test_the_kept_drawing_is_scored_with_both_views():
    reaction = {"key": "r", "type": "reaction", "name": "a -> b", "direction": ">", "biological_state_key": "auto",
                "place_basis": "not_stated", "left": [_ref("compound", "a")], "right": [_ref("compound", "b")], "enzymes": [],
                "regulators": [dict(_ref("protein", "p"), key="r.m1", role="activator", evidence="")]}
    ir = {"pathway": {"name": "t"}, "cell_types": [], "subcellular_locations": [],
          "entities": {"compounds": [{"key": "a", "name": "alpha"}, {"key": "b", "name": "beta"}],
                       "proteins": [{"key": "p", "name": "gamma"}], "protein_complexes": [], "nucleic_acids": []},
          "biological_states": [{"key": "auto", "name": "__auto_state__", "subcellular_location_key": None, "cell_type_key": None,
                                 "place": "", "place_basis": "not_stated"}],
          "processes": {"reactions": [reaction], "transports": [], "interactions": []}}
    kept = min(diagram.candidates(ir), key=lambda row: row[7])
    svg = diagram.render_svg(ir)
    assert 'class="view-full"' in svg
    assert kept[6] == svg_layout_metrics(svg)
    assert kept[6]["jargon_text"] == 4  # two "not stated" texts in each view; without the toggle view's the score says 2
