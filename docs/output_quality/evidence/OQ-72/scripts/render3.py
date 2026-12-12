# render3.py <outdir> : one payload with a '>' step, a '<>' step and a '<' step, drawn in each style; SVGs only.
import sys
from pathlib import Path
sys.path.insert(0, "C:/t/oq/OQ-72/src")
import t2pw.vision.diagram as dg

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
DIRS = [">", "<>", "<"]
names = ["A", "B", "C", "D"]
ir = {
    "pathway": {"key": "pathway_1", "name": "Arrowhead test", "subject": "Metabolic"},
    "species": [{"key": "sp_1", "name": "Testus"}],
    "subcellular_locations": [{"key": "scl_1", "name": "cytoplasm"}],
    "cell_types": [],
    "biological_states": [{"key": "bs_1", "name": "cytoplasmic state", "species_key": "sp_1", "subcellular_location_key": "scl_1"}],
    "entities": {"compounds": [{"key": f"c_{n}", "name": f"compound {n}", "class": "compound"} for n in names],
                 "proteins": [], "nucleic_acids": [], "protein_complexes": []},
    "processes": {"reactions": [
        {"key": f"rxn_{i}", "name": f"step {i}", "direction": DIRS[i - 1], "biological_state_key": "bs_1",
         "left": [{"key": f"rxn_{i}_l", "entity_type": "compound", "entity_key": f"c_{names[i - 1]}", "stoichiometry": 1}],
         "right": [{"key": f"rxn_{i}_r", "entity_type": "compound", "entity_key": f"c_{names[i]}", "stoichiometry": 1}],
         "enzymes": [], "spontaneous": False} for i in (1, 2, 3)], "transports": [], "interactions": []},
}
for st in (None, "bands", "cell", "spine"):
    svg = dg.render_svg(ir, style=st)
    (out / f"{st or 'auto'}.svg").write_text(svg, encoding="utf-8")
    print(st, len(svg), dg.selfcheck(ir, svg)["failures"])
