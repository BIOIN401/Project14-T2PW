"""probe1.py <tree>: marked default states: drawing caption, selfcheck, SBML basis"""
import sys, re, copy, os
import xml.etree.ElementTree as ET
t = sys.argv[1]; sys.path.insert(0, t + "/src"); sys.path.insert(0, t + "/tests")
os.environ["T2PW_OFFLINE_CURATOR"] = "1"
from t2pw.vision import diagram
from t2pw.vision import generate as G
from t2pw.vision.drawing_model import from_payload
def base():
    return {"entities": {"compounds": [{"name": n} for n in ("alpha", "beta", "gamma", "delta")],
            "proteins": [{"name": "EnzA"}, {"name": "EnzB"}], "subcellular_locations": [{"name": "cytoplasm"}]},
            "biological_states": [{"name": "cyto state", "subcellular_location": "cytoplasm", "species": "Homo sapiens"}],
            "processes": {"reactions": [{"name": "r1", "inputs": ["alpha"], "outputs": ["beta"], "enzymes": ["EnzA"], "biological_state": "cyto state"}], "transports": [], "interactions": []}}
def show(tag, p):
    try:
        kept = p
        dm, rep = from_payload(kept, "x")
        out = []
        for st in ("bands", "cell", "spine"):
            svg = diagram.render_svg(dm, style=st)
            txt = " ".join(ET.fromstring(svg).itertext())
            out.append((st, diagram.selfcheck(dm, svg)["failures"], "caption(default)" if "place not stated in the paper (default)" in txt else "", "box(not stated)" if "location not stated" in txt or "location unknown" in txt else ""))
        sb = G._sbml(kept, {})
        print(tag, "| states", [(s["name"], s.get("place"), s.get("place_basis"), s.get("place_is_default")) for s in dm["biological_states"]])
        print("   rx", [(r["name"], r.get("place_basis"), r["biological_state_key"]) for r in dm["processes"]["reactions"]])
        for o in out: print("   ", o)
        print("   SBML", re.findall(r'<compartment [^>]*name="([^"]*)"', sb), re.findall(r'<t2pw:placeBasis[^>]*>[^<]*', sb), re.findall(r'Location[^<]*', sb))
    except Exception as e:
        import traceback; traceback.print_exc()
p = base(); p["biological_states"].append({"name": "AutoState_Homo_cell", "subcellular_location": "cell", "species": "Homo sapiens", "subcellular_location_is_default": True})
show("A unused marked default state", p)
q = copy.deepcopy(p); q["processes"]["reactions"].append({"name": "r2", "inputs": ["gamma"], "outputs": ["delta"], "enzymes": ["EnzB"], "biological_state": "AutoState_Homo_cell"})
show("B used marked default state", q)
q2 = copy.deepcopy(p); q2["processes"]["reactions"].append({"name": "r2", "inputs": ["gamma"], "outputs": ["delta"], "biological_state": "AutoState_Homo_cell"})
q2["element_locations"] = {"compound_locations": [{"compound": "gamma", "biological_state": "cyto state"}, {"compound": "delta", "biological_state": "cyto state"}]}
show("C used, but participants all in cytoplasm", q2)
r = copy.deepcopy(q); r["biological_states"][1]["cell_type"] = "hepatocyte"
show("D marked default state with a stated cell type", r)
s = copy.deepcopy(q); s["biological_states"] = [s["biological_states"][1]]; s["processes"]["reactions"] = s["processes"]["reactions"][1:]
show("E only a marked default state", s)
