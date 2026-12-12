"""probe2.py <tree>: the OQ-41 stage with default / stated 'cell' / no-location / organelle states"""
import sys, os, copy, json
t = sys.argv[1]; sys.path.insert(0, t + "/src"); os.environ["T2PW_OFFLINE_CURATOR"] = "1"; os.environ["T2PW_CONSOLIDATION"] = "1"; os.environ["T2PW_RHEA_ANCHORING"] = "0"
from t2pw.service import final_payload_reactions as F
from t2pw.service import final_payload_stages as S
S_ = {"def": {"name": "AutoState_Homo_cell", "subcellular_location": "cell", "species": "Homo sapiens", "subcellular_location_is_default": True},
      "defcyt": {"name": "AutoState_Homo_cyt", "subcellular_location": "cytoplasm", "species": "Homo sapiens", "subcellular_location_is_default": True},
      "auto": {"name": "__auto_state__", "subcellular_location": "cell", "species": "Homo sapiens"},
      "cell": {"name": "whole cell state", "subcellular_location": "cell", "species": "Homo sapiens"},
      "none": {"name": "some state", "species": "Homo sapiens"},
      "mito": {"name": "mito state", "subcellular_location": "mitochondrion", "species": "Homo sapiens"},
      "cyt": {"name": "cyt state", "subcellular_location": "cytoplasm", "species": "Homo sapiens"},
      "defct": {"name": "hep state", "subcellular_location": "cell", "cell_type": "hepatocyte", "species": "Homo sapiens", "subcellular_location_is_default": True}}
def pay(a, b):
    st = [S_["cyt"], S_[a]] + ([S_[b]] if b != a else [])
    rx = lambda n, s: {"name": n, "inputs": ["alpha"], "outputs": ["beta"], "enzymes": [{"entity": "EnzA", "entity_type": "protein"}], "biological_state": S_[s]["name"], "evidence": "alpha is converted to beta by EnzA (%s)" % n}
    return copy.deepcopy({"entities": {"compounds": [{"name": "alpha"}, {"name": "beta"}], "proteins": [{"name": "EnzA"}]}, "biological_states": st,
            "processes": {"reactions": [rx("one", a), rx("two", b)], "transports": [], "interactions": []}})
for a, b in (("def", "cell"), ("cell", "def"), ("auto", "cell"), ("def", "auto"), ("defcyt", "def"), ("defcyt", "cyt"), ("defcyt", "cell"), ("none", "cell"), ("def", "none"), ("def", "mito"), ("def", "cyt"), ("defct", "cell")):
    p = pay(a, b)
    try:
        pl = F._Places(p); k = [pl.key(r["biological_state"]) for r in p["processes"]["reactions"]]
        rep = S.apply_output_stages(p, {"offline": True, "today": "2026-12-01"})
        rs = p["processes"]["reactions"]
        print("%-7s %-7s keys %s -> %d step(s) in %s" % (a, b, [x[2] for x in k], len(rs), [r["biological_state"] for r in rs]), [x for x in [rep.get("reaction_consolidation", {}).get("error"), rep.get("reaction_consolidation", {}).get("skipped")] if x])
    except Exception as e:
        print(a, b, type(e).__name__, e)
