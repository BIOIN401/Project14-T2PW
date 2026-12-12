import sys
sys.path.insert(0, sys.argv[1] + "/src"); sys.path.insert(0, sys.argv[1] + "/tests")
import test_oq_F5_no_id_flag as T
p = T._payload()
p["processes"]["reactions"].append({"name": "C to Zz", "inputs": ["C"], "outputs": ["Zz"], "enzymes": [{"entity": "BioF"}], "biological_state": "cytosol"})
p["processes"]["reactions"].append({"name": "Zz to Yy", "inputs": ["Zz"], "outputs": ["Yy"], "enzymes": [{"entity": "BioQ"}], "biological_state": "cytosol"})
kept, svg, sbml = T._outputs(p)
d, s = T._drawn_flags(svg), T._sbml_flags(sbml)
print("drawing", d); print("sbml   ", s)
print("agree:", {k: (d.get(k), s.get(k)) for k in set(d) | set(s) if d.get(k) != s.get(k)})
