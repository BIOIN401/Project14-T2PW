import json, sys, re
import xml.etree.ElementTree as ET
sys.path.insert(0, sys.argv[2] + "/src")
from t2pw.clean_model import build_from_payload
from t2pw.clean_model.export import sbml as X

SB = "{%s}" % X.SBML_NS
NS = {"s": X.SBML_NS, "t": X.T2PW_NS}
p = json.load(open(sys.argv[1], encoding="utf-8"))
m = build_from_payload(p, {"pmcid": "PMC1", "pmid": "1", "title": "t"})
root = ET.fromstring(X.sbml_text(m).encode("utf-8"))
raw = {r.get("name"): r for r in p["processes"]["reactions"]}
c = {"true": 0, "false": 0}
for r in root.iter(SB + "reaction"):
    c[r.get("reversible")] = c.get(r.get("reversible"), 0) + 1
    if r.get("sboTerm") == "SBO:0000176" and raw.get(r.get("name"), {}).get("reversible") is not None:
        st = r.find("s:annotation/t:info/t:directionStated", NS)
        print("REACTION", r.get("name"), "payload reversible=", raw[r.get("name")].get("reversible"),
              "direction=", raw[r.get("name")].get("direction"), "-> SBML reversible=", r.get("reversible"),
              "directionStated=", st.text if st is not None else None)
print("TOTALS reversible attr counts", c)
