import json, sys
sys.path.insert(0, sys.argv[2] + "/src")
from t2pw.clean_model import build_from_payload
from t2pw.clean_model.export import sbml as X
p = json.load(open(sys.argv[1], encoding="utf-8"))
m = build_from_payload(p, {"pmcid": "PMC1", "pmid": "1", "title": "t"})
open(sys.argv[3], "w", encoding="utf-8", newline="\n").write(X.sbml_text(m))
