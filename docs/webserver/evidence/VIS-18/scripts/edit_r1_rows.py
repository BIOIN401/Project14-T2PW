"""Review round 1: the reviewed rows keep only the residue the rules cannot reach (rules alone measured in eval18b)."""
import json
from pathlib import Path
P = Path("C:/t/vis18/data/compound_confirmations.json")
d = json.loads(P.read_text(encoding="utf-8"))
keep = {"phosphoribosylamine", "menaquinone"}
d["rows"] = [r for r in d["rows"] if r["name"] in keep]
d["description"] = ("VIS-18 reviewed (our compound name, PathBank compound id) pairs for compound_confirm.confirm_candidate, "
                    "only for the residue the rules (names, PathBank synonyms from data/pathbank_compound_names.json.gz, short "
                    "names, ids, InChIKey) cannot reach or get wrong. 'same': confirmed; 'different': refused whatever else agrees. "
                    "Measured with the rows disabled (docs/webserver/evidence/VIS-18/audit/eval18b_rules_only.txt): the rules "
                    "alone keep 55 of the 56 right corpus fallback ids and confirm one wrong one; these two rows are exactly those.")
for r in d["rows"]:
    if r["name"] == "menaquinone":
        r["reason"] += " The rules alone confirm it through that PathBank synonym; this row refuses it."
P.write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print([r["name"] for r in d["rows"]])
