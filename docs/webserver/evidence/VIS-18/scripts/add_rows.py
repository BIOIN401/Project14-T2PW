"""Add the reviewed rows the SBML A/B showed (runs whose PWML export fails on both sides)."""
import json
from pathlib import Path
P = Path("C:/t/vis18/data/compound_confirmations.json")
s = P.read_text(encoding="utf-8")
new = [
 '  {"name": "CoA", "pathbank_compound_id": 1099, "pathbank_name": "Coenzyme A", "verdict": "same",\n   "reason": "CoA is coenzyme A; PathBank lists \'Coa\' and \'Coenzyme a\' among this row\'s synonyms (KEGG C00010, HMDB0001423); the exact-name query that tied on the short name CoA held no synonyms before VIS-18. Corpus 75 (json_to_sbml species id; its PWML export fails on both sides): right."},',
 '  {"name": "3-ketodihydrosphingosine", "pathbank_compound_id": 1139, "pathbank_name": "3-Dehydrosphinganine", "verdict": "same",\n   "reason": "PathBank lists \'3-ketodihydrosphingosine\' among this row\'s synonyms (KEGG C02934, HMDB0001480); stored candidates hold no synonyms. Corpus 115 (json_to_sbml species id): right."},',
 '  {"name": "6,7-dimethyl-8-ribityllumazine", "pathbank_compound_id": 1973, "pathbank_name": "6,7-Dimethyl-8-(1-D-ribityl)lumazine", "verdict": "same",\n   "reason": "PathBank lists \'6,7-dimethyl-8-ribityllumazine\' among this row\'s synonyms (KEGG C04332, HMDB0003826); stored candidates hold no synonyms. Corpus 117 (json_to_sbml species id): right."},',
]
anchor = '  {"name": "menaquinone", "pathbank_compound_id": 1260'
assert s.count(anchor) == 1
s = s.replace(anchor, "\n".join(new) + "\n" + anchor)
json.loads(s)
P.write_text(s, encoding="utf-8")
print("ok", len(json.loads(s)["rows"]))
