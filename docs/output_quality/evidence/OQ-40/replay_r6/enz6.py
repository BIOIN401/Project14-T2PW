"""Review 3 reproduction rv3_enz.py re-run on the committed tree (rr/tree_r6). Original: Review 3 of OQ-40: is a second enzyme of a step checked when the first enzyme's accession tier already found the record?
Uses the committed test file's fixtures (tree/tests) and recorded answers; no network, no LLM.
A: second enzyme with an ACCESSION whose Rhea answer is empty (the committed test's case) -> enzymes_disagree expected.
B: second enzyme with only an EC number whose Rhea answer is empty -> enzymes_disagree expected too.
C: second enzyme named, no identifier at all -> (residual) what happens.
D: second enzyme with 5th accession (beyond accs[:4])."""
import copy
import os
import sys
from pathlib import Path

HERE = Path("C:/t/vis-runs/scratch/oq/OQ-40/rr")
os.environ["T2PW_OFFLINE_CURATOR"] = "1"
os.environ["T2PW_RHEA_ANCHORING"] = "1"
sys.path.insert(0, str(HERE / "tree_r6" / "src"))
sys.path.insert(0, str(HERE / "tree_r6" / "tests"))
sys.stdout.reconfigure(encoding="utf-8")
import test_oq_40_rhea_anchoring as T  # noqa: E402
from t2pw.clean_model.fill.cache import request_key  # noqa: E402
from t2pw.clean_model.fill import sources as S  # noqa: E402
from t2pw.service import final_payload_reactions as R  # noqa: E402

EMPTY = {"count": 0, "results": []}


def show(label, p, fake):
    rep = R.anchor_reactions(p, T.ctx(fake))
    c = T.completion(p)
    asked = [prm.get("query") for u, prm in fake.calls if prm and "query" in prm]
    print(f"{label} (tree_r6): source {c['source']} reason {c.get('reason')} rhea {c.get('rhea_id')} enzyme {c.get('enzyme')!r} "
          f"inputs {p['processes']['reactions'][0]['inputs']} | Rhea queries asked {asked}")


# A: the committed test's case
p = T._step_with_a_second_enzyme()
show("A accession, no record", p, T.Fake({request_key("json", S.RHEA, {"query": "uniprot:Q9XXX2", "format": "json"}): EMPTY}))

# B: the second enzyme has only an EC number (UniProt id mapping failed, the extractor gave an EC)
p = T.biow()
p["entities"]["proteins"].append({"name": "BioX", "ec_numbers": ["1.1.1.1"]})
p["entities"]["protein_complexes"].append({"name": "BioX complex", "components": [{"name": "BioX"}]})
p["processes"]["reactions"][0]["enzymes"].append({"entity": "BioX complex"})
fake = T.Fake({request_key("json", S.RHEA, {"query": "ec:1.1.1.1", "format": "json"}): EMPTY,
               request_key("json", S.RHEA, {"query": "ec:6.2.1.14", "format": "json"}): copy.deepcopy(T.Fake().map[request_key("json", S.RHEA, {"query": "uniprot:Q6GE10", "format": "json"})])})
show("B EC only, no record", p, fake)

# B2: same, but the first enzyme has no accession either (both EC only): the EC tier is asked for both
p = T.biow()
p["entities"]["proteins"] = [{"name": "BioW", "ec_numbers": ["6.2.1.14"]}, {"name": "BioX", "ec_numbers": ["1.1.1.1"]}]
p["entities"]["protein_complexes"] = [{"name": "BioW complex", "components": [{"name": "BioW"}]}, {"name": "BioX complex", "components": [{"name": "BioX"}]}]
p["processes"]["reactions"][0]["enzymes"].append({"entity": "BioX complex"})
show("B2 both EC only", p, fake)

# C: second enzyme named, no identifier
p = T.biow()
p["entities"]["proteins"].append({"name": "BioX"})
p["entities"]["protein_complexes"].append({"name": "BioX complex", "components": [{"name": "BioX"}]})
p["processes"]["reactions"][0]["enzymes"].append({"entity": "BioX complex"})
show("C no identifier", p, T.Fake())
