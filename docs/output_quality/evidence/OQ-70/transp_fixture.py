"""OQ-70 round 2: run39 fixture + one synthetic transport with a transporter -> cross_format classes. usage: transp_fixture.py <tree> [dump]"""
import json
import os
import sys
from pathlib import Path

tree = sys.argv[1]
sys.path.insert(0, tree + "/src")
os.environ["T2PW_OFFLINE_CURATOR"] = "1"
from t2pw.vision import generate as G  # noqa: E402
from t2pw.vision.checks import consistency  # noqa: E402
from t2pw.vision.payload import build_big_payload  # noqa: E402
from t2pw.vision.view import DEFAULT  # noqa: E402

FIX = Path("C:/t/oq/OQ-70/tests/data/vision/generate/run39_final_mapped.json")
OPTS = {"strict_db": True, "export_mode": "pathwhiz", "pathway_context": {"key_compounds": [
    "alas2 aminolevulinic acid synthase 2", "aminolevulinic acid ala", "glycine", "heme", "pyridoxal 5phosphate plp", "succinylcoa"]}}
fm = json.loads(FIX.read_text(encoding="utf-8"))
if len(sys.argv) > 2:
    print("compounds", [c["name"] for c in fm["entities"]["compounds"]])
    print("proteins", [c["name"] for c in fm["entities"]["proteins"]])
    sys.exit(0)
fm["biological_states"].append({"name": "cytosol state", "species": "Homo sapiens", "subcellular_location": "cytosol", "evidence": "x"})
fm["processes"]["transports"] = [{"name": "heme export", "cargo": "heme", "from_biological_state": "mitochondrial matrix state",
                                  "to_biological_state": "cytosol state", "evidence": "heme leaves the mitochondrion", "provenance": "extracted",
                                  "transporters": [{"entity": "ALAS2", "entity_type": "protein", "role": "transporter", "provenance": "extracted", "evidence": "x"}]}]
G._MEMO.clear()
G._KEPT.clear()
big = build_big_payload(fm)
outs = {}
for f in ("pwml", "sbml", "sbgn", "kgml"):
    try:
        outs[f] = G.generate(big, DEFAULT, f, export=OPTS)
    except Exception as e:
        print("refused", f, " ".join(str(e).split())[:200])
from t2pw.vision.view import view  # noqa: E402
ir = G._export_pwml(view(big, DEFAULT), dict(OPTS))[1]
rep = consistency.cross_format(outs, pwml_ir=ir)
print("formats", sorted(outs), "classes", sorted({f["class"] for f in rep["failures"]}))
for f in rep["failures"]:
    print("  FAIL", f["class"], str(f.get("items", f.get("details", "")))[:300])
import re as _re  # noqa: E402
s = outs["sbml"].decode("utf-8")
print(_re.findall(r'<reaction id="t_1".*?</reaction>', s, flags=_re.S)[0].count("modifierSpeciesReference"), "modifier tags in t_1")
sg = outs["sbgn"].decode("utf-8")
print("sbgn arcs:", _re.findall(r'<(?:\w+:)?arc [^>]*class="(\w+)"', sg))
