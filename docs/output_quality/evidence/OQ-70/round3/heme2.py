"""OQ-70 round 3: the same fixture, cross_format with the SBGN exporter's own report (how run_checks calls it)."""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "C:/t/oq/OQ-70/src")
os.environ["T2PW_OFFLINE_CURATOR"] = "1"
from pathlib import Path  # noqa: E402

from t2pw.vision import generate as G  # noqa: E402
from t2pw.vision.checks import consistency  # noqa: E402
from t2pw.vision.export_sbgn import sbgn_export  # noqa: E402
from t2pw.vision.payload import build_big_payload  # noqa: E402
from t2pw.vision.view import DEFAULT, view  # noqa: E402

FIX = Path("C:/t/oq/OQ-70/tests/data/vision/generate/run39_final_mapped.json")
OPTS = {"strict_db": True, "export_mode": "pathwhiz", "pathway_context": {"key_compounds": [
    "alas2 aminolevulinic acid synthase 2", "aminolevulinic acid ala", "glycine", "heme", "pyridoxal 5phosphate plp", "succinylcoa"]}}
big = build_big_payload(json.loads(FIX.read_text(encoding="utf-8")))
outs = {f: G.generate(big, DEFAULT, f, export=OPTS) for f in ("pwml", "sbml", "sbgn", "kgml")}
ir = G._export_pwml(view(big, DEFAULT), dict(OPTS))[1]
rep = sbgn_export(G._kept(view(big, DEFAULT), dict(OPTS)), ir=ir)[1]
print("sbgn report omitted:", json.dumps(rep["omitted"]), "exported:", json.dumps(rep["exported"]))
c = consistency.cross_format(outs, pwml_ir=ir, sbgn_report=rep)
print("ok:", c["ok"], "failures:", json.dumps(c["failures"], ensure_ascii=False)[:500])
print("known b:", json.dumps(c["known"].get("b_sbgn_omitted_regulatory_arcs")), json.dumps(c["known"].get("g_pwml_modifier_interactions"), ensure_ascii=False)[:300])
import re
sg = outs["sbgn"].decode("utf-8")
print("SBGN arc classes:", sorted(re.findall(r'<(?:\w+:)?arc [^>]*?class="([^"]+)"', sg)))
print("SBGN glyph labels:", re.findall(r'<(?:\w+:)?label text="([^"]*)"', sg))
