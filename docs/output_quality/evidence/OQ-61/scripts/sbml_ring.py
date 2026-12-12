"""OQ-61 scratch: SBML of a payload with the RING forced (via drawing_geometry style=ring), then the glyph completeness checks of
tests/test_sbml_layout.py. usage: sbml_ring.py <payload.json> <out.sbml> [ring|auto]"""
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ["T2PW_OFFLINE_CURATOR"] = "1"
sys.path.insert(0, os.environ.get("OQ_TREE", "C:/t/oq/OQ-61") + "/src")
sys.stdout.reconfigure(encoding="utf-8")
from t2pw.vision import diagram  # noqa: E402
from t2pw.vision import generate as G  # noqa: E402
from t2pw.vision.payload import build_big_payload  # noqa: E402
from t2pw.vision.view import DEFAULT  # noqa: E402

mode = sys.argv[3] if len(sys.argv) > 3 else "ring"
if mode == "ring":
    orig = diagram.drawing_geometry
    diagram.drawing_geometry = lambda ir, style=None: orig(ir, style="ring")
S = "http://www.sbml.org/sbml/level3/version2/core"
L = "http://www.sbml.org/sbml/level3/version1/layout/version1"
fm = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
OPTS = {"strict_db": True, "export_mode": "pathwhiz"}
G._MEMO.clear()
G._KEPT.clear()
sbml = G.generate(build_big_payload(fm), DEFAULT, "sbml", export=OPTS).decode("utf-8")
Path(sys.argv[2]).write_text(sbml, encoding="utf-8")
root = ET.fromstring(sbml)
ids = {t: {e.get("id") for e in root.iter("{%s}%s" % (S, t))} for t in ("species", "reaction", "compartment")}
gl = {t: {e.get("{%s}%s" % (L, t)) for e in root.iter("{%s}%sGlyph" % (L, t))} for t in ids}
print("species", len(ids["species"]), "with glyph", len(ids["species"] & gl["species"]), "| reactions", len(ids["reaction"]), "with glyph",
      len(ids["reaction"] & gl["reaction"]), "| compartments", len(ids["compartment"]), "glyphs", len(gl["compartment"]))
print("species without glyph:", sorted(ids["species"] - gl["species"])[:10])
print("reactions without glyph:", sorted(ids["reaction"] - gl["reaction"])[:10])
lay = [e.get("name") or e.get("id") for e in root.iter("{%s}layout" % L)]
print("layouts", lay)
