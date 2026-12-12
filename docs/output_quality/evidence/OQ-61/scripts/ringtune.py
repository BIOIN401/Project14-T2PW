"""ringtune.py: ring crossings/backward per shape for several IRs, for several RING_BIAS values."""
import json
import os
import sys
from pathlib import Path

os.environ["T2PW_OFFLINE_CURATOR"] = "1"
sys.path.insert(0, os.environ.get("OQ_TREE", "C:/t/oq/OQ-61") + "/src")
sys.stdout.reconfigure(encoding="utf-8")
from t2pw.vision.checks.layout_metrics import svg_layout_metrics  # noqa: E402
from t2pw.vision.diagram import render as R  # noqa: E402

S = "C:/t/vis-runs/scratch/oq/OQ-61/"
IRS = {k: json.loads(Path(S + f).read_text(encoding="utf-8")) for k, f in
       [("urea", "syn/urea.json"), ("urea_nb", "syn/urea_nb.json"), ("cycle6", "syn/cycle6.json"), ("cbranch", "syn/cbranch.json"), ("two", "syn/two.json"),
        ("cycle4", "syn/cycle4.json"), ("cycle9", "syn/cycle9.json"), ("closed", "urea_closed_ir.json")]}
for bias in [float(x) for x in sys.argv[1:]] or [R.RING_BIAS]:
    R.RING_BIAS = bias
    line = []
    for k, ir in IRS.items():
        for shape in R.RING_SHAPES:
            try:
                svg, m, lay = R.render(ir, "ring", "b", order=shape)
                q = svg_layout_metrics(svg)
                line.append(f"{k}/{shape[0]}={q['crossings']}x{q['backward_products']}b")
            except Exception as e:  # noqa: BLE001
                line.append(f"{k}/{shape[0]}=ERR({str(e)[:30]})")
    print("bias", bias, " ".join(line), flush=True)
