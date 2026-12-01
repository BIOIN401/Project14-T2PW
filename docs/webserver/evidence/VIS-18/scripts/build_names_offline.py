"""Build data/pathbank_compound_names.json.gz offline from VIS-13's saved read-only SELECT of every PathBank compound
row (C:/t/vis13-work/r1/all_compounds.json: id, name, short_name, synonyms, ids), with the module's own build()."""
import os, sys, time
sys.path.insert(0, os.environ.get("T18SRC", "C:/t/vis18/src"))
import json
from pathlib import Path
from t2pw.mapping import refresh_pathbank_names as R

rows = json.load(open("C:/t/vis13-work/r1/all_compounds.json", encoding="utf-8"))
t = time.time()
names = R.build(rows)
out = Path(sys.argv[1] if len(sys.argv) > 1 else str(R.DEFAULT_PATH))
R.write(out, names, query=R.SQL + "  (offline: VIS-13 saved SELECT C:/t/vis13-work/r1/all_compounds.json, 2026-11-30)")
print("rows", len(rows), "with names", len(names), "forms", sum(len(v) for v in names.values()),
      "bytes", out.stat().st_size, "secs", round(time.time() - t, 1))
