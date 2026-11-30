"""List the recorded pins and the KEGG DBLINKS PubChem lines in each equivalence fixture (read only)."""
import gzip, json, re, sys
from pathlib import Path
for p in sorted(Path("C:/t/vis15/tests/fixtures/equivalence").glob("*.json.gz")):
    fx = json.loads(gzip.decompress(p.read_bytes()).decode("utf-8"))
    rec = fx.get("recorded") or {}
    print("==", p.name, p.stat().st_size, "keys:", sorted(fx.keys()))
    print("  recorded:", {k: (v if not isinstance(v, (dict, list)) else type(v).__name__) for k, v in rec.items()})
    text = json.dumps(fx.get("entries"))
    print("  KEGG PubChem lines:", sorted(set(re.findall(r"PubChem: (\d+)", text))))
    print("  kegg cpd urls:", len(re.findall(r"rest\.kegg\.jp/get/cpd:C\d+", text)))
