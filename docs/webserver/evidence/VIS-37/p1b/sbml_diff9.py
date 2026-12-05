"""sbml_diff9.py: compartments of base9 vs after9 SBML for the pathways whose SBML differs, with species counts per compartment."""
import re
import sys
from pathlib import Path

base, after = Path(sys.argv[1]), Path(sys.argv[2])
for p in sorted(base.glob("*.sbml")):
    a, b = p.read_bytes(), (after / p.name).read_bytes()
    if a == b:
        continue
    def comps(t):
        t = t.decode("utf-8")
        return sorted(re.findall(r'<compartment id="[^"]+" metaid="[^"]+" name="([^"]+)"', t))
    ca, cb = comps(a), comps(b)
    print(p.name, "compartments base", len(ca), "after", len(cb))
    print("  removed:", [x for x in ca if x not in cb])
    print("  added:", [x for x in cb if x not in ca])
