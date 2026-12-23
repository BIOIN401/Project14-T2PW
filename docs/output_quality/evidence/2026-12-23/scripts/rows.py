import csv
from fx import S
D = S / "wt/docs/output_quality/evidence/2026-12-21/fast"
def rows():
    out = {}
    for fn in ("fresh24.txt", "dev24.txt"):
        for ln in (D / fn).read_text(encoding="utf-8").splitlines():
            if ln.strip():
                n, _, name, org = ln.split("|"); out[n] = (name, org.strip())
    return out
def missed():
    return [r for r in csv.DictReader((D / "job75_causes.csv").open(encoding="utf-8"))]
