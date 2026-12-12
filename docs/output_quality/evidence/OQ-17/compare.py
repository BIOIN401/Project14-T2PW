"""OQ-17: compare base and tip measure TSVs. argv: <base.tsv> <tip.tsv> <out.txt>. Offline."""
import json
import sys
from pathlib import Path

base_f, tip_f, out = sys.argv[1:4]


def load(p):
    return [l.split("\t") for l in Path(p).read_text(encoding="utf-8").splitlines() if l]


b, t = load(base_f), load(tip_f)
assert len(b) == len(t) and all(x[:4] == y[:4] for x, y in zip(b, t)), "row sets differ"
lines = []
why = {
    "GC-MS": "instrument/vendor phrase, not a compound",
    "BBA": "journal name (Biochimica et Biophysica acta)",
    "TMS": "growth medium (Tris minimal succinate medium)",
    "AUC": "pharmacokinetic term (area under the curve)",
    "MPPGL": "physiological scaling term (microsomal protein per gram of liver)",
    "EV": "experimental control (empty vector control)",
    "SCTR": "funding institute name",
    "i.e.": "'i.e.' with a sentence fragment, not a name",
    "PIAS": "protein family name (protein inhibitors of activated STATs), not a compound",
    "STATs": "protein family name (signal transducers and activators of transcription), not a compound",
    "Pi": "clause fragment 'phosphatase releases inorganic phosphate' (the OQ-14 known cost)",
}
lf_total = lf_changed = 0
mism = []
ascii_flip = []
for x, y in zip(b, t):
    if x[0] != "LF":
        continue
    if x[4]:
        lf_total += 1
    if x[4] != y[4]:
        lf_changed += 1
        assert x[4] and not y[4], "tip accepted something base refused"
        lines.append(f"{x[1]} | {x[2]} | {x[4]} | {x[5]} | {x[6]} | {x[4]} | (refused) | {why.get(x[2], 'UNEXPLAINED')}")
    if x[6] != x[8]:
        mism.append(x)
    if x[4] and int(x[5]) > int(x[7]) and int(x[5]) <= int(x[6]):
        ascii_flip.append(x)
res = ["paper | abbreviation | long form | words | letters | before | after | reason"] + lines
res.append(f"long forms before: {lf_total}; changed: {lf_changed}; after: {lf_total - lf_changed}")
res.append(f"unchanged: {lf_total - lf_changed}")
res.append(f"pairs (any, incl. no long form) scanned: {sum(1 for x in b if x[0]=='LF')}")
res.append(f"name vs key letter-count mismatches: {len(mism)} {[m[2] for m in mism]}")
res.append(f"long forms the ASCII-only letter count (open question 3) would additionally drop: {len(ascii_flip)} {[(a[1], a[2], a[4]) for a in ascii_flip]}")
res.append("")
res.append("STUDY compound rows (every compound row name of merged_payload.json vs the run's own paper text)")
for slug in ("biotin", "irinotecan", "urea_cycle", "artemisinin"):
    rows_b = [(x, y) for x, y in zip(b, t) if x[0] == "STUDY" and x[1] == slug]
    with_full_b = sum(1 for x, _ in rows_b if x[4])
    with_full_t = sum(1 for _, y in rows_b if y[4])
    ch = [(x, y) for x, y in rows_b if x[4] != y[4]]
    res.append(f"{slug}: compound rows {len(rows_b)}; with a full name before {with_full_b}, after {with_full_t}; changed {len(ch)}")
    for x, y in ch:
        res.append(f"  CHANGED {x[2]!r}: {x[4]!r} -> {y[4]!r}")
    for x, _ in rows_b:
        if x[4]:
            res.append(f"  kept {x[2]!r} -> {x[4]!r}")
Path(out).write_text("\n".join(res) + "\n", encoding="utf-8")
print("\n".join(res))
