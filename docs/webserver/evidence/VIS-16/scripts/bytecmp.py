"""VIS-16 A/B, byte level: every replayed output file (corpus PWMLs + IRs, showcase pathway.pwml / ours.sbml /
pwml_ir.json / final_payload.json) base vs head. usage: bytecmp.py OUT.txt"""
import glob, os, sys, hashlib
W = "C:/t/vis16-work"
pairs = []
for p in sorted(glob.glob(W + "/replay/c16base/pwml/*.pwml")) + sorted(glob.glob(W + "/replay/c16base/ir/*.json")):
    pairs.append((p, p.replace("/c16base/", "/c16head/")))
for p in sorted(glob.glob(W + "/show/base/*/*")):
    if os.path.isfile(p):
        pairs.append((p, p.replace("/show/base/", "/show/head/")))
h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else "MISSING"
diff = [(a, b) for a, b in pairs if h(a) != h(b)]
with open(sys.argv[1], "w", encoding="utf-8") as f:
    f.write(f"files compared {len(pairs)}, identical {len(pairs) - len(diff)}, differ {len(diff)}\n")
    for a, b in diff:
        f.write(f"DIFF {a} {b}\n")
print(open(sys.argv[1], encoding="utf-8").read()[:2000])
