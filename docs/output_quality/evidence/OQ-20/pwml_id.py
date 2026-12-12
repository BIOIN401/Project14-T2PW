"""PWML byte identity on real runs: new tree, big payload with vs without the output-only keys. No LLM."""
import hashlib
import os
import sys

tree = sys.argv[1]
sys.path.insert(0, tree + "/src")
os.environ["T2PW_OFFLINE_CURATOR"] = "1"
from t2pw.clean_model.builder import read_run_meta  # noqa: E402
from t2pw.vision import generate as G  # noqa: E402
from t2pw.vision.payload import OUTPUT_KEYS, big_from_run  # noqa: E402
from t2pw.vision.view import DEFAULT  # noqa: E402

for arg in sys.argv[2:]:
    slug, rd = arg.split("=", 1)
    big = big_from_run(rd)
    bare = {**big, "base": {k: v for k, v in big["base"].items() if k not in OUTPUT_KEYS}}
    export, meta = G.export_options_from_run(rd), read_run_meta(rd)
    out = []
    for b in (big, bare):
        try:
            out.append(hashlib.sha256(G.generate(b, DEFAULT, "pwml", export=export, meta=meta, run_dir=rd)).hexdigest()[:16])
        except G.GenerateError as e:
            out.append("refused:" + str(e)[:40])
    print(slug, "keys:", sorted(k for k in big["base"] if k in OUTPUT_KEYS), out, "IDENTICAL" if out[0] == out[1] else "DIFFERENT")
