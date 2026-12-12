"""F5: sha256 of the PWML export of one pathway, from a tree. Usage: python -I pwml_hash.py <tree> <slug> <final_payload.json> <run_dir>
(the payload is the kit's final_payload.json, run_dir the run folder: the same inputs the kit gives generate())."""
import hashlib
import json
import os
import sys

tree, slug, fp, rd = sys.argv[1:5]
sys.path.insert(0, tree + "/src")
os.environ["T2PW_OFFLINE_CURATOR"] = "1"
from t2pw.clean_model.builder import read_run_meta  # noqa: E402
from t2pw.vision import generate as G  # noqa: E402
from t2pw.vision.payload import build_big_payload  # noqa: E402
from t2pw.vision.view import DEFAULT  # noqa: E402

fm = json.load(open(fp, encoding="utf-8"))
big = build_big_payload(fm)
try:
    data = G.generate(big, DEFAULT, "pwml", export=G.export_options_from_run(rd), meta=read_run_meta(rd), offline=True, run_dir=rd)
    print(slug, "pwml", len(data), hashlib.sha256(data).hexdigest())
except G.GenerateError as e:
    print(slug, "refused", " ".join(str(e).split())[:160])
