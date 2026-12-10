"""OQ-02b: 84e889c9 final_payload.py vs this tree's, on the four study payloads (offline), other modules from this tree."""
import copy
import hashlib
import importlib.util
import json
import os
import sys

os.environ["T2PW_FINAL_PAYLOAD"] = "1"
os.environ["T2PW_OFFLINE_CURATOR"] = "1"
import t2pw.service.final_payload as head
from t2pw.clean_model.fill.cache import Cache

Cache._path = lambda self, key: None
spec = importlib.util.spec_from_file_location("merge_fp", "C:/t/vis-runs/scratch/oq/OQ-02b/merge_final_payload.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
assert head.__file__.replace("\\", "/").startswith("C:/t/oq/OQ-02b/src")


class NoNet:
    def get_json(self, url, params=None):
        return None

    get_text = get_json


B = "C:/t/vis-runs/new1203-out/legs/"
RUNS = {"biotin": "biotin/2026-12-04_1652/papers/PMC12642757/strict",
        "irinotecan": "irinotecan/2026-12-04_1856/papers/PMC13246723/strict",
        "urea_cycle": "urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/strict",
        "artemisinin": "artemisinin-r2/2026-12-04_2040/papers/PMC12022088/strict"}
out = {}
for slug, rel in RUNS.items():
    src = json.load(open(B + rel + "/final_mapped.json", encoding="utf-8"))
    text = open(B + rel.rsplit("/", 1)[0] + "/01_source_text.txt", encoding="utf-8", errors="replace").read()
    row = {}
    for name, mod in (("merge84e889c9", old), ("head", head)):
        p = copy.deepcopy(src)
        mod.maybe_apply_final_id_fill(p, {}, {"final_payload_paper_text": text}, fetcher=NoNet())
        row[name] = hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()
    row["identical"] = row["merge84e889c9"] == row["head"]
    out[slug] = row
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps(out, indent=1))
