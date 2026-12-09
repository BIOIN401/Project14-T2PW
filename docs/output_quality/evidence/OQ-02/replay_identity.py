"""OQ-02 proof on real data: final_mapped.json of the four study pathways through maybe_apply_final_id_fill.
Run once per tree (argv[1] = output json): the base tree (no stage seam) and the OQ-02 tree. Offline: a fetcher that
answers nothing, no cache file, no LLM. In the OQ-02 tree it also runs with T2PW_OUTPUT_STAGES=0."""
import copy
import hashlib
import json
import os
import sys

os.environ["T2PW_FINAL_PAYLOAD"] = "1"
os.environ["T2PW_OFFLINE_CURATOR"] = "1"
import t2pw.service.final_payload as fp
from t2pw.clean_model.fill.cache import Cache

try:
    import t2pw.service.final_payload_stages as fps
    stages_len = len(fps.STAGES)
except ImportError:
    fps, stages_len = None, None

Cache._path = lambda self, key: None  # memory only, no cache file written

BASE = "C:/t/vis-runs/new1203-out/legs/"
RUNS = {
    "biotin": "biotin/2026-12-04_1652/papers/PMC12642757/strict",
    "irinotecan": "irinotecan/2026-12-04_1856/papers/PMC13246723/strict",
    "urea_cycle": "urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/strict",
    "artemisinin": "artemisinin-r2/2026-12-04_2040/papers/PMC12022088/strict",
}


class NoNet:
    def get_json(self, url, params=None):
        return None

    get_text = get_json


def run(src, text, off):
    if off:
        os.environ["T2PW_OUTPUT_STAGES"] = "0"
    else:
        os.environ.pop("T2PW_OUTPUT_STAGES", None)
    p = copy.deepcopy(src)
    rep = fp.maybe_apply_final_id_fill(p, {}, {"final_payload_paper_text": text}, fetcher=NoNet())
    return json.dumps(p, sort_keys=True), rep


def h(s):
    return hashlib.sha256(s.encode()).hexdigest()


out = {"tree": os.environ["PYTHONPATH"], "stages_len": stages_len, "pathways": {}}
for slug, rel in RUNS.items():
    src = json.load(open(BASE + rel + "/final_mapped.json", encoding="utf-8"))
    text = open(BASE + rel.rsplit("/", 1)[0] + "/01_source_text.txt", encoding="utf-8", errors="replace").read()
    sa, ra = run(src, text, off=False)
    row = {"sha256": h(sa), "bytes": len(sa), "changed_vs_input": sa != json.dumps(src, sort_keys=True),
           "output_stages_report": ra.get("output_stages", "<absent>")}
    if fps is not None:
        sb, rb = run(src, text, off=True)
        row["sha256_flag_off"] = h(sb)
        row["output_stages_report_flag_off"] = rb.get("output_stages", "<absent>")
    out["pathways"][slug] = row
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps(out, indent=1))
