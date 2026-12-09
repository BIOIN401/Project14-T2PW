"""OQ-02 round 3: review-2's reproduction on real biotin final_mapped.json (offline, no LLM, no cache file)."""
import copy
import json
import os
import sys

os.environ["T2PW_FINAL_PAYLOAD"] = "1"
os.environ["T2PW_OFFLINE_CURATOR"] = "1"
os.environ.pop("T2PW_OUTPUT_STAGES", None)
import t2pw.service.final_payload as head
import t2pw.service.final_payload_stages as fps
from t2pw.clean_model.fill.cache import Cache
from t2pw.pwml.prefreeze_resolution import PrefreezeResolutionError

assert head.__file__.replace("\\", "/").startswith("C:/t/oq/OQ-02/src"), head.__file__
Cache._path = lambda self, key: None


class NoNet:
    def get_json(self, url, params=None):
        return None

    get_text = get_json


ROOT = "C:/t/vis-runs/new1203-out/legs/"
src = json.load(open(ROOT + "biotin/2026-12-04_1652/papers/PMC12642757/strict/final_mapped.json", encoding="utf-8"))
out = {}


def scenario(stages, fail_calls):
    fps.STAGES[:] = stages
    calls = []

    def resolve(p):
        calls.append(1)
        if len(calls) <= fail_calls:
            p["entities"]["compounds"][0]["name"] = "RENAMED IN PLACE"
            raise PrefreezeResolutionError("PREFREEZE_X", "species refused")
        return {"ok": True}

    p = copy.deepcopy(src)
    try:
        _, rep = head.prefreeze_with_final_fill(p, resolve, {"likely_organism": "x"}, {}, fetcher=NoNet(), today="2026-12-08")
        outcome = "returned"
    except PrefreezeResolutionError as exc:
        rep, outcome = {}, "raised: " + str(exc)
    return {"resolver_calls": len(calls), "outcome": outcome,
            "output_stages": rep.get("output_stages"),
            "stage_keys": sorted(k for k in rep if k.startswith("output_stages_"))}


noop = [("noop", lambda payload, ctx: {"changed": 0})]
out["noop_stage_resolver_mutates_then_raises_once"] = scenario(noop, 1)   # review-2: was 3 calls and 2 false keys
out["noop_stage_resolver_always_raises"] = scenario(noop, 99)
out["empty_stages_resolver_mutates_then_raises_once"] = scenario([], 1)


def real_stage(payload, ctx):
    payload["processes"]["reactions"][0]["name"] = "STAGE RENAMED"
    return {"changed": 1}


def resolve_refuses_stage_change(p):
    resolve_refuses_stage_change.calls += 1
    if p["processes"]["reactions"][0]["name"] == "STAGE RENAMED":
        raise PrefreezeResolutionError("PREFREEZE_Y", "refuses the stage's rename")
    return {"ok": True}


resolve_refuses_stage_change.calls = 0
fps.STAGES[:] = [("rename", real_stage)]
p = copy.deepcopy(src)
_, rep = head.prefreeze_with_final_fill(p, resolve_refuses_stage_change, {"likely_organism": "x"}, {}, fetcher=NoNet(), today="2026-12-08")
out["a_real_stage_change_the_resolver_refuses"] = {
    "resolver_calls": resolve_refuses_stage_change.calls,
    "stage_keys": sorted(k for k in rep if k.startswith("output_stages_")),
    "stage_change_gone": p["processes"]["reactions"][0]["name"] != "STAGE RENAMED",
    "fill_kept": bool(p.get("final_payload_fill")) or "final_payload_merge" in p or p != src,
}
fps.STAGES[:] = []
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps(out, indent=1))
