"""OQ-40 replay over the four study runs: the stage with the real fetcher (cache fills), then the resolver-acceptance proof.
No LLM: T2PW_OFFLINE_CURATOR=1 and no chat_fn. Writes to C:/t/vis-runs/scratch/oq/OQ-40/replay/<name>/."""
import copy
import json
import os
import sys
import time
from pathlib import Path

os.environ["T2PW_OFFLINE_CURATOR"] = "1"
sys.path.insert(0, "C:/t/oq/OQ-40/src")
from t2pw.clean_model.fill.cache import Cache  # noqa: E402
from t2pw.clean_model.fill.http import FetchError, Throttle, UrllibFetcher  # noqa: E402
from t2pw.service import final_payload_reactions as R  # noqa: E402

LEGS = Path("C:/t/vis-runs/new1203-out/legs")
RUNS = {
    "biotin": "biotin/2026-12-04_1652/papers/PMC12642757/strict",
    "irinotecan": "irinotecan/2026-12-04_1856/papers/PMC13246723/strict",
    "urea_cycle": "urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/strict",
    "artemisinin": "artemisinin-r2/2026-12-04_2040/papers/PMC12022088/strict",
}
OUT = Path("C:/t/vis-runs/scratch/oq/OQ-40/replay")
ONLY = sys.argv[1:] or list(RUNS)
TODAY = time.strftime("%Y-%m-%d")


class CachedOnly:
    """A fetcher that never touches the network: every request fails like a dead network."""
    refused = 0
    circuit_open = False

    def get_json(self, url, params=None):
        raise FetchError("cached only")

    get_text = get_json


def load(name):
    return json.loads((LEGS / RUNS[name] / "final_mapped.json").read_text(encoding="utf-8"))


def step1(payload, cache, fetcher):
    """Hit rates: main participants with a ChEBI id; reactions whose (substrate id, product id) pair query returned records."""
    net = R._Net(fetcher, cache, TODAY)
    run = R._Run(payload, net, R._Chebi(net))
    mains = with_id = rx_n = rx_pair = rx_hit = 0
    for rx in payload.get("processes", {}).get("reactions", []):
        ins, outs = R._stated(run, rx.get("inputs")), R._stated(run, rx.get("outputs"))
        mi, mo = [m for m in ins if m.main], [m for m in outs if m.main]
        rx_n += 1
        for m in mi + mo:
            mains += 1
            with_id += bool(m.ids)
        a = next((m.ids[:2] for m in mi if m.ids), [])
        b = next((m.ids[:2] for m in mo if m.ids), [])
        if a and b:
            rx_pair += 1
            hit = any(run.search(f"chebi:{x} chebi:{y}", 50) for x in a for y in b)
            rx_hit += bool(hit)
    return {"reactions": rx_n, "main_participants": mains, "main_with_chebi_id": with_id, "reactions_with_pair": rx_pair, "reactions_pair_hit_rhea": rx_hit}


for name in ONLY:
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    payload = load(name)
    cache = Cache()  # <tree>/clean_model_cache
    fetcher = UrllibFetcher(throttle=Throttle(interval=1.0))
    t0 = time.time()
    s1 = step1(copy.deepcopy(payload), cache, fetcher)
    (d / "step1.json").write_text(json.dumps(s1, indent=1), encoding="utf-8")
    print(name, "step1", s1, round(time.time() - t0), "s", flush=True)
    after = copy.deepcopy(payload)
    ctx = {"fetcher": fetcher, "cache": cache, "today": TODAY, "paper_text": None, "chat_fn": None, "offline": True, "state": {}, "organism": ""}
    rep = R.anchor_reactions(after, ctx)
    (d / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    (d / "payload_after.json").write_text(json.dumps(after, indent=1, ensure_ascii=False), encoding="utf-8")
    (d / "payload_before.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(name, "stage", {k: v for k, v in rep.items() if k not in ("details",)}, round(time.time() - t0), "s", flush=True)
    # idempotence on the real data
    again = copy.deepcopy(after)
    rep2 = R.anchor_reactions(again, {**ctx, "fetcher": CachedOnly()})
    print(name, "idempotent:", again == after, flush=True)
print("done", flush=True)
