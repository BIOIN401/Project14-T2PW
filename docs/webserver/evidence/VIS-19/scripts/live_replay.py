"""VIS-19 live A/B, mapping half: every map_payload call a live head leg made (captured by live/hook/sitecustomize.py)
replayed through map_payload of --src with the recorded input payload and switches; head passes the recorded paper text,
base does not (base has no such argument). id_source "db" (read-only), use_cache False, no network / LLM, DB answers
memoised in --memo (base first). Writes OUT/<label>/<call>.json: per compound name, PathBank id, mapped ids, full-name note.
usage: live_replay.py --src SRC --label L --dump DIR --out OUT --memo MEMO.json [--paper]"""
import argparse, copy, glob, json, os, sys

ap = argparse.ArgumentParser()
for k in ("--src", "--label", "--dump", "--out", "--memo"):
    ap.add_argument(k, required=True)
ap.add_argument("--paper", action="store_true")
a = ap.parse_args()
sys.path.insert(0, a.src)
os.environ["T2PW_SPECIES_LLM"] = "0"
os.environ["T2PW_SPECIES_NCBI"] = "0"
from t2pw.mapping import map_ids  # noqa: E402
from t2pw.pipeline.export_mode import coerce_mode  # noqa: E402
import t2pw.llm.client as llm_client  # noqa: E402


def _no_net(*_a, **_k):
    raise RuntimeError("network forbidden (VIS-19 live replay)")


map_ids.HttpClient.get = _no_net
llm_client.chat = _no_net
MEMO = json.load(open(a.memo, encoding="utf-8")) if os.path.exists(a.memo) else {}
_orig = map_ids.PathBankDbResolver._query


def _q(self, sql, params):
    k = json.dumps([sql, list(params)], default=str)
    if k not in MEMO:
        before = self.last_error
        rows = _orig(self, sql, params)
        if self.last_error and self.last_error != before:
            return rows
        MEMO[k] = json.loads(json.dumps(rows, default=str))
    return copy.deepcopy(MEMO[k])


map_ids.PathBankDbResolver._query = _q
out = os.path.join(a.out, a.label)
os.makedirs(out, exist_ok=True)
for p in sorted(glob.glob(os.path.join(a.dump, "call_*.json"))):
    rec = json.load(open(p, encoding="utf-8"))
    kw = dict(rec["kwargs"])
    paper = kw.pop("paper_text", None)
    kw.pop("cache_path", None)
    kw.update(cache_path=os.path.join(out, "cache.json"), id_source="db", use_cache=False)
    if "mode" in kw:
        kw["mode"] = coerce_mode(kw["mode"])
    if a.paper and paper:
        kw["paper_text"] = paper
    res = map_ids.map_payload(copy.deepcopy(rec["payload"]), **kw)
    comps = [{"name": c.get("name"), "pathbank_compound_id": c.get("pathbank_compound_id"), "mapped_ids": c.get("mapped_ids"),
              "full_name": (c.get("mapping_meta") or {}).get("full_name")}
             for c in res["payload"]["entities"].get("compounds") or [] if isinstance(c, dict)]
    json.dump({"call": os.path.basename(p), "had_paper_text": bool(paper), "compounds": comps},
              open(os.path.join(out, os.path.basename(p)), "w", encoding="utf-8"), indent=0, ensure_ascii=False, default=str)
    print(os.path.basename(p), len(comps), flush=True)
json.dump(MEMO, open(a.memo, "w", encoding="utf-8"))
print("LIVE_REPLAY_DONE", a.label, flush=True)
os._exit(0)
