"""VIS-19 remap replay: stored final_mapped.json (+ the run's paper text on head) through map_payload of the tree --src,
then the same final-id fill and run_pwml_export as VIS-17's replays (replay97_17.py / show_replay17.py, unchanged calls).
The existing replays start from final_mapped.json and never call map_payload, so they cannot see VIS-19's mapping change.

- map_payload: id_source "db" (read-only SELECTs, PathBank DB settings loaded by live_launch.py, never printed),
  use_cache False, the Stage-2 pass's switches (no wrapper creation, no structural cleanup: the payload is already the
  Stage-6 result), the run's export mode; --paper passes the run's 01_source_text.txt as paper_text (head only).
- No network, no LLM: HttpClient.get and t2pw.llm.client.chat raise; species LLM / NCBI off.
- DB answers are memoised in --memo (sql, params) -> rows, so base and head see the same database answers; the first
  side (base) fills it, the second reuses it and adds only its own new queries.
Writes --out/<label>/pwml/<idx>.pwml, ir/<idx>.pwml_ir.json, comp/<idx>.json (corpus) and show/<slug>/... (showcases).
usage: remap_replay.py --src SRC --label L --out OUT --memo MEMO.json [--paper] [--only KEY,KEY]"""
import argparse, copy, csv, hashlib, json, os, shutil, sys, threading, time, traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--memo", required=True)
ap.add_argument("--paper", action="store_true")
ap.add_argument("--only", default="")
ap.add_argument("--guard", type=float, default=900.0)
a = ap.parse_args()

sys.path.insert(0, a.src)
os.environ["T2PW_FINAL_PAYLOAD"] = "1"
os.environ["T2PW_PWML_LAYOUT"] = "v2"
os.environ["T2PW_OFFLINE_CURATOR"] = "1"
os.environ["T2PW_SPECIES_LLM"] = "0"
os.environ["T2PW_SPECIES_NCBI"] = "0"

from t2pw.mapping import map_ids  # noqa: E402
from t2pw.service import postpipeline  # noqa: E402
from t2pw.pipeline.export_mode import coerce_mode  # noqa: E402
from t2pw.clean_model.builder import read_run_meta  # noqa: E402
from t2pw.clean_model.fill.cache import Cache  # noqa: E402
from t2pw.service import final_payload as fp  # noqa: E402
import t2pw.llm.client as llm_client  # noqa: E402


def _no_net(*_a, **_k):
    raise RuntimeError("network forbidden (VIS-19 remap replay)")


map_ids.HttpClient.get = _no_net
llm_client.chat = _no_net

MEMO = json.load(open(a.memo, encoding="utf-8")) if os.path.exists(a.memo) else {}
STATS = {"hit": 0, "miss": 0, "errors": 0}
_orig_query = map_ids.PathBankDbResolver._query


def _memo_query(self, sql, params):
    k = json.dumps([sql, list(params)], default=str)
    if k in MEMO:
        STATS["hit"] += 1
        return copy.deepcopy(MEMO[k])
    before = self.last_error
    rows = _orig_query(self, sql, params)
    if self.last_error and self.last_error != before:
        STATS["errors"] += 1  # not memoised: a failed query must not become an answer
        return rows
    STATS["miss"] += 1
    MEMO[k] = json.loads(json.dumps(rows, default=str))
    return copy.deepcopy(MEMO[k])


map_ids.PathBankDbResolver._query = _memo_query


def save_memo():
    tmp = a.memo + ".tmp"
    json.dump(MEMO, open(tmp, "w", encoding="utf-8"))
    os.replace(tmp, a.memo)


class NoNet:
    n = 0

    def get_json(self, url, params=None):
        NoNet.n += 1
        from t2pw.clean_model.fill.http import FetchError
        raise FetchError("network forbidden (replay: fill cache miss)")
    get_text = get_json


REPO = Path(a.src).resolve().parent
OUT = Path(a.out) / a.label
P = "C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/"
meta = {}
for r in csv.DictReader(open("C:/t/integ/docs/pwml_output/evidence/01/tidy_runs.csv", encoding="utf-8")):
    k = r["path"].rsplit("/final_mapped.json", 1)[0]
    meta[k[len(P):] if k.startswith(P) else k] = r
runs = [x for x in json.load(open("C:/t/ev-cm/runlist.json", encoding="utf-8")) if x["q"]]
corpus = sorted(int(p.split(".")[0]) for p in os.listdir("C:/t/vis18-work/ab/replay/c18base/pwml"))
specs = json.load(open("C:/t/vis-pw8-work/scripts/spec.json", encoding="utf-8")) + \
    json.load(open("C:/t/vis-pw8-work/scripts/spec_item6.json", encoding="utf-8"))


def items():
    for idx in corpus:
        run = runs[idx]
        k = run["dir"][len(P):] if run["dir"].startswith(P) else run["dir"]
        m = meta[k]
        yield f"corpus/{idx}", Path(run["dir"]), m["mode"], m.get("pathway_name") or "", m.get("organism") or "", False, \
            OUT / "pwml" / f"{idx}.pwml", OUT / "ir" / f"{idx}.pwml_ir.json", OUT / "comp" / f"{idx}.json", "C:/t/showcase/_work/fillcache"
    for s in specs:
        d = OUT / "show" / s["slug"]
        yield f"show/{s['slug']}", Path(s["run_dir"]), s["mode"], s["pathway_name"], s["organism"], bool(s.get("prefilled")), \
            d / "pathway.pwml", d / "pwml_ir.json", d / "comp.json", "C:/t/showcase2/_work/fillcache"


def one(label, d, mode, pathway_name, organism, prefilled, pwml_p, ir_p, comp_p, fillcache):
    rec = {"item": label, "dir": str(d), "mode": mode, "ok": False, "error": ""}
    payload = json.load(open(d / "final_mapped.json", encoding="utf-8"))
    dropped = []
    for c in payload["entities"].get("compounds") or []:
        if not isinstance(c, dict):
            continue
        pid = map_ids._to_positive_int(c.get("pathbank_compound_id"))
        mm = c.get("mapping_meta") if isinstance(c.get("mapping_meta"), dict) else {}
        dbr = c.get("db_row") if isinstance(c.get("db_row"), dict) else {}
        if pid and map_ids._to_positive_int(mm.get("pathbank_compound_id")) != pid and map_ids._to_positive_int(dbr.get("id")) != pid:
            for f in ("pathbank_compound_id", "pw_compound_id", "pathwhiz_id", "db_id"):
                c.pop(f, None)
            if str((c.get("mapped_ids") or {}).get("pathbank_compound_id") or "") == str(pid):
                c["mapped_ids"].pop("pathbank_compound_id")
            dropped.append([c.get("name"), pid])
    rec["legacy_ids_dropped"] = dropped
    txt = next((c for c in (d / "01_source_text.txt", d.parent / "01_source_text.txt") if c.exists()), None)
    paper_text = txt.read_text(encoding="utf-8", errors="replace") if txt is not None else None
    rec["paper_text"] = bool(paper_text)
    kw = {"paper_text": paper_text} if a.paper else {}
    res = map_ids.map_payload(copy.deepcopy(payload), cache_path=OUT / "work" / "cache.json", id_source="db", use_cache=False,
                              allow_complex_wrapper_creation=False, allow_structural_cleanup=False,
                              mode=coerce_mode(mode), **kw)
    payload = res["payload"]
    comp_p.parent.mkdir(parents=True, exist_ok=True)
    json.dump([{"name": c.get("name"), "pathbank_compound_id": c.get("pathbank_compound_id"),
                "mapped_ids": c.get("mapped_ids"), "query": (c.get("mapping_meta") or {}).get("query"),
                "full_name": (c.get("mapping_meta") or {}).get("full_name"),
                "resolution": (c.get("mapping_meta") or {}).get("resolution"),
                "cands": [x.get("pathbank_compound_id") for x in (c.get("mapping_meta") or {}).get("candidates") or [] if isinstance(x, dict)][:6]}
               for c in payload["entities"].get("compounds") or [] if isinstance(c, dict)],
              open(comp_p, "w", encoding="utf-8"), indent=0, ensure_ascii=False, default=str)
    qr = json.load(open(d / "quarantine_report.json", encoding="utf-8")) if (d / "quarantine_report.json").exists() else {}
    di = qr.get("decision_inputs") or {}
    terms = list(dict.fromkeys(list(di.get("requested_core") or []) + list(di.get("pathway_context_core") or [])))
    ctx = {"key_compounds": terms} if terms else {}
    sdb = bool(qr.get("strict_db", True))
    rm = read_run_meta(str(d))
    if rm.get("pmid_source"):
        rm.pop("pmid", None)
    paper = {k: str(rm[k]) for k in ("pmid", "pmcid", "doi", "title", "year") if rm.get(k)}
    ctx["pathway_name"] = pathway_name
    if organism:
        ctx["likely_organism"] = organism
    if not prefilled:
        state = {"final_payload_paper": paper}
        if paper_text is not None:
            state["final_payload_paper_text"] = paper_text
            state["final_payload_paper_text_source"] = "01_source_text.txt"
        n0 = NoNet.n
        frep = fp.maybe_apply_final_id_fill(payload, ctx, state, fetcher=NoNet(), cache=Cache(fillcache)) or {}
        rec["fill_error"], rec["fill_written"], rec["network_attempts"] = frep.get("error"), frep.get("written"), NoNet.n - n0
    root = OUT / "work" / label.replace("/", "_")
    shutil.rmtree(root, ignore_errors=True)
    (root / "reference").mkdir(parents=True)
    ref = next(p for p in (REPO / "reference/PW000001.pwml", REPO / "reference/PW012926.pwml") if p.exists())
    shutil.copy(ref, root / "reference" / ref.name)
    out = postpipeline.run_pwml_export(
        payload, "Generated Pathway", "", "Metabolic", root, root / "reference" / ref.name,
        3200, 1400, "#FFFFFF", None, sdb, None, None, ctx, coerce_mode(mode))
    rec["ok"] = bool(out.get("ok"))
    rec["error"] = str(out.get("error") or "")[:300]
    xb = out.get("xml_bytes")
    pwml_p.parent.mkdir(parents=True, exist_ok=True)
    ir_p.parent.mkdir(parents=True, exist_ok=True)
    if rec["ok"] and xb:
        pwml_p.write_bytes(xb)
        rec["sha256"] = hashlib.sha256(xb).hexdigest()
    if out.get("pwml_ir") is not None:
        ir_p.write_text(json.dumps(out["pwml_ir"], default=str), encoding="utf-8")
    shutil.rmtree(root, ignore_errors=True)
    return rec


only = set(x for x in a.only.split(",") if x)
OUT.mkdir(parents=True, exist_ok=True)
log = open(OUT / "results.jsonl", "a", encoding="utf-8")
for it in items():
    if only and it[0] not in only:
        continue
    t0, box = time.time(), {}

    def target():
        try:
            box["rec"] = one(*it)
        except BaseException as e:  # noqa: BLE001
            box["err"] = traceback.format_exc()[-600:]

    th = threading.Thread(target=target, daemon=True)
    th.start()
    th.join(a.guard)
    rec = box.get("rec") or {"item": it[0], "ok": False, "error": box.get("err", "TIMEOUT")}
    rec["seconds"] = round(time.time() - t0, 1)
    rec["db"] = dict(STATS)
    log.write(json.dumps(rec) + "\n")
    log.flush()
    save_memo()
    print(it[0], rec["ok"], rec["seconds"], STATS, flush=True)
print("REMAP_DONE", a.label, "network_attempts", NoNet.n, STATS, flush=True)
os._exit(0)
