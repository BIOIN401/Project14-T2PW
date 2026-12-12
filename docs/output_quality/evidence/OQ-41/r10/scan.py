"""scan.py [anchor]: every saved payload through the stage with the round-8 fold and with the fold disabled (= old code); lists each fold, losses, idempotence, switch off."""
import copy, json, os, socket, sys, collections
from pathlib import Path
HERE = Path(__file__).parent
ANCH = "anchor" in sys.argv
os.environ["T2PW_CONSOLIDATION"] = "1"
def _no(*a, **k): raise RuntimeError("NETWORK")
socket.socket.connect = _no
from t2pw.clean_model.fill.cache import Cache
from t2pw.service import final_payload_reactions as R
assert "OQ-41" in R.__file__, R.__file__
os.environ[R.SWITCH] = "1" if ANCH else "0"
class RO(Cache):
    def put(self, *a, **k): pass
CACHE = RO("C:/t/vis-runs/oqkit/rhea_cache")
def load(p):
    j = json.loads(open(p, "rb").read().decode("utf-8-sig"))
    for _ in range(2):
        if not isinstance(j.get("processes"), dict):
            j = next(j[k] for k in ("payload", "final_payload", "result", "data", "extraction") if isinstance(j.get(k), dict))
    return j
def ctx(paper): return {"fetcher": None, "cache": CACHE, "today": "2026-12-01", "paper_text": paper, "chat_fn": None, "offline": True, "state": {}, "organism": ""}
dumps = lambda x: json.dumps(x, sort_keys=True, default=str, ensure_ascii=False)
LOG = []
mg, ff = R._Consol.merge_group, R._Consol.fold_enzymeless
def rec_mg(self, cl, why, item, opposite=False, prefer=None):
    if prefer is None: return mg(self, cl, why, item, opposite)
    e, v = cl[0], cl[1]
    e0, v0 = copy.deepcopy(e.rx), copy.deepcopy(v.rx)
    k = mg(self, cl, why, item, opposite, prefer)
    r = k.rx
    parts = (r.get("inputs") or []) + (r.get("outputs") or [])
    fl = dumps(r.get("flags") or [])
    lost = [n for n in v.ins + v.outs + [x for x in (e0.get("inputs") or []) + (e0.get("outputs") or []) if isinstance(x, str)] if not any(self.same(n, m) for m in parts) and n not in fl]
    qs = [q.get("quote") if isinstance(q, dict) else q for q in r.get("evidence_quotes") or []]
    LOG.append({"v": v0.get("name"), "e": e0.get("name"), "name": r.get("name"), "v_io": [v0.get("inputs"), v0.get("outputs")], "e_io": [e0.get("inputs"), e0.get("outputs")], "io": [r.get("inputs"), r.get("outputs")],
                "e_enz": [self.M._actor_name(a) for a in e0.get("enzymes") or []], "e_mod": [self.M._actor_name(a) for a in e0.get("modifiers") or []], "enz": [self.M._actor_name(a) for a in r.get("enzymes") or []],
                "e_prov": sorted({str(a.get("provenance")) for a in e0.get("enzymes") or [] if isinstance(a, dict)}),
                "vq": v.quotes, "eq": e.quotes, "v_state": v0.get("biological_state"), "e_state": e0.get("biological_state"), "state": r.get("biological_state"),
                "rev": [v0.get("reversible"), v0.get("direction"), e0.get("reversible"), e0.get("direction"), r.get("reversible"), r.get("direction")],
                "lost_participants": lost, "lost_quotes": [q for q in v.quotes + e.quotes if q not in qs],
                "v_extra": {k2: x for k2, x in v0.items() if x not in (None, "", [], {}, False) and k2 not in ("name", "inputs", "outputs", "evidence", "biological_state", "enzymes", "modifiers") and r.get(k2) != x},
                "new_flags": [f for f in r.get("flags") or [] if f not in (e0.get("flags") or [])]})
    return k
R._Consol.merge_group = rec_mg
items = json.load(open(HERE / "payloads.json"))
res, uniq, cnt = [], collections.OrderedDict(), collections.Counter()
for it in items:
    p0 = load(it["path"])
    paper = open(it["paper"], encoding="utf-8", errors="replace").read() if it.get("paper") else ""
    cnt["payloads"] += 1
    os.environ["T2PW_CONSOLIDATION"] = "0"
    p = copy.deepcopy(p0); R.consolidate_reactions(p, ctx(paper)); cnt["off_changed"] += dumps(p) != dumps(p0)
    os.environ["T2PW_CONSOLIDATION"] = "1"
    R._Consol.fold_enzymeless = lambda self: None
    o = copy.deepcopy(p0); ro = R.consolidate_reactions(o, ctx(paper))
    R._Consol.fold_enzymeless = ff
    LOG.clear()
    n = copy.deepcopy(p0); rn = R.consolidate_reactions(n, ctx(paper))
    if "error" in rn or "error" in ro: cnt["errors"] += 1; print("ERROR", it["path"], ro.get("error"), rn.get("error"))
    folds = copy.deepcopy(LOG)
    LOG.clear()
    n2 = copy.deepcopy(n); R.consolidate_reactions(n2, ctx(paper))
    if dumps(n2) != dumps(n):
        o2 = copy.deepcopy(o); R.consolidate_reactions(o2, ctx(paper)) 
        cnt["not_idempotent"] += 1; print("NOT IDEMPOTENT", it["path"], "refold", len(LOG), "keys", [k for k in n2 if dumps(n2.get(k)) != dumps(n.get(k))])
    several = [(r.get("name"), f.get("candidates"), r.get("evidence")) for r in n["processes"]["reactions"] if isinstance(r, dict) for f in r.get("flags") or [] if isinstance(f, dict) and f.get("flag") == "no_enzyme_could_fold_into_several"]
    sep = []
    for r in n["processes"]["reactions"]:
        if isinstance(r, dict) and not r.get("enzymes") and R._SEPARATE_ROUTE.search(" ".join([str(r.get("name") or "")] + R._quotes(r))): sep.append(r.get("name"))
    cnt["reactions"] += len(p0["processes"]["reactions"]); cnt["folds"] += len(folds); cnt["payloads_with_folds"] += bool(folds); cnt["several"] += len(several); cnt["sep_guard_rows"] += len(sep)
    if not folds and not several and dumps(o) != dumps(n): cnt["changed_without_fold"] += 1; print("CHANGED WITHOUT FOLD", it["path"])
    for f in folds:
        k = dumps([f["v"], f["e"], f["v_io"], f["e_io"], f["vq"], f["eq"]])
        uniq.setdefault(k, {**f, "paths": [], "paper": it.get("paper")})["paths"].append(it["path"])
    for s in several:
        uniq.setdefault("SEV" + dumps(s), {"several": s, "paths": []})["paths"].append(it["path"])
tag = "anchor" if ANCH else "plain"
json.dump(list(uniq.values()), open(HERE / f"folds_{tag}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
print(tag, dict(cnt), "unique", len(uniq))
