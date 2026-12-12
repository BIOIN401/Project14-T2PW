"""OQ-19 study (offline: no DB, network or LLM). usage: study2.py TREE OUT.json
Part 1: final_mapped.json of the four study runs through _enforce_shipped_identity_names, digest per row.
Part 2: the eight real fold pairs: fold (process_normalizer._dedupe_named_rows) then map_payload over the emulated PathBank,
        with the run's own paper text; per pair the surviving row's record keys."""
import copy, hashlib, json, sys, tempfile
from pathlib import Path
TREE, OUT = sys.argv[1], sys.argv[2]
sys.path.insert(0, TREE + "/src"); sys.path.insert(0, TREE + "/tests")
import test_vis19_full_name_match as vis19
import test_oq_14_abbreviations as oq14
from t2pw.mapping import map_ids
from t2pw.pipeline import process_normalizer as pn

ROOT = "C:/t/vis-runs/new1203-out/legs/"
RUNS = {
    "biotin": "biotin/2026-12-04_1652/papers/PMC12642757",
    "irinotecan": "irinotecan/2026-12-04_1856/papers/PMC13246723",
    "urea_cycle": "urea_cycle-r2/2026-12-04_1953/papers/PMC13252948",
    "artemisinin": "artemisinin-r2/2026-12-04_2040/papers/PMC12022088",
}
PAIRS = {
    "artemisinin": [("AA", "artemisinic acid"), ("DHAA", "dihydroartemisinic acid"), ("ART", "artemisinin"), ("FPP", "farnesyl diphosphate")],
    "biotin": [("KAPA", "7-keto-8-aminopelargonic acid"), ("DAPA", "7,8-diaminopelargonic acid"), ("DTB", "dethiobiotin")],
    "urea_cycle": [("ADMA", "asymmetric dimethylarginine")],
    "irinotecan": [],
}
vis19.ROWS = vis19.ROWS + [oq14.DHAA]
tmp = Path(tempfile.mkdtemp(prefix="oq19s_"))
out = {"part1": {}, "part2": {}}


def dig(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, default=str).encode()).hexdigest()[:12]


for slug, rel in RUNS.items():
    base = ROOT + rel
    meta = json.load(open(base + "/strict/merged_payload.json", encoding="utf-8"))
    fm = json.load(open(base + "/strict/final_mapped.json", encoding="utf-8"))
    organism = str((fm.get("metadata") or {}).get("organism") or "")
    rows1 = {}
    for kind, key in (("compound", "compounds"), ("protein", "proteins")):
        for i, row in enumerate(fm["entities"].get(key, [])):
            r = copy.deepcopy(row)
            m = r.get("mapping_meta") or {}
            pool = m.get("candidates") or m.get("rejected_candidates") or []
            res = {"status": "mapped" if r.get("mapped_ids") else "unmapped", "candidates": copy.deepcopy(pool),
                   "mapped_ids": copy.deepcopy(r.get("mapped_ids") or {})}
            rep = map_ids._enforce_shipped_identity_names(r, res, kind=kind, entity_name=str(r.get("name") or ""), organism=organism)
            rows1["%s#%d:%s" % (kind, i, r.get("name"))] = {"digest": dig(r), "rejected": rep["rejected"],
                "rejected_mapped_ids": (r.get("mapping_meta") or {}).get("rejected_mapped_ids"),
                "had_prior_rejected": bool((row.get("mapping_meta") or {}).get("rejected_mapped_ids")),
                "had_full_name": "full_name" in (row.get("mapping_meta") or {})}
    out["part1"][slug] = rows1
    # part 2
    text = open(base + "/01_source_text.txt", encoding="utf-8", errors="replace").read()
    fm_by = {str(c.get("name")): c for c in fm["entities"]["compounds"]}
    for abbr, fullrow in PAIRS[slug]:
        fmr = fm_by.get(abbr) or fm_by.get(fullrow) or {}
        ids = {k: v for k, v in (fmr.get("mapped_ids") or (fmr.get("mapping_meta") or {}).get("rejected_mapped_ids") or {}).items() if v}
        if abbr == "DHAA":
            abbr_meta = vis19._map(["DHAA"], text if "dihydroartemisinic acid (DHAA)" in text else
                                   "The enzyme makes dihydroartemisinic acid (DHAA) from artemisinic acid.", tmp)["DHAA"]["mapping_meta"]
            src = "emulated DB: real OQ-14 refusal of 977"
        elif ids:
            abbr_meta = {"full_name": {"name": fullrow, "decision": "refused", "reason": "full_name_confirms_nothing",
                                       "refused_candidate": {"pathbank_compound_id": ids.get("pathbank_compound_id"), "names": [abbr]}},
                         "rejected_mapped_ids": ids}
            src = "synthetic OQ-14 record from the saved final_mapped ids of %r" % (fmr.get("name"),)
        else:
            abbr_meta = {}
            src = "no id to refuse (saved row ships none)"
        alias = {"name": fullrow, "mapped_ids": {}, "mapping_meta": copy.deepcopy(abbr_meta)}
        full = {"name": fullrow, "mapped_ids": {}, "mapping_meta": {"resolution": {"status": "novel"}, "candidates": []}}
        rows = [copy.deepcopy(full), alias]
        pn._dedupe_named_rows(rows)
        folded = rows[0]
        res_row = vis19._map([fullrow], text, tmp, {fullrow: folded})[fullrow]
        m = res_row["mapping_meta"]
        out["part2"]["%s:%s->%s" % (slug, abbr, fullrow)] = {
            "record_source": src, "keys": sorted(k for k in ("full_name", "rejected_mapped_ids", "identity_admission") if k in m),
            "full_name_decision": (m.get("full_name") or {}).get("decision"),
            "refused_candidate": (m.get("full_name") or {}).get("refused_candidate"),
            "rejected_mapped_ids": m.get("rejected_mapped_ids"),
            "mapped_ids": res_row.get("mapped_ids"), "pathbank_compound_id": res_row.get("pathbank_compound_id"),
            "resolution_status": (m.get("resolution") or {}).get("status")}
json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1, sort_keys=True, default=str)
print("wrote", OUT, {s: len(v) for s, v in out["part1"].items()}, len(out["part2"]))
