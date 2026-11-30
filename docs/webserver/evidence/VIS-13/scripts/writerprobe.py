"""Runs the probe sets of evalmech.py through the REAL writer predicate (head tree), both record shapes. usage: writerprobe.py OUT.json"""
import json, re, sys, collections, runpy
sys.path.insert(0, "C:/t/vis13/src")
from t2pw.pwml.writer import _short_name_only_pathbank_match
E = runpy.run_path("C:/t/vis13-work/r1/evalmech.py", run_name="not_main") if False else None
k = lambda s: re.sub(r"[\W_]+", "", str(s or "").casefold())
rows = json.load(open("C:/t/vis13-work/r1/all_compounds.json", encoding="utf-8")); by = {int(r["id"]): r for r in rows}
D = json.load(open("C:/t/vis13/data/pathbank_short_names.json")); NS, CUR = set(D["not_synonym"]), set(D["curated"])
short_ix = collections.defaultdict(set)
for r in rows:
    if k(r["short_name"]): short_ix[k(r["short_name"])].add(int(r["id"]))
src = open("C:/t/vis13-work/r1/evalmech.py", encoding="utf-8").read()
ns = {}
exec(src[src.index("REVIEWER = "):src.index("RIGHT_IN_PROBE")], ns)
REVIEWER, EXTRA_RIGHT, DOUBT, ABBR = ns["REVIEWER"], ns["EXTRA_RIGHT"], ns["DOUBT"], ns["ABBR"]
def rec(a, p, tie):
    c = [{"pathbank_compound_id": p, "name": by[p]["name"], "short_name": by[p]["short_name"]}]
    if tie:
        c += [{"pathbank_compound_id": q, "name": by[q]["name"], "short_name": by[q]["short_name"]} for q in short_ix[k(by[p]["short_name"])] if q != p]
    return {"name": a, "pathbank_compound_id": p, "mapping_meta": {"candidates": c}}
def refused(a, p, tie):
    return _short_name_only_pathbank_match(rec(a, p, tie), {}, p) is not None
out = {}
for shape in ("single", "tie"):
    t = shape == "tie"
    probe = [(a, p) for a in ABBR for p in short_ix.get(k(a), ())]
    c = collections.Counter()
    lost = []
    for a, p in probe:
        v = "right" if (a, p) in set(REVIEWER) | EXTRA_RIGHT or p in CUR else "doubtful" if (a, p) in DOUBT else "wrong" if p in NS else "own-synonym"
        r = refused(a, p, t); c[(v, r)] += 1
        if r and v in ("right", "doubtful"): lost.append((a, p, by[p]["name"][:30], v))
    cur_lost = [(by[p]["short_name"], p) for p in CUR if p in NS and refused(by[p]["short_name"], p, t)]
    rev_lost = [(a, p) for a, p in REVIEWER if refused(a, p, t)]
    out[shape] = {"probe": {"%s/%s" % (v, "refused" if r else "kept"): n for (v, r), n in sorted(c.items())}, "right_or_doubtful_lost": lost,
                  "reviewer_lost": rev_lost, "curated_lost": len(cur_lost)}
    print(shape, json.dumps(out[shape], ensure_ascii=False))
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
