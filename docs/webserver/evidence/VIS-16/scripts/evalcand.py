"""VIS-16 step 2: measure candidate rules for short-name-only PathBank matches on
 (i) the audit table (260 curated owned/shared rows + the probe's curated rows + the extra wrong rows),
 (ii) every compound record of the corpus + showcase IRs (VIS-13 replays; IR is upstream of the writer),
 (iii) the VIS-13 reviewer probes (test_rev13.py, test_rev13b.py, abbr.py's abbreviation list) and VIS-13's own pins,
 (iv) the glycolysis / TCA probe.
Two record shapes: single (the record holds only that row) and tie (it holds every row sharing that short name).
The common part (is it a short-name-only match at all?) is the writer's own code, imported from the base tree;
only the decision tail varies. usage: evalcand.py VERDICTS.json OUT.json"""
import json, re, sys, glob, collections
sys.path.insert(0, "C:/t/vis16-work/s")
sys.path.insert(0, "C:/t/vis16/src")
from t2pw.pwml import writer as W
from probe_rows import EVAL, REV, GLYTCA

k = lambda s: re.sub(r"[\W_]+", "", str(s or "").casefold())
V = {int(i): v["verdict"] for i, v in json.load(open(sys.argv[1], encoding="utf-8")).items()}
D = json.load(open("C:/t/vis16/data/pathbank_short_names.json", encoding="utf-8"))
NS, OWN, SHR, CUR = (set(D[n]) for n in ("not_synonym", "owned", "shared", "curated"))
RW = {i for i, v in V.items() if v == "wrong"}
rows = json.load(open("C:/t/vis13-work/r1/all_compounds.json", encoding="utf-8"))
by = {int(r["id"]): r for r in rows}
short_ix = collections.defaultdict(set)
for r in rows:
    if k(r["short_name"]):
        short_ix[k(r["short_name"])].add(int(r["id"]))
# keep-list for (b): audit-right rows that (a) can refuse (owned, or shared in a tie)
KEEP = {i for i, v in V.items() if v == "right" and (i in OWN or i in SHR)}
REVIEWER_RIGHT = {281137, 108676, 284410, 112813, 112818, 108758, 104621, 109267}  # VIS-13 round 1 (+ H+ 109267)
REVIEWER_DOUBT = {40443, 40444}


def first_int(r, keys):
    for key in keys:
        v = W._to_positive_int(r.get(key))
        if v is not None:
            return v
    return None


def facts(record, db_row, pid):
    """The writer's own test for a short-name-only match; returns None (not one) or (owned_or_greek, shared_tie)."""
    rows_ = W._held_pathbank_rows(record, db_row, pid)
    shorts = {W._plain_key(r["short_name"]) for r in rows_ if W._plain_key(r["short_name"])}
    ours = [v for n in [db_row.get("name") or record.get("name")] for v in W._name_variants(n)]
    direct = {W._plain_key(v) for v in ours} | {W._plain_key(W._STEREO_OR_LOCANT.sub("", v.casefold().strip())) for v in ours}
    greek = {W._plain_key(W._LEADING_DESCRIPTORS.sub("", W._greek_spelled(v))) for v in ours}
    if not shorts & (direct | greek):
        return None
    full = [r["name"] for r in rows_ if r.get("name")]
    mine = ours + [s for s in record.get("synonyms") or [] if isinstance(s, str)]
    if any(W._same_compound_name(o, f) for o in mine for f in full):
        return None
    meta = record.get("mapping_meta") if isinstance(record.get("mapping_meta"), dict) else {}
    match = record.get("db_match") if isinstance(record.get("db_match"), dict) else {}
    tie = any(isinstance(c, dict) and W._plain_key(c.get("short_name")) in shorts
              and (W._to_positive_int(c.get("pathbank_compound_id") or c.get("id")) or pid) != pid
              for c in list(meta.get("candidates") or []) + list(match.get("candidates") or []))
    return (pid in OWN or not shorts & direct), (pid in SHR and tie)


def refuse(variant, pid, f):
    if f is None or pid is None:
        return False
    og, st = f
    if variant in ("d", "b+d") and pid in RW:
        return True
    if pid not in NS:
        return False
    if variant in ("base", "d"):
        return pid not in CUR and (og or st)
    if variant == "a":
        return og or st
    if variant in ("b", "b+d"):
        return pid not in KEEP and (og or st)
    if variant == "c":
        return st or (pid not in CUR and og)
    raise ValueError(variant)


VARIANTS = ["base", "a", "b", "c", "d", "b+d", "head"]


def rec(a, p, tie):
    c = [{"pathbank_compound_id": p, "name": by[p]["name"], "short_name": by[p]["short_name"]}]
    if tie:
        c += [{"pathbank_compound_id": q, "name": by[q]["name"], "short_name": by[q]["short_name"]}
              for q in sorted(short_ix[k(by[p]["short_name"])]) if q != p][:8]  # the tie flag needs one; names of other ids never count
    return {"name": a, "pathbank_compound_id": p, "mapping_meta": {"candidates": c}}


def verdict(p):
    if p in V:
        return V[p]
    if p in REVIEWER_RIGHT:
        return "right"
    if p in REVIEWER_DOUBT:
        return "amb"
    if p in CUR:
        return "UNREVIEWED"
    return "wrong"  # VIS-13 probe accounting: a non-curated row labelled with a common abbreviation


def tally(cases):
    """cases: (name, pid, verdict, shape, record). Returns per variant counts and the lost / still-written lists."""
    out = {}
    fs = [facts(r, {}, p) for a, p, v, shape, r in cases]
    for var in VARIANTS:
        c = collections.Counter(); lost, kept_wrong = [], []
        for (a, p, v, shape, r), f in zip(cases, fs):
            if f is None:
                c["not_short_only"] += 1
                continue
            x = (W._short_name_only_pathbank_match(r, {}, p) is not None) if var == "head" else refuse(var, p, f)
            c[f"{v}/{'refused' if x else 'kept'}"] += 1
            if x and (v == "right" or (v == "amb" and shape == "single")):
                lost.append(f"{a}->{p} {shape} ({v})")
            if not x and v == "wrong":
                kept_wrong.append(f"{a}->{p} {shape}")
        out[var] = {"counts": dict(sorted(c.items())), "correct_lost": lost, "wrong_still_written": kept_wrong[:40],
                    "n_wrong_still_written": len(kept_wrong)}
    return out


def abbr_cases(abbrs):
    cases = []
    for a in dict.fromkeys(abbrs):
        for p in sorted(short_ix.get(k(a), ())):
            for shape in ("single", "tie"):
                cases.append((a, p, verdict(p), shape, rec(a, p, shape == "tie")))
    return cases


R = {}
# (i) audit table
audit_ids = sorted(V)
R["i_audit"] = tally([(by[p]["short_name"], p, V[p], s, rec(by[p]["short_name"], p, s == "tie")) for p in audit_ids for s in ("single", "tie")])
# (iii) reviewer probes
rev_cases = []
for a, p in [("Gln", 500), ("Pro", 106), ("Man", 111), ("S1P", 188), ("aKG", 134), ("ACP", 104621)]:  # test_rev13.py
    rev_cases.append((a, p, verdict(p), "single", rec(a, p, False)))
rev_cases.append(("S1P", 188, "right", "tie", rec("S1P", 188, True)))  # test_rev13b.py
for a, p in [("G6P", 969), ("G6P", 43030), ("F6P", 41456), ("Glu", 395), ("MAG", 40622), ("MK", 15980)]:  # test_rev13b WRONG
    for s in ("single", "tie"):
        rev_cases.append((a, p, "wrong", s, rec(a, p, s == "tie")))
R["iii_reviewer_tests"] = tally(rev_cases)
R["iii_reviewer_abbr"] = tally(abbr_cases(REV))
R["iii_vis13_evalmech_abbr"] = tally(abbr_cases(EVAL))
# (iv) glycolysis / TCA
R["iv_glycolysis_tca"] = tally(abbr_cases(GLYTCA))
# (ii) corpus + showcases: every compound record of the IRs the writer reads
irs = sorted(glob.glob("C:/t/vis13-work/replay/c13head3/ir/*.pwml_ir.json")) + sorted(glob.glob("C:/t/vis13-work/show/head3/*/pwml_ir.json"))
irs = [p for p in irs if not p.endswith("_report.json")]
corp = collections.defaultdict(list)
n_rec = 0
for path in irs:
    ir = json.load(open(path, encoding="utf-8"))
    for r in (ir.get("entities") or {}).get("compounds") or []:
        if not isinstance(r, dict):
            continue
        n_rec += 1
        pid = first_int(r, ["pw_compound_id", "pathbank_compound_id"]) or first_int(r, ["pathwhiz_id"])
        held = r.get("db_row") if isinstance(r.get("db_row"), dict) else {}
        f = facts(r, held, pid) if pid else None
        for var in VARIANTS:
            if ((W._short_name_only_pathbank_match(r, held, pid) is not None) if (var == "head" and pid) else refuse(var, pid, f)):
                corp[var].append(f"{path.split('/')[-1][:40]}|{r.get('name')}->{pid}")
R["ii_corpus_show"] = {"ir_files": len(irs), "compound_records": n_rec,
                       **{var: {"refused": len(corp[var]), "list": corp[var]} for var in VARIANTS}}
json.dump(R, open(sys.argv[2], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
for setname, res in R.items():
    print("==", setname)
    if setname.startswith("ii_"):
        for var in VARIANTS:
            print(f"  {var:5} refused {res[var]['refused']}: {res[var]['list'][:12]}")
        continue
    for var, x in res.items():
        print(f"  {var:5} {x['counts']} LOST={len(x['correct_lost'])} {x['correct_lost'][:8]} WRONG_KEPT={x['n_wrong_still_written']}")
