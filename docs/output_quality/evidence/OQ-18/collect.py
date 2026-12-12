"""OQ-18 scratch: collect every compound ChEBI id of the 4 study runs + 9 showcase payloads, read the PathBank row
(SELECT only) and ChEBI (read-only GET), classify agreement. Writes collect.json beside this file. No credentials printed."""
import json, os, re, sys, glob, unicodedata
sys.path.insert(0, "C:/t/oq/OQ-18/src")

OUT = "C:/t/vis-runs/scratch/oq/OQ-18"
RUNS = {
    "biotin": "C:/t/vis-runs/new1203-out/legs/biotin/2026-12-04_1652/papers/PMC12642757/strict/final_mapped.json",
    "irinotecan": "C:/t/vis-runs/new1203-out/legs/irinotecan/2026-12-04_1856/papers/PMC13246723/strict/final_mapped.json",
    "urea_cycle": "C:/t/vis-runs/new1203-out/legs/urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/strict/final_mapped.json",
    "artemisinin": "C:/t/vis-runs/new1203-out/legs/artemisinin-r2/2026-12-04_2040/papers/PMC12022088/strict/final_mapped.json",
}
for d in sorted(glob.glob("C:/t/vis-pw12-work/show/d1203/*/final_payload.json")) + ["C:/t/vis-pw12-work/item6/d1203/ent-item6/final_payload.json"]:
    RUNS["show:" + os.path.basename(os.path.dirname(d))] = d


def num(v):
    m = re.search(r"(\d+)", str(v or ""))
    return m.group(1) if m else None


def compounds(doc):
    ents = doc.get("entities") if isinstance(doc.get("entities"), dict) else doc
    return [r for r in ents.get("compounds") or [] if isinstance(r, dict)]


def nrm(s):
    s = unicodedata.normalize("NFKD", str(s or "")).casefold()
    return re.sub(r"[^a-z0-9]+", "", s)


CHG = re.compile(r"\(\d*[+\-\u2212]\)$")


def name_keys(s):
    s = str(s or "").strip()
    out = {nrm(s)}
    out.add(nrm(CHG.sub("", s)))
    out.add(nrm(re.sub(r"\([^)]*\)", "", s)))          # drop parentheticals
    for m in re.findall(r"\(([^)]*)\)", s):             # and each parenthetical on its own ("CPT-11")
        out.add(nrm(m))
    return {k for k in out if len(k) >= 2}


def formula_atoms(f):
    f = re.sub(r"[+\-\u2212]\d*$", "", str(f or "").replace(" ", ""))
    c = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", f):
        c[el] = c.get(el, 0) + int(n or 1)
    return c


def main():
    rows = []
    for slug, p in RUNS.items():
        doc = json.load(open(p, encoding="utf-8"))
        for r in compounds(doc):
            mm = r.get("mapping_meta") if isinstance(r.get("mapping_meta"), dict) else {}
            mi = r.get("mapped_ids") if isinstance(r.get("mapped_ids"), dict) else {}
            cands = [c for c in (mm.get("candidates") or []) if isinstance(c, dict)]
            enr = ((r.get("enrichment") or {}).get("compound") or {}) if isinstance(r.get("enrichment"), dict) else {}
            kx = ((enr.get("kegg") or {}).get("cross_references") or {}) if isinstance(enr.get("kegg"), dict) else {}
            ids = {"row": num(r.get("chebi_id")), "mapped_ids": num(mi.get("chebi")),
                   "cand0": num(((cands[0].get("mapped_ids") or {}).get("chebi")) if cands else None)}
            if not any(ids.values()):
                continue
            q = mm.get("query") if isinstance(mm.get("query"), dict) else {}
            strict = [r.get("name"), q.get("name"), q.get("full_name")]
            names = [r.get("name"), r.get("short_name"), mm.get("resolved_name")] + list(r.get("synonyms") or []) \
                + [c.get("name") for c in cands[:1]] + [enr.get("primary_name")] + list(enr.get("synonyms") or [])
            rows.append({"run": slug, "name": r.get("name"), "pb_id": num(r.get("pathbank_compound_id") or mm.get("pathbank_compound_id") or mi.get("pathbank_compound_id")),
                         "chebi": ids, "kegg_xref_chebi": num(kx.get("chebi_id")), "kegg_id": r.get("kegg_id") or mi.get("kegg"),
                         "hmdb_id": r.get("hmdb_id") or mi.get("hmdb"),
                         "formula": enr.get("formula") or (enr.get("kegg") or {}).get("formula") if isinstance(enr, dict) else None,
                         "names": [n for n in names if n], "strict": [n for n in strict if n], "db_status": r.get("db_status"), "chosen_rule": mm.get("chosen_rule") or r.get("chosen_rule")})
    print("rows with a chebi id:", len(rows), {s: sum(1 for r in rows if r["run"] == s) for s in RUNS})

    # ---- PathBank rows (SELECT only)
    pbids = sorted({r["pb_id"] for r in rows if r["pb_id"]}, key=int)
    dbrows = {}
    try:
        from t2pw.mapping.map_ids import PathBankDbResolver
        res = PathBankDbResolver.from_env()
        if res is None:
            print("DB not configured")
        else:
            for i in range(0, len(pbids), 50):
                chunk = pbids[i:i + 50]
                got = res._query("SELECT id, name, hmdb_id, kegg_id, chebi_id FROM compounds WHERE id IN (%s)" % ",".join(["%s"] * len(chunk)), tuple(chunk))
                for g in got:
                    dbrows[str(g["id"])] = {k: (None if v is None else str(v)) for k, v in g.items()}
            print("db rows read:", len(dbrows), "of", len(pbids), "last_error:", "yes" if res.last_error else "no")
            res.close()
    except Exception as e:
        print("DB step failed:", type(e).__name__)

    # ---- ChEBI (read-only GET, throttled, in-memory + disk cache)
    from t2pw.clean_model.fill.http import UrllibFetcher, FetchError
    from t2pw.clean_model.fill import sources as S
    cpath = os.path.join(OUT, "chebi_cache.json")
    cache = json.load(open(cpath, encoding="utf-8")) if os.path.exists(cpath) else {}
    f = UrllibFetcher(retries=2, timeout=20.0)
    allids = sorted({v for r in rows for v in r["chebi"].values() if v} | {r["kegg_xref_chebi"] for r in rows if r["kegg_xref_chebi"]}
                    | {d["chebi_id"] and num(d["chebi_id"]) for d in dbrows.values() if d.get("chebi_id")}, key=int)
    print("distinct chebi ids:", len(allids))
    for n in allids:
        if n in cache:
            continue
        try:
            info = S.chebi_compound(f, n)
            cache[n] = {"status": "ok" if info else "not_found", "info": info}
        except FetchError as e:
            cache[n] = {"status": "unreachable", "info": None}
        if len(cache) % 25 == 0:
            json.dump(cache, open(cpath, "w", encoding="utf-8"))
    json.dump(cache, open(cpath, "w", encoding="utf-8"))

    # ---- classify
    for r in rows:
        r["db_row"] = dbrows.get(r["pb_id"]) if r["pb_id"] else None
        r["db_chebi"] = num(r["db_row"]["chebi_id"]) if r["db_row"] and r["db_row"].get("chebi_id") else None
        used = sorted({v for v in r["chebi"].values() if v})
        res_ = {}
        mine = set()
        for n in r["names"]:
            mine |= name_keys(n)
        for n in used:
            c = cache.get(n) or {"status": "unreachable"}
            if c["status"] != "ok":
                res_[n] = {"verdict": c["status"]}
                continue
            i = c["info"]
            theirs = set()
            for n2 in [i.get("name"), i.get("ascii_name")] + list(i.get("synonyms") or []):
                theirs |= name_keys(n2)
            nm = bool(mine & theirs)
            from t2pw.mapping.compound_confirm import name_forms, _forms_match
            import html as _h
            tags = lambda s: re.sub(r"<[^>]+>", "", _h.unescape(str(s or "")))
            theirs_f = {f for n2 in [i.get("name"), i.get("ascii_name")] + list(i.get("synonyms") or []) for f in name_forms(tags(n2))}
            ours_f = [f for n2 in r["strict"] for v in __import__("t2pw.mapping.compound_confirm", fromlist=["x"]).name_variants(n2) for f in name_forms(v)]
            sn = _forms_match(ours_f, theirs_f)
            ours_all = [f for n2 in r["names"] for f in name_forms(n2)]
            an = _forms_match(ours_all, theirs_f)
            fa = bool(r["formula"] and i.get("formula") and formula_atoms(r["formula"]) == formula_atoms(i["formula"]))
            fh = bool(r["formula"] and i.get("formula") and {k: v for k, v in formula_atoms(r["formula"]).items() if k != "H"} == {k: v for k, v in formula_atoms(i["formula"]).items() if k != "H"})
            xr = bool((r["kegg_id"] and r["kegg_id"] in (i["xrefs"].get("kegg_compound") or [])) or (r["hmdb_id"] and r["hmdb_id"] in (i["xrefs"].get("hmdb") or [])))
            res_[n] = {"verdict": "agree" if (nm or fa or xr) else "disagree", "strict_name": sn, "all_name": an,
                       "strict_verdict": "agree" if (sn or fa or fh) else "disagree", "name": nm, "formula_exact": fa, "formula_noH": fh, "xref": xr,
                       "chebi_name": i.get("name"), "chebi_formula": i.get("formula")}
        r["result"] = res_
    json.dump(rows, open(os.path.join(OUT, "collect.json"), "w", encoding="utf-8"), indent=1)
    print("done")


if __name__ == "__main__":
    main()
