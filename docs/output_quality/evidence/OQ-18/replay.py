"""OQ-18 study replay: run the chebi_crosscheck stage alone on the 4 study final_mapped.json and the 9 showcase payloads, answering
ChEBI from the committed answers (chebi_cache.json, 133 ids) and nothing else. No network, no DB, no LLM.

usage: replay.py <tree> <answers.json> <outdir> [--live]     (--live: the real ChEBI service, read-only GET, instead of the answers)
Writes <outdir>/<slug>/{before,after}.json, <outdir>/changes.json and prints a summary."""
import copy, glob, json, os, sys

tree, answers_path, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
live = "--live" in sys.argv
sys.path.insert(0, tree + "/src")

from t2pw.clean_model.fill.cache import Cache
from t2pw.clean_model.fill.http import FetchError, UrllibFetcher
from t2pw.service import final_payload_stages as fps
from t2pw.service.final_payload_chebi_check import crosscheck_chebi

RUNS = {
    "biotin": "C:/t/vis-runs/new1203-out/legs/biotin/2026-12-04_1652/papers/PMC12642757/strict/final_mapped.json",
    "irinotecan": "C:/t/vis-runs/new1203-out/legs/irinotecan/2026-12-04_1856/papers/PMC13246723/strict/final_mapped.json",
    "urea_cycle": "C:/t/vis-runs/new1203-out/legs/urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/strict/final_mapped.json",
    "artemisinin": "C:/t/vis-runs/new1203-out/legs/artemisinin-r2/2026-12-04_2040/papers/PMC12022088/strict/final_mapped.json",
}
for d in sorted(glob.glob("C:/t/vis-pw12-work/show/d1203/*/final_payload.json")) + ["C:/t/vis-pw12-work/item6/d1203/ent-item6/final_payload.json"]:
    RUNS["show:" + os.path.basename(os.path.dirname(d))] = d


class Replay:
    """get_json(url) -> the ChEBI API shape rebuilt from the committed answers; 404 -> None; no answer -> FetchError."""

    def __init__(self, answers):
        self.answers, self.asked = answers, []

    def get_json(self, url, params=None):
        n = url.rstrip("/").rsplit("/", 1)[-1]
        self.asked.append(n)
        a = self.answers.get(n)
        if not a or a["status"] == "unreachable":
            raise FetchError("no committed answer for %s" % n)
        if a["status"] == "not_found":
            return None
        i = a["info"]
        acc = [{"source_name": "KEGG COMPOUND", "accession_number": x} for x in i["xrefs"].get("kegg_compound", [])]
        return {"id": i["id"], "chebi_accession": "CHEBI:" + i["id"], "name": i["name"], "ascii_name": i["ascii_name"],
                "names": {"SYNONYM": [{"name": s} for s in i["synonyms"]]},
                "chemical_data": {"formula": i["formula"], "charge": i["charge"]},
                "default_structure": {"smiles": i["smiles"], "standard_inchi_key": i["inchikey"]},
                "database_accessions": {"MANUAL_X_REF": acc}}

    get_text = get_json


def diff(a, b, path=""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a:
                out.append(("added", path + "/" + str(k)))
            elif k not in b:
                out.append(("removed", path + "/" + str(k), a[k]))
            else:
                out += diff(a[k], b[k], path + "/" + str(k))
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            out += diff(x, y, path + "[%d]" % i)
    elif a != b:
        out.append(("changed", path, a, b))
    return out


def chebi_ids(row):
    mm = row.get("mapping_meta") or {}
    c0 = (mm.get("candidates") or [{}])[0] if mm.get("candidates") else {}
    return {"chebi_id": row.get("chebi_id"), "mapped_ids.chebi": (row.get("mapped_ids") or {}).get("chebi"),
            "candidate": (c0.get("mapped_ids") or {}).get("chebi"), "db_row": (row.get("db_row") or {}).get("chebi_id")}


answers = json.load(open(answers_path, encoding="utf-8"))
total, changes, per = {}, [], {}
for slug, p in RUNS.items():
    before = json.load(open(p, encoding="utf-8"))
    after = copy.deepcopy(before)
    net = UrllibFetcher(retries=2, timeout=20.0) if live else Replay(answers)
    ctx = {"fetcher": net, "cache": Cache(None), "today": "2026-12-10", "offline": True}
    rep = crosscheck_chebi(after, ctx)
    again = copy.deepcopy(after)
    rep2 = crosscheck_chebi(again, {**ctx, "fetcher": UrllibFetcher() if live else Replay(answers), "cache": Cache(None)})
    assert again == after, "not idempotent on " + slug
    # OQ-18 coverage count, NOT a proof of the live seam. SHIPPED = rows holding a top-level chebi_id in the saved (post-resolver) payload.
    # CHECKED = judged (keep, flag or drop) by one direct pass with the complete committed answers; UNCHECKED = kept and listed under
    # unchecked_ids. It shows the stage reads and judges all 128 saved ids when the answers exist. The strip-and-restore run below only
    # checks that run_stage_again is deterministic on the same rows (no resolver, no prefreeze_with_final_fill). The proof of the second
    # pass on the live seam is the tests in tests/test_oq_18_chebi_crosscheck.py that go through fp.prefreeze_with_final_fill.
    rows_b = (before.get("entities") or before).get("compounds") or []
    shipped = [r for r in rows_b if r.get("chebi_id")]
    unch = {(u["entity"], u["chebi_id"]) for u in rep["unchecked_ids"]}
    n_unch = sum(1 for r in shipped if (r.get("name"), "CHEBI:" + str(r["chebi_id"]).split(":")[-1].lstrip("0")) in unch)
    stripped = copy.deepcopy(before)
    for r in (stripped.get("entities") or stripped).get("compounds") or []:
        r.pop("chebi_id", None); (r.get("mapped_ids") or {}).pop("chebi", None); (r.get("db_row") or {}).pop("chebi_id", None)
        for c in ((r.get("mapping_meta") or {}).get("candidates") or [])[:1]:
            (c.get("mapped_ids") or {}).pop("chebi", None); c.pop("chebi", None)
    ctx_sim = {"fetcher": UrllibFetcher(retries=2, timeout=20.0) if live else Replay(answers), "cache": Cache(None), "today": "2026-12-10", "offline": True}
    p1 = fps.run_stage_again("chebi_crosscheck", stripped, ctx_sim)
    assert p1["rows_with_chebi_id"] == 0, p1
    (stripped.get("entities") or stripped)["compounds"] = copy.deepcopy(rows_b)  # the resolver stamps every id
    p2 = fps.run_stage_again("chebi_crosscheck", stripped, ctx_sim)
    assert stripped == after, "live (pass 1 empty, resolver stamps, pass 2) != replay on " + slug
    sim = {"shipped": len(shipped), "unchecked": n_unch, "checked": len(shipped) - n_unch,
           "sim_second_pass_judged": p2["ids_judged"], "sim_second_pass_dropped": p2["dropped"], "canary": rep["canary"], "skipped": rep["skipped"]}
    os.makedirs(os.path.join(outdir, slug.replace(":", "_")), exist_ok=True)
    json.dump(before, open(os.path.join(outdir, slug.replace(":", "_"), "before.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(after, open(os.path.join(outdir, slug.replace(":", "_"), "after.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    # which ids changed, by row (positional: the stage never reorders rows)
    rb = (before.get("entities") or before).get("compounds") or []
    ra = (after.get("entities") or after).get("compounds") or []
    assert len(rb) == len(ra)
    for x, y in zip(rb, ra):
        ib, ia = chebi_ids(x), chebi_ids(y)
        if ib != ia:
            changes.append({"run": slug, "entity": x.get("name"), "before": ib, "after": ia})
    other = [d for d in diff(before, after) if "chebi" not in json.dumps(d, default=str).casefold()]
    per[slug] = {"counts": {k: rep[k] for k in ("rows_with_chebi_id", "ids_judged", "keep", "keep_flagged", "dropped", "unchecked", "already_refused_skipped", "requests", "cache_hits")},
                 "second_pass_changes": 0, "shipped_check": sim, "diff_paths_not_about_chebi": other[:10], "entries": rep["entries"], "unchecked_ids": rep["unchecked_ids"]}
    for k, v in per[slug]["counts"].items():
        total[k] = total.get(k, 0) + v
json.dump({"total": total, "per_run": per, "changed_ids": changes}, open(os.path.join(outdir, "changes.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("TOTAL", total)
for slug, d in per.items():
    print(slug, d["counts"], "non-chebi diff paths:", len(d["diff_paths_not_about_chebi"]))
tot = {k: sum(d["shipped_check"][k] for d in per.values()) for k in ("shipped", "unchecked", "checked", "sim_second_pass_judged", "sim_second_pass_dropped")}
print("SHIPPED-ID COVERAGE (all saved top-level chebi_id judged, answers complete; not a seam proof):", tot, "canary:", sorted({d["shipped_check"]["canary"] for d in per.values()}))
print("CHANGED IDS:", len(changes))
for c in changes:
    print(" ", c["run"], "|", c["entity"], "|", c["before"], "->", c["after"])
with open(os.path.join(outdir, "entries.txt"), "w", encoding="utf-8") as fh:
    for slug, d in per.items():
        for e in d["entries"]:
            fh.write(" | ".join(str(x) for x in (slug, e["entity"], e["chebi_id"], e["verdict"], e["reason"], e.get("consistent_via"), e["chebi_name"], e["chebi_formula"], e["row_formula"], e["kegg_chebi_id"])) + "\n")
