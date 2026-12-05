"""diag4: per pathway, every name used by a step that one row carries by NAME and exactly one OTHER row of the same bucket lists as a
SYNONYM (the alias-first condition), with both rows' primary ids; and every pair of same-bucket rows sharing a primary id."""
import json
import sys
from pathlib import Path
sys.path.insert(0, "C:/t/vr2-37/src")
from t2pw.vision import generate as G  # noqa: E402
from t2pw.vision.payload import build_big_payload  # noqa: E402
from t2pw.vision.view import DEFAULT, view  # noqa: E402
from t2pw.vision.drawing_model import _norm, _list  # noqa: E402

SL = ["menaquinone", "enterobactin", "lipid-a", "ceramide-sphingolipid", "chlorophyll", "coenzyme-a", "sour-taste", "furochromone", "ent-item6"]
PRIMARY = ("chebi_id", "kegg_id", "hmdb_id", "uniprot", "uniprot_id")


def prim(row):
    mi = row.get("mapped_ids") if isinstance(row.get("mapped_ids"), dict) else {}
    out = {}
    for k in PRIMARY:
        v = row.get(k) or mi.get(k.replace("_id", ""))
        if v not in (None, "", "Unknown"):
            out[k] = str(v)
    return out


def names_of(v):
    out = []
    for it in _list(v):
        if isinstance(it, str):
            out.append(it)
        elif isinstance(it, dict):
            out.append(next((it.get(k) for k in ("name", "compound", "protein", "protein_complex", "element", "entity") if it.get(k)), ""))
    return out


for s in SL:
    d = Path("C:/t/vis-pw12-work/item6/d1203/ent-item6" if s == "ent-item6" else "C:/t/vis-pw12-work/show/d1203/" + s)
    big = build_big_payload(json.load(open(d / "final_payload.json", encoding="utf-8")))
    rd = json.load(open(d / "replay.json", encoding="utf-8")).get("run_dir")
    opts = G.export_options_from_run(rd) if rd and Path(rd).is_dir() else {}
    kept = G._kept(view(big, DEFAULT), opts)
    used = set()
    for rx in _list(kept.get("processes", {}).get("reactions")):
        for f in ("inputs", "outputs", "enzymes", "modifiers"):
            used |= {_norm(n) for n in names_of(rx.get(f))}
    for t in _list(kept.get("processes", {}).get("transports")):
        used |= {_norm(n) for n in names_of(t.get("transporters"))} | {_norm(t.get("cargo"))}
    print("==", s)
    allrows = [(b_, r) for b_ in ("compounds", "proteins", "nucleic_acids", "element_collections", "protein_complexes")
               for r in _list(kept.get("entities", {}).get(b_)) if isinstance(r, dict) and r.get("name")]
    bn, ba = {}, {}
    for i, (b_, r) in enumerate(allrows):
        bn.setdefault(_norm(r["name"]), []).append(i)
        for al in [r.get("raw_name"), r.get("short_name"), r.get("common_name"), *_list(r.get("synonyms"))]:
            if _norm(al):
                ba.setdefault(_norm(al), []).append(i)
    for n in sorted(used):
        a, b = bn.get(n, []), sorted(set(ba.get(n, [])))
        if a and len(b) == 1 and b[0] not in a:
            print("  [ALL-BUCKETS] alias-first %r: named %s row %r ids=%s | synonym of %s row %r ids=%s" % (
                n, allrows[a[0]][0], allrows[a[0]][1]["name"], prim(allrows[a[0]][1]), allrows[b[0]][0], allrows[b[0]][1]["name"], prim(allrows[b[0]][1])))
    for bucket in ("compounds", "proteins", "protein_complexes"):
        rows = [r for r in _list(kept.get("entities", {}).get(bucket)) if isinstance(r, dict) and r.get("name")]
        byname, byal = {}, {}
        for i, r in enumerate(rows):
            byname.setdefault(_norm(r["name"]), []).append(i)
            for al in [r.get("raw_name"), r.get("short_name"), r.get("common_name"), *_list(r.get("synonyms"))]:
                if _norm(al):
                    byal.setdefault(_norm(al), []).append(i)
        for n in sorted(used):
            a, b = byname.get(n, []), sorted(set(byal.get(n, [])))
            if a and len(b) == 1 and b[0] not in a:
                ra, rb = rows[a[0]], rows[b[0]]
                print("  [%s] ALIAS-FIRST: %r named row %r ids=%s | synonym of row %r ids=%s" % (bucket, n, ra["name"], prim(ra), rb["name"], prim(rb)))
        seen = {}
        for i, r in enumerate(rows):
            for k, v in prim(r).items():
                seen.setdefault((k, v), []).append(i)
        for key, idx in seen.items():
            if len(idx) > 1:
                print("  [%s] SHARED ID %s: %s" % (bucket, key, [rows[i]["name"] for i in idx]))
