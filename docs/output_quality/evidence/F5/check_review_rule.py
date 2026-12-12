"""Review F5: independent id rule vs the flag, in the kept payload, the drawing and the SBML. argv: out dir, mode (four|nine)."""
import json, os, re, sys, traceback
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

os.environ["T2PW_OFFLINE_CURATOR"] = "1"
sys.stdout.reconfigure(encoding="utf-8")
from t2pw.vision import generate as G
from t2pw.vision.payload import build_big_payload
from t2pw.vision.view import DEFAULT, view

print("tree", G.__file__)
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
cases = {}
if sys.argv[2] == "four":
    for line in Path("C:/t/vis-runs/oqkit/runs-study.tsv").read_text().splitlines():
        s, rd = line.split("\t"); cases[s] = (Path("C:/t/vis-runs/out/oq/oq-wA2") / s / "final_payload.json", rd.strip())
else:
    for p in sorted(Path("C:/t/vis-pw12-work/show/d1203").glob("*/final_payload.json")) + [Path("C:/t/vis-pw12-work/item6/d1203/ent-item6/final_payload.json")]:
        rj = p.parent / "replay.json"
        cases[p.parent.name] = (p, json.loads(rj.read_text(encoding="utf-8")).get("run_dir") if rj.is_file() else None)
UNI = re.compile(r"([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2})(-\d+)?")
d = lambda v: v if isinstance(v, dict) else {}


def own(kind, r):
    mi = d(r.get("mapped_ids"))
    if kind == "compounds":
        return [str(v) for v in (r.get("chebi_id"), mi.get("chebi"), mi.get("chebi_id")) if v and re.fullmatch(r"(?i)(chebi:)?0*[1-9]\d*", str(v).strip())]
    return [str(v) for v in (r.get("uniprot"), r.get("uniprot_id"), mi.get("uniprot"), mi.get("uniprot_id")) if v and UNI.fullmatch(str(v).strip())]


tot = defaultdict(int)
for slug, (path, rd) in cases.items():
    print("=" * 20, slug)
    try:
        fm = json.loads(path.read_text(encoding="utf-8"))
        opts = G.export_options_from_run(rd) if rd and os.path.isdir(rd) else {}
        kept = G._kept(view(build_big_payload(fm), DEFAULT), opts)
        dm, rep = G._dm(kept, opts)
        svg, sbml = G._drawing(kept, "svg", opts), G._sbml(kept, {})
    except Exception as e:
        print("FAILED", type(e).__name__, str(e)[:300]); tot["failed"] += 1; continue
    (out / (slug + ".svg")).write_text(svg, encoding="utf-8"); (out / (slug + ".sbml")).write_text(sbml, encoding="utf-8")
    rows = {}
    for k in ("compounds", "proteins", "nucleic_acids", "protein_complexes", "element_collections"):
        for r in d(kept.get("entities")).get(k) or []:
            rows.setdefault((k, r.get("name")), []).append(r)
            f = bool(r.get("no_database_id"))
            tot[k + (" flagged" if f else " unflagged")] += 1
            if k in ("compounds", "proteins"):
                ids = own(k, r)
                if f == bool(ids):
                    print("  ROW MISMATCH", k, r.get("name"), "flag", f, "ids", ids, "| raw", r.get("chebi_id") or r.get("uniprot"), r.get("mapped_ids")); tot["row mismatch"] += 1
                if f:
                    other = {a: b for a, b in {**{x: y for x, y in r.items() if x.endswith("_id") or x in ("cas", "pubchem_cid", "drugbank")}, **d(r.get("mapped_ids"))}.items() if b and "species" not in a and "taxon" not in a}
                    print("  flagged", k, "|", r.get("name"), "| other ids:", other, "| db_added" if r.get("db_added") else "", "| status", r.get("db_status") or r.get("identity_status") or d(r.get("mapping_meta")).get("identity_status")); tot["flagged with another db id"] += bool(other)
                    if r.get("db_added"): print("     DB_ADDED", r["db_added"])
            elif k == "protein_complexes":
                print("  complex |", r.get("name"), "| comps", [(c.get("name"), d(c.get("mapped_ids")).get("uniprot") or c.get("uniprot")) if isinstance(c, dict) else c for c in r.get("components") or []], "| ids", r.get("mapped_ids"))
            elif f:
                print("  flagged", k, "|", r.get("name"))
    for k, v in rows.items():
        if len(v) > 1: print("  DUP", k, [(bool(x.get("no_database_id")), x.get("chebi_id"), d(x.get("mapped_ids"))) for x in v])
    # drawing
    root = ET.fromstring(svg)
    ent = {t + ":" + e["key"]: e for t, b in (("compound", "compounds"), ("protein", "proteins"), ("protein_complex", "protein_complexes"), ("nucleic_acid", "nucleic_acids")) for e in dm["entities"].get(b, [])}
    drawn = defaultdict(set)
    for g in root.iter("{http://www.w3.org/2000/svg}g"):
        if g.get("data-ent"): drawn[ent[g.get("data-ent")]["name"]].add(g.get("data-noid") == "1")
    meta = json.loads(next(x for x in root if x.get("id") == "t2pw-drawing").text)
    print("  selfcheck", meta["selfcheck"]["ok"], str(meta["selfcheck"]["failures"])[:400])
    # sbml
    sp = {}
    for el in ET.fromstring(sbml.encode("utf-8")).iter():
        if el.tag.endswith("}species") and el.get("name"):
            tags = [x.tag.rsplit("}", 1)[-1] for x in el.iter()]
            kind = next((x.get("kind") for x in el.iter() if x.tag.endswith("}entity")), "")
            uris = [v for x in el.iter() for a, v in x.attrib.items() if a.endswith("resource") and "identifiers.org" in v]
            sp.setdefault((kind, el.get("name")), {"flag": set(), "uris": uris})["flag"].add("noDatabaseId" in tags)
    for (kind, n), s in sorted(sp.items()):
        want = "/chebi/" if kind == "compound" else "/uniprot/"
        has = any(want in u for u in s["uris"])
        if kind in ("compound", "protein"):
            tot["sbml species"] += 1
            if True in s["flag"] and s["uris"]: print("  SBML FLAG + URI", kind, n, s["uris"]); tot["sbml flagged but some URI"] += 1
            if True not in s["flag"] and not has: print("  SBML UNFLAGGED, NO", want, kind, n, s["uris"]); tot["sbml unflagged and no needed id"] += 1
        if kind == "undeclared":
            al = [e for e in ent.values() if n.lower() in [str(x["name"]).lower() for x in e.get("synonym_merged", [])] or e["name"].lower() == n.lower()]
            carry = [(r.get("name"), own("compounds", r), own("proteins", r)) for k, v in rows.items() for r in v if n.casefold() in [str(x).casefold() for x in (r.get("synonyms") or []) + [r.get("raw_name"), r.get("short_name"), r.get("common_name")]]]
            print("  SBML UNDECLARED", n, s["flag"], "| drawn:", drawn.get(n), "| declared row that carries this alias:", carry); tot["sbml undeclared"] += 1; tot["sbml undeclared, alias row has id"] += any(c[1] or c[2] for c in carry)
        if n in drawn and drawn[n] != s["flag"]: print("  DRAWING/SBML DISAGREE", kind, n, "drawing", drawn[n], "sbml", s["flag"]); tot["disagree"] += 1
    names = {n for _, n in sp}
    for n, f in drawn.items():
        if n not in names: print("  drawn, not in sbml by name:", n, f)
    print("  unresolved", rep["unresolved_names"])
    for key in ("merged_by_id", "merged_by_synonym", "merged_named_rows"):
        for x in rep[key]: print("  ", key, json.dumps(x, ensure_ascii=False)[:420])
print(json.dumps(tot, indent=1))
