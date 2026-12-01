"""VIS-19 A/B of the remap replay (remap_replay.py): base vs head PWML per compound (same position; each side's own IR
says which written <id> is a PathBank id), the mapping decision behind each change (head comp JSON: the full name and
decision), element-count equality, and the VIS-13 audit verdict of every removed / changed id. Added ids are gains:
each needs an eye audit (verdict GAIN). Also a sanity check: base remap PWML vs the stored replay PWML (VIS-18 head).
usage: remap_diff.py RUN_DIR OUT.json"""
import collections, glob, json, os, sys
from lxml import etree

R, OUTF = sys.argv[1], sys.argv[2]
IDS = ["hmdb-id", "kegg-id", "chebi-id", "pubchem-cid", "cas", "biocyc-id", "chemspider-id", "drugbank-id", "pwc-id", "short-name"]
AUD = {(a["file"], a["compound"], a["id_type"], str(a["id"])): a["verdict"]
       for a in json.load(open("C:/t/vis19/docs/webserver/evidence/VIS-13/audit/audit_base.json", encoding="utf-8"))}
STORED = "C:/t/vis18-work/ab"


def files(lab):
    for p in sorted(glob.glob(f"{R}/{lab}/pwml/*.pwml"), key=lambda x: int(os.path.basename(x).split(".")[0])):
        n = os.path.basename(p).split(".")[0]
        yield f"corpus/{n}", p, f"{R}/{lab}/ir/{n}.pwml_ir.json", f"{R}/{lab}/comp/{n}.json", f"{STORED}/replay/c18head/pwml/{n}.pwml"
    for p in sorted(glob.glob(f"{R}/{lab}/show/*/pathway.pwml")):
        d = os.path.dirname(p)
        s = os.path.basename(d)
        yield f"show/{s}", p, d + "/pwml_ir.json", d + "/comp.json", f"{STORED}/show/head/{s}/pathway.pwml"


def comps(root):
    return [c for c in root.iter("compound") if c.getparent() is not None and c.getparent().tag == "compounds"]


def ids(c, rec):
    pid = rec.get("pw_compound_id") or rec.get("pathbank_compound_id") or rec.get("pathwhiz_id")
    d = {k: (c.findtext(k) or "").strip() for k in IDS}
    w = int(c.findtext("id"))
    d["pathbank"] = str(w) if pid and int(pid) == w else ""
    return d


def parse(p):
    return etree.parse(p, etree.XMLParser(huge_tree=True)).getroot()


out = {"changes": [], "problems": [], "sanity": [], "totals": {}}
tot = collections.Counter()
head = {lab: (p, irp, cp) for lab, p, irp, cp, _ in files("head")}
for lab, bp, birp, bcp, sp in files("base"):
    tot["base_files"] += 1
    # sanity: base remap vs the stored replay
    if os.path.exists(sp):
        same = open(sp, "rb").read() == open(bp, "rb").read()
        tot["sanity_identical" if same else "sanity_differs"] += 1
        if not same:
            sb, bb = comps(parse(sp)), comps(parse(bp))
            diff = [(x.findtext("name"), x.findtext("id"), y.findtext("id")) for x, y in zip(sb, bb) if x.findtext("id") != y.findtext("id")]
            out["sanity"].append({"file": lab, "compounds": [len(sb), len(bb)], "id_diffs": diff[:20]})
    if lab not in head:
        out["problems"].append([lab, "head PWML missing"])
        continue
    hp, hirp, hcp = head[lab]
    bt, ht = open(bp, "rb").read(), open(hp, "rb").read()
    if bt == ht:
        tot["identical"] += 1
        continue
    tot["differ"] += 1
    br, hr = parse(bp), parse(hp)
    cb = collections.Counter(e.tag for e in br.iter() if isinstance(e.tag, str))
    ch = collections.Counter(e.tag for e in hr.iter() if isinstance(e.tag, str))
    if cb != ch:
        out["problems"].append([lab, "element counts differ", {k: (cb[k], ch[k]) for k in set(cb) | set(ch) if cb[k] != ch[k]}])
    bir = [r for r in json.load(open(birp, encoding="utf-8"))["entities"].get("compounds") or [] if isinstance(r, dict)]
    hir = [r for r in json.load(open(hirp, encoding="utf-8"))["entities"].get("compounds") or [] if isinstance(r, dict)]
    hcomp = {c["name"]: c for c in json.load(open(hcp, encoding="utf-8"))}
    bc, hc = comps(br), comps(hr)
    if not (len(bc) == len(hc) == len(bir) == len(hir)):
        out["problems"].append([lab, "compound counts differ", [len(bc), len(hc), len(bir), len(hir)]])
        continue
    for i, (x, y, rb, rh) in enumerate(zip(bc, hc, bir, hir)):
        dx, dy = ids(x, rb), ids(y, rh)
        name = x.findtext("name")
        q = ((rb.get("mapping_meta") or {}).get("query") or {}).get("name") or rb.get("raw_name") or name
        note = (hcomp.get(q) or hcomp.get(name) or {}).get("full_name")
        for k in dx:
            if dx[k] == dy[k]:
                continue
            kind = "added" if not dx[k] else "removed" if not dy[k] else "changed"
            verdict = "GAIN" if kind == "added" else AUD.get((lab, name, k, dx[k]), "UNAUDITED")
            out["changes"].append({"file": lab, "i": i, "compound": name, "query": q, "id_type": k, "base": dx[k],
                                   "head": dy[k], "kind": kind, "verdict": verdict, "full_name": note})
            tot[f"{kind}:{k}:{verdict}"] += 1
out["totals"] = dict(sorted(tot.items()))
json.dump(out, open(OUTF, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
for k, v in out["totals"].items():
    print(k, v)
print("PROBLEMS", len(out["problems"]))
for p in out["problems"]:
    print("  ", p)
print("CHANGES")
for c in out["changes"]:
    print("  ", c["file"], c["compound"], "|", c["query"], c["id_type"], c["base"], "->", c["head"], c["kind"], c["verdict"],
          (c["full_name"] or {}).get("name"), (c["full_name"] or {}).get("decision"))
