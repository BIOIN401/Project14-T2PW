"""VIS-13 A/B: base vs head PWMLs. Per compound, database ids added / removed / changed (PathBank <id> counts only when it
is the record's PathBank id, not a local id); and a content check: every other differing line must be (a) inside the
<compound> record of a compound whose ids changed, or (b) a reference to that compound's <id> (old value -> new value).
Element counts (compounds, reactions, proteins, ...) must be equal.
usage: abdiff.py OUT.json BASE_PWML_DIR HEAD_PWML_DIR IR_DIR [corpus|show]  (repeatable as groups of 4 after OUT)"""
import difflib, glob, json, os, re, sys, collections
from lxml import etree
IDS = ["hmdb-id", "kegg-id", "chebi-id", "pubchem-cid", "cas", "biocyc-id", "chemspider-id", "drugbank-id", "pwc-id", "short-name"]
out = {"files": {}, "changes": [], "unexplained": []}
args = sys.argv[2:]
def pairs():
    for i in range(0, len(args), 4):
        b, h, ird, kind = args[i:i + 4]
        if kind == "corpus":
            for p in sorted(glob.glob(b + "/*.pwml")):
                n = os.path.basename(p).split(".")[0]
                yield "corpus/" + n, p, h + "/" + n + ".pwml", ird + "/" + n + ".pwml_ir.json"
        else:
            for d in sorted(glob.glob(b + "/*/pathway.pwml")):
                s = os.path.basename(os.path.dirname(d))
                yield "show/" + s, d, h + "/" + s + "/pathway.pwml", os.path.dirname(d) + "/pwml_ir.json"
def comps(root):
    return [c for c in root.iter("compound") if c.getparent() is not None and c.getparent().tag == "compounds"]
def counts(root):
    return collections.Counter(e.tag for e in root.iter() if isinstance(e.tag, str))
tot = collections.Counter()
for label, bp, hp, irp in pairs():
    if not os.path.exists(hp):
        out["unexplained"].append([label, "head file missing"]); continue
    bt, ht = open(bp, encoding="utf-8").read(), open(hp, encoding="utf-8").read()
    tot["files"] += 1
    if bt == ht:
        tot["identical"] += 1; continue
    br, hr = etree.fromstring(bt.encode()), etree.fromstring(ht.encode())
    ir = [r for r in json.load(open(irp, encoding="utf-8"))["entities"].get("compounds") or [] if isinstance(r, dict)]
    bc, hc = comps(br), comps(hr)
    assert len(bc) == len(hc) == len(ir), label
    idmap, touched = {}, set()
    for i, (x, y, r) in enumerate(zip(bc, hc, ir)):
        pid = r.get("pw_compound_id") or r.get("pathbank_compound_id") or r.get("pathwhiz_id")
        def ids(c):
            d = {k: (c.findtext(k) or "").strip() for k in IDS}
            w = int(c.findtext("id")); d["pathbank"] = str(w) if pid and int(pid) == w else ""
            return d, w
        (dx, wx), (dy, wy) = ids(x), ids(y)
        if wx != wy: idmap[str(wx)] = str(wy)
        for k in dx:
            if dx[k] != dy[k]:
                kind = "added" if not dx[k] else "removed" if not dy[k] else "changed"
                out["changes"].append({"file": label, "i": i, "compound": x.findtext("name"), "id_type": k, "base": dx[k], "head": dy[k], "kind": kind})
                touched.add(i); tot[kind] += 1
        if wx != wy: touched.add(i)
    if counts(br) != counts(hr):
        out["unexplained"].append([label, "element counts differ"])
    # line check
    bl, hl = bt.splitlines(), ht.splitlines()
    def blocks(lines):
        res, inside, k, start = {}, False, -1, 0
        for n, line in enumerate(lines):
            s = line.strip()
            if s == "<compounds>": inside = True
            elif s == "</compounds>": inside = False
            elif inside and s == "<compound>": k += 1; start = n
            elif inside and s == "</compound>": res[k] = (start, n)
        return res
    bb, hb = blocks(bl), blocks(hl)
    def in_touched(n, bl_):
        return any(a <= n <= b for k, (a, b) in bl_.items() if k in touched)
    sub = lambda line: re.sub(r">(\d+)<", lambda m: ">" + idmap.get(m.group(1), m.group(1)) + "<", line)
    bad = 0
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, bl, hl, autojunk=False).get_opcodes():
        if op == "equal": continue
        for n in range(i1, i2):
            if in_touched(n, bb): continue
            if op == "replace" and (n - i1) < (j2 - j1) and sub(bl[n]) == hl[j1 + n - i1]: continue
            bad += 1
        for n in range(j1, j2):
            if in_touched(n, hb): continue
            if op == "replace" and (n - j1) < (i2 - i1) and sub(bl[i1 + n - j1]) == hl[n]: continue
            bad += 1
    if bad:
        out["unexplained"].append([label, "%d unexplained differing lines" % bad])
    out["files"][label] = {"idmap": idmap, "touched": sorted(touched), "unexplained_lines": bad}
    tot["differ"] += 1
out["totals"] = dict(tot)
print(json.dumps(out["totals"]), "unexplained:", out["unexplained"])
for c in out["changes"]: print(c["file"], "|", c["compound"], "|", c["id_type"], c["kind"], c["base"], "->", c["head"])
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
