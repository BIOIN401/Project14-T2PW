"""VIS-17 A/B: SBML base vs head. For every ours.sbml and json_to_sbml output, list each annotation / id removed, added or
changed per owner element; counts of species and reactions; and, for every removed id, whether the HEAD PWML of the same
file writes it for a compound of that name (it must not: the PWML writer already refuses it).
usage: abdiff17.py OUT.json BASE_CORPUS_DIR HEAD_CORPUS_DIR BASE_SHOW_DIR HEAD_SHOW_DIR  (corpus dir = .../replay/c17<lab>)"""
import glob, json, os, re, sys, collections
from lxml import etree

out_path, bc, hc, bs, hs = sys.argv[1:6]
RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
PW = "{http://www.spmdb.ca/pathwhiz}"


def plain(v):
    v = re.sub(r"(?i)^chebi[:_]?", "", str(v or "").strip())
    return re.sub(r"[\W_]+", "", v.casefold())


def local(tag):
    return tag.split("}")[-1] if isinstance(tag, str) else ""


def parse_items(path):
    """-> (items: Counter of (owner, kind, db, id), species n, reactions n, species names, reaction names)"""
    root = etree.parse(path).getroot()
    items = collections.Counter()
    nsp = nrx = 0
    spnames, rxnames = [], []
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        t = local(el.tag)
        if t == "species":
            nsp += 1; spnames.append((el.get("name"), el.get("compartment")))
        elif t == "reaction":
            nrx += 1; rxnames.append(el.get("name"))
    for owner in root.iter():
        if not isinstance(owner.tag, str) or local(owner.tag) not in ("species", "reaction", "compartment"):
            continue
        key = (local(owner.tag), owner.get("name"), owner.get("compartment"))
        ann = [c for c in owner if local(c.tag) == "annotation"]
        for a in ann:
            for e in a.iter():
                if not isinstance(e.tag, str):
                    continue
                t = local(e.tag)
                if t == "li":
                    r = e.get(RDF + "resource") or ""
                    m = re.match(r"https://identifiers.org/([^/]+)/(.+)$", r) or re.match(r"urn:miriam:([^:]+):(.+)$", r)
                    items[key + ("rdf",) + ((m.group(1), m.group(2)) if m else (r, ""))] += 1
                elif t == "id" and e.get("db"):
                    items[key + ("t2pw:id", e.get("db"), e.get("id") + (" [invalid]" if e.get("valid") == "false" else ""))] += 1
                elif t == "inferred":
                    items[key + ("t2pw:inferred", e.get("field"), (e.text or "")[:80])] += 1
                elif t == "species" and e.get(PW + "species_id"):
                    items[key + ("pw:species_id", "", e.get(PW + "species_id"))] += 1
    return items, nsp, nrx, sorted(spnames, key=str), sorted(rxnames, key=str)


def pwml_ids(path):
    """compound name (plain) -> set of plain id values the PWML writes for it"""
    out = collections.defaultdict(set)
    if not os.path.exists(path):
        return None
    root = etree.parse(path).getroot()
    for c in root.iter("compound"):
        n = plain(c.findtext("name"))
        for tag in ("hmdb-id", "kegg-id", "chebi-id", "pubchem-cid", "cas", "biocyc-id", "chemspider-id", "drugbank-id"):
            v = c.findtext(tag)
            if v and not c.find(tag).get("nil"):
                out[n].add(plain(v))
        for tag in ("id",):
            out[n].add("pb" + plain(c.findtext("id")))
    return out


def pairs():
    for p in sorted(glob.glob(bc + "/sbml/*.ours.sbml"), key=lambda x: int(os.path.basename(x).split(".")[0])):
        n = os.path.basename(p).split(".")[0]
        yield "corpus/%s/ours" % n, p, hc + "/sbml/%s.ours.sbml" % n, bc + "/pwml/%s.pwml" % n, hc + "/pwml/%s.pwml" % n
        yield "corpus/%s/json" % n, bc + "/sbml/%s.json.sbml" % n, hc + "/sbml/%s.json.sbml" % n, bc + "/pwml/%s.pwml" % n, hc + "/pwml/%s.pwml" % n
    for p in sorted(glob.glob(bs + "/*/ours.sbml")):
        s = os.path.basename(os.path.dirname(p))
        yield "show/%s/ours" % s, p, hs + "/%s/ours.sbml" % s, bs + "/%s/pathway.pwml" % s, hs + "/%s/pathway.pwml" % s
        yield "show/%s/json" % s, bs + "/%s/showcase.json.sbml" % s, hs + "/%s/showcase.json.sbml" % s, bs + "/%s/pathway.pwml" % s, hs + "/%s/pathway.pwml" % s


res = {"files": 0, "missing": [], "byte_identical": 0, "differ": [], "removed": [], "added": [], "changed_species_or_counts": [],
       "pwml_pairs_identical": 0, "pwml_pairs": 0, "removed_not_refused_by_pwml": []}
seen_pwml = set()
for label, bp, hp, bpw, hpw in pairs():
    res["files"] += 1
    if not (os.path.exists(bp) and os.path.exists(hp)):
        res["missing"].append([label, os.path.exists(bp), os.path.exists(hp)]); continue
    if (bpw, hpw) not in seen_pwml:
        seen_pwml.add((bpw, hpw)); res["pwml_pairs"] += 1
        if os.path.exists(bpw) and os.path.exists(hpw) and open(bpw, "rb").read() == open(hpw, "rb").read():
            res["pwml_pairs_identical"] += 1
    if open(bp, "rb").read() == open(hp, "rb").read():
        res["byte_identical"] += 1; continue
    bi, bsp, brx, bsn, brn = parse_items(bp)
    hi, hsp, hrx, hsn, hrn = parse_items(hp)
    res["differ"].append(label)
    if (bsp, brx) != (hsp, hrx) or bsn != hsn or brn != hrn:
        res["changed_species_or_counts"].append([label, [bsp, brx], [hsp, hrx], bsn == hsn, brn == hrn])
    # json_to_sbml species ids / pw species_id change with a refused row: owner keys use name+compartment; the pw:species_id
    # item of a refused compound moves to a counter id, so it is reported as removed + added and judged by hand
    rem = bi - hi
    add = hi - bi
    pw = pwml_ids(hpw)
    for k in sorted(rem, key=str):
        row = {"file": label, "owner": list(k[:3]), "kind": k[3], "db": k[4], "id": k[5]}
        res["removed"].append(row)
        if pw is not None and k[3] != "pw:species_id":
            name = plain(k[1])
            if plain(k[5]) in set().union(*pw.values()):  # the id is written by the head PWML for some compound
                res["removed_not_refused_by_pwml"].append(dict(row, name_in_pwml=name in pw))
    for k in sorted(add, key=str):
        res["added"].append({"file": label, "owner": list(k[:3]), "kind": k[3], "db": k[4], "id": k[5]})
c = collections.Counter((r["kind"], r["db"]) for r in res["removed"])
res["removed_by_kind"] = {"%s/%s" % k: v for k, v in c.items()}
json.dump(res, open(out_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print({k: (len(v) if isinstance(v, list) else v) for k, v in res.items() if k != "removed_by_kind"}, res["removed_by_kind"])
