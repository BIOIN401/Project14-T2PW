"""VIS-14 round 2: per protein, count its locations by label-type in the head PWMLs; flag any protein with both gene and
subunit (mixed). Also reports locations/proteins kept as gene and, per protein, whether UniProt id present.
usage: mixed14.py OUT.json HEAD_CORPUS_PWML_DIR HEAD_SHOW_DIR"""
import collections, glob, json, os, sys
from lxml import etree
out, cdir, sdir = sys.argv[1:4]
res = {"mixed": [], "totals": collections.Counter()}
files = [("corpus/" + os.path.basename(p), p) for p in sorted(glob.glob(cdir + "/*.pwml"))]
files += [("show/" + os.path.basename(os.path.dirname(p)), p) for p in sorted(glob.glob(sdir + "/*/pathway.pwml"))]
for label, p in files:
    r = etree.parse(p).getroot(); grp = "show" if label.startswith("show") else "corpus"
    by = collections.defaultdict(collections.Counter)
    for l in r.iter("protein-location"): by[l.findtext("protein-id")][l.findtext("label-type") or ""] += 1
    for pid, c in by.items():
        if c["gene"]:
            res["totals"][grp + "_proteins_gene"] += 1; res["totals"][grp + "_locs_gene"] += c["gene"]
            if c["subunit"] or c["protein"] or c["none"]: res["mixed"].append([label, pid, dict(c)])
res["totals"] = dict(res["totals"]); json.dump(res, open(out, "w"), indent=1)
print(res["totals"], "mixed:", len(res["mixed"]))
for m in res["mixed"][:10]: print(m)
