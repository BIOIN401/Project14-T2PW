"""VIS-14 round 2: of the proteins/locations the first version (v1) switched to gene, how many stay and why the rest
revert, split corpus / showcases; also the v2 -> now delta. usage: counts14b.py"""
import collections, glob, sys
sys.path.insert(0, "C:/t/vis14/src")
from lxml import etree
from t2pw.pwml.writer import _is_symbol
W = "C:/t/vis14-work"
def pairs(old):
    out = [("corpus", p, p.replace("c14head_" + old, "c14head")) for p in glob.glob(W + f"/replay/c14head_{old}/pwml/*.pwml")]
    out += [("show", p, p.replace("head_" + old, "head")) for p in glob.glob(W + f"/show/head_{old}/*/pathway.pwml")]
    return out
def run(old):
    c = collections.Counter(); rev = collections.Counter()
    for grp, a, b in pairs(old):
        ra, rb = etree.parse(a).getroot(), etree.parse(b).getroot()
        gl = lambda r: sum(1 for l in r.iter("protein-location") if l.findtext("label-type") == "gene")
        c[grp + "_gene_locs_old"] += gl(ra); c[grp + "_gene_locs_now"] += gl(rb)
        pb = {p.findtext("id"): p for p in rb.iter("protein")}
        for p in ra.iter("protein"):
            if not (p.findtext("gene-name") or "").strip(): continue
            c[grp + "_proteins_old"] += 1
            if (pb[p.findtext("id")].findtext("gene-name") or "").strip(): c[grp + "_proteins_now"] += 1
            else: rev[grp + ":" + ("shape" if not _is_symbol((p.findtext("name") or "").strip()) else "no_provable_symbol")] += 1
    print("vs", old, dict(c)); print("  reverted", dict(rev))
run("v1"); run("v2")
