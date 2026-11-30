"""VIS-14 review fixes: of the proteins the first version switched to gene labels, how many stay and why the rest revert."""
import collections, glob, os, sys
sys.path.insert(0, "C:/t/vis14/src")
from lxml import etree
from t2pw.pwml.writer import _is_symbol
W = "C:/t/vis14-work"
pairs = [(p, p.replace("c14head_v1", "c14head")) for p in glob.glob(W + "/replay/c14head_v1/pwml/*.pwml")]
pairs += [(p, p.replace("head_v1", "head")) for p in glob.glob(W + "/show/head_v1/*/pathway.pwml")]
c = collections.Counter(); rev = collections.Counter(); keptnames = collections.Counter()
for a, b in pairs:
    ra, rb = etree.parse(a).getroot(), etree.parse(b).getroot()
    gl = lambda r: collections.Counter(l.findtext("protein-id") for l in r.iter("protein-location") if l.findtext("label-type") == "gene")
    ga, gb = gl(ra), gl(rb)
    c["gene_locs_v1"] += sum(ga.values()); c["gene_locs_now"] += sum(gb.values())
    pb = {p.findtext("id"): p for p in rb.iter("protein")}
    for p in ra.iter("protein"):
        if not (p.findtext("gene-name") or "").strip(): continue
        pid = p.findtext("id"); name = (p.findtext("name") or "").strip()
        c["proteins_v1"] += 1
        if (pb[pid].findtext("gene-name") or "").strip():
            c["proteins_stay_gene"] += 1; keptnames["no_uniprot" if not (p.findtext("uniprot-id") or "").strip() else "uniprot_known"] += 1
        else:
            why = "not_symbol_shape" if not _is_symbol(name) else "uniprot_no_known_symbol"
            rev[why] += 1; rev["name:" + name] += 1
print(dict(c)); print("kept", dict(keptnames))
print({k: v for k, v in rev.items() if not k.startswith("name:")})
for k, v in sorted(rev.items(), key=lambda x: -x[1]):
    if k.startswith("name:") and k[5:] in ("Fur", "Prickle", "Inturned"): print(k, v)
print("top reverted names:", [(k[5:], v) for k, v in rev.most_common(40) if k.startswith("name:")][:25])
