import glob, json, collections
from lxml import etree
m = json.load(open("mixed.json"))["mixed"]
c = collections.Counter()
for lab, pid, d in m:
    c["gene+subunit" if d.get("subunit") else "gene+protein/none only"] += 1
print(dict(c)); print([x for x in m if x[2].get("subunit")][:10])
names = {"HvLAC1","HvLAC2","CYP79D71","CYP83E46","CYP83E47","UGT85K31"}
for f in glob.glob("replay/c14head/pwml/*.pwml") + glob.glob("show/head/*/pathway.pwml"):
    r = etree.parse(f).getroot()
    gl = {l.findtext("protein-id") for l in r.iter("protein-location") if l.findtext("label-type") == "gene"}
    for p in r.iter("protein"):
        if p.findtext("name") in names: print(f.split("/")[-1], p.findtext("name"), p.findtext("uniprot-id"), "gene" if p.findtext("id") in gl else "kept-subunit")
