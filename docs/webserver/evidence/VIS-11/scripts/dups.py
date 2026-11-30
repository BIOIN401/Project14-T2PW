"""usage: dups.py PWML... -- per file: compound locations per compound (top shared), protein locations used by >1 transport."""
import sys, collections
from lxml import etree
L=lambda e:e.tag.rsplit("}",1)[-1] if isinstance(e.tag,str) else ""
def d(e): return {L(k):(k.text or "").strip() for k in e}
for p in sys.argv[1:]:
    r=etree.parse(p, etree.XMLParser(recover=True, huge_tree=True)).getroot()
    names={}; locs=collections.defaultdict(list)
    for e in r.iter():
        if L(e)=="compound": 
            k=d(e)
            if k.get("id") and k.get("name"): names[k["id"]]=k["name"]
    ploc={}
    for e in r.iter():
        if L(e)=="compound-location":
            k=d(e)
            if k.get("hidden")!="true": locs[k.get("compound-id")].append(k["id"])
        if L(e)=="protein-location": ploc[d(e).get("id")]=d(e)
    use=collections.Counter()
    for e in r.iter():
        if L(e)=="reaction-compound-visualization": use[d(e)["compound-location-id"]]+=1
        if L(e)=="transport-compound-visualization": use[d(e)["compound-location-id"]]+=1
    tuse=collections.Counter()
    for e in r.iter():
        if L(e)=="transport-transporter-visualization":
            k=d(e); tuse[k.get("protein-location-id") or "pcv"+k.get("protein-complex-visualization-id","")]+=1
    top=sorted(((sum(use[i] for i in v),names.get(c,c),len(v)) for c,v in locs.items()),reverse=True)[:5]
    print(p.replace("\\","/").split("/")[-2:], "shared-uses(name,uses,locs):", [(n,u,l) for u,n,l in top], "transporter-uses:", tuse.most_common(3))
