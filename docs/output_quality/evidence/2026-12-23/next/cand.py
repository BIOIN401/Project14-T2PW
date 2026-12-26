import json,re
from pathlib import Path
d=json.load(open("listPathways.json",encoding="utf-8"))["organisms"]
used=[u[0].lower() for u in json.load(open("used.json",encoding="utf-8"))]
STOP=set("pathway pathways metabolism metabolic biosynthesis synthesis degradation of and in the by from to superpathway i ii iii iv v vi vii de novo cycle process processes reactions disorders related overview integrated catabolism with via".split())
key=lambda s: frozenset(w for w in re.findall(r"[a-z0-9]+",s.lower()) if w not in STOP)
U={key(u) for u in used if key(u)}
YES=re.compile(r"metaboli|biosynth|synthesis|degrad|catabol|cycle|oxidation|glycoly|gluconeo|shunt|salvage|ketogen|lipogen|lipolys|steroidogen|conversion|formation",re.I)
NO=re.compile(r"signal|cancer|carcin|cell cycle|protein|mrna|dna|rna|transcript|regulat|apopto|autophag|proteas|disorder|deficien|disease|defect|error|syndrome|immun|covid|sars|inhibit|drug|receptor|ferropt|collagen|matrix|glia",re.I)
H="Homo sapiens"; P={"Arabidopsis thaliana","Oryza sativa","Zea mays","Solanum lycopersicum","Populus trichocarpa","Triticum aestivum","Hordeum vulgare","Glycine max","Vitis vinifera","Brassica napus","Nicotiana tabacum"}
A={"Mus musculus","Rattus norvegicus","Bos taurus","Danio rerio","Gallus gallus","Drosophila melanogaster","Caenorhabditis elegans","Sus scrofa","Canis familiaris","Equus caballus","Pan troglodytes","Anopheles gambiae"}
print([o["latin"] for o in d])
g={"human":[],"animal":[],"plant":[]}
for o in d:
    for p in o["pathways"]:
        s,n=p["species"],p["name"]
        k="human" if s==H else "animal" if s in A else "plant" if s in P else None
        if not k: continue
        if k!="plant" and (not YES.search(n) or NO.search(n)): continue
        g[k].append((n,s,p["id"],key(n) in U))
for k,v in g.items():
    print("==",k,len(v),"new",sum(not x[3] for x in v))
    for x in sorted(v): print("  ","USED" if x[3] else "new ",x[2],x[0],"|",x[1])
json.dump(g,open("cand.json","w",encoding="utf-8"),indent=0)
