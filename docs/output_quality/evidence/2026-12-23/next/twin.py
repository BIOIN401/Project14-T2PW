"""Pairs of compounds that may be one molecule, and whether joining them makes fewer pieces of solid steps."""
import json,re,glob,os,sys
from itertools import combinations
H={f"pb36_{i}" for i in (19,20,22,24,25,28,29,31,33,36)}|{"dev24_123"}
dirs=[d for d in glob.glob("C:/t/slimfetch/j215/out_new/*") if os.path.basename(d) not in H]
for b in ("j221","j223","j224"): dirs+=glob.glob(f"C:/t/fast/{b}/runs/*")
def pieces(steps,m,cur):
    p={}
    def f(x):
        while p.setdefault(x,x)!=x: x=p[x]
        return x
    for r in steps:
        for x in r["inputs"]+r["outputs"]:
            c=m.get(x["ref"],x["ref"])
            if c not in cur: p[f(("s",r["id"]))]=f(c)
    return len({f(("s",r["id"])) for r in steps})
nm=lambda s:re.sub(r"[^a-z0-9+]","",re.sub(r"\((?:\d*[-+]|[rsez])\)","",s.lower()))
first=True;tot={};rows=0
for d in dirs:
    try:j=json.load(open(d+"/pathway.json",encoding="utf-8"))
    except Exception: continue
    rows+=1
    C=j["compounds"]; C=list(C.values()) if isinstance(C,dict) else C
    if first: print(list(j)[:20]); print(json.dumps(C[0])[:600]); print(json.dumps(j["reactions"][0])[:500]); first=False
    steps=[r for r in j["reactions"] if r.get("status")!="possible" and not r.get("hidden")]
    n={}
    for r in steps:
        for x in r["inputs"]+r["outputs"]: n[x["ref"]]=n.get(x["ref"],0)+1
    cur={c["id"] for c in C if n.get(c["id"],0)>=0 and re.fullmatch(r"(h2o|water|atp|adp|amp|h\+|proton|co2|nad.*|coa|coenzyme a|o2|oxygen|phosphate|orthophosphate|diphosphate|fad.*|gtp|gdp|nh3|ammonia)",c["name"].lower())}
    use=[c for c in C if c["id"] in n and c["id"] not in cur]
    base=pieces(steps,{},cur)
    for a,b in combinations(use,2):
        ia,ib=a.get("ids") or {},b.get("ids") or {}
        low=lambda i:{k.lower():v for k,v in i.items() if v}
        ia,ib=low(ia),low(ib); why=[]
        for k in ("kegg","chebi","inchikey"):
            va,vb=ia.get(k),ib.get(k)
            if va and va==vb: why.append(k)
        if ia.get("inchikey") and ib.get("inchikey") and ia["inchikey"]!=ib["inchikey"] and str(ia["inchikey"])[:14]==str(ib["inchikey"])[:14]: why.append("block")
        if nm(a["name"])==nm(b["name"]): why.append("name")
        syn=lambda c:{nm(s) for s in [c["name"],*(c.get("synonyms") or c.get("aliases") or [])]}
        if "name" not in why and (nm(a["name"]) in syn(b) or nm(b["name"]) in syn(a)): why.append("synonym")
        if why:
            g=base-pieces(steps,{b["id"]:a["id"]},cur)
            print(os.path.basename(d),"+".join(why),"|",a["name"],"|",b["name"],"| pieces",base,"->",base-g)
            k="+".join(why); t=tot.setdefault(k,[0,0]); t[0]+=1; t[1]+=g>0
print(rows,"rows",tot)
