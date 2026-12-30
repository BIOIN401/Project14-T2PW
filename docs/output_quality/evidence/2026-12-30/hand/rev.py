import json
from pathlib import Path
src=open("C:/t/slimfetch/j307/count.py",encoding="utf-8").read().split("\nres = {}")[0]; exec(src)
tot=0; same_r=0
for p in sorted(Path("C:/t/plant50/ideas/night/runs").glob("*/pathway.json")):
    d=json.loads(p.read_text(encoding="utf-8")); comp={c["id"]:c for c in d["compounds"]}
    same=lambda i: comp[i].get("kegg") or comp[i].get("chebi") or comp[i]["name"].casefold()
    pw=Pathway.from_dict(d); ids={r.id for r in pw.reactions if shown(r) and _solid(r)}
    R=[(r,frozenset(same(i) for i in B.mains(comp,r["inputs"])),frozenset(same(i) for i in B.mains(comp,r["outputs"]))) for r in d["reactions"] if r["id"] in ids]
    for i,(a,x,y) in enumerate(R):
        for b,u,v in R[:i]:
            if x==v and y==u and x!=y:
                tot+=1; print("reversed",p.parent.name,b["id"],a["id"],"rev",b.get("reversible"),a.get("reversible"),b.get("rhea"),a.get("rhea"),"place",(b.get("place")or"-"),(a.get("place") or"-"))
            elif x==u and y==v: print("repeat",p.parent.name,b["id"],a["id"],"place",b.get("place"),a.get("place"),b.get("rhea"),a.get("rhea"))
print("reversed pairs",tot)
d=json.load(open("C:/t/plant50/ideas/night/runs/h_412/pathway.json",encoding="utf-8")); c={x["id"]:x for x in d["compounds"]}
for r in d["reactions"][:2]: print(r["id"],r["status"],r.get("reversible"),r.get("rhea"),[(c[p["ref"]]["name"],c[p["ref"]].get("chebi"),c[p["ref"]].get("kegg")) for p in r["inputs"]],"->",[(c[p["ref"]]["name"],c[p["ref"]].get("chebi"),c[p["ref"]].get("kegg")) for p in r["outputs"]])
