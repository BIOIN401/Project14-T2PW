"""A second development set: 24 public metabolic PathBank pathways picked by a fixed seed, none already in pb36 or set32."""
import csv, random, re, sys
from pathlib import Path
SLIM=Path("C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/slim"); sys.path.insert(0,str(SLIM))
from t2pw_slim import config
from t2pw_slim.lookup import pathbank_db
F=Path("C:/t/fast"); DROP={"metabolism","biosynthesis","degradation","pathway","synthesis","and","of","the","i","ii","iii","de","novo","catabolism","cycle"}
key=lambda s: frozenset(w for w in re.findall(r"[a-z0-9]+",s.lower().replace("ic acid","ate")) if w not in DROP)
used={key(l.split("|")[2]) for n in ("pb36.txt","set32.txt","dev24.txt") for l in (F/n).read_text(encoding="utf-8").splitlines() if l.count("|")>=3}
usedpw={r["pw"] for m in ("pb36_map.csv","dev24_map.csv") for r in csv.DictReader((F/m).open(encoding="utf-8"))}
q=pathbank_db.connect(config.load(SLIM/".env"))
sp={r["id"]:r["name"] for r in q("SELECT id,name FROM species WHERE name IN ('Homo sapiens','Escherichia coli','Saccharomyces cerevisiae','Pseudomonas aeruginosa','Bos taurus','Caenorhabditis elegans','Drosophila melanogaster')",())}
pool={}
for sid,name in sp.items():
    rows=q("SELECT p.id, p.name, s.pw_id, p.species_id FROM pathways p JOIN super_pathway_visualizations s ON s.named_for_id=p.id AND s.named_for_type='Pathway' "
           "WHERE p.subject='Metabolic' AND p.species_id=%s AND p.private_pathway=0 AND s.private_pathway=0 AND s.pw_id IS NOT NULL AND p.name NOT LIKE '%%:%%' AND p.name NOT LIKE '%%(%%/%%'",(sid,))
    print(name,"public metabolic, no chain names:",len(rows))
    pool[name]=rows
random.seed(20261223); want={"Homo sapiens":12,"Escherichia coli":8,"Saccharomyces cerevisiae":4}; seen=set(used); out=[]
for org,n in want.items():
    rows=sorted(pool.get(org,[]),key=lambda r:r["id"]); random.shuffle(rows); got=0
    for r in rows:
        k=key(r["name"])
        if got==n: break
        if int(r["pw_id"][2:])>=3000 or re.search(r"(?i)test|tutorial|skeleton|copy|example|magaly|imp pnt|\btca\b",r["name"]) or r["pw_id"] in usedpw or not k or any(k<=u or u<=k for u in seen if u): continue
        c=q("SELECT COUNT(DISTINCT process_id) AS n FROM pathway_elements WHERE pathway_id=%s AND process_type='Reaction'",(r["id"],))[0]["n"]
        if not 5<=c<=60: continue
        seen.add(k); out.append((r["pw_id"],r["name"].strip(),org,c)); got+=1
with (F/"fresh24.txt").open("w",encoding="utf-8",newline="\n") as a,(F/"fresh24_map.csv").open("w",encoding="utf-8",newline="\n") as b:
    b.write("n,pw,set\n")
    for i,(pw,n,o,c) in enumerate(out,201):
        a.write(f"{i}||{n}|{o}\n"); b.write(f"{i},{pw},tune\n"); print(i,pw,n,"|",o,"| reactions",c)
