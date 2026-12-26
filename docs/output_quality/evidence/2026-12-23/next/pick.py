"""30 names never used, 10 per group, fixed seed. Written before any run. The first n per group are the first slice."""
import json,random,re
from cand import key,U
g=json.load(open("cand.json",encoding="utf-8"))
BROAD=re.compile(r"overview|metapathway|meta-pathway|network|senescen|phase i\b|cytochrome p450$|map$|placenta|cardiomyocyte|fibroblast|effects|cachexia|associated|amino acid metabolism|lipid metabolism|energy|signal|develop|flower|stress|transport$|interactions|photosynthetic electron|electron transport",re.I)
# used before under another name (citric acid cycle, allantoin, triacylglycerol, ketone bodies, heme, catecholamines); toxins and controlled drugs
OUT=re.compile(r"tca|krebs|ureide|triacylgly|keto|heme|amine synth|toxin|colchicine|cocaine|heroin|codeine|cannabinol|cbd|malformation",re.I)
rng=random.Random(226); seen=set(); out=[]
for grp in ("plant","animal","human"):
    c=sorted({tuple(x) for x in g[grp]}); rng.shuffle(c); n=0; pool=0
    for name,org,wp,_ in c:
        k=key(name)
        if not k or BROAD.search(name) or OUT.search(name): continue
        if any(u<=k or k<=u for u in U): continue      # same subject used before, any species
        pool+=1
        if n==10 or any(s&k for s in seen): continue    # one subject once
        seen.add(k); n+=1; out.append((f"{grp[0]}{n:02d}",name.strip(),org,wp))
    print(grp,"pool",pool,"picked",n)
for o in out: print("|".join(o))
open("list30.txt","w",encoding="utf-8",newline="\n").write("".join(f"{i}||{n}|{o}\n" for i,n,o,_ in out))
open("refs.txt","w",encoding="utf-8",newline="\n").write("".join(f"{i} {w}\n" for i,_,_,w in out))
