import json,collections
from kg import *
T=json.load(open(S/"targets.json"))
c=collections.Counter()
for x in T:
    if x["row"]=="122" and not x["rn"]: c["122 no KEGG record"]+=1
    elif not x["rn"]: c["other no KEGG reaction"]+=1; print("NO",x["row"],x["gold_step"])
    elif not any(rn_map[r] for r in x["rn"]): c["reaction on no map"]+=1; print("NOMAP",x["row"],x["gold_step"],x["rn"])
    elif not x["gene"]: c["on a map, no gene"]+=1; print("NOGENE",x["row"],x["gold_step"][:100],x["rn"])
    else: c["on a map with gene"]+=1
print(c)
