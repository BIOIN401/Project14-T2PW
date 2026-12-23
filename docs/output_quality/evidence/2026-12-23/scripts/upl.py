import json, collections
from fx import S
for code in ("hsa","eco","sce","ath"):
    d=json.load(open(S/f"up/{code}.json"))["results"]
    c=collections.Counter()
    for e in d:
        for x in e.get("comments",[]):
            if x["commentType"]=="PATHWAY":
                for t in x["texts"]: c["; ".join(t["value"].split("; ")[:2]).split(":")[0].rstrip(".")]+=1
    print("==",code,len(d),len(c))
    if code!="ath": print(" | ".join(f"{k} {v}" for k,v in sorted(c.items())))
