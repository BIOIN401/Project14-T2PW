import json,os
def load(d):
    r={}
    for l in open(d+"/results.jsonl",encoding="utf-8"):
        j=json.loads(l); r[os.path.basename(j["file"])]=j
    return r
a=load("C:/t/vis-pw8-work/pw/pb11"); b=load("C:/t/vis-pw8-work/pw/pa11")
for k in sorted(a):
    x,y=a[k].get("created") or {},b[k].get("created") or {}
    d={t:(x.get(t),y.get(t)) for t in set(x)|set(y) if x.get(t)!=y.get(t)}
    if d: print(k,d)
