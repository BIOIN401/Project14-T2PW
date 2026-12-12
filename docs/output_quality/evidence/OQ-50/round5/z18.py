"""z18.py : errors/warnings per pathway, integration vs head (kit checks.json)"""
import json,os
O="C:/t/vis-runs/out/oq/"
P=[("artemisinin","oq50-int5","r5-artemisinin"),("biotin","oq50-int5","r5-biotin"),("ceramide-sphingolipid","oq50-int9","r5-ceramide-sphingolipid"),("chlorophyll","oq50-int9","r5-chlorophyll"),("coenzyme-a","oq50-int9","r5-coenzyme-a"),("ent-item6","oq50-int9","r5-ent-item6"),("enterobactin","oq50-int9","r5-enterobactin"),("furochromone","oq50-int9","r5-furochromone"),("irinotecan","oq50-int5","r5-irino"),("irinotecan_live","oq50-int5","r5-irinotecan_live"),("lipid-a","oq50-int9","r5-lipid-a"),("menaquinone","oq50-int9","r5-menaquinone"),("sour-taste","oq50-int9","r5-sour-taste"),("urea_cycle","oq50-int5","r5-urea")]
def cnt(lab,slug):
    p=O+lab+"/"+slug+"/checks.json"
    if not os.path.exists(p): return None
    d=json.load(open(p,encoding="utf-8")); f=d["findings"]
    e={}
    for x in f:
        if x["severity"]=="error": e[x["check"]]=e.get(x["check"],0)+1
    return sum(e.values()), e
for slug,i,h in P:
    a,b=cnt(i,slug),cnt(h,slug)
    if b is None: print(slug,"MISSING head"); continue
    print("%-22s errors int %3d head %3d %s"%(slug,a[0],b[0],"" if b[0]<=a[0] else "WORSE"), {k:(a[1].get(k,0),b[1].get(k,0)) for k in sorted(set(a[1])|set(b[1])) if a[1].get(k,0)!=b[1].get(k,0)})
