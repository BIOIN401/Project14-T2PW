"""usage: survey11.py SRC OUT.json PWMLDIR_OR_FILE... -- how many currency (writer's _is_chain_hub_compound_record) compound
locations are used by more than one process, and protein locations / complex visualizations used by more than one transport."""
import sys, json, collections, glob
sys.path.insert(0, sys.argv[1] + "")
from lxml import etree
from t2pw.pwml.writer import _is_chain_hub_compound_record, _is_currency_compound_record
L=lambda e:e.tag.rsplit("}",1)[-1] if isinstance(e.tag,str) else ""
def d(e): return {L(k):(k.text or "").strip() for k in e}
files=[]
for a in sys.argv[3:]:
    files += sorted(glob.glob(a+"/*.pwml")) if not a.endswith(".pwml") else [a]
res={}; tot=collections.Counter()
for p in files:
    r=etree.parse(p, etree.XMLParser(recover=True, huge_tree=True)).getroot()
    comp={}; loc={}
    for e in r.iter():
        if L(e)=="compound": k=d(e); comp[k.get("id")]=k
        if L(e)=="compound-location": k=d(e); loc[k["id"]]=k
    use=collections.defaultdict(set)   # location -> set of (kind, process viz id)
    for pv in r.iter():
        if L(pv) in ("reaction-visualization","transport-visualization","interaction-visualization"):
            for m in pv.iter():
                if L(m).endswith("compound-visualization") and L(m)!="protein-complex-compound-visualization":
                    k=d(m)
                    if k.get("compound-location-id"): use[k["compound-location-id"]].add((L(pv),d(pv)["id"]))
    cur_multi=[(comp.get(loc[i].get("compound-id"),{}).get("name"),len(u)) for i,u in use.items() if i in loc and len(u)>1 and _is_chain_hub_compound_record(comp.get(loc[i].get("compound-id"),{}))]
    cur_multi_any=[(comp.get(loc[i].get("compound-id"),{}).get("name"),len(u)) for i,u in use.items() if i in loc and len(u)>1 and _is_currency_compound_record(comp.get(loc[i].get("compound-id"),{}))]
    other_multi=sum(1 for i,u in use.items() if i in loc and len(u)>1)
    tr=collections.defaultdict(set)
    for tv in r.iter():
        if L(tv)=="transport-visualization":
            for m in tv.iter():
                if L(m)=="transport-transporter-visualization":
                    k=d(m); tr[k.get("protein-location-id") or "pcv"+k.get("protein-complex-visualization-id","")].add(d(tv)["id"])
    tmulti=[len(v) for v in tr.values() if len(v)>1]
    res[p.replace("\\","/").split("/")[-1]]={"cur_multi":cur_multi,"cur_multi_any":len(cur_multi_any),"multi_any":other_multi,"transporter_multi":tmulti}
    tot["files"]+=1; tot["cur_multi_locs"]+=len(cur_multi); tot["cur_multi_files"]+=bool(cur_multi)
    tot["cur_multi_any_locs"]+=len(cur_multi_any); tot["multi_any_locs"]+=other_multi
    tot["tmulti_files"]+=bool(tmulti); tot["tmulti_extra_locs"]+=sum(x-1 for x in tmulti)
json.dump(res,open(sys.argv[2],"w"),indent=1)
print(dict(tot))
