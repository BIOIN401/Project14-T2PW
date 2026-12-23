from kg import *
from t2pw_slim.lookup.kegg_parse import parse_flat, parse_module
import re
_ids=[a for a,_ in tab("list/module")]; MOD={}
for i in range(0,len(_ids),10):
    for blob in (f.get_text("https://rest.kegg.jp/get/"+"+".join(_ids[i:i+10])) or "").split("\n///"):
        m=re.search(r"ENTRY\s+(M\d{5})",blob)
        if m: MOD[m[1]]=(parse_module(blob+"\n///")[0], blob)
def has(mid,o):
    """[(rns, frm, to, gene?)] of the module; gene by the module's own orthologs, else by the reaction's."""
    og={}
    for ln in (parse_flat(MOD[mid][1]) or [{}])[0].get("ORTHOLOGY",[]):
        m=re.match(r"(\S+)\s+.*\[RN:([^\]]*)\]",ln)
        if m:
            for r in m[2].split(): og[r]=og.get(r,False) or any(k in OK[o] for k in re.findall(r"K\d{5}",m[1]))
    return [(rns,a,b,any(og[r] for r in rns if r in og) if any(r in og for r in rns) else any(gene(r,o) for r in rns)) for rns,a,b in MOD[mid][0]]
def whole(mid,o):
    h=has(mid,o); return bool(h) and all(x[3] for x in h)
def ends(mid):
    """(compounds the route starts from, compounds it ends in), currency left out."""
    r=MOD[mid][0]; A={c for _,a,_ in r for c in a}-CUR_C; Bp={c for _,_,b in r for c in b}-CUR_C
    return A-Bp, Bp-A
