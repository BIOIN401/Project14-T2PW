"""Calibration (the rejected idea A53 in this harness): all gene-backed reactions of the maps that hold the subject compound; and row 122 in UniProt."""
from e4 import *
def subjmaps(n,a,o,b):
    cs=set()
    base=re.sub(WAYW," ",re.sub(r"\([^)]*\)\s*$","",a)).strip()
    for p in re.split(r",\s+(?:and\s+)?|\s+and\s+",base): cs|=cids(p.strip())
    ms={m for c in cs for r in byc[c] for m in rn_map[r] if not m.startswith(("map011","map012"))}
    return {r:rstep(r,why=m) for m in ms for r in map_rn[m] if gene(r,o)}
t,d=run48(subjmaps); print("maps of subject compound",t,{n:(len(v[0]),len(v[2])) for n,v in d.items() if v[2]}, run32(subjmaps),flush=True)
for e in UP["sce"]:
    g=(e.get("genes") or [{}])[0].get("geneName",{}).get("value","")
    if g in("ELO2","ELO3","IFA38","PHS1","HSD17B12","TSC13","ELO1","OLE1","CRD1","PGS1","GEP4","TAZ1","CLD1"):
        print(g,list(labels(e))); [print("    ",a["rhea"],a["eq"]) for a in acts(e) if g[:3] not in("ELO",) or "icos" in a["eq"] or "docos" in a["eq"] or "cosan" in a["eq"]]
