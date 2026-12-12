"""z10.py INTDIR HEADPREFIX [slug...] : per pathway, every SBML species' place on integration vs this head, with its role (SBO of its modifier roles)."""
import sys,json,os
sys.path.insert(0,"C:/t/oq/OQ-50/src")
from t2pw.vision.checks.output_checks import sbml_facts
ROLE={"SBO:0000013":"transporter","SBO:0000460":"enzyme","SBO:0000019":"modifier","SBO:0000020":"inhibitor","SBO:0000459":"stimulator","SBO:0000013 ":"transporter"}
def load(path):
    sf=sbml_facts(open(path,encoding="utf-8").read())
    roles={}
    for r in sf["reactions"]:
        for sid,sbo in r["modifiers"]:
            roles.setdefault(sid,set()).add(ROLE.get(sbo,sbo or "modifier"))
    for it in sf["interactions"]:
        for k in ("source_species","target_species"):
            if it[k]: roles.setdefault(it[k],set()).add("link-end")
    d={}
    for sid,s in sf["species"].items():
        d.setdefault(s["name"],[]).append((s["comp"],"/".join(sorted(roles.get(sid,{"participant"})))))
    return d
def main():
    a,b=sys.argv[1],sys.argv[2]; slugs=sys.argv[3:]
    for spec in slugs:
        slug,_,lab=spec.partition("=")
        pa=os.path.join(a,slug,"served.sbml"); pb=os.path.join(b+"-"+slug if not os.path.isdir(b) else os.path.join(b,slug),"served.sbml") if False else None
        pb=os.path.join("C:/t/vis-runs/out/oq",b+"-"+(lab or slug),slug,"served.sbml")
        if not os.path.exists(pa) or not os.path.exists(pb): print("MISSING",slug,pa,pb); continue
        A,B=load(pa),load(pb); n=0
        print("== %s: %d species integration, %d head"%(slug,sum(map(len,A.values())),sum(map(len,B.values()))))
        for name in sorted(set(A)|set(B)):
            ca=sorted(A.get(name,[])); cb=sorted(B.get(name,[]))
            if ca!=cb:
                n+=1; print("  %-40s INT %s | HEAD %s"%(name[:40],ca,cb))
        print("  changes:",n)
main()
