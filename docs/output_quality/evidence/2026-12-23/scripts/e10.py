"""Strict hand verdicts for option A. FALSE: name-match hits that are another reaction. OFF: read by hand as another pathway."""
from e4 import *
import csv,sys
FALSE={("207",9),("207",8),("207",13),("107",5),("113",6),("113",7),("115",3),("115",4),("115",7),("114",9)}
OFF={"201":"11888 16185","207":"21292 12709 27449 33191 78951 37015 32995 12937 67748","208":"48680 69284 32711","212":"67680","214":"10152 27485 15329 17029 22984 11304 42960",
"219":"23872","220":"11304","107":"24292","108":"12172","110":"11264","111":"36171 10388 87311","117":"13557 43892 21272 23904 13285","120":"24132 45468 24702 23596 27734 24710 27722 19889","124":"16813"}
OWN=lambda n,a,o,b:o1v2(a,o)
OWNL=lambda n,a,o,b:linked(o1v2(a,o),sd(b))
def tally(fn,out=None):
    mp,ot,on,off=set(),set(),0,0; per={}
    for n,(name,org) in rows().items():
        st=fn(n,name,CODE[org],BASE[n]); fr=sd(BASE[n]); r=[0,0,0,0]
        for k,s in st.items():
            if any(same(s,f) for f in fr): continue
            rid=k.split()[0].split(":")[-1].split("|")[0]
            h=[t for t in byrow[n]+OTH[n] if th(s,t) and (n,int(t["step_index"])) not in FALSE]
            if rid in("32995","12937","67748"): h=[]
            v="off" if rid in OFF.get(n,"").split() else "on"
            if h: 
                v="gold missed step"
                for t in h:
                    z=mp if t["cause"]=="MAP" else ot
                    if (n,t["step_index"]) not in z: z.add((n,t["step_index"])); r[0 if z is mp else 1]+=1
            elif v=="on": on+=1; r[2]+=1
            else: off+=1; r[3]+=1
            if out: out.writerow([n,name,org,"RHEA:"+rid,s["text"].split(" ",1)[-1],v," ".join(t["cause"]+":"+t["step_index"] for t in h)])
        if any(r): per[n]=tuple(r)
    return len(mp),len(ot),on,off,per
if __name__=="__main__":
    for l,f in {"label":A,"linked":AL,"own":OWN,"own linked":OWNL}.items(): print(l,tally(f),run32(f),flush=True)
    w=csv.writer(open("optA_linked.csv","w")); w.writerow("row pathway organism rhea equation verdict gold_step".split()); tally(AL,w)
    print("32, linked:"); run32(AL,True)
