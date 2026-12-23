from e10 import *
R=rows(); got=set(); drawn=set()
for n,(name,org) in R.items():
    fr=sd(BASE[n])
    for t in byrow[n]:
        if any(th(s,t) for s in fr) and (n,int(t["step_index"])) not in FALSE: drawn.add((n,t["step_index"]))
    for opt,fn in (("A",AL),("B",O2),("T",T4)):
        for k,s in fn(n,name,CODE[org],BASE[n]).items():
            rid=k.split(":")[-1]
            if rid in("32995","12937","67748"): continue
            for t in byrow[n]+(OTH[n] if opt!="A" else []):
                if th(s,t) and (n,int(t["step_index"])) not in FALSE:
                    if t["cause"]=="MAP": got.add((opt,n,t["step_index"]))
                    if opt!="A": print(opt,n,t["cause"],t["step_index"],k,s["text"][:85],"|",t["gold_step"][:120])
g={(n,i) for _,n,i in got}
print({o:len([1 for x in got if x[0]==o and x[1:] not in drawn]) for o in "ABT"},"union new",len(g-drawn),"drawn now",sorted(drawn))
left={n:len([t for t in byrow[n] if (n,t["step_index"]) not in g|drawn]) for n in R}
print("unreached",sum(left.values()),{f"{n} {R[n][0][:40]}":v for n,v in sorted(left.items(),key=lambda x:-x[1]) if v})
