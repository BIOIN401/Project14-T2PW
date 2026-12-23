from ev import *
def linked(st, more=()):
    """Keep a step only if it shares a main compound with another step of the set (or of `more`)."""
    out={}
    for k,s in st.items():
        me=(s["L"]|s["R"])-CUR_C
        if any(me&((t["L"]|t["R"])-CUR_C) for kk,t in st.items() if kk!=k and not same(s,t)) or any(me&((t["L"]|t["R"])-CUR_C) for t in more): out[k]=s
    return out
sd=lambda b:bsteps(b,"filled")
def uni(*ds):
    o={}
    for d in ds: o.update(d)
    return o
A=lambda n,a,o,b:o1v2c(a,o)
AL=lambda n,a,o,b:linked(o1v2c(a,o),sd(b))
O2=lambda n,a,o,b:o2(a,o)
T4=lambda n,a,o,b:o4(a,o)
U=lambda n,a,o,b:uni(A(n,a,o,b),O2(n,a,o,b),T4(n,a,o,b))
known=lambda n,a,o,b:sd(b)+list(U(n,a,o,b).values())
def minus(new,old): return {k:s for k,s in new.items() if not any(same(s,x) for x in old)}
C=lambda n,a,o,b:minus(o5(known(n,a,o,b),o),known(n,a,o,b))
C0=lambda n,a,o,b:minus(o5(sd(b),o),sd(b))
N=lambda hub,side:(lambda n,a,o,b:minus(o3(known(n,a,o,b),o,side,hub),known(n,a,o,b)))
if __name__=="__main__":
    for k,fn in {"A label":A,"A linked":AL,"A own only":lambda n,a,o,b:o1v2(a,o),"B title-in-name":O2,"T tRNA":T4,"A+B+T":U,"C closing on frame":C0,"C closing on frame+A+B+T":C,"N neighbour mods":N(True,"both"),"N no hubs":N(False,"both"),"N no hubs down":N(False,"down"),"N no hubs up":N(False,"up")}.items():
        t,d=run48(fn); print(f"{k:28}", t, "rows hit", sum(bool(v[0]) for v in d.values()), "| 32:", run32(fn))
