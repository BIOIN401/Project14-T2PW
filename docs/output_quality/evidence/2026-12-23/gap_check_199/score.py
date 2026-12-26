"""Job 199: joins key and labels once. Rules: JOB.md, written before any answer. Primary = the readers' labels as they stand (reader A on shared ends)."""
import csv,json,math,random,collections
J="C:/t/slimfetch/"; SIDE={"nothing makes it":"unmade","nothing uses it":"unused"}
rd=lambda p:list(csv.DictReader(open(J+p,encoding="utf-8-sig")))
def w(k,n,z=1.959964):
    if not n: return "n/a"
    p=k/n;d=1+z*z/n;c=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return f"{k} of {n} = {100*p:.1f}% (95% {100*(c-h):.0f} to {100*(c+h):.0f})"
a={x["n"]:x for x in rd("j199/labels_a.csv")}; b={x["n"]:x for x in rd("j199/labels_b.csv")}; lab={**b,**a}
grp={x["n"]:x["group"] for x in rd("j199key/key.csv")}; assert set(grp)==set(lab) and len(lab)==280
ends={}
for p in ("j197/vote.json","j199/rest.json","j197rev/hidden.json"): ends.update(json.load(open(J+p,encoding="utf-8"))["ends"])
idx={(f,e["compound"],e["side"]):e for f,es in ends.items() for e in es}
g_of=lambda x:(lambda e:"called" if e["kind"]=="gap" else "turned" if "votes" in e else "notasked")(idx[(x["file"],x["cid"],SIDE[x["side"]])])
for n,x in lab.items(): assert g_of(x)==grp[n],n
new=[(grp[n],x) for n,x in lab.items()]; hid=[(g_of(x),x) for x in rd("j194hid/hidden.csv")]
print("hidden by group",collections.Counter(g for g,_ in hid),"labels new",collections.Counter((g,x["label"]) for g,x in new))
print("hidden labels",collections.Counter((g,x["label"]) for g,x in hid))
N={"called":184,"turned":235,"notasked":759}   # never labelled ends by group (draw.py)
def recall(new,hid,isgap,reps=4000):
    S={g:[isgap(x) for q,x in new if q==g] for g in N}; H={g:sum(isgap(x) for q,x in hid if q==g) for g in N}
    f=lambda S:(lambda T:T["called"]/max(sum(T.values()),1e-9))({g:N[g]*sum(S[g])/len(S[g])+H[g] for g in N})
    R=random.Random(1); bs=sorted(f({g:R.choices(v,k=len(v)) for g,v in S.items()}) for _ in range(reps))
    T={g:N[g]*sum(S[g])/len(S[g])+H[g] for g in N}
    return f"{100*f(S):.1f}% (95% {100*bs[int(.025*reps)]:.0f} to {100*bs[int(.975*reps)]:.0f}); gaps estimated called {T['called']:.0f}, turned {T['turned']:.0f}, not asked {T['notasked']:.0f}; seen in the sample {({g:(sum(S[g]),len(S[g])) for g in N})}, hidden {H}"
def show(t,new,hid,isgap=lambda x:x["label"]=="gap"):
    c=[x for g,x in new if g=="called"]; h=[x for g,x in hid if g=="called"]; k=sum(map(isgap,c)); m=sum(map(isgap,h))
    print(f"\n{t}\n  right calls, pooled {w(k+m,len(c)+len(h))} | new draw {w(k,len(c))} | hidden {w(m,len(h))}\n  gaps found {recall(new,hid,isgap)}")
show("PRIMARY, labels as they stand",new,hid)
show("without unclear",[t for t in new if t[1]["label"]!="unclear"],[t for t in hid if t[1]["label"]!="unclear"])
show("without unclear and doubtful",[t for t in new if t[1]["label"]!="unclear" and t[1]["sure"]=="yes"],[t for t in hid if t[1]["label"]!="unclear" and t[1]["sure"]=="yes"])
sw=lambda ns:[(g,{**x,"label":"gap" if x["label"]!="gap" else "exit"} if x["n"] in ns else x) for g,x in new]
show("1003 by reader B (exit)",sw({"1003"}),hid); show("checker's two, 1076 and 1180, as gaps",sw({"1076","1180"}),hid)
nr=lambda L:[t for t in L if t[1]["row"]!="dev24_123"]; print("\ndev24_123 ends new",[(g,x["n"],x["molecule"],x["label"]) for g,x in new if x["row"]=="dev24_123"],"hidden",[(g,x["label"]) for g,x in hid if x["row"]=="dev24_123"])
show("without dev24_123 (yeast ether lipid)",nr(new),nr(hid))
print("\ngroups of the checker's points",{n:grp[n] for n in ("1076","1180","1057","1092","1245","1255","1190","1251","1003")})
wrong=[x for g,x in new+hid if g=="called" and x["label"]!="gap"]
print("wrong calls",len(wrong),collections.Counter((x["label"],x["sub"]) for x in wrong)); print("  wrong marked doubtful",sum(x["sure"]!="yes" for x in wrong),"by pathway",collections.Counter(x["row"] for x in wrong).most_common(6))
for k in ("open","plant"):
    print(k,w(sum(x["label"]=="gap" for g,x in new+hid if g=="called" and x["kind"]==k),sum(g=="called" and x["kind"]==k for g,x in new+hid)))
miss=[(g,x) for g,x in new+hid if g!="called" and x["label"]=="gap"]; print("missed gaps",len(miss),collections.Counter((g,x["sub"]) for g,x in miss))
V=collections.defaultdict(list)
for g,x in new+hid:
    if g=="called": V[sum(q["answer"]=="gap" for q in idx[(x["file"],x["cid"],SIDE[x["side"]])]["votes"])].append(x["label"]=="gap")
for v,L in sorted(V.items()): print("votes for gap",v,w(sum(L),len(L)))
