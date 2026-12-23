from e4 import *
for n,(name,org) in rows().items():
    for k,s in A(n,name,CODE[org],BASE[n]).items():
        for t in byrow[n]+OTH[n]:
            if th(s,t): print(n,t["step_index"],t["cause"],"|",t["gold_step"][:110],"<<",s["text"][:120])
