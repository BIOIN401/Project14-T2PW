import json
b=json.load(open("bench/bench.json")); f={r["id"]:r for r in json.load(open("bench/fidelity.json"))}
tot={m:[0,0] for m in ("png","none","path","font")}
for r in b:
    for m in tot: tot[m][0]+=r[m]["kb"]; tot[m][1]+=r[m]["s"]
print(tot)
for m in ("none","path","font"):
    print(m, "mean px diff", round(sum(f[k][m]["mean"] for k in f)/len(f),3), "gt64 %", round(sum(f[k][m]["gt64pct"] for k in f)/len(f),3))
print("ratio of svg to png size, path:", [round(r["path"]["kb"]/r["png"]["kb"],2) for r in b])
