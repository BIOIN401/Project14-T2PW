import json,collections
r=json.load(open("C:/t/vis17-work/ab17.json",encoding="utf-8"))
c=collections.Counter((x["file"].split("/")[0],x["file"].split("/")[-1],x["kind"],x["db"]) for x in r["removed"])
for k,v in sorted(c.items()): print(k,v)
print("ADDED", collections.Counter((x["file"].split("/")[-1],x["kind"]) for x in r["added"]))
print("NOT_REFUSED")
for x in r["removed_not_refused_by_pwml"]: print(x)
print([x for x in r["added"]][:4])
