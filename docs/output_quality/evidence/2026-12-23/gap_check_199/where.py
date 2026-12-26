"""After the score: does a dashed step of our own file already make or use the end on the missing side? Labels as they stand, new + hidden, one per end."""
import csv,json,collections,functools
exec(open("C:/t/slimfetch/j199/score.py",encoding="utf-8").read().split("print(\"hidden by group\"")[0])
@functools.lru_cache(None)
def F(p): return json.load(open(p,encoding="utf-8"))
T=collections.defaultdict(collections.Counter); D=collections.defaultdict(collections.Counter)
for g,x in new+hid:
    side="outputs" if x["side"]=="nothing makes it" else "inputs"
    d=[r for r in F(x["file"])["reactions"] if r["status"]=="possible" and any(p["ref"]==x["cid"] for p in r[side])]
    k="no dashed step" if not d else "dashed core" if any(r.get("scope")!="neighbour" for r in d) else "dashed neighbour only"
    ev="" 
    if k=="dashed core":
        E=[e for r in d if r.get("scope")!="neighbour" for e in r["evidence"]]; ev=" / paper" if any(e.get("kind")=="paper" for e in E) else " / database only"
    T[k+ev][x["label"]]+=1; D[(g,k)][x["label"]=="gap"]+=1
for k,c in T.items(): print(k,"| gap",w(c["gap"],sum(c.values())),dict(c))
for k,c in sorted(D.items()): print(k,w(c[True],c[True]+c[False]))
