import json,collections,re
c=collections.Counter()
for f in ("ab_corpus.json","ab_show.json"):
    for lab,d in json.load(open(f))["files"].items():
        for k,n in d.items():
            if k.startswith("protein/gene-name"): c[k.split(" -> ")[0]]+=n
print(c)
