import json,glob,re,collections
from pathlib import Path
used=set()
for f in glob.glob("C:/t/fast/*.txt")+glob.glob("C:/t/plant100/*.txt")+glob.glob("C:/t/slimfetch/**/*.txt",recursive=False)+glob.glob("C:/t/slimfetch/j2*/*.txt"):
    for l in open(f,encoding="utf-8",errors="ignore"):
        p=l.rstrip("\n").split("|")
        if len(p)==4: used.add((p[2].strip(),p[3].strip()))
for pat in ("C:/t/fast/*/runs/*/summary.json","C:/t/plant100/*/runs/*/summary.json","C:/t/slimfetch/*/*/*/summary.json","C:/t/slimfetch/plant/*/*/*/summary.json","C:/t/slimfetch/j2*/runs/*/summary.json"):
    for f in glob.glob(pat):
        try: s=json.load(open(f,encoding="utf-8")); used.add((s["pathway"],s["organism"]))
        except Exception: pass
Path("used.json").write_text(json.dumps(sorted(used),indent=0),encoding="utf-8")
print(len(used),collections.Counter(o for _,o in used).most_common(12))
for n in ("listPathways.json","getPathwayInfo.json"):
    try:
        d=json.load(open(n,encoding="utf-8")); print(n,type(d),list(d)[:3] if isinstance(d,dict) else d[:1]); 
        rows=next(iter(d.values())) if isinstance(d,dict) else d
        print(str(rows)[:900])
    except Exception as e: print(n,e)
