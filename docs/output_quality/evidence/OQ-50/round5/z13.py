import json,sys
a,b,slug=sys.argv[1:4]
A=json.load(open("C:/t/vis-runs/scratch/oq/OQ-50/z11/%s/%s.json"%(a,slug),encoding="utf-8")); B=json.load(open("C:/t/vis-runs/scratch/oq/OQ-50/z11/%s/%s.json"%(b,slug),encoding="utf-8"))
print(a,A["style"],A["crossings"],"|",b,B["style"],B["crossings"])
sa,sb=set(A["pairs"]),set(B["pairs"])
print("ONLY",a); [print("  ",x) for x in sorted(sa-sb)]
print("ONLY",b); [print("  ",x) for x in sorted(sb-sa)]
for k in ("covered","crossed"):
    print(k,a,A[k]); print(k,b,B[k])
