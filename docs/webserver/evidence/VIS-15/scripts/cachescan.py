"""Scan the main checkout's enrichment cache (read only): which compound sources carry a pubchem cross reference."""
import json, collections, sys
c = json.load(open(sys.argv[1], encoding="utf-8"))
comps = c.get("compounds") if isinstance(c, dict) else None
print(type(c), list(c.keys())[:5] if isinstance(c, dict) else "")
cnt = collections.Counter(); ex = {}
for k, v in (comps or {}).items():
    if not isinstance(v, dict): continue
    src = k.split(":")[0]
    xr = v.get("cross_references") or {}
    for kk in xr:
        if "pubchem" in kk:
            cnt[(src, kk)] += 1; ex.setdefault((src, kk), (k, xr[kk]))
    cnt[(src, "total")] += 1
for k in sorted(cnt): print(k, cnt[k], ex.get(k))
