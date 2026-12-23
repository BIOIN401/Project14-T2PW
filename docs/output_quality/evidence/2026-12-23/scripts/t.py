from mlib import *
print(len(MOD), sum(bool(v[0]) for v in MOD.values()))
for m in ("M00087","M00002","M00007","M00063","M00909","M00793","M00741","M00307","M00093","M00060"): print(m,MODS.get(m),ends(m) if m in MOD else None,{o:whole(m,o) for o in OK} if m in MOD else "")
