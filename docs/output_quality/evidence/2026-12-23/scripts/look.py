import sys,re
from kg import *
for q in sys.argv[1:]:
    if re.fullmatch(r"[CG]\d{5}",q): print(q,CN.get(q)); [print("   ",r,RN[r],sorted(rn_map[r])[:4]) for r in sorted(byc[q])[:25]]
    elif re.fullmatch(r"R\d{5}",q): print(q,RN.get(q),rn_map[q],rn_ec[q],{o:gene(q,o) for o in OK})
    elif re.fullmatch(r"M\d{5}",q): print(q,MODS[q]); [print("   ",r,RN.get(r),{o:gene(r,o) for o in OK}) for r in sorted(mod_rn[q])]
    else:
        print("??",q); [print("   ",c,L[:4]) for c,L in CN.items() if any(q.lower() in x.lower() for x in L)][:0]
