from ev import *
seed = lambda b: bsteps(b, "filled")
O = {"O1 label": lambda n,a,o,b: o1(a,o), "O1own label, own only": lambda n,a,o,b: o1own(a,o), "O2 module title in name, chain": lambda n,a,o,b: o2(a,o), "O2 no chain filter": lambda n,a,o,b: o2(a,o,False),
 "O4 tRNA": lambda n,a,o,b: o4(a,o), "O5 closing(frame)": lambda n,a,o,b: o5(seed(b),o),
 "O3 neighbour modules (frame)": lambda n,a,o,b: o3(seed(b),o), "O3 no hubs": lambda n,a,o,b: o3(seed(b),o,hubs=False),
 "O3 after O1+O2": lambda n,a,o,b: o3(seed(b)+list(o1own(a,o).values())+list(o2(a,o).values()),o), "O3 no hubs after O1+O2": lambda n,a,o,b: o3(seed(b)+list(o1own(a,o).values())+list(o2(a,o).values()),o,hubs=False),
 "O5 after O1+O2": lambda n,a,o,b: o5(seed(b)+list(o1own(a,o).values())+list(o2(a,o).values()),o)}
t,_=run48(lambda n,a,o,b:{str(i):s for i,s in enumerate(seed(b))}); print("current frame itself: MAP targets it already draws solid", t)
t,d=run48(lambda n,a,o,b:{str(i):s for i,s in enumerate(bsteps(b,'possible'))}); print("...or dashed", t, {k:len(v[0]) for k,v in d.items() if v[0]})
for k, fn in O.items(): print(f"{k:38} 48 new names: MAP/other/rest {run48(fn)[0]}   32 names: frame/new/extra/gold {run32(fn)}")
