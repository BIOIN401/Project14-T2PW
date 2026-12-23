from ev import *
import sys
O={"o4":lambda n,a,o,b:o4(a,o),"o2":lambda n,a,o,b:o2(a,o),"o2nc":lambda n,a,o,b:o2(a,o,False),"o1":lambda n,a,o,b:o1own(a,o),"o1v2":lambda n,a,o,b:o1v2(a,o),"o1v2c":lambda n,a,o,b:o1v2c(a,o)}
if len(sys.argv)>1: run48(O[sys.argv[1]],True); print("-----32"); run32(O[sys.argv[1]],True)
else:
    for k,fn in O.items(): print(k, run48(fn)[0], run32(fn))
