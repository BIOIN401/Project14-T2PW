from ev import *
import sys
O={"o4":lambda n,a,o,b:o4(a,o),"o2":lambda n,a,o,b:o2(a,o),"o1":lambda n,a,o,b:o1own(a,o)}
fn=O[sys.argv[1]]
run48(fn,True); print("-----32"); run32(fn,True)
