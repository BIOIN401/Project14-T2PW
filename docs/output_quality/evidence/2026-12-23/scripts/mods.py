import sys
from fx import F
f=F(); k=int(sys.argv[1])
ids=[l.split("\t")[0] for l in f.get_text("https://rest.kegg.jp/list/module").splitlines()]
B=[ids[i:i+10] for i in range(0,len(ids),10)][k::3]
for b in B: f.get_text("https://rest.kegg.jp/get/"+"+".join(b))
print("ok",len(B),F.live)
