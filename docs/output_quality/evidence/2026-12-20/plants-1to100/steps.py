import json,sys,os,collections
W=sys.argv[1]
names={}
for line in open(os.path.join(W,'batch.txt'),encoding='utf-8'):
    p=line.rstrip('\n').split("|")
    if p and p[0].strip().isdigit(): names[int(p[0])]=p[2] if len(p)>2 else ''
for n in range(1,101):
    f=os.path.join(W,'runs',str(n),'pathway.json')
    if not os.path.exists(f): print(n,'nojson',names.get(n,'')); continue
    d=json.load(open(f,encoding='utf-8'))
    rx=d.get('reactions',[])
    c=collections.Counter(r.get('status') for r in rx)
    print(n,len(rx),dict(c),names.get(n,''))
